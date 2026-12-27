"""make_chart: deterministic PNG charts from a validated specification."""

from __future__ import annotations

from typing import Any, Literal

import matplotlib

matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from langchain_core.tools import BaseTool, tool  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from dataharness.errors import ToolExecutionError  # noqa: E402
from dataharness.jsonutil import jsonable  # noqa: E402
from dataharness.tools.context import ToolContext  # noqa: E402

Aggregation = Literal["none", "mean", "sum", "count", "median", "min", "max"]
ChartType = Literal["bar", "line", "scatter", "histogram"]
_MAX_POINTS_PREVIEW = 100
_BLUE = "#3B73B9"


class ChartInput(BaseModel):
    chart_type: ChartType = Field(
        description="bar, line, scatter or histogram."
    )
    x: str = Field(description="Column for the x-axis (or the numeric column for a histogram).")
    y: str | None = Field(
        default=None,
        description=(
            "Column for the y-axis. Required for scatter and line. For bar/line, "
            "omit y with agg='count' (or agg='none') to count rows per x value."
        ),
    )
    agg: Aggregation = Field(
        default="none",
        description=(
            "How to combine rows with the same x: none, mean, sum, count, median, "
            "min or max. Use none for raw points (scatter/line), or omit y to count "
            "rows per x value. Histogram takes no aggregation."
        ),
    )
    table: str = Field(default="data", description="Loaded table name.")
    title: str | None = Field(default=None, description="Optional chart title.")


def _require_columns(frame: pd.DataFrame, table: str, columns: list[str]) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        available = ", ".join(str(column) for column in frame.columns)
        raise ToolExecutionError(
            f"Column(s) {missing} not found in table {table!r}. "
            f"Available columns: {available}."
        )


def _is_numeric(series: pd.Series) -> bool:
    return bool(pd.api.types.is_numeric_dtype(series))


def _prepare(
    frame: pd.DataFrame, table: str, spec: ChartInput
) -> dict[str, Any]:
    """Validate the spec and return plotting data plus a description."""

    chart_type = spec.chart_type
    x = spec.x
    y = spec.y
    agg = spec.agg
    rows_total = len(frame)

    if chart_type == "histogram":
        if y is not None:
            raise ToolExecutionError("A histogram uses only x; omit y.")
        if agg != "none":
            raise ToolExecutionError("A histogram does not aggregate; leave agg as 'none'.")
        _require_columns(frame, table, [x])
        present = frame[x].dropna()
        if len(present) == 0:
            raise ToolExecutionError(f"Column {x!r} has no non-missing values.")
        if not _is_numeric(frame[x]):
            raise ToolExecutionError(f"Histogram column {x!r} must be numeric.")
        values = present.astype(float)
        edges = np.histogram_bin_edges(values.to_numpy(), bins="auto")
        counts, _ = np.histogram(values.to_numpy(), bins=edges)
        plotted = [
            {
                "bin_start": float(edges[index]),
                "bin_end": float(edges[index + 1]),
                "count": int(counts[index]),
            }
            for index in range(len(counts))
        ]
        return {
            "plot": {"kind": "histogram", "values": values.to_numpy(), "edges": edges},
            "plotted_data": plotted,
            "chart_type": chart_type,
            "resolved_x": x,
            "resolved_y": None,
            "resolved_agg": "none",
            "y_label": "Frequency",
            "default_title": f"Distribution of {x}",
            "rows_used": int(len(values)),
            "rows_dropped": int(rows_total - len(values)),
        }

    if chart_type == "scatter":
        if not y:
            raise ToolExecutionError("A scatter chart requires both x and y.")
        if agg != "none":
            raise ToolExecutionError("A scatter chart plots raw points; set agg to 'none'.")
        _require_columns(frame, table, [x, y])
        if not _is_numeric(frame[x]) or not _is_numeric(frame[y]):
            raise ToolExecutionError("Scatter x and y columns must both be numeric.")
        clean = frame[[x, y]].dropna()
        if clean.empty:
            raise ToolExecutionError("No rows remain after removing missing x/y values.")
        plotted = [
            {"x": jsonable(x_value), "y": jsonable(y_value)}
            for x_value, y_value in clean.itertuples(index=False, name=None)
        ]
        return {
            "plot": {"kind": "scatter", "x": clean[x].to_numpy(), "y": clean[y].to_numpy()},
            "plotted_data": plotted,
            "chart_type": chart_type,
            "resolved_x": x,
            "resolved_y": y,
            "resolved_agg": "none",
            "y_label": y,
            "default_title": f"{y} vs {x}",
            "rows_used": int(len(clean)),
            "rows_dropped": int(rows_total - len(clean)),
        }

    # bar and line
    if y is None:
        if agg not in ("none", "count"):
            raise ToolExecutionError(
                f"agg={agg!r} needs a y column. To count rows per {x!r}, omit y "
                "or use agg='count'."
            )
        resolved_agg = "count"
        _require_columns(frame, table, [x])
        clean = frame[[x]].dropna()
        if clean.empty:
            raise ToolExecutionError(f"Column {x!r} has no non-missing values.")
        grouped = (
            clean.groupby(x, sort=True, dropna=True)
            .size()
            .reset_index(name="value")
        )
        y_column = "value"
        y_label = "row count"
    else:
        _require_columns(frame, table, [x, y])
        resolved_agg = agg
        clean = frame[[x, y]].dropna()
        if clean.empty:
            raise ToolExecutionError(
                "No rows remain after removing missing x/y values."
            )
        if resolved_agg == "none":
            if not _is_numeric(frame[y]):
                raise ToolExecutionError(
                    f"y column {y!r} must be numeric for bar/line charts. "
                    "Use agg='count' to count rows, or omit y."
                )
            grouped = clean[[x, y]]
            y_column = y
        elif resolved_agg == "count":
            grouped = (
                clean.groupby(x, sort=True, dropna=True)[y]
                .count()
                .reset_index(name="value")
            )
            y_column = "value"
        else:
            if not _is_numeric(frame[y]):
                raise ToolExecutionError(
                    f"y column {y!r} must be numeric for agg={resolved_agg!r}."
                )
            grouped = (
                clean.groupby(x, sort=True, dropna=True)[y]
                .agg(resolved_agg)
                .dropna()
                .reset_index(name="value")
            )
            y_column = "value"
        y_label = y if resolved_agg == "none" else f"{resolved_agg}({y})"

    if grouped.empty:
        raise ToolExecutionError("No data points remain to plot.")

    if chart_type == "line":
        try:
            grouped = grouped.sort_values(x, kind="mergesort")
        except TypeError:
            pass
        default_title = f"{y_label} by {x}"
    else:
        default_title = f"{y_label} by {x}"

    plotted = [
        {"x": jsonable(x_value), "y": jsonable(y_value)}
        for x_value, y_value in grouped[[x, y_column]].itertuples(index=False, name=None)
    ]
    return {
        "plot": {
            "kind": chart_type,
            "x": grouped[x].tolist(),
            "y": grouped[y_column].astype(float).tolist(),
        },
        "plotted_data": plotted,
        "chart_type": chart_type,
        "resolved_x": x,
        "resolved_y": y if resolved_agg != "count" else None,
        "resolved_agg": resolved_agg,
        "y_label": y_label,
        "default_title": default_title,
        "rows_used": int(len(clean)),
        "rows_dropped": int(rows_total - len(clean)),
    }


def _draw(plot: dict[str, Any], *, x_label: str, y_label: str, title: str) -> Any:
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    kind = plot["kind"]
    if kind == "histogram":
        ax.hist(plot["values"], bins=plot["edges"], color=_BLUE, edgecolor="white")
        ax.grid(axis="y", alpha=0.25)
    elif kind == "scatter":
        ax.scatter(plot["x"], plot["y"], color=_BLUE, alpha=0.75, s=30)
        ax.grid(alpha=0.25)
    elif kind == "bar":
        labels = [str(jsonable(value)) for value in plot["x"]]
        ax.bar(labels, plot["y"], color=_BLUE)
        ax.grid(axis="y", alpha=0.25)
        if len(labels) > 10:
            ax.tick_params(axis="x", labelrotation=45)
            for label in ax.get_xticklabels():
                label.set_horizontalalignment("right")
    elif kind == "line":
        marker = "o" if len(plot["x"]) <= 40 else None
        ax.plot(plot["x"], plot["y"], color=_BLUE, linewidth=2, marker=marker)
        ax.grid(axis="y", alpha=0.25)
    else:  # pragma: no cover - guarded by the Literal schema
        raise ToolExecutionError(f"Unsupported chart type: {kind}")

    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.set_title(title)
    fig.tight_layout()
    return fig


def create_chart(ctx: ToolContext, spec: ChartInput) -> dict[str, Any]:
    loaded = ctx.dataset.get(spec.table)
    prepared = _prepare(loaded.frame, loaded.name, spec)
    title = spec.title.strip() if spec.title and spec.title.strip() else prepared["default_title"]

    chart_id = ctx.next_chart_id()
    relative_path = f"artifacts/{chart_id}.png"
    absolute_path = ctx.run_dir / relative_path
    absolute_path.parent.mkdir(parents=True, exist_ok=True)

    fig = None
    try:
        fig = _draw(
            prepared["plot"],
            x_label=spec.x,
            y_label=prepared["y_label"],
            title=title,
        )
        fig.savefig(absolute_path, format="png", dpi=120, bbox_inches="tight")
    except Exception as exc:
        if absolute_path.exists():
            absolute_path.unlink(missing_ok=True)
        raise ToolExecutionError(f"Could not create chart: {exc}") from exc
    finally:
        if fig is not None:
            plt.close(fig)

    record: dict[str, Any] = {
        "chart_id": chart_id,
        "path": relative_path,
        "chart_type": prepared["chart_type"],
        "table": loaded.name,
        "x": prepared["resolved_x"],
        "y": prepared["resolved_y"],
        "agg": prepared["resolved_agg"],
        "title": title,
    }
    ctx.register_chart(record)

    plotted = prepared["plotted_data"]
    preview = plotted[:_MAX_POINTS_PREVIEW]
    return jsonable(
        {
            "ok": True,
            **record,
            "rows_used": prepared["rows_used"],
            "rows_dropped": prepared["rows_dropped"],
            "plotted_points": len(plotted),
            "plotted_data": preview,
            "plotted_data_truncated": len(plotted) > _MAX_POINTS_PREVIEW,
        }
    )


def build_chart_tool(ctx: ToolContext) -> BaseTool:
    @tool("make_chart", args_schema=ChartInput)
    def make_chart(
        chart_type: ChartType,
        x: str,
        y: str | None = None,
        agg: Aggregation = "none",
        table: str = "data",
        title: str | None = None,
    ) -> dict[str, Any]:
        """Create a PNG chart and return its chart_id, relative path and the data
        that was plotted. Supported charts: bar (categories on x; count rows per x
        when y is omitted or agg='count', or use sum/mean/median/min/max on a
        numeric y), line (numeric y over x, raw or aggregated), scatter (two
        numeric columns, raw points) and histogram (one numeric column x).
        Reference the returned chart_id in finish() to attach the chart to the
        final answer. Missing values in plotted columns are removed and counted
        in rows_dropped.
        """

        return create_chart(ctx, ChartInput(chart_type=chart_type, x=x, y=y, agg=agg, table=table, title=title))

    return make_chart
