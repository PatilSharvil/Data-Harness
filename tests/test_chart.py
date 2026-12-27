from __future__ import annotations

from dataclasses import replace

import pandas as pd
import pytest
from pydantic import ValidationError

from dataharness.errors import DataLoadError, ToolExecutionError
from dataharness.tools import build_tools
from dataharness.tools.context import ToolContext

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _context(dataset, config, tmp_path):
    return ToolContext(dataset=dataset, config=config, run_dir=tmp_path / "run")


def test_supported_chart_types_produce_pngs_and_plotted_data(sales_dataset, config, tmp_path):
    ctx = _context(sales_dataset, config, tmp_path)
    chart = build_tools(ctx)["make_chart"]

    bar = chart.invoke(
        {
            "chart_type": "bar",
            "x": "region",
            "y": "revenue",
            "agg": "sum",
            "title": "Revenue by region",
        }
    )
    assert bar["ok"] is True
    assert bar["chart_id"] == "chart-1"
    assert bar["path"] == "artifacts/chart-1.png"
    assert bar["title"] == "Revenue by region"
    assert bar["y"] == "revenue"
    assert bar["agg"] == "sum"
    assert bar["rows_used"] == 4
    assert bar["rows_dropped"] == 0
    assert bar["plotted_data"] == [
        {"x": "East", "y": 70.0},
        {"x": "North", "y": 200.0},
        {"x": "South", "y": 50.0},
    ]
    assert bar["plotted_points"] == 3
    assert bar["plotted_data_truncated"] is False

    counts = chart.invoke({"chart_type": "bar", "x": "region"})
    assert counts["chart_id"] == "chart-2"
    assert counts["agg"] == "count"
    assert counts["y"] is None
    assert counts["title"] == "row count by region"
    assert counts["plotted_data"] == [
        {"x": "East", "y": 1},
        {"x": "North", "y": 2},
        {"x": "South", "y": 1},
    ]

    line = chart.invoke(
        {"chart_type": "line", "x": "order_id", "y": "revenue", "agg": "none"}
    )
    assert line["chart_id"] == "chart-3"
    assert [point["x"] for point in line["plotted_data"]] == [1, 2, 3, 4]
    assert line["agg"] == "none"

    scatter = chart.invoke({"chart_type": "scatter", "x": "order_id", "y": "revenue"})
    assert scatter["chart_id"] == "chart-4"
    assert len(scatter["plotted_data"]) == 4

    histogram = chart.invoke({"chart_type": "histogram", "x": "revenue"})
    assert histogram["chart_id"] == "chart-5"
    assert histogram["ok"] is True
    assert histogram["rows_used"] == 4
    assert sum(item["count"] for item in histogram["plotted_data"]) == 4
    assert all(
        item["bin_start"] <= item["bin_end"] for item in histogram["plotted_data"]
    )

    assert [record["chart_id"] for record in ctx.charts] == [
        "chart-1",
        "chart-2",
        "chart-3",
        "chart-4",
        "chart-5",
    ]
    for record in ctx.charts:
        file = ctx.run_dir / record["path"]
        assert file.is_file()
        assert file.read_bytes().startswith(PNG_SIGNATURE)
    assert ctx.chart("missing") is None


def test_missing_values_are_dropped_and_counted(make_dataset, config, tmp_path):
    dataset = make_dataset(
        pd.DataFrame(
            {
                "region": ["A", "A", None, "B"],
                "revenue": [10.0, None, 20.0, 30.0],
            }
        )
    )
    ctx = _context(dataset, config, tmp_path)
    chart = build_tools(ctx)["make_chart"]

    result = chart.invoke(
        {"chart_type": "bar", "x": "region", "y": "revenue", "agg": "sum"}
    )

    assert result["rows_used"] == 2
    assert result["rows_dropped"] == 2
    assert result["plotted_data"] == [{"x": "A", "y": 10.0}, {"x": "B", "y": 30.0}]
    assert (ctx.run_dir / result["path"]).is_file()


def test_count_without_y_counts_all_rows_and_reports_dropped(make_dataset, config, tmp_path):
    dataset = make_dataset(pd.DataFrame({"region": ["A", "B", "A", None]}))
    ctx = _context(dataset, config, tmp_path)
    chart = build_tools(ctx)["make_chart"]

    result = chart.invoke({"chart_type": "bar", "x": "region", "agg": "none"})

    assert result["plotted_data"] == [{"x": "A", "y": 2}, {"x": "B", "y": 1}]
    assert result["rows_used"] == 3
    assert result["rows_dropped"] == 1


@pytest.mark.parametrize(
    ("spec", "fragment"),
    [
        ({"chart_type": "bar", "x": "missing_col"}, "not found"),
        ({"chart_type": "scatter", "x": "order_id"}, "both x and y"),
        ({"chart_type": "scatter", "x": "region", "y": "revenue"}, "numeric"),
        ({"chart_type": "scatter", "x": "order_id", "y": "revenue", "agg": "sum"}, "raw points"),
        ({"chart_type": "histogram", "x": "revenue", "y": "order_id"}, "only x"),
        ({"chart_type": "histogram", "x": "region"}, "numeric"),
        ({"chart_type": "histogram", "x": "revenue", "agg": "mean"}, "does not aggregate"),
        ({"chart_type": "bar", "x": "region", "agg": "sum"}, "needs a y column"),
        ({"chart_type": "bar", "x": "region", "y": "product", "agg": "mean"}, "numeric"),
        ({"chart_type": "line", "x": "order_id", "y": "product"}, "numeric"),
    ],
)
def test_invalid_chart_specs_fail_clearly_without_creating_files(
    sales_dataset, config, tmp_path, spec, fragment
):
    ctx = _context(sales_dataset, config, tmp_path)
    chart = build_tools(ctx)["make_chart"]

    with pytest.raises(ToolExecutionError) as excinfo:
        chart.invoke(spec)

    assert fragment.lower() in str(excinfo.value).lower()
    assert ctx.charts == []
    assert list(ctx.artifacts_dir.glob("*.png")) == []


def test_unknown_table_and_empty_input_are_rejected(make_dataset, config, tmp_path):
    dataset = make_dataset(pd.DataFrame({"x": [None, None]}))
    ctx = _context(dataset, config, tmp_path)
    chart = build_tools(ctx)["make_chart"]

    with pytest.raises(DataLoadError):
        chart.invoke({"chart_type": "histogram", "x": "x", "table": "nope"})

    with pytest.raises(ToolExecutionError) as excinfo:
        chart.invoke({"chart_type": "histogram", "x": "x"})
    assert "no non-missing" in str(excinfo.value).lower()
    assert list(ctx.artifacts_dir.glob("*.png")) == []


def test_unknown_chart_type_is_rejected_by_schema(sales_dataset, config, tmp_path):
    ctx = _context(sales_dataset, config, tmp_path)
    chart = build_tools(ctx)["make_chart"]

    with pytest.raises(ValidationError):
        chart.invoke({"chart_type": "pie", "x": "region"})


def test_long_category_axis_and_line_with_many_points_still_save(make_dataset, config, tmp_path):
    frame = pd.DataFrame(
        {
            "category": [f"category-{index % 15:02d}" for index in range(50)],
            "x": list(range(50)),
            "y": [index * 1.5 for index in range(50)],
        }
    )
    ctx = ToolContext(
        dataset=make_dataset(frame),
        config=replace(config, runs_dir=tmp_path / "runs2"),
        run_dir=tmp_path / "run2",
    )
    chart = build_tools(ctx)["make_chart"]

    bars = chart.invoke({"chart_type": "bar", "x": "category", "y": "x", "agg": "sum"})
    line = chart.invoke({"chart_type": "line", "x": "x", "y": "y"})

    assert bars["plotted_points"] == 15
    assert line["plotted_points"] == 50
    assert (ctx.run_dir / bars["path"]).is_file()
    assert (ctx.run_dir / line["path"]).is_file()
