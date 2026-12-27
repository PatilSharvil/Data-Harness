"""profile_data: a deterministic overview of one loaded table."""

from __future__ import annotations

import warnings
from typing import Any

from langchain_core.tools import BaseTool, tool

from dataharness.dataset import Dataset
from dataharness.jsonutil import jsonable
from dataharness.tools.context import ToolContext


def build_profile(dataset: Dataset, table: str = "data") -> dict[str, Any]:
    loaded = dataset.get(table)
    frame = loaded.frame
    numeric = frame.select_dtypes(include="number")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        numeric_summary = numeric.describe().to_dict() if len(numeric.columns) else {}

    return jsonable(
        {
            "table": loaded.name,
            "rows": int(len(frame)),
            "columns": int(len(frame.columns)),
            "column_names": [str(column) for column in frame.columns],
            "dtypes": {str(column): str(dtype) for column, dtype in frame.dtypes.items()},
            "missing_values": {
                str(column): int(count) for column, count in frame.isna().sum().items()
            },
            "total_missing_cells": int(frame.isna().to_numpy().sum()),
            "duplicate_rows": int(frame.duplicated().sum()),
            "numeric_summary": numeric_summary,
            "sample_rows": frame.head(5).to_dict(orient="records"),
        }
    )


def build_profile_tool(ctx: ToolContext) -> BaseTool:
    @tool("profile_data")
    def profile_data(table: str = "data") -> dict[str, Any]:
        """Profile a loaded table: row/column counts, data types, missing values,
        duplicate rows, numeric summary and the first five rows.

        Use this before deciding how to analyse a table.
        """

        return build_profile(ctx.dataset, table)

    return profile_data
