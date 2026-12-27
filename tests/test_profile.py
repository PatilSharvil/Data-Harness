from __future__ import annotations

import json

import pandas as pd
import pytest

from dataharness.errors import DataLoadError
from dataharness.tools.profile import build_profile, build_profile_tool
from dataharness.tools.context import ToolContext


def test_profile_reports_missing_values_duplicates_and_summary(make_dataset, config, tmp_path):
    frame = pd.DataFrame(
        {
            "region": ["A", "A", "B", "B", None],
            "sales": [10.0, None, 30.0, 30.0, 40.0],
            "note": ["x", "x", "y", "y", "z"],
        }
    )
    dataset = make_dataset(frame)

    profile = build_profile(dataset)

    assert profile["table"] == "data"
    assert profile["rows"] == 5
    assert profile["columns"] == 3
    assert profile["column_names"] == ["region", "sales", "note"]
    assert profile["missing_values"] == {"region": 1, "sales": 1, "note": 0}
    assert profile["total_missing_cells"] == 2
    assert profile["duplicate_rows"] == 1
    assert profile["numeric_summary"]["sales"]["count"] == 4.0
    assert profile["numeric_summary"]["sales"]["mean"] == 27.5
    assert profile["numeric_summary"]["sales"]["min"] == 10.0
    assert profile["numeric_summary"]["sales"]["max"] == 40.0
    assert len(profile["sample_rows"]) == 5
    assert profile["sample_rows"][1]["sales"] is None
    assert profile["sample_rows"][4]["region"] is None
    # Strict JSON, without NaN tokens, is what the trace and ToolMessage need.
    json.dumps(profile, allow_nan=False)

    ctx = ToolContext(dataset=dataset, config=config, run_dir=tmp_path / "run")
    via_tool = build_profile_tool(ctx).invoke({"table": "data"})
    assert via_tool == profile


def test_profile_rejects_unknown_table(sales_dataset):
    with pytest.raises(DataLoadError) as excinfo:
        build_profile(sales_dataset, "nope")
    assert "nope" in str(excinfo.value)


def test_profile_handles_no_numeric_columns_and_zero_rows(tmp_path, make_dataset):
    dataset = make_dataset(pd.DataFrame({"name": ["a", "b"], "city": ["x", "y"]}))
    profile = build_profile(dataset)
    assert profile["numeric_summary"] == {}

    empty = tmp_path / "headers_only.csv"
    empty.write_text("region,revenue\n", encoding="utf-8")
    from dataharness.dataset import load_dataset

    empty_profile = build_profile(load_dataset(empty))
    assert empty_profile["rows"] == 0
    assert empty_profile["duplicate_rows"] == 0
    assert empty_profile["sample_rows"] == []
    json.dumps(empty_profile, allow_nan=False)
