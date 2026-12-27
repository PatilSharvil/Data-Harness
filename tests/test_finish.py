from __future__ import annotations

import pytest
from pydantic import ValidationError

from dataharness.errors import ToolExecutionError
from dataharness.tools import build_tools
from dataharness.tools.context import ToolContext
from dataharness.tools.finish import FinishInput, validate_finish_payload


def _context(sales_dataset, config, tmp_path):
    return ToolContext(dataset=sales_dataset, config=config, run_dir=tmp_path / "run")


def test_finish_schema_defaults_and_normalizes_values(sales_dataset, config, tmp_path):
    ctx = _context(sales_dataset, config, tmp_path)

    payload = validate_finish_payload(ctx, {"answer": "  Two rows.  "})

    assert payload == {"answer": "Two rows.", "assumptions": [], "chart_ids": []}


def test_finish_rejects_blank_or_missing_answer(sales_dataset, config, tmp_path):
    ctx = _context(sales_dataset, config, tmp_path)

    with pytest.raises(ValidationError):
        validate_finish_payload(ctx, {"answer": "   "})
    with pytest.raises(ValidationError):
        validate_finish_payload(ctx, {})
    with pytest.raises(ValidationError):
        FinishInput.model_validate({"answer": ""})


def test_finish_validates_chart_ids_and_cleans_assumptions(sales_dataset, config, tmp_path):
    ctx = _context(sales_dataset, config, tmp_path)
    tools = build_tools(ctx)

    with pytest.raises(ToolExecutionError) as excinfo:
        validate_finish_payload(
            ctx, {"answer": "See chart.", "chart_ids": ["chart-1"]}
        )
    assert "chart-1" in str(excinfo.value)
    assert "none" in str(excinfo.value).lower()

    tools["make_chart"].invoke({"chart_type": "bar", "x": "region"})
    payload = validate_finish_payload(
        ctx,
        {
            "answer": "  North has the most rows.  ",
            "assumptions": ["  Rows are orders.  ", "", "   "],
            "chart_ids": ["chart-1", "chart-1"],
        },
    )
    assert payload == {
        "answer": "North has the most rows.",
        "assumptions": ["Rows are orders."],
        "chart_ids": ["chart-1"],
    }

    result = tools["finish"].invoke(
        {"answer": "Done.", "chart_ids": ["chart-1"]}
    )
    assert result == {"recorded": True, "chart_ids": ["chart-1"]}
