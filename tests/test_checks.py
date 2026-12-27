from __future__ import annotations

import pandas as pd

from dataharness.checks import (
    collect_numeric_values,
    evaluate_checks,
    extract_numeric_claims,
)


def test_extract_numeric_claims_handles_currency_percent_and_ignores_identifiers():
    text = (
        "East made $1,080.00, up 12.5 percent from 960; see chart-1 on 2026-01-05 "
        "(about 68%)."
    )

    claims = extract_numeric_claims(text)
    raw = [claim["raw"] for claim in claims]

    assert "1,080.00" in raw
    assert "12.5 percent" in raw
    assert "960" in raw
    assert "68%" in raw
    assert "chart-1" not in raw
    assert "1" not in raw  # not the 1 inside chart-1
    assert "2026-01-05" not in raw
    assert all("2026" not in item for item in raw)
    percent_claim = next(claim for claim in claims if claim["raw"] == "68%")
    assert percent_claim["is_percent"] is True
    assert percent_claim["value"] == 68.0


def test_collect_numeric_values_walks_nested_results_and_strict_strings():
    values = collect_numeric_values(
        {
            "rows": [["East", 1080.0], ["North", 640]],
            "nested": {"rate": "0.675", "label": "chart-1", "flag": True},
        }
    )

    assert 1080.0 in values
    assert 640.0 in values
    assert 0.675 in values
    assert 1.0 not in values  # booleans are not numbers
    assert all(value != 1080.0 or isinstance(value, float) for value in values)


def _evaluate(dataset, tmp_path, **overrides):
    params = {
        "question": "Which region has the highest revenue?",
        "dataset": dataset,
        "answer": "North has the highest revenue at 200.0.",
        "assumptions": [],
        "charts": [],
        "evidence": [
            {
                "tool": "run_sql",
                "ok": True,
                "result": {
                    "columns": ["region", "total"],
                    "rows": [["North", 200.0], ["East", 70.0]],
                    "truncated": False,
                },
            }
        ],
        "run_dir": tmp_path,
    }
    params.update(overrides)
    return evaluate_checks(**params)


def test_all_checks_pass_for_grounded_answer_with_evidence(sales_dataset, tmp_path):
    result = _evaluate(sales_dataset, tmp_path)

    assert result["verdict"] == "verified"
    assert result["failed"] == []
    assert result["warnings"] == []
    assert [check["name"] for check in result["checks"]] == [
        "analysis_performed",
        "numeric_grounding",
        "statistical_support",
        "charts_exist",
        "data_quality",
        "output_limits",
    ]
    assert all(check["status"] == "pass" for check in result["checks"])


def test_missing_tool_evidence_fails_analysis_and_ungrounded_number(sales_dataset, tmp_path):
    result = _evaluate(
        sales_dataset,
        tmp_path,
        answer="The total is 999.0.",
        evidence=[],
    )

    by_name = {check["name"]: check for check in result["checks"]}
    assert result["verdict"] == "rejected"
    assert set(result["failed"]) == {"analysis_performed", "numeric_grounding"}
    assert "without a successful data-analysis tool" in by_name["analysis_performed"]["detail"]
    assert "999.0" in by_name["numeric_grounding"]["detail"]


def test_numeric_grounding_accepts_rounding_and_percent_scaling(sales_dataset, tmp_path):
    evidence = [
        {
            "tool": "run_python",
            "ok": True,
            "result": {"share": 0.675, "mean": 80.0},
        }
    ]

    result = _evaluate(
        sales_dataset,
        tmp_path,
        answer="The mean is 80 and the share is about 68% (0.675 exactly).",
        evidence=evidence,
    )
    by_name = {check["name"]: check for check in result["checks"]}
    assert by_name["numeric_grounding"]["status"] == "pass"
    assert result["failed"] == []


def test_number_from_question_may_be_repeated_in_answer(sales_dataset, tmp_path):
    result = _evaluate(
        sales_dataset,
        tmp_path,
        question="For order 1001, what is the revenue?",
        answer="Order 1001 has revenue 200.0.",
    )
    by_name = {check["name"]: check for check in result["checks"]}
    assert by_name["numeric_grounding"]["status"] == "pass"


def test_qualitative_answer_has_no_numeric_claims_to_check(sales_dataset, tmp_path):
    result = _evaluate(sales_dataset, tmp_path, answer="North is the top region.")
    by_name = {check["name"]: check for check in result["checks"]}
    assert by_name["numeric_grounding"]["status"] == "pass"
    assert result["verdict"] == "verified"


def test_statistical_claim_requires_run_python(sales_dataset, tmp_path):
    sql_only = _evaluate(
        sales_dataset,
        tmp_path,
        answer="There is a significant correlation between revenue and region.",
    )
    by_name = {check["name"]: check for check in sql_only["checks"]}
    assert by_name["statistical_support"]["status"] == "fail"
    assert "run_python" in by_name["statistical_support"]["detail"]

    with_python = _evaluate(
        sales_dataset,
        tmp_path,
        answer="There is a significant correlation between revenue and region.",
        evidence=[
            {
                "tool": "run_python",
                "ok": True,
                "result": {"corr": 0.4, "p_value": 0.2},
            }
        ],
    )
    by_name = {check["name"]: check for check in with_python["checks"]}
    assert by_name["statistical_support"]["status"] == "pass"


def test_dataset_missing_values_warn_unless_disclosed(make_dataset, tmp_path):
    dataset = make_dataset(
        pd.DataFrame({"region": ["A", None, "B"], "revenue": [10.0, 20.0, None]})
    )
    evidence = [{"tool": "profile_data", "ok": True, "result": {"rows": 3}}]

    undisclosed = _evaluate(
        dataset,
        tmp_path,
        answer="There are 3 rows.",
        evidence=evidence,
    )
    by_name = {check["name"]: check for check in undisclosed["checks"]}
    assert by_name["data_quality"]["status"] == "warn"
    assert undisclosed["verdict"] == "needs_review"
    assert undisclosed["failed"] == []

    disclosed = _evaluate(
        dataset,
        tmp_path,
        answer="There are 3 rows.",
        assumptions=["Two cells are missing."],
        evidence=evidence,
    )
    by_name = {check["name"]: check for check in disclosed["checks"]}
    assert by_name["data_quality"]["status"] == "pass"
    assert disclosed["verdict"] == "verified"


def test_truncated_or_dropped_output_warns_unless_disclosed(sales_dataset, tmp_path):
    evidence = [
        {
            "tool": "run_sql",
            "ok": True,
            "truncated": False,
            "result": {"columns": ["region"], "rows": [["North"]], "truncated": True},
        },
        {
            "tool": "make_chart",
            "ok": True,
            "result": {"rows_used": 3, "rows_dropped": 1},
        },
    ]

    undisclosed = _evaluate(sales_dataset, tmp_path, answer="North is first.", evidence=evidence)
    by_name = {check["name"]: check for check in undisclosed["checks"]}
    assert by_name["output_limits"]["status"] == "warn"
    assert "row limit" in by_name["output_limits"]["detail"]
    assert "dropped 1" in by_name["output_limits"]["detail"]

    disclosed = _evaluate(
        sales_dataset,
        tmp_path,
        answer="North is first; the result was truncated and one row was dropped.",
        evidence=evidence,
    )
    by_name = {check["name"]: check for check in disclosed["checks"]}
    assert by_name["output_limits"]["status"] == "pass"
    assert disclosed["verdict"] == "verified"


def test_missing_chart_file_fails(sales_dataset, tmp_path):
    result = _evaluate(
        sales_dataset,
        tmp_path,
        charts=[{"chart_id": "chart-1", "path": "artifacts/chart-1.png"}],
    )
    by_name = {check["name"]: check for check in result["checks"]}
    assert by_name["charts_exist"]["status"] == "fail"
    assert "chart-1" in by_name["charts_exist"]["detail"]
    assert result["verdict"] == "rejected"

    artifact_dir = tmp_path / "artifacts"
    artifact_dir.mkdir()
    (artifact_dir / "chart-1.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    fixed = _evaluate(
        sales_dataset,
        tmp_path,
        charts=[{"chart_id": "chart-1", "path": "artifacts/chart-1.png"}],
    )
    by_name = {check["name"]: check for check in fixed["checks"]}
    assert by_name["charts_exist"]["status"] == "pass"
    assert fixed["verdict"] == "verified"
