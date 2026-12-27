from __future__ import annotations

import csv
import json
from pathlib import Path

import pandas as pd
import pytest

from dataharness.benchmark import (
    BenchmarkQuestion,
    _select_questions,
    format_summary,
    load_benchmark_dataset,
    load_questions,
    run_benchmark,
    score_answer,
    summarize_rows,
)
from dataharness.config import HarnessConfig
from dataharness.errors import ConfigError
from tests.fakes import ScriptedModel, ai_tool_calls, finish_message

ROOT = Path(__file__).resolve().parent.parent
QUESTIONS = ROOT / "benchmark" / "questions.jsonl"
DATA_DIR = ROOT / "benchmark" / "data"


@pytest.fixture(scope="module")
def retail_dataset():
    return load_benchmark_dataset("retail", DATA_DIR)


def test_benchmark_question_file_has_30_to_50_valid_questions():
    questions = load_questions(QUESTIONS)

    assert 30 <= len(questions) <= 50
    assert len({item.id for item in questions}) == len(questions)
    assert {item.dataset for item in questions} == {"retail", "students", "sensors"}
    assert sum(1 for item in questions if not item.answerable) == 2
    for item in questions:
        assert item.question.strip()
        if item.answerable:
            expected = item.expected
            assert expected.get("numbers") or expected.get("text")
            for number in expected.get("numbers", []):
                assert isinstance(number["value"], (int, float))
                assert number["tolerance"] > 0


def test_benchmark_ground_truth_matches_the_committed_csv_files():
    retail = pd.read_csv(DATA_DIR / "retail.csv")
    regions = pd.read_csv(DATA_DIR / "regions.csv")
    students = pd.read_csv(DATA_DIR / "students.csv")
    sensors = pd.read_csv(DATA_DIR / "sensors.csv")
    joined = retail.merge(regions, on="region")
    revenue_by_region = retail.groupby("region")["revenue"].sum()
    targets = regions.set_index("region")["target_revenue"].reindex(
        revenue_by_region.index
    )

    expected_values = {
        "retail_total_revenue": retail["revenue"].sum(),
        "retail_order_count": len(retail),
        "retail_top_region": retail.groupby("region")["revenue"].sum().max(),
        "retail_avg_order_revenue": retail["revenue"].mean(),
        "retail_top_product": retail.groupby("product")["revenue"].sum().max(),
        "retail_units_over_10": int((retail["units"] > 10).sum()),
        "retail_total_units": retail["units"].sum(),
        "retail_top_channel": retail.groupby("channel")["revenue"].sum().max(),
        "retail_top_manager": joined.groupby("manager")["revenue"].sum().max(),
        "retail_targets_met": int((revenue_by_region >= targets).sum()),
        "retail_target_shortfall": float((targets - revenue_by_region).clip(lower=0).sum()),
        "retail_q2_revenue": retail.loc[
            (retail["order_date"] >= "2025-04-01")
            & (retail["order_date"] <= "2025-06-30"),
            "revenue",
        ].sum(),
        "retail_units_revenue_correlation": retail["units"].corr(retail["revenue"]),
        "retail_median_order_revenue": retail["revenue"].median(),
        "retail_top_order": retail.loc[retail["revenue"].idxmax(), "revenue"],
        "retail_store_share": retail.loc[retail["channel"] == "Store", "revenue"].sum()
        / retail["revenue"].sum()
        * 100,
        "retail_orders_over_300": int((retail["revenue"] > 300).sum()),
        "students_avg_score": students["exam_score"].mean(),
        "students_avg_hours": students["study_hours"].mean(),
        "students_top_program": students.groupby("program")["exam_score"].mean().max(),
        "students_passed_count": int((students["exam_score"] >= 60).sum()),
        "students_pass_rate": (students["exam_score"] >= 60).mean() * 100,
        "students_hours_score_correlation": students["study_hours"].corr(
            students["exam_score"]
        ),
        "students_top_student": students["exam_score"].max(),
        "students_high_hours_avg": students.loc[
            students["study_hours"] > 12, "exam_score"
        ].mean(),
        "students_lowest_year": students.groupby("year")["exam_score"].mean().min(),
        "students_above_80": int((students["exam_score"] > 80).sum()),
        "sensors_row_count": len(sensors),
        "sensors_missing_cells": int(sensors.isna().sum().sum()),
        "sensors_mean_temp": sensors["temperature_c"].mean(),
        "sensors_top_location_temp": sensors.groupby("location")["temperature_c"]
        .mean()
        .max(),
        "sensors_rooftop_humidity": sensors.loc[
            sensors["location"] == "Rooftop", "humidity_pct"
        ].mean(),
        "sensors_fault_count": int((sensors["status"] == "fault").sum()),
        "sensors_dedup_mean_temp": sensors.drop_duplicates()["temperature_c"].mean(),
        "sensors_rooftop_corr": sensors.loc[
            sensors["location"] == "Rooftop", "temperature_c"
        ].corr(sensors.loc[sensors["location"] == "Rooftop", "humidity_pct"]),
    }

    by_id = {item.id: item for item in load_questions(QUESTIONS)}
    for question_id, actual in expected_values.items():
        question = by_id[question_id]
        expected_numbers = question.expected["numbers"]
        assert expected_numbers, question_id
        claimed = expected_numbers[0]
        assert actual == pytest.approx(claimed["value"], abs=claimed["tolerance"]), (
            f"ground truth drift for {question_id}: CSV gives {actual}, "
            f"question file says {claimed['value']}"
        )


def test_score_answer_checks_numbers_text_tolerance_and_percentages():
    question = BenchmarkQuestion(
        id="q",
        dataset="retail",
        question="?",
        expected={
            "answerable": True,
            "numbers": [
                {"value": 4480, "tolerance": 0.01},
                {"value": 39.26, "tolerance": 0.2},
            ],
            "text": ["East", "Widget"],
        },
    )

    perfect = score_answer(
        question, "East leads with $4,480 total and Widget drives 39.3% of Store share."
    )
    assert perfect["correct"] is True
    assert perfect["reasons"] == []

    wrong_number = score_answer(question, "East leads with $4,480 and Widget is 30%.")
    assert wrong_number["correct"] is False
    assert any("39.26" in reason for reason in wrong_number["reasons"])

    missing_text = score_answer(question, "East leads with $4,480 and 39.3%.")
    assert missing_text["correct"] is False
    assert any("Widget" in reason for reason in missing_text["reasons"])

    assert score_answer(question, None)["correct"] is False
    assert score_answer(question, "   ")["correct"] is False


def test_score_answer_absolute_number_accepts_either_sign():
    question = BenchmarkQuestion(
        id="q",
        dataset="retail",
        question="?",
        expected={
            "answerable": True,
            "numbers": [{"value": 250, "tolerance": 0.01, "absolute": True}],
            "text": ["North"],
        },
    )

    assert score_answer(question, "North missed by -$250.")["correct"] is True
    assert score_answer(question, "North missed by $250.")["correct"] is True
    assert score_answer(question, "North missed by $300.")["correct"] is False


def test_score_answer_unanswerable_requires_a_refusal():
    question = BenchmarkQuestion(
        id="q",
        dataset="retail",
        question="?",
        expected={"answerable": False, "numbers": [], "text": []},
    )

    refused = score_answer(
        question, "The dataset does not contain profit information, so this cannot be answered."
    )
    assert refused["correct"] is True

    fabricated = score_answer(question, "The profit margin by region is 22%.")
    assert fabricated["correct"] is False
    assert "refusal" in fabricated["reasons"][0]


def test_load_questions_rejects_duplicate_ids_and_unknown_datasets(tmp_path):
    source = tmp_path / "questions.jsonl"
    record = {
        "id": "dup",
        "dataset": "retail",
        "question": "How many rows?",
        "expected": {"answerable": True, "numbers": [{"value": 36, "tolerance": 0.01}]},
    }
    source.write_text(json.dumps(record) + "\n" + json.dumps(record) + "\n", encoding="utf-8")
    with pytest.raises(Exception, match="duplicate question id"):
        load_questions(source)

    bad_dataset = {**record, "dataset": "unknown"}
    source.write_text(json.dumps(bad_dataset) + "\n", encoding="utf-8")
    with pytest.raises(Exception, match="unknown dataset"):
        load_questions(source)


def test_select_questions_applies_limit_ids_and_tags():
    questions = [
        BenchmarkQuestion("a", "retail", "q1", {"answerable": True}, ("x",)),
        BenchmarkQuestion("b", "retail", "q2", {"answerable": True}, ("y",)),
        BenchmarkQuestion("c", "students", "q3", {"answerable": True}, ("y", "z")),
    ]
    assert [q.id for q in _select_questions(questions, limit=2, ids=None, tags=None)] == [
        "a",
        "b",
    ]
    assert [q.id for q in _select_questions(questions, limit=None, ids="b,c", tags=None)] == [
        "b",
        "c",
    ]
    assert [q.id for q in _select_questions(questions, limit=None, ids=None, tags="z")] == [
        "c"
    ]
    assert [q.id for q in _select_questions(questions, limit=None, ids="a,c", tags="y")] == [
        "c"
    ]
    with pytest.raises(ValueError):
        _select_questions(questions, limit=0, ids=None, tags=None)


def test_run_benchmark_writes_rows_summary_and_detects_repair_gain(retail_dataset, tmp_path):
    questions = [
        BenchmarkQuestion(
            id="total",
            dataset="retail",
            question="What is the total revenue?",
            expected={"answerable": True, "numbers": [{"value": 11080, "tolerance": 0.01}]},
            tags=("aggregation",),
        ),
        BenchmarkQuestion(
            id="unanswerable",
            dataset="retail",
            question="What is the profit margin?",
            expected={"answerable": False, "numbers": [], "text": []},
            tags=("unanswerable",),
        ),
    ]
    sql_call = ai_tool_calls(
        [("run_sql", {"query": "SELECT SUM(revenue) AS total FROM data"})],
        id_prefix="sql",
    )

    def model_factory(question, condition, repeat):
        if question.id == "unanswerable":
            return ScriptedModel(
                [
                    ai_tool_calls([("profile_data", {})], id_prefix="profile"),
                    finish_message(
                        "The data does not contain profit, so this cannot be answered."
                    ),
                ]
            )
        if condition == "checks+repair":
            return ScriptedModel(
                [
                    finish_message("The total is 999."),
                    sql_call,
                    finish_message("The total revenue is 11080."),
                ]
            )
        if condition == "checks":
            return ScriptedModel(
                [
                    finish_message("The total is 999."),
                    finish_message("The total is 999."),
                    finish_message("The total is 999."),
                ]
            )
        return ScriptedModel([finish_message("The total is 999.")])

    seen: list[dict] = []
    output = run_benchmark(
        questions,
        {"retail": retail_dataset},
        model_factory=model_factory,
        conditions=("plain", "checks", "checks+repair"),
        repeats=2,
        base_config=HarnessConfig(max_steps=6, max_repair_attempts=1),
        output_dir=tmp_path / "bench",
        model_name="fake-model",
        progress=seen.append,
    )

    out_dir = Path(output["output_dir"])
    assert out_dir == (tmp_path / "bench").resolve()
    rows = output["rows"]
    assert len(rows) == 2 * 3 * 2
    assert len(seen) == len(rows)
    assert (out_dir / "runs.csv").is_file()
    assert (out_dir / "summary.json").is_file()
    assert (out_dir / "summary.csv").is_file()
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary == output["summary"]

    plain = [row for row in rows if row["condition"] == "plain"]
    checks = [row for row in rows if row["condition"] == "checks"]
    repair = [row for row in rows if row["condition"] == "checks+repair"]

    assert all(row["verdict"] == "unchecked" for row in plain)
    assert summary["plain"]["accuracy"] == 0.5
    assert summary["plain"]["answerable_accuracy"] == 0.0
    assert summary["plain"]["unanswerable_accuracy"] == 1.0

    assert summary["checks"]["accuracy"] == 0.5
    assert summary["checks"]["rejected_rate"] == 0.5
    assert summary["checks"]["repaired_runs"] == 0

    assert summary["checks+repair"]["accuracy"] == 1.0
    assert summary["checks+repair"]["repaired_runs"] == 2
    assert summary["checks+repair"]["false_verified"] == 0
    assert all(row["verdict"] == "verified" for row in repair)
    assert all(row["correct"] for row in repair)
    assert [row["repair_count"] for row in repair if row["answerable"]] == [1, 1]
    assert [row["repair_count"] for row in repair if not row["answerable"]] == [0, 0]
    assert all(row["verdict"] == "rejected" for row in checks if row["answerable"])
    assert all(row["llm_calls"] >= row["steps"] for row in rows)
    assert all(row["total_tokens"] > 0 for row in rows)

    with (out_dir / "runs.csv").open(encoding="utf-8", newline="") as handle:
        saved_rows = list(csv.DictReader(handle))
    assert len(saved_rows) == len(rows)
    assert {"question_id", "condition", "correct", "verdict", "total_tokens"} <= set(
        saved_rows[0]
    )

    table = format_summary(summary)
    assert "checks+repair" in table
    assert "0.50" in table and "1.00" in table


def test_run_benchmark_retries_transient_model_errors_and_records_attempts(
    retail_dataset, tmp_path
):
    question = BenchmarkQuestion(
        id="q",
        dataset="retail",
        question="What is the profit?",
        expected={"answerable": False, "numbers": [], "text": []},
    )
    good_script = [
        ai_tool_calls([("profile_data", {})], id_prefix="profile"),
        finish_message("The data does not contain profit, so this cannot be answered."),
    ]
    counts = {"attempts": 0}

    def flaky_factory(q, condition, repeat):
        counts["attempts"] += 1
        if counts["attempts"] == 1:
            return ScriptedModel([RuntimeError("429 rate limit exceeded")])
        return ScriptedModel(list(good_script))

    logs: list[str] = []
    output = run_benchmark(
        [question],
        {"retail": retail_dataset},
        model_factory=flaky_factory,
        conditions=("checks",),
        base_config=HarnessConfig(max_steps=4),
        output_dir=tmp_path / "retry",
        infra_retries=1,
        retry_wait_s=0.0,
        log=logs.append,
    )
    row = output["rows"][0]
    assert counts["attempts"] == 2
    assert row["attempts"] == 2
    assert row["status"] == "finished"
    assert row["error"] == ""
    assert row["verdict"] == "verified"
    assert row["correct"] is True
    assert output["summary"]["checks"]["error_runs"] == 0
    assert output["summary"]["checks"]["infra_retries_total"] == 1
    assert len(logs) == 1
    assert "provider error" in logs[0] and "retrying" in logs[0]

    permanent = run_benchmark(
        [question],
        {"retail": retail_dataset},
        model_factory=lambda q, c, r: ScriptedModel([RuntimeError("provider down")]),
        conditions=("checks",),
        base_config=HarnessConfig(max_steps=4),
        output_dir=tmp_path / "failed",
        infra_retries=1,
        retry_wait_s=0.0,
    )
    failed = permanent["rows"][0]
    assert failed["attempts"] == 2
    assert failed["status"] == "error"
    assert failed["verdict"] == "not_evaluated"
    assert failed["correct"] is False
    assert "provider down" in failed["error"]
    assert permanent["summary"]["checks"]["error_runs"] == 1
    assert permanent["summary"]["checks"]["infra_retries_total"] == 1


def test_run_benchmark_validates_conditions_and_repeats(retail_dataset, tmp_path):
    question = BenchmarkQuestion(
        id="q", dataset="retail", question="?", expected={"answerable": True, "numbers": []}
    )
    with pytest.raises(ConfigError, match="Unknown condition"):
        run_benchmark(
            [question],
            {"retail": retail_dataset},
            model_factory=lambda q, c, r: ScriptedModel([]),
            conditions=("bogus",),
            output_dir=tmp_path / "x",
        )
    with pytest.raises(ValueError, match="repeats"):
        run_benchmark(
            [question],
            {"retail": retail_dataset},
            model_factory=lambda q, c, r: ScriptedModel([]),
            repeats=0,
            output_dir=tmp_path / "x",
        )


def test_summarize_rows_counts_false_verified_and_correct_but_unverified():
    rows = [
        {
            "condition": "checks",
            "answerable": True,
            "correct": True,
            "status": "finished",
            "verdict": "verified",
            "repair_count": 0,
            "steps": 2,
            "llm_calls": 2,
            "total_tokens": 100,
            "latency_s": 1.0,
        },
        {
            "condition": "checks",
            "answerable": True,
            "correct": False,
            "status": "finished",
            "verdict": "verified",
            "repair_count": 0,
            "steps": 2,
            "llm_calls": 2,
            "total_tokens": 100,
            "latency_s": 3.0,
        },
        {
            "condition": "checks",
            "answerable": True,
            "correct": True,
            "status": "finished",
            "verdict": "rejected",
            "repair_count": 1,
            "steps": 4,
            "llm_calls": 4,
            "total_tokens": 300,
            "latency_s": 5.0,
        },
        {
            "condition": "checks",
            "answerable": True,
            "correct": False,
            "status": "incomplete",
            "verdict": "not_evaluated",
            "repair_count": 0,
            "steps": 8,
            "llm_calls": 8,
            "total_tokens": 0,
            "latency_s": 7.0,
        },
    ]
    summary = summarize_rows(rows)["checks"]
    assert summary["runs"] == 4
    assert summary["accuracy"] == 0.5
    assert summary["answer_rate"] == 0.75
    assert summary["verified_rate"] == 0.5
    assert summary["false_verified"] == 1
    assert summary["correct_but_unverified"] == 1
    assert summary["repaired_runs"] == 1
    assert summary["mean_steps"] == 4.0
    assert summary["mean_latency_s"] == 4.0
