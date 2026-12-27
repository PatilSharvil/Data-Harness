from __future__ import annotations

import json
from dataclasses import replace

import pandas as pd
from langchain_core.messages import HumanMessage, ToolMessage

from dataharness.graph import run_analysis
from dataharness.trace import read_trace
from tests.fakes import ScriptedModel, ai_tool_calls, finish_message

SQL_BY_REGION = (
    "SELECT region, SUM(revenue) AS total FROM data "
    "GROUP BY region ORDER BY total DESC"
)


def _events(result, name: str | None = None) -> list[dict]:
    records = read_trace(result.trace_path)
    if name is None:
        return records
    return [record for record in records if record["event"] == name]


def test_rejected_answer_is_repaired_then_verified(sales_dataset, config):
    model = ScriptedModel(
        [
            finish_message("The answer is 999.0.", call_id="bad-finish"),
            ai_tool_calls(
                [("run_sql", {"query": SQL_BY_REGION})],
                id_prefix="sql",
            ),
            finish_message(
                "North has the highest total revenue at 200.0.",
                call_id="good-finish",
            ),
        ]
    )

    result = run_analysis(
        "Which region has the highest total revenue?",
        sales_dataset,
        model,
        config,
        model_name="fake",
    )

    assert result.status == "finished"
    assert result.verdict == "verified"
    assert result.repair_count == 1
    assert result.steps == 3
    assert result.answer == "North has the highest total revenue at 200.0."
    assert [check["status"] for check in result.checks] == ["pass"] * 6
    assert len(model.calls) == 3
    assert model.remaining == 0

    repair_prompt = model.calls[1][-1]
    assert isinstance(repair_prompt, HumanMessage)
    assert "Deterministic checks failed" in repair_prompt.content
    assert "numeric_grounding" in repair_prompt.content
    assert "analysis_performed" in repair_prompt.content
    assert "repair attempt 1 of 2" in repair_prompt.content

    checks_events = _events(result, "checks")
    assert [event["verdict"] for event in checks_events] == ["rejected", "verified"]
    assert checks_events[0]["failed"] == ["analysis_performed", "numeric_grounding"]
    repair_events = _events(result, "repair")
    assert len(repair_events) == 1
    assert repair_events[0]["repair_count"] == 1
    assert repair_events[0]["failed_checks"] == [
        "analysis_performed",
        "numeric_grounding",
    ]
    run_end = _events(result, "run_end")[-1]
    assert run_end["verdict"] == "verified"
    assert run_end["repair_count"] == 1
    assert run_end["failed_checks"] == []

    saved = json.loads(result.report_path.read_text(encoding="utf-8"))
    assert saved["verdict"] == "verified"
    assert saved["repair_count"] == 1
    assert saved["checks"] == result.checks
    assert len(saved["checks"]) == 6


def test_repair_budget_exhausted_finalizes_as_rejected(sales_dataset, config):
    limited = replace(config, max_repair_attempts=1)
    model = ScriptedModel(
        [
            finish_message("The answer is 999.0.", call_id="bad-1"),
            finish_message("The answer is still 999.0.", call_id="bad-2"),
        ]
    )

    result = run_analysis("Which region is best?", sales_dataset, model, limited)

    assert result.status == "finished"
    assert result.verdict == "rejected"
    assert result.repair_count == 1
    assert result.steps == 2
    assert result.answer == "The answer is still 999.0."
    assert result.error is None
    assert {check["name"] for check in result.checks if check["status"] == "fail"} == {
        "analysis_performed",
        "numeric_grounding",
    }
    assert len(model.calls) == 2
    assert len(_events(result, "repair")) == 1
    assert [event["verdict"] for event in _events(result, "checks")] == [
        "rejected",
        "rejected",
    ]
    run_end = _events(result, "run_end")[-1]
    assert run_end["status"] == "finished"
    assert run_end["verdict"] == "rejected"
    assert run_end["repair_count"] == 1


def test_checks_without_repair_still_reject_but_do_not_call_model_again(
    sales_dataset, config
):
    no_repair = replace(config, enable_repair=False)
    model = ScriptedModel([finish_message("The answer is 999.0.")])

    result = run_analysis("Which region is best?", sales_dataset, model, no_repair)

    assert result.status == "finished"
    assert result.verdict == "rejected"
    assert result.repair_count == 0
    assert result.steps == 1
    assert len(model.calls) == 1
    assert _events(result, "repair") == []
    assert len(_events(result, "checks")) == 1
    saved = json.loads(result.report_path.read_text(encoding="utf-8"))
    assert saved["features"]["repair"] is False
    assert saved["features"]["checks"] is True


def test_no_checks_skips_checks_and_marks_unchecked(sales_dataset, config):
    plain = replace(config, enable_checks=False, enable_repair=False)
    model = ScriptedModel([finish_message("The answer is 999.0.")])

    result = run_analysis("Which region is best?", sales_dataset, model, plain)

    assert result.status == "finished"
    assert result.verdict == "unchecked"
    assert result.checks == []
    assert result.repair_count == 0
    assert _events(result, "checks") == []
    assert _events(result, "run_end")[-1]["verdict"] == "unchecked"
    assert json.loads(result.report_path.read_text(encoding="utf-8"))["checks"] == []


def test_no_repair_when_no_model_steps_remain(sales_dataset, config):
    limited = replace(config, max_steps=1)
    model = ScriptedModel([finish_message("The answer is 999.0.")])

    result = run_analysis("Which region is best?", sales_dataset, model, limited)

    assert result.status == "finished"
    assert result.verdict == "rejected"
    assert result.repair_count == 0
    assert result.steps == 1
    assert len(model.calls) == 1
    assert _events(result, "repair") == []
    assert _events(result, "checks")[0]["verdict"] == "rejected"


def test_warning_only_result_needs_review_and_is_not_repaired(make_dataset, config):
    dataset = make_dataset(
        pd.DataFrame(
            {
                "region": ["North", "South", None],
                "revenue": [10.0, 20.0, 30.0],
            }
        )
    )
    evidence_call = ai_tool_calls([("profile_data", {})], id_prefix="profile")

    undisclosed_model = ScriptedModel(
        [evidence_call, finish_message("The table has 3 rows.")]
    )
    undisclosed = run_analysis("How many rows?", dataset, undisclosed_model, config)

    assert undisclosed.status == "finished"
    assert undisclosed.verdict == "needs_review"
    assert undisclosed.repair_count == 0
    assert len(undisclosed_model.calls) == 2
    assert _events(undisclosed, "repair") == []
    warn_checks = [check for check in undisclosed.checks if check["status"] == "warn"]
    assert [check["name"] for check in warn_checks] == ["data_quality"]

    disclosed_model = ScriptedModel(
        [
            evidence_call,
            finish_message(
                "The table has 3 rows.",
                assumptions=["One region value is missing."],
            ),
        ]
    )
    disclosed = run_analysis("How many rows?", dataset, disclosed_model, config)

    assert disclosed.status == "finished"
    assert disclosed.verdict == "verified"
    assert disclosed.repair_count == 0
    assert all(check["status"] == "pass" for check in disclosed.checks)


def test_clarification_interrupts_resumes_and_is_traced(sales_dataset, config):
    model = ScriptedModel(
        [
            ai_tool_calls(
                [
                    (
                        "ask_clarification",
                        {
                            "question": "Which revenue measure should I use?",
                            "options": ["gross", "net"],
                        },
                    )
                ],
                id_prefix="ask",
            ),
            ai_tool_calls([("profile_data", {})], id_prefix="profile"),
            finish_message("The table has 4 rows.", call_id="finish"),
        ]
    )
    requests: list[dict] = []

    def clarifier(request: dict) -> str:
        requests.append(request)
        return "Use gross revenue."

    result = run_analysis(
        "Which region earns the most?",
        sales_dataset,
        model,
        config,
        model_name="fake",
        clarifier=clarifier,
    )

    assert requests == [
        {
            "question": "Which revenue measure should I use?",
            "options": ["gross", "net"],
        }
    ]
    assert result.status == "finished"
    assert result.verdict == "verified"
    assert result.steps == 3
    assert result.clarifications == [
        {
            "question": "Which revenue measure should I use?",
            "options": ["gross", "net"],
            "answer": "Use gross revenue.",
        }
    ]
    assert len(model.calls) == 3
    observation = model.calls[1][-1]
    assert isinstance(observation, ToolMessage)
    assert observation.name == "ask_clarification"
    assert observation.status == "success"
    assert json.loads(observation.content) == {
        "ok": True,
        "answer": "Use gross revenue.",
    }

    assert len(_events(result, "clarification_request")) == 1
    ask_events = [
        event
        for event in _events(result, "tool_call")
        if event["tool"] == "ask_clarification"
    ]
    assert len(ask_events) == 1
    assert ask_events[0]["ok"] is True
    assert ask_events[0]["result"]["answer"] == "Use gross revenue."
    assert _events(result, "run_end")[-1]["status"] == "finished"
    saved = json.loads(result.report_path.read_text(encoding="utf-8"))
    assert saved["clarifications"] == result.clarifications


def test_clarification_without_clarifier_returns_tool_error_and_continues(
    sales_dataset, config
):
    model = ScriptedModel(
        [
            ai_tool_calls(
                [("ask_clarification", {"question": "Which column?"})],
                id_prefix="ask",
            ),
            ai_tool_calls([("profile_data", {})], id_prefix="profile"),
            finish_message("The table has 4 rows."),
        ]
    )

    result = run_analysis("Which region earns the most?", sales_dataset, model, config)

    assert result.status == "finished"
    assert result.verdict == "verified"
    assert result.steps == 3
    assert result.clarifications == []
    observation = model.calls[1][-1]
    assert isinstance(observation, ToolMessage)
    assert observation.status == "error"
    assert "not available" in observation.content
    assert _events(result, "clarification_request") == []
    ask_event = [
        event
        for event in _events(result, "tool_call")
        if event["tool"] == "ask_clarification"
    ][0]
    assert ask_event["ok"] is False
    assert ask_event["executed"] is False


def test_mixed_clarification_call_is_rejected_without_interrupting(
    sales_dataset, config
):
    model = ScriptedModel(
        [
            ai_tool_calls(
                [
                    ("profile_data", {}),
                    ("ask_clarification", {"question": "Which column?"}),
                ],
                id_prefix="mixed",
            ),
            ai_tool_calls([("profile_data", {})], id_prefix="profile"),
            finish_message("The table has 4 rows."),
        ]
    )
    called = {"value": False}

    def clarifier(request: dict) -> str:  # pragma: no cover - must not be called
        called["value"] = True
        return "x"

    result = run_analysis(
        "Which region earns the most?", sales_dataset, model, config, clarifier=clarifier
    )

    assert result.status == "finished"
    assert result.verdict == "verified"
    assert called["value"] is False
    assert result.clarifications == []
    observations = [msg for msg in model.calls[1] if isinstance(msg, ToolMessage)]
    assert len(observations) == 2
    assert all(msg.status == "error" for msg in observations)
    ask_event = [
        event
        for event in _events(result, "tool_call")
        if event["tool"] == "ask_clarification"
    ][0]
    assert ask_event["ok"] is False
    assert ask_event["executed"] is False
    assert _events(result, "clarification_request") == []


def test_clarifier_exception_becomes_tool_error_and_model_continues(
    sales_dataset, config
):
    model = ScriptedModel(
        [
            ai_tool_calls([("ask_clarification", {"question": "Which column?"})]),
            ai_tool_calls([("profile_data", {})], id_prefix="profile"),
            finish_message("The table has 4 rows."),
        ]
    )

    def broken_clarifier(request: dict) -> str:
        raise RuntimeError("stdin closed")

    result = run_analysis(
        "Which region earns the most?",
        sales_dataset,
        model,
        config,
        clarifier=broken_clarifier,
    )

    assert result.status == "finished"
    assert result.clarifications == []
    observation = model.calls[1][-1]
    assert isinstance(observation, ToolMessage)
    assert observation.status == "error"
    assert "Could not collect a clarification answer" in observation.content
    assert "stdin closed" in observation.content


def test_invalid_clarification_arguments_do_not_interrupt(sales_dataset, config):
    model = ScriptedModel(
        [
            ai_tool_calls([("ask_clarification", {})], id_prefix="bad-ask"),
            ai_tool_calls([("profile_data", {})], id_prefix="profile"),
            finish_message("The table has 4 rows."),
        ]
    )
    called = {"value": False}

    def clarifier(request: dict) -> str:  # pragma: no cover - must not be called
        called["value"] = True
        return "x"

    result = run_analysis(
        "Which region earns the most?", sales_dataset, model, config, clarifier=clarifier
    )

    assert result.status == "finished"
    assert result.verdict == "verified"
    assert called["value"] is False
    observation = model.calls[1][-1]
    assert isinstance(observation, ToolMessage)
    assert observation.status == "error"
    assert "question" in observation.content


def test_clarification_at_step_limit_finalizes_incomplete(sales_dataset, config):
    limited = replace(config, max_steps=1)
    model = ScriptedModel(
        [ai_tool_calls([("ask_clarification", {"question": "Which column?"})])]
    )

    result = run_analysis(
        "Which region earns the most?",
        sales_dataset,
        model,
        limited,
        clarifier=lambda request: "revenue",
    )

    assert result.status == "incomplete"
    assert result.verdict == "not_evaluated"
    assert result.steps == 1
    assert result.answer is None
    assert len(model.calls) == 1
    assert len(result.clarifications) == 1


def test_disabled_clarification_is_not_bound(sales_dataset, config):
    disabled = replace(config, enable_clarification=False)
    model = ScriptedModel(
        [
            ai_tool_calls([("profile_data", {})], id_prefix="profile"),
            finish_message("The table has 4 rows."),
        ]
    )

    result = run_analysis("How many rows?", sales_dataset, model, disabled)

    assert model.bound_tools == [
        "profile_data",
        "run_sql",
        "run_python",
        "make_chart",
        "finish",
    ]
    assert result.status == "finished"
    assert result.verdict == "verified"
    assert result.report["features"]["clarification"] is False
