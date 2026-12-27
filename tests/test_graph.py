from __future__ import annotations

import json
from dataclasses import replace

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from dataharness.graph import run_analysis
from dataharness.trace import read_trace
from tests.fakes import (
    DEFAULT_USAGE,
    ScriptedModel,
    ai_text,
    ai_tool_calls,
    finish_message,
)


def _events(result, name: str | None = None) -> list[dict]:
    records = read_trace(result.trace_path)
    if name is None:
        return records
    return [record for record in records if record["event"] == name]


def _plain(config):
    """Disable checks, repair and clarification to test the bare agent loop."""

    return replace(
        config,
        enable_checks=False,
        enable_repair=False,
        enable_clarification=False,
    )


def test_full_flow_runs_tools_traces_calls_and_writes_report(sales_dataset, config):
    model = ScriptedModel(
        [
            ai_tool_calls([("profile_data", {})], id_prefix="profile"),
            ai_tool_calls(
                [
                    (
                        "run_sql",
                        {
                            "query": (
                                "SELECT region, SUM(revenue) AS total FROM data "
                                "GROUP BY region ORDER BY total DESC"
                            )
                        },
                    )
                ],
                id_prefix="sql",
            ),
            finish_message(
                "North has the highest total revenue at 200.0.",
                assumptions=["Revenue is in the CSV's currency."],
                call_id="finish",
            ),
        ]
    )

    result = run_analysis(
        "Which region has the highest total revenue?",
        sales_dataset,
        model,
        config,
        model_name="fake-model",
    )

    assert model.bound_tools == [
        "profile_data",
        "run_sql",
        "run_python",
        "make_chart",
        "ask_clarification",
        "finish",
    ]
    assert result.status == "finished"
    assert result.verdict == "verified"
    assert [check["status"] for check in result.checks] == ["pass"] * 6
    assert result.answer == "North has the highest total revenue at 200.0."
    assert result.assumptions == ["Revenue is in the CSV's currency."]
    assert result.steps == 3
    assert result.error is None
    assert result.charts == []
    assert len(model.calls) == 3
    assert model.remaining == 0

    profile_message = model.calls[1][-1]
    assert isinstance(profile_message, ToolMessage)
    assert profile_message.name == "profile_data"
    assert profile_message.status == "success"
    profile_payload = json.loads(profile_message.content)
    assert profile_payload["rows"] == 4
    assert profile_payload["duplicate_rows"] == 0
    assert profile_payload["missing_values"]["revenue"] == 0

    sql_message = model.calls[2][-1]
    assert isinstance(sql_message, ToolMessage)
    assert sql_message.name == "run_sql"
    assert sql_message.status == "success"
    sql_payload = json.loads(sql_message.content)
    assert sql_payload["columns"] == ["region", "total"]
    assert sql_payload["rows"] == [["North", 200.0], ["East", 70.0], ["South", 50.0]]
    assert sql_payload["truncated"] is False

    trace = _events(result)
    assert trace[0]["event"] == "run_start"
    assert trace[0]["model"] == "fake-model"
    assert trace[0]["tables"] == ["data"]
    assert trace[-1]["event"] == "run_end"
    assert trace[-1]["status"] == "finished"
    assert trace[-1]["verdict"] == "verified"
    assert trace[-1]["steps"] == 3
    assert trace[-1]["answer"] == result.answer
    assert "report" not in trace[0]
    checks_event = _events(result, "checks")
    assert len(checks_event) == 1
    assert checks_event[0]["verdict"] == "verified"

    llm_calls = _events(result, "llm_call")
    assert [event["step"] for event in llm_calls] == [1, 2, 3]
    assert all(event["ok"] is True for event in llm_calls)
    assert all(event["model"] == "fake-model" for event in llm_calls)
    assert all(event["usage"] == DEFAULT_USAGE for event in llm_calls)
    assert all(isinstance(event["latency_ms"], (int, float)) for event in llm_calls)
    assert llm_calls[0]["input_messages"][0]["role"] == "system"
    assert llm_calls[0]["input_messages"][1]["role"] == "human"
    assert llm_calls[2]["response"]["tool_calls"][0]["name"] == "finish"

    tool_calls = _events(result, "tool_call")
    assert [event["tool"] for event in tool_calls] == [
        "profile_data",
        "run_sql",
        "finish",
    ]
    assert all(event["ok"] is True for event in tool_calls)
    assert tool_calls[0]["result"]["rows"] == 4
    assert tool_calls[1]["result"]["rows"][0] == ["North", 200.0]
    assert tool_calls[2]["result"]["recorded"] is True
    assert all(event["latency_ms"] >= 0 for event in tool_calls)

    assert result.report_path.is_file()
    saved_report = json.loads(result.report_path.read_text(encoding="utf-8"))
    assert saved_report == result.report
    assert saved_report["status"] == "finished"
    assert saved_report["question"] == "Which region has the highest total revenue?"
    assert saved_report["model"] == "fake-model"
    assert saved_report["steps"] == 3


def test_finish_alone_records_answer_and_missing_usage_stays_missing(sales_dataset, config):
    model = ScriptedModel([finish_message("The table has 4 rows.", usage=False)])

    result = run_analysis("How many rows?", sales_dataset, model, _plain(config), model_name="fake")

    assert result.status == "finished"
    assert result.verdict == "unchecked"
    assert result.checks == []
    assert result.answer == "The table has 4 rows."
    assert result.steps == 1
    assert result.assumptions == []
    assert len(model.calls) == 1
    tool_events = _events(result, "tool_call")
    assert [event["tool"] for event in tool_events] == ["finish"]
    assert tool_events[0]["result"]["recorded"] is True
    llm_event = _events(result, "llm_call")[0]
    assert llm_event["usage"] is None
    assert llm_event["input_messages"][0]["role"] == "system"
    assert "Table \"data\"" in llm_event["input_messages"][0]["content"]


def test_failed_tool_is_returned_to_model_and_model_recovers(sales_dataset, config):
    model = ScriptedModel(
        [
            ai_tool_calls(
                [("run_sql", {"query": "SELECT * FROM no_such_table"})],
                id_prefix="bad-sql",
            ),
            finish_message("I could not query a table that does not exist.", call_id="finish"),
        ]
    )

    result = run_analysis("Query the missing table.", sales_dataset, model, _plain(config))

    assert result.status == "finished"
    assert result.steps == 2
    assert result.answer == "I could not query a table that does not exist."

    first_error_observation = model.calls[1][-1]
    assert isinstance(first_error_observation, ToolMessage)
    assert first_error_observation.name == "run_sql"
    assert first_error_observation.status == "error"
    assert first_error_observation.tool_call_id == "bad-sql-1"
    error_payload = json.loads(first_error_observation.content)
    assert error_payload["ok"] is False
    assert "no_such_table" in error_payload["error"]

    tool_events = _events(result, "tool_call")
    assert [event["ok"] for event in tool_events] == [False, True]
    assert tool_events[0]["executed"] is True
    assert "no_such_table" in tool_events[0]["error"]
    assert tool_events[0]["result"] is None


def test_mixed_finish_and_other_tool_are_rejected_without_running_anything(
    sales_dataset, config
):
    model = ScriptedModel(
        [
            ai_tool_calls(
                [("profile_data", {}), ("finish", {"answer": "Too early"})],
                id_prefix="mixed",
            ),
            finish_message("Correct final answer.", call_id="finish"),
        ]
    )

    result = run_analysis("Profile and finish.", sales_dataset, model, _plain(config))

    assert result.status == "finished"
    assert result.answer == "Correct final answer."
    assert result.steps == 2
    assert len(model.calls) == 2

    observations = [msg for msg in model.calls[1] if isinstance(msg, ToolMessage)]
    assert len(observations) == 2
    assert all(msg.status == "error" for msg in observations)
    assert {msg.tool_call_id for msg in observations} == {"mixed-1", "mixed-2"}
    assert all("only tool call" in msg.content for msg in observations)

    tool_events = _events(result, "tool_call")
    assert [event["tool"] for event in tool_events] == ["profile_data", "finish", "finish"]
    assert [event["executed"] for event in tool_events] == [False, False, True]
    assert [event["ok"] for event in tool_events] == [False, False, True]


def test_plain_text_reply_triggers_protocol_correction(sales_dataset, config):
    model = ScriptedModel(
        [
            ai_text("The answer is probably 42."),
            finish_message("There is not enough data to answer."),
        ]
    )

    result = run_analysis("What is the answer?", sales_dataset, model, _plain(config))

    assert result.status == "finished"
    assert result.answer == "There is not enough data to answer."
    assert result.steps == 2
    assert model.calls[1][-1].type == "human"
    assert "did not call a tool" in model.calls[1][-1].content
    assert isinstance(model.calls[1][-2], AIMessage)
    assert len(_events(result, "llm_call")) == 2


def test_step_limit_returns_incomplete_without_an_extra_model_call(sales_dataset, config):
    limited = replace(config, max_steps=1)
    model = ScriptedModel([ai_tool_calls([("profile_data", {})])])

    result = run_analysis("Profile the data.", sales_dataset, model, limited)

    assert result.status == "incomplete"
    assert result.answer is None
    assert result.steps == 1
    assert result.error is not None
    assert "without a final answer" in result.error
    assert "limit: 1" in result.error
    assert len(model.calls) == 1
    assert model.remaining == 0

    tool_events = _events(result, "tool_call")
    assert [event["tool"] for event in tool_events] == ["profile_data"]
    assert tool_events[0]["ok"] is True
    assert _events(result, "run_end")[-1]["status"] == "incomplete"


def test_plain_text_at_step_limit_is_incomplete_without_correction(sales_dataset, config):
    limited = replace(config, max_steps=1)
    model = ScriptedModel([ai_text("I will just answer directly.")])

    result = run_analysis("Answer directly.", sales_dataset, model, limited)

    assert result.status == "incomplete"
    assert result.answer is None
    assert "without calling finish" in result.error
    assert len(model.calls) == 1
    assert _events(result, "tool_call") == []


def test_model_failure_is_traced_and_reported(sales_dataset, config):
    model = ScriptedModel([RuntimeError("provider exploded")])

    result = run_analysis("Will this fail?", sales_dataset, model, config, model_name="fake")

    assert result.status == "error"
    assert result.answer is None
    assert result.steps == 1
    assert result.error == "Model call failed: RuntimeError: provider exploded"
    assert result.charts == []

    llm_events = _events(result, "llm_call")
    assert len(llm_events) == 1
    assert llm_events[0]["ok"] is False
    assert llm_events[0]["error"] == "RuntimeError: provider exploded"
    assert llm_events[0]["usage"] is None
    assert llm_events[0]["input_messages"][1]["content"] == "Will this fail?"
    run_end = _events(result, "run_end")
    assert len(run_end) == 1
    assert run_end[0]["status"] == "error"
    assert "provider exploded" in run_end[0]["error"]
    assert result.report_path.is_file()
    assert json.loads(result.report_path.read_text(encoding="utf-8"))["status"] == "error"


def test_invalid_finish_arguments_are_sent_back_for_repair(sales_dataset, config):
    model = ScriptedModel(
        [
            ai_tool_calls([("finish", {})], id_prefix="bad-finish"),
            finish_message("A valid answer this time.", call_id="good-finish"),
        ]
    )

    result = run_analysis("Answer the question.", sales_dataset, model, _plain(config))

    assert result.status == "finished"
    assert result.steps == 2
    observation = model.calls[1][-1]
    assert isinstance(observation, ToolMessage)
    assert observation.name == "finish"
    assert observation.status == "error"
    error_payload = json.loads(observation.content)
    assert "answer" in error_payload["error"]
    tool_events = _events(result, "tool_call")
    assert [event["ok"] for event in tool_events] == [False, True]
    assert tool_events[0]["executed"] is True


def test_unknown_chart_id_is_rejected_then_finish_can_succeed(sales_dataset, config):
    model = ScriptedModel(
        [
            finish_message("See the chart.", chart_ids=["chart-99"], call_id="bad-chart"),
            finish_message("No chart after all.", call_id="good-finish"),
        ]
    )

    result = run_analysis("Show me a chart.", sales_dataset, model, _plain(config))

    assert result.status == "finished"
    assert result.answer == "No chart after all."
    assert result.charts == []
    observation = model.calls[1][-1]
    assert observation.status == "error"
    assert "chart-99" in observation.content


def test_chart_tool_output_is_attached_to_report(sales_dataset, config):
    model = ScriptedModel(
        [
            ai_tool_calls(
                [
                    (
                        "make_chart",
                        {
                            "chart_type": "bar",
                            "x": "region",
                            "y": "revenue",
                            "agg": "sum",
                            "title": "Revenue by region",
                        },
                    )
                ],
                id_prefix="chart",
            ),
            finish_message(
                "North has the highest total revenue at 200.0.",
                chart_ids=["chart-1"],
                call_id="finish",
            ),
        ]
    )

    result = run_analysis("Chart revenue by region.", sales_dataset, model, config)

    assert result.status == "finished"
    assert len(result.charts) == 1
    chart = result.charts[0]
    assert chart["chart_id"] == "chart-1"
    assert chart["path"] == "artifacts/chart-1.png"
    assert chart["title"] == "Revenue by region"
    chart_file = result.run_dir / chart["path"]
    assert chart_file.is_file()
    assert chart_file.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert result.report["charts"] == result.charts
    finish_event = _events(result, "tool_call")[-1]
    assert finish_event["args"]["chart_ids"] == ["chart-1"]
    assert finish_event["ok"] is True


def test_bind_tools_failure_is_reported_without_raising(sales_dataset, config):
    class BadBinder:
        def bind_tools(self, tools):
            raise RuntimeError("this model cannot bind tools")

    result = run_analysis("Any question.", sales_dataset, BadBinder(), config, model_name="bad")

    assert result.status == "error"
    assert result.answer is None
    assert result.steps == 0
    assert "this model cannot bind tools" in result.error
    assert result.report_path.is_file()
    events = _events(result)
    assert events[0]["event"] == "run_start"
    assert events[-1]["event"] == "run_end"
    assert events[-1]["status"] == "error"
