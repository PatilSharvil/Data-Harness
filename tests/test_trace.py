from __future__ import annotations

import json
from datetime import date, datetime, timezone
from decimal import Decimal

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from dataharness.trace import Tracer, read_trace, serialize_message, utc_now


def test_tracer_writes_one_json_object_per_line_with_safe_values(tmp_path):
    path = tmp_path / "nested" / "trace.jsonl"
    tracer = Tracer(path)

    tracer.emit(
        "example",
        nan_value=float("nan"),
        inf_value=float("inf"),
        decimal=Decimal("1.25"),
        moment=datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc),
        day=date(2026, 1, 2),
    )

    raw_lines = path.read_text(encoding="utf-8").splitlines()
    assert len(raw_lines) == 1
    record = json.loads(raw_lines[0])
    assert record["event"] == "example"
    assert record["ts"].endswith("Z")
    assert record["nan_value"] is None
    assert record["inf_value"] is None
    assert record["decimal"] == 1.25
    assert record["moment"] == "2026-01-02T03:04:05+00:00"
    assert record["day"] == "2026-01-02"
    assert "NaN" not in raw_lines[0]


def test_tracer_appends_and_read_trace_skips_blank_lines(tmp_path):
    path = tmp_path / "trace.jsonl"
    tracer = Tracer(path)
    tracer.emit("one", value=1)
    tracer.emit("two", value=2)
    with path.open("a", encoding="utf-8") as handle:
        handle.write("\n")

    records = read_trace(path)

    assert [record["event"] for record in records] == ["one", "two"]
    assert [record["value"] for record in records] == [1, 2]


def test_utc_now_is_iso_utc():
    value = utc_now()
    assert value.endswith("Z")
    datetime.fromisoformat(value.replace("Z", "+00:00"))


def test_serialize_message_includes_tool_details():
    human = serialize_message(HumanMessage(content="hello"))
    assert human == {"role": "human", "content": "hello"}

    ai = serialize_message(
        AIMessage(
            content="",
            tool_calls=[
                {"name": "profile_data", "args": {}, "id": "call-1", "type": "tool_call"}
            ],
        )
    )
    assert ai["role"] == "ai"
    assert ai["tool_calls"][0]["name"] == "profile_data"

    tool = serialize_message(
        ToolMessage(content='{"ok": true}', tool_call_id="call-1", name="profile_data")
    )
    assert tool["role"] == "tool"
    assert tool["name"] == "profile_data"
    assert tool["tool_call_id"] == "call-1"
    assert tool["status"] == "success"
