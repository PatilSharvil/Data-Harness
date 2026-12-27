"""Append-only JSONL trace for model calls, tool calls and run events."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dataharness.jsonutil import jsonable


def utc_now() -> str:
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z")
    )


class Tracer:
    """Write one JSON object per line so a run leaves an inspectable trace."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def emit(self, event: str, **fields: Any) -> None:
        record = {"ts": utc_now(), "event": event, **jsonable(fields)}
        line = json.dumps(record, ensure_ascii=False, allow_nan=False)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")


def serialize_message(message: Any) -> dict[str, Any]:
    """Turn a LangChain message into a small JSON-friendly trace record."""

    record: dict[str, Any] = {
        "role": getattr(message, "type", type(message).__name__),
        "content": jsonable(getattr(message, "content", "")),
    }
    tool_calls = getattr(message, "tool_calls", None)
    if tool_calls:
        record["tool_calls"] = jsonable(tool_calls)
    tool_call_id = getattr(message, "tool_call_id", None)
    if tool_call_id:
        record["tool_call_id"] = tool_call_id
    name = getattr(message, "name", None)
    if name:
        record["name"] = name
    status = getattr(message, "status", None)
    if status:
        record["status"] = status
    return record


def read_trace(path: str | Path) -> list[dict[str, Any]]:
    """Read a trace file back, ignoring blank lines."""

    records: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
    return records
