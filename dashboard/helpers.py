"""Pure helpers behind the dashboard.

Kept free of Streamlit imports so they can be unit-tested without a browser or
a Streamlit runtime.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from dataharness.trace import read_trace


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def load_report(run_dir: str | Path) -> dict[str, Any] | None:
    """Read ``report.json`` for one run folder."""

    return _read_json(Path(run_dir) / "report.json")


def list_runs(runs_dir: str | Path) -> list[dict[str, Any]]:
    """Return saved top-level runs in newest-first order."""

    root = Path(runs_dir)
    if not root.is_dir():
        return []
    runs: list[dict[str, Any]] = []
    for report_path in root.glob("*/report.json"):
        report = _read_json(report_path)
        if report is None:
            continue
        run_dir = report_path.parent
        runs.append(
            {
                "run_id": str(report.get("run_id") or run_dir.name),
                "created_at": str(report.get("created_at") or ""),
                "status": str(report.get("status") or ""),
                "verdict": str(report.get("verdict") or "unchecked"),
                "question": str(report.get("question") or ""),
                "answer": str(report.get("answer") or ""),
                "steps": int(report.get("steps") or 0),
                "repair_count": int(report.get("repair_count") or 0),
                "model": str(report.get("model") or ""),
                "run_dir": str(run_dir),
                "report": report,
            }
        )
    runs.sort(key=lambda item: (item["created_at"], item["run_id"]), reverse=True)
    return runs


def trace_metrics(trace_path: str | Path) -> dict[str, Any]:
    """Aggregate token usage, call counts and latency from a trace file."""

    metrics = {
        "llm_calls": 0,
        "tool_calls": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "llm_latency_ms": 0.0,
    }
    path = Path(trace_path)
    if not path.is_file():
        return metrics
    try:
        records = read_trace(path)
    except (OSError, json.JSONDecodeError):
        return metrics
    for record in records:
        event = record.get("event")
        if event == "llm_call":
            metrics["llm_calls"] += 1
            metrics["llm_latency_ms"] += float(record.get("latency_ms") or 0.0)
            usage = record.get("usage")
            if isinstance(usage, dict):
                metrics["input_tokens"] += int(usage.get("input_tokens") or 0)
                metrics["output_tokens"] += int(usage.get("output_tokens") or 0)
                metrics["total_tokens"] += int(usage.get("total_tokens") or 0)
        elif event == "tool_call":
            metrics["tool_calls"] += 1
    metrics["llm_latency_ms"] = round(metrics["llm_latency_ms"], 2)
    return metrics


def _tool_names_from_record(record: dict[str, Any]) -> str:
    response = record.get("response")
    if not isinstance(response, dict):
        return ""
    calls = response.get("tool_calls")
    if not isinstance(calls, list):
        return ""
    return ", ".join(
        str(call.get("name")) for call in calls if isinstance(call, dict)
    )


def _trace_detail(record: dict[str, Any]) -> str:
    event = record.get("event")
    if event == "run_start":
        tables = record.get("tables") or []
        return f"model={record.get('model')} tables={','.join(str(t) for t in tables)}"
    if event == "llm_call":
        if record.get("ok") is False:
            return f"FAILED: {record.get('error', '')}"
        usage = record.get("usage") or {}
        tokens = ""
        if isinstance(usage, dict) and usage:
            tokens = (
                f" tokens={usage.get('input_tokens', 0)}/"
                f"{usage.get('output_tokens', 0)}"
            )
        calls = _tool_names_from_record(record)
        return (
            f"ok latency={record.get('latency_ms', 0)}ms{tokens}"
            + (f" tools=[{calls}]" if calls else "")
        )
    if event == "tool_call":
        tool = record.get("tool", "")
        if record.get("ok") is False and not record.get("executed"):
            return f"{tool} rejected: {record.get('error', '')}"
        status = "ok" if record.get("ok") else "error"
        suffix = f" error={record.get('error')}" if record.get("error") else ""
        return f"{tool} {status} latency={record.get('latency_ms', 0)}ms{suffix}"
    if event == "checks":
        failed = record.get("failed") or []
        warnings = record.get("warnings") or []
        return (
            f"verdict={record.get('verdict')} "
            f"failed={','.join(str(x) for x in failed) or '-'} "
            f"warnings={','.join(str(x) for x in warnings) or '-'}"
        )
    if event == "repair":
        failed = record.get("failed_checks") or []
        return f"attempt {record.get('repair_count')} failed={','.join(str(x) for x in failed)}"
    if event == "clarification_request":
        return str(record.get("question") or "")
    if event == "run_end":
        return (
            f"status={record.get('status')} verdict={record.get('verdict')} "
            f"steps={record.get('steps')} repairs={record.get('repair_count')}"
        )
    return ""


def flatten_trace(trace_path: str | Path) -> list[dict[str, Any]]:
    """Turn trace JSONL into rows for a table."""

    path = Path(trace_path)
    if not path.is_file():
        return []
    try:
        records = read_trace(path)
    except (OSError, json.JSONDecodeError):
        return []
    rows: list[dict[str, Any]] = []
    for index, record in enumerate(records, start=1):
        timestamp = str(record.get("ts") or "")
        rows.append(
            {
                "#": index,
                "time (UTC)": timestamp[11:19],
                "event": str(record.get("event") or ""),
                "step": record.get("step", ""),
                "detail": _trace_detail(record),
            }
        )
    return rows


def _parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "1", "yes"}


def _read_runs_csv(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    try:
        with path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
    except OSError:
        return []
    cleaned: list[dict[str, Any]] = []
    for row in rows:
        item: dict[str, Any] = dict(row)
        item["correct"] = _parse_bool(item.get("correct"))
        item["answerable"] = _parse_bool(item.get("answerable"))
        for name in ("repeat", "repair_count", "steps", "llm_calls", "total_tokens"):
            try:
                item[name] = int(item.get(name) or 0)
            except (TypeError, ValueError):
                item[name] = 0
        try:
            item["latency_s"] = float(item.get("latency_s") or 0.0)
        except (TypeError, ValueError):
            item["latency_s"] = 0.0
        cleaned.append(item)
    return cleaned


def list_benchmark_results(benchmark_dir: str | Path) -> list[dict[str, Any]]:
    """Find saved benchmark folders (containing summary.json + runs.csv)."""

    root = Path(benchmark_dir)
    if not root.is_dir():
        return []
    results: list[dict[str, Any]] = []
    for summary_path in root.rglob("summary.json"):
        folder = summary_path.parent
        summary = _read_json(summary_path)
        if not summary:
            continue
        try:
            mtime = summary_path.stat().st_mtime
        except OSError:
            mtime = 0.0
        try:
            name = folder.resolve().relative_to(root.resolve()).as_posix()
        except ValueError:
            name = folder.name
        results.append(
            {
                "name": name or folder.name,
                "path": str(folder),
                "mtime": mtime,
                "summary": summary,
                "runs": _read_runs_csv(folder / "runs.csv"),
            }
        )
    results.sort(key=lambda item: (item["mtime"], item["name"]), reverse=True)
    return results
