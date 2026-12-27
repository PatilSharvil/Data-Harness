from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from dashboard.helpers import (
    flatten_trace,
    list_benchmark_results,
    list_runs,
    load_report,
    trace_metrics,
)
from dataharness.trace import Tracer


def _write_run(root: Path, run_id: str, **report_overrides) -> Path:
    run_dir = root / run_id
    run_dir.mkdir(parents=True)
    report = {
        "run_id": run_id,
        "created_at": f"2026-01-0{run_id[-1]}T00:00:00Z",
        "status": "finished",
        "verdict": "verified",
        "question": "How many rows?",
        "answer": "4 rows.",
        "steps": 2,
        "repair_count": 0,
        "model": "fake/model",
    }
    report.update(report_overrides)
    (run_dir / "report.json").write_text(json.dumps(report), encoding="utf-8")
    tracer = Tracer(run_dir / "trace.jsonl")
    tracer.emit(
        "run_start",
        model="fake/model",
        tables=["data"],
        question=report["question"],
    )
    tracer.emit(
        "llm_call",
        step=1,
        ok=True,
        latency_ms=100.5,
        usage={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
        response={"tool_calls": [{"name": "run_sql"}]},
    )
    tracer.emit(
        "tool_call",
        step=1,
        tool="run_sql",
        ok=True,
        executed=True,
        latency_ms=12.0,
        result={"rows": [[4]]},
    )
    tracer.emit("checks", step=2, verdict=report["verdict"], failed=[], warnings=[])
    tracer.emit("run_end", status="finished", verdict=report["verdict"], steps=2)
    return run_dir


def test_list_runs_orders_newest_first_and_skips_broken_reports(tmp_path):
    _write_run(tmp_path, "run-1", verdict="verified")
    _write_run(tmp_path, "run-2", verdict="rejected", created_at="2026-01-02T00:00:00Z")
    broken = tmp_path / "run-3"
    broken.mkdir()
    (broken / "report.json").write_text("{not json", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("ignore me", encoding="utf-8")

    runs = list_runs(tmp_path)

    assert [run["run_id"] for run in runs] == ["run-2", "run-1"]
    assert runs[0]["verdict"] == "rejected"
    assert runs[0]["report"]["question"] == "How many rows?"
    assert load_report(tmp_path / "run-1")["answer"] == "4 rows."
    assert list_runs(tmp_path / "does-not-exist") == []


def test_trace_metrics_and_flattened_trace(tmp_path):
    run_dir = _write_run(tmp_path, "run-1")

    metrics = trace_metrics(run_dir / "trace.jsonl")
    assert metrics == {
        "llm_calls": 1,
        "tool_calls": 1,
        "input_tokens": 10,
        "output_tokens": 5,
        "total_tokens": 15,
        "llm_latency_ms": 100.5,
    }

    rows = flatten_trace(run_dir / "trace.jsonl")
    assert [row["event"] for row in rows] == [
        "run_start",
        "llm_call",
        "tool_call",
        "checks",
        "run_end",
    ]
    by_event = {row["event"]: row for row in rows}
    assert "tokens=10/5" in by_event["llm_call"]["detail"]
    assert "tools=[run_sql]" in by_event["llm_call"]["detail"]
    assert "run_sql ok" in by_event["tool_call"]["detail"]
    assert "verdict=verified" in by_event["checks"]["detail"]
    assert "steps=2" in by_event["run_end"]["detail"]

    assert trace_metrics(tmp_path / "missing.jsonl")["total_tokens"] == 0
    assert flatten_trace(tmp_path / "missing.jsonl") == []


def test_list_benchmark_results_reads_summary_and_typed_runs(tmp_path):
    folder = tmp_path / "subset-a"
    folder.mkdir()
    (folder / "summary.json").write_text(
        json.dumps(
            {
                "plain": {"runs": 2, "accuracy": 0.5},
                "checks+repair": {"runs": 2, "accuracy": 1.0},
            }
        ),
        encoding="utf-8",
    )
    (folder / "runs.csv").write_text(
        "question_id,condition,correct,answerable,repeat,repair_count,steps,"
        "llm_calls,total_tokens,latency_s,verdict,answer\n"
        "q1,plain,False,True,1,0,2,2,120,1.5,unchecked,999\n"
        "q1,checks+repair,True,True,1,1,4,4,300,3.2,verified,11080\n",
        encoding="utf-8",
    )
    other = tmp_path / "subset-b"
    other.mkdir()
    (other / "summary.json").write_text(json.dumps({"plain": {"runs": 1}}), encoding="utf-8")

    results = list_benchmark_results(tmp_path)

    assert {item["name"] for item in results} == {"subset-a", "subset-b"}
    subset = next(item for item in results if item["name"] == "subset-a")
    assert subset["summary"]["checks+repair"]["accuracy"] == 1.0
    assert len(subset["runs"]) == 2
    first, second = subset["runs"]
    assert first["correct"] is False
    assert second["correct"] is True
    assert second["answerable"] is True
    assert second["repair_count"] == 1
    assert second["steps"] == 4
    assert second["total_tokens"] == 300
    assert second["latency_s"] == 3.2
    assert list_benchmark_results(tmp_path / "missing") == []


def test_dashboard_helpers_do_not_import_streamlit():
    code = (
        "import sys; import dashboard.helpers; "
        "assert 'streamlit' not in sys.modules, 'streamlit leaked into helpers'"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(Path(__file__).resolve().parent.parent),
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
