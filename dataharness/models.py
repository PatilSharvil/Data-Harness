"""Public result types returned by the harness."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

RunStatus = Literal["finished", "incomplete", "error"]


@dataclass
class RunResult:
    """The outcome of one agent run and where its artifacts were written."""

    run_id: str
    status: RunStatus
    answer: str | None
    error: str | None
    steps: int
    assumptions: list[str]
    charts: list[dict[str, Any]]
    run_dir: Path
    trace_path: Path
    report_path: Path
    report: dict[str, Any]
    verdict: str = "unchecked"
    checks: list[dict[str, Any]] = field(default_factory=list)
    repair_count: int = 0
    clarifications: list[dict[str, Any]] = field(default_factory=list)
