"""State shared by tools during one run (never stored inside graph state)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dataharness.config import HarnessConfig
from dataharness.dataset import Dataset


@dataclass
class ToolContext:
    dataset: Dataset
    config: HarnessConfig
    run_dir: Path

    charts: list[dict[str, Any]] = field(default_factory=list)
    _chart_counter: int = field(default=0, init=False, repr=False)

    def __post_init__(self) -> None:
        self.run_dir = Path(self.run_dir).resolve()
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.work_dir.mkdir(parents=True, exist_ok=True)

    @property
    def artifacts_dir(self) -> Path:
        return self.run_dir / "artifacts"

    @property
    def work_dir(self) -> Path:
        return self.run_dir / "work"

    def next_chart_id(self) -> str:
        self._chart_counter += 1
        return f"chart-{self._chart_counter}"

    def register_chart(self, record: dict[str, Any]) -> None:
        self.charts.append(record)

    def chart(self, chart_id: str) -> dict[str, Any] | None:
        for record in self.charts:
            if record["chart_id"] == chart_id:
                return record
        return None
