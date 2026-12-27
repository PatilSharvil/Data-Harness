"""DataHarness: a traced, checked data-analysis agent."""

from dataharness.graph import run_analysis
from dataharness.models import RunResult

__all__ = ["RunResult", "run_analysis"]
