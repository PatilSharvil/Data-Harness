"""run_python: execute short generated code in the guarded child process."""

from __future__ import annotations

from typing import Any

from langchain_core.tools import BaseTool, tool

from dataharness.execution.runner import PythonRunner
from dataharness.tools.context import ToolContext


def build_python_tool(ctx: ToolContext, runner: PythonRunner | None = None) -> BaseTool:
    active_runner = runner or PythonRunner(ctx.config)

    @tool("run_python")
    def run_python(code: str) -> dict[str, Any]:
        """Run a short, self-contained Python script with pandas, numpy and scipy
        available for calculations that are awkward in SQL. Each call is a fresh
        process. The loaded tables are CSV files in the current folder named
        data.csv, and any extra tables use <table_name>.csv.

        Assign the final JSON-serializable value to a variable named result
        (plain Python numbers, strings, lists and dicts). Print output only for
        debugging. The script cannot use the network, run system commands or
        access files outside its working folder. If the script raises an error,
        the tool returns ok=false with the error so you can fix it.
        """

        return active_runner.run(code, ctx.dataset, ctx.work_dir)

    return run_python
