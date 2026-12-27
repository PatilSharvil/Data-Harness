"""Builds the LangChain tools bound to one run's data and output folder."""

from __future__ import annotations

from typing import Any

from langchain_core.tools import BaseTool

from dataharness.tools.chart import build_chart_tool
from dataharness.tools.clarify import ClarificationInput, build_clarify_tool
from dataharness.tools.context import ToolContext
from dataharness.tools.finish import FinishInput, build_finish_tool, validate_finish_payload
from dataharness.tools.profile import build_profile_tool
from dataharness.tools.python_tool import build_python_tool
from dataharness.tools.sql import build_sql_tool

TOOL_NAMES = (
    "profile_data",
    "run_sql",
    "run_python",
    "make_chart",
    "ask_clarification",
    "finish",
)


def build_tools(
    ctx: ToolContext, *, include_clarification: bool = True
) -> dict[str, BaseTool]:
    """Return the tools bound for one run, keyed by the name shown to the model."""

    tools: list[BaseTool] = [
        build_profile_tool(ctx),
        build_sql_tool(ctx),
        build_python_tool(ctx),
        build_chart_tool(ctx),
    ]
    if include_clarification:
        tools.append(build_clarify_tool())
    tools.append(build_finish_tool(ctx))
    return {item.name: item for item in tools}


__all__ = [
    "ClarificationInput",
    "FinishInput",
    "TOOL_NAMES",
    "ToolContext",
    "build_tools",
    "validate_finish_payload",
]
