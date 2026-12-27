"""finish: the only way the model can end a run with an answer."""

from __future__ import annotations

from typing import Any

from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, Field, field_validator

from dataharness.errors import ToolExecutionError
from dataharness.tools.context import ToolContext


class FinishInput(BaseModel):
    answer: str = Field(
        description=(
            "The final answer to the user's question, using only values that "
            "appear in tool outputs. State clearly when the data cannot answer it."
        )
    )
    assumptions: list[str] = Field(
        default_factory=list,
        description="Assumptions or caveats the answer depends on. Leave empty if none.",
    )
    chart_ids: list[str] = Field(
        default_factory=list,
        description="IDs returned by make_chart that belong in the final report.",
    )

    @field_validator("answer")
    @classmethod
    def _answer_not_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("answer must not be empty")
        return cleaned

    @field_validator("assumptions")
    @classmethod
    def _clean_assumptions(cls, values: list[str]) -> list[str]:
        return [item.strip() for item in values if item and item.strip()]

    @field_validator("chart_ids")
    @classmethod
    def _unique_chart_ids(cls, values: list[str]) -> list[str]:
        cleaned = [item.strip() for item in values if item and item.strip()]
        return list(dict.fromkeys(cleaned))


def validate_finish_payload(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    payload = FinishInput.model_validate(args).model_dump()
    for chart_id in payload["chart_ids"]:
        if ctx.chart(chart_id) is None:
            available = ", ".join(record["chart_id"] for record in ctx.charts) or "none"
            raise ToolExecutionError(
                f"Unknown chart_id {chart_id!r}. Existing chart IDs: {available}."
            )
    return payload


def build_finish_tool(ctx: ToolContext) -> BaseTool:
    @tool("finish", args_schema=FinishInput)
    def finish(
        answer: str,
        assumptions: list[str] | None = None,
        chart_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        """Submit the final answer and end the analysis. Call finish alone, not
        together with other tools. Use only numbers supported by tool outputs and
        list every chart that should appear in the report. If the data cannot
        answer the question, say so plainly in answer.
        """

        payload = validate_finish_payload(
            ctx,
            {
                "answer": answer,
                "assumptions": assumptions or [],
                "chart_ids": chart_ids or [],
            },
        )
        return {"recorded": True, "chart_ids": payload["chart_ids"]}

    return finish
