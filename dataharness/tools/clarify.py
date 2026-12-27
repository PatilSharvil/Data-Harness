"""ask_clarification: pause the graph to ask the user one short question."""

from __future__ import annotations

from typing import Any

from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, Field, field_validator


class ClarificationInput(BaseModel):
    question: str = Field(
        description=(
            "One short, specific question whose answer would change how the "
            "analysis should be done."
        )
    )
    options: list[str] = Field(
        default_factory=list,
        description="Optional suggested answers to offer the user. Leave empty if open-ended.",
    )

    @field_validator("question")
    @classmethod
    def _question_not_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("question must not be empty")
        return cleaned

    @field_validator("options")
    @classmethod
    def _clean_options(cls, values: list[str]) -> list[str]:
        cleaned = [item.strip() for item in values if item and item.strip()]
        return list(dict.fromkeys(cleaned))


def build_clarify_tool() -> BaseTool:
    @tool("ask_clarification", args_schema=ClarificationInput)
    def ask_clarification(
        question: str, options: list[str] | None = None
    ) -> dict[str, Any]:
        """Ask the user a short clarifying question when the request is genuinely
        ambiguous and the missing detail changes the analysis. Call this alone, not
        together with other tools. The graph pauses until the answer arrives. Do
        not use it for details you can reasonably assume and state in finish().
        """

        return {
            "clarification_request": True,
            "question": question,
            "options": options or [],
        }

    return ask_clarification
