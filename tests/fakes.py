"""Test doubles: a scripted chat model and helpers for building AI messages."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage

DEFAULT_USAGE = {"input_tokens": 11, "output_tokens": 7, "total_tokens": 18}


def usage_or_none(usage: bool) -> dict[str, int] | None:
    return dict(DEFAULT_USAGE) if usage else None


def ai_tool_calls(
    calls: list[tuple[str, dict[str, Any]]],
    *,
    content: str = "",
    usage: bool = True,
    id_prefix: str = "call",
) -> AIMessage:
    """Build an AIMessage containing one or more tool calls."""

    tool_calls = [
        {
            "name": name,
            "args": args,
            "id": f"{id_prefix}-{index + 1}",
            "type": "tool_call",
        }
        for index, (name, args) in enumerate(calls)
    ]
    kwargs: dict[str, Any] = {"content": content, "tool_calls": tool_calls}
    if usage:
        kwargs["usage_metadata"] = dict(DEFAULT_USAGE)
    return AIMessage(**kwargs)


def ai_text(content: str, *, usage: bool = True) -> AIMessage:
    kwargs: dict[str, Any] = {"content": content}
    if usage:
        kwargs["usage_metadata"] = dict(DEFAULT_USAGE)
    return AIMessage(**kwargs)


def finish_message(
    answer: str,
    *,
    assumptions: list[str] | None = None,
    chart_ids: list[str] | None = None,
    usage: bool = True,
    call_id: str = "finish-1",
) -> AIMessage:
    args: dict[str, Any] = {"answer": answer}
    if assumptions is not None:
        args["assumptions"] = assumptions
    if chart_ids is not None:
        args["chart_ids"] = chart_ids
    return ai_tool_calls([("finish", args)], usage=usage, id_prefix=call_id)


class ScriptedModel:
    """Mimics the tiny part of a chat model the graph uses.

    ``bind_tools`` records the tool names and returns self. Each ``invoke``
    returns the next scripted AIMessage, raises the next scripted exception, or
    calls a callable with the messages.
    """

    def __init__(self, responses: list[Any]) -> None:
        self._responses = list(responses)
        self.model_name = "scripted-fake-model"
        self.bound_tools: list[str] | None = None
        self.calls: list[list[Any]] = []

    def bind_tools(self, tools: list[Any]) -> "ScriptedModel":
        self.bound_tools = [getattr(item, "name", str(item)) for item in tools]
        return self

    def invoke(self, messages: list[Any]) -> Any:
        self.calls.append(list(messages))
        if not self._responses:
            raise AssertionError("The graph made more model calls than the test scripted.")
        item = self._responses.pop(0)
        if isinstance(item, BaseException):
            raise item
        if callable(item) and not isinstance(item, AIMessage):
            return item(messages)
        return item

    @property
    def remaining(self) -> int:
        return len(self._responses)
