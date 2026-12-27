"""The LangGraph agent loop: agent -> tools/clarify -> checks -> repair/finalize."""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Any, TypedDict

from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command, interrupt
from pydantic import ValidationError

from dataharness.checks import evaluate_checks
from dataharness.config import HarnessConfig
from dataharness.dataset import Dataset
from dataharness.errors import DataHarnessError
from dataharness.jsonutil import json_dumps, jsonable
from dataharness.models import RunResult, RunStatus
from dataharness.prompts import build_system_prompt
from dataharness.tools import (
    ClarificationInput,
    ToolContext,
    build_tools,
    validate_finish_payload,
)
from dataharness.trace import Tracer, serialize_message, utc_now

try:  # LangGraph 1.x name; MemorySaver is the older alias.
    from langgraph.checkpoint.memory import InMemorySaver
except ImportError:  # pragma: no cover - depends on installed LangGraph version
    from langgraph.checkpoint.memory import MemorySaver as InMemorySaver

Clarifier = Callable[[dict[str, Any]], str]


class AgentState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    step_count: int
    repair_count: int
    finish: dict[str, Any] | None
    status: str
    error: str | None
    next_node: str
    report: dict[str, Any] | None
    checks: list[dict[str, Any]]
    verdict: str | None


@dataclass
class _Runtime:
    run_id: str
    question: str
    model_name: str
    model: Any
    config: HarnessConfig
    dataset: Dataset
    ctx: ToolContext
    tools: dict[str, BaseTool]
    tracer: Tracer
    run_dir: Path
    report_path: Path
    clarifier: Clarifier | None = None
    bound_model: Any = None
    steps: int = 0
    evidence: list[dict[str, Any]] = field(default_factory=list)
    clarifications: list[dict[str, Any]] = field(default_factory=list)


def _error_text(exc: BaseException, limit: int = 1_500) -> str:
    if isinstance(exc, ValidationError):
        parts = []
        for error in exc.errors():
            location = ".".join(str(item) for item in error.get("loc", ())) or "arguments"
            parts.append(f"{location}: {error.get('msg', 'invalid value')}")
        text = "Invalid arguments: " + "; ".join(parts)
    else:
        text = f"{type(exc).__name__}: {exc}"
    text = " ".join(text.split())
    if len(text) > limit:
        return text[:limit] + "... [truncated]"
    return text


def _error_json(message: str) -> str:
    return json_dumps({"ok": False, "error": message})


def _render_result(result: Any, max_chars: int) -> tuple[str, Any, bool]:
    """Return (message content, result recorded in the trace, was_truncated)."""

    plain = jsonable(result)
    full = json_dumps(plain)
    if len(full) <= max_chars:
        return full, plain, False
    wrapper = {
        "truncated": True,
        "note": (
            f"Tool output was {len(full)} characters, above the {max_chars}-character "
            "limit. Return a smaller result with only the numbers you need."
        ),
        "preview": full[: max(0, max_chars - 250)],
    }
    return json_dumps(wrapper), wrapper, True


def _usage_from(response: AIMessage) -> Any:
    usage = getattr(response, "usage_metadata", None)
    if usage:
        return jsonable(usage)
    return None


def _tool_call_error(
    runtime: _Runtime,
    *,
    step: int,
    call: dict[str, Any],
    message: str,
    executed: bool,
    latency_ms: float = 0.0,
) -> ToolMessage:
    runtime.tracer.emit(
        "tool_call",
        step=step,
        tool=call.get("name", ""),
        args=call.get("args", {}),
        call_id=call.get("id", ""),
        ok=False,
        executed=executed,
        latency_ms=latency_ms,
        result=None,
        error=message,
    )
    return ToolMessage(
        content=_error_json(message),
        tool_call_id=call.get("id", ""),
        name=call.get("name", ""),
        status="error",
    )


def _charts_for(runtime: _Runtime, finish_payload: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        dict(record)
        for chart_id in finish_payload.get("chart_ids", [])
        if (record := runtime.ctx.chart(chart_id)) is not None
    ]


def _build_workflow(runtime: _Runtime) -> Any:
    config = runtime.config

    def agent_node(state: AgentState) -> dict[str, Any]:
        step = int(state.get("step_count", 0)) + 1
        incoming = list(state.get("messages", []))
        runtime.steps = step
        started = time.perf_counter()
        try:
            response = runtime.bound_model.invoke(incoming)
        except Exception as exc:  # model/network/provider error
            latency_ms = round((time.perf_counter() - started) * 1000, 2)
            error = _error_text(exc)
            runtime.tracer.emit(
                "llm_call",
                step=step,
                model=runtime.model_name,
                ok=False,
                latency_ms=latency_ms,
                input_messages=[serialize_message(message) for message in incoming],
                usage=None,
                error=error,
            )
            return {
                "step_count": step,
                "status": "error",
                "error": f"Model call failed: {error}",
                "next_node": "finalize",
            }

        latency_ms = round((time.perf_counter() - started) * 1000, 2)
        usage = _usage_from(response)

        if not isinstance(response, AIMessage):
            error = (
                "Model call failed: expected an AIMessage from the chat model, "
                f"got {type(response).__name__}."
            )
            runtime.tracer.emit(
                "llm_call",
                step=step,
                model=runtime.model_name,
                ok=False,
                latency_ms=latency_ms,
                input_messages=[serialize_message(message) for message in incoming],
                usage=None,
                error=error,
            )
            return {
                "step_count": step,
                "status": "error",
                "error": error,
                "next_node": "finalize",
            }

        input_records = [serialize_message(message) for message in incoming]

        invalid_calls = list(getattr(response, "invalid_tool_calls", None) or [])
        if invalid_calls:
            reasons: list[str] = []
            for item in invalid_calls:
                if isinstance(item, dict):
                    reasons.append(str(item.get("error") or item.get("name") or "malformed call"))
                else:
                    reasons.append(str(item))
            reason_text = "; ".join(reasons)[:800]
            cleaned = response.model_copy(
                update={"tool_calls": [], "invalid_tool_calls": []}
            )
            runtime.tracer.emit(
                "llm_call",
                step=step,
                model=runtime.model_name,
                ok=True,
                latency_ms=latency_ms,
                input_messages=input_records,
                response={
                    "content": jsonable(response.content),
                    "tool_calls": [],
                    "invalid_tool_calls": jsonable(response.invalid_tool_calls),
                },
                usage=usage,
            )
            if step >= config.max_steps:
                return {
                    "messages": [cleaned],
                    "step_count": step,
                    "status": "incomplete",
                    "error": (
                        f"Stopped after {step} model steps: the last tool call had "
                        f"invalid arguments ({reason_text})."
                    ),
                    "next_node": "finalize",
                }
            correction = HumanMessage(
                content=(
                    "Your tool call could not be parsed: "
                    f"{reason_text}. Call the tool again with valid JSON arguments. "
                    "Do not reply with plain text."
                )
            )
            return {
                "messages": [cleaned, correction],
                "step_count": step,
                "status": "running",
                "next_node": "agent",
            }

        normalized_calls: list[dict[str, Any]] = []
        for index, call in enumerate(response.tool_calls or []):
            args = call.get("args")
            normalized_calls.append(
                {
                    "name": call.get("name") or "",
                    "args": args if isinstance(args, dict) else {},
                    "id": call.get("id") or f"call_{step}_{index + 1}",
                    "type": "tool_call",
                }
            )
        stored = response.model_copy(
            update={"tool_calls": normalized_calls, "invalid_tool_calls": []}
        )

        runtime.tracer.emit(
            "llm_call",
            step=step,
            model=runtime.model_name,
            ok=True,
            latency_ms=latency_ms,
            input_messages=input_records,
            response={
                "content": jsonable(response.content),
                "tool_calls": normalized_calls,
            },
            usage=usage,
        )

        if not normalized_calls:
            if step >= config.max_steps:
                return {
                    "messages": [stored],
                    "step_count": step,
                    "status": "incomplete",
                    "error": (
                        f"Stopped after {step} model steps without calling finish."
                    ),
                    "next_node": "finalize",
                }
            correction = HumanMessage(
                content=(
                    "You did not call a tool. You must call a tool now. Do not answer "
                    "in plain text; use finish only when you have the final answer."
                )
            )
            return {
                "messages": [stored, correction],
                "step_count": step,
                "status": "running",
                "next_node": "agent",
            }

        tool_names = [call["name"] for call in normalized_calls]
        next_node = (
            "clarify"
            if tool_names == ["ask_clarification"] and config.enable_clarification
            else "tools"
        )
        return {
            "messages": [stored],
            "step_count": step,
            "status": "running",
            "next_node": next_node,
        }

    def tools_node(state: AgentState) -> dict[str, Any]:
        step = int(state.get("step_count", 0))
        messages = list(state.get("messages", []))
        if not messages or not isinstance(messages[-1], AIMessage):
            raise DataHarnessError("The tools node was reached without an AI tool request.")
        calls = list(messages[-1].tool_calls or [])
        tool_messages: list[ToolMessage] = []
        finish_payload: dict[str, Any] | None = None

        if any(call.get("name") == "ask_clarification" for call in calls):
            message = (
                "ask_clarification must be the only tool call in a turn. No tool was "
                "run; call ask_clarification alone, or use other tools first."
            )
            for call in calls:
                tool_messages.append(
                    _tool_call_error(
                        runtime,
                        step=step,
                        call=call,
                        message=message,
                        executed=False,
                    )
                )
        elif any(call.get("name") == "finish" for call in calls):
            if len(calls) > 1:
                message = (
                    "finish must be the only tool call in a turn. No tool was run; "
                    "call again with finish alone, or use the other tools first."
                )
                for call in calls:
                    tool_messages.append(
                        _tool_call_error(
                            runtime,
                            step=step,
                            call=call,
                            message=message,
                            executed=False,
                        )
                    )
            else:
                call = calls[0]
                started = time.perf_counter()
                try:
                    payload = validate_finish_payload(runtime.ctx, call.get("args", {}))
                    result_obj = {"ok": True, "recorded": True, "chart_ids": payload["chart_ids"]}
                    latency_ms = round((time.perf_counter() - started) * 1000, 2)
                    content, recorded, _ = _render_result(
                        result_obj, config.max_tool_output_chars
                    )
                    runtime.tracer.emit(
                        "tool_call",
                        step=step,
                        tool="finish",
                        args=call.get("args", {}),
                        call_id=call.get("id", ""),
                        ok=True,
                        executed=True,
                        latency_ms=latency_ms,
                        result=recorded,
                        error=None,
                    )
                    tool_messages.append(
                        ToolMessage(
                            content=content,
                            tool_call_id=call.get("id", ""),
                            name="finish",
                            status="success",
                        )
                    )
                    finish_payload = payload
                except Exception as exc:
                    latency_ms = round((time.perf_counter() - started) * 1000, 2)
                    tool_messages.append(
                        _tool_call_error(
                            runtime,
                            step=step,
                            call=call,
                            message=_error_text(exc),
                            executed=True,
                            latency_ms=latency_ms,
                        )
                    )
        else:
            for call in calls:
                name = call.get("name", "")
                args = call.get("args", {})
                started = time.perf_counter()
                tool = runtime.tools.get(name)
                if tool is None:
                    available = ", ".join(sorted(runtime.tools))
                    tool_messages.append(
                        _tool_call_error(
                            runtime,
                            step=step,
                            call=call,
                            message=f"Unknown tool {name!r}. Available tools: {available}.",
                            executed=False,
                        )
                    )
                    continue
                try:
                    raw_result = tool.invoke(args)
                    latency_ms = round((time.perf_counter() - started) * 1000, 2)
                    result_obj = jsonable(raw_result)
                    ok = True
                    error: str | None = None
                    if isinstance(result_obj, dict) and result_obj.get("ok") is False:
                        ok = False
                        error = str(result_obj.get("error") or "Tool reported failure.")
                    content, recorded, was_truncated = _render_result(
                        result_obj, config.max_tool_output_chars
                    )
                    runtime.evidence.append(
                        {
                            "tool": name,
                            "step": step,
                            "args": args,
                            "ok": ok,
                            "result": recorded if was_truncated else result_obj,
                            "truncated": was_truncated,
                        }
                    )
                    runtime.tracer.emit(
                        "tool_call",
                        step=step,
                        tool=name,
                        args=args,
                        call_id=call.get("id", ""),
                        ok=ok,
                        executed=True,
                        latency_ms=latency_ms,
                        result=recorded,
                        error=error,
                        truncated=was_truncated,
                    )
                    tool_messages.append(
                        ToolMessage(
                            content=content,
                            tool_call_id=call.get("id", ""),
                            name=name,
                            status="success" if ok else "error",
                        )
                    )
                except Exception as exc:
                    latency_ms = round((time.perf_counter() - started) * 1000, 2)
                    runtime.evidence.append(
                        {
                            "tool": name,
                            "step": step,
                            "args": args,
                            "ok": False,
                            "result": None,
                            "truncated": False,
                            "error": _error_text(exc),
                        }
                    )
                    tool_messages.append(
                        _tool_call_error(
                            runtime,
                            step=step,
                            call=call,
                            message=_error_text(exc),
                            executed=True,
                            latency_ms=latency_ms,
                        )
                    )

        if finish_payload is not None:
            next_node = "check" if config.enable_checks else "finalize"
        elif step >= config.max_steps:
            next_node = "finalize"
        else:
            next_node = "agent"

        return {
            "messages": tool_messages,
            "finish": finish_payload,
            "next_node": next_node,
        }

    def clarify_node(state: AgentState) -> dict[str, Any]:
        step = int(state.get("step_count", 0))
        messages = list(state.get("messages", []))
        if not messages or not isinstance(messages[-1], AIMessage):
            raise DataHarnessError("The clarify node was reached without an AI request.")
        calls = list(messages[-1].tool_calls or [])
        if len(calls) != 1 or calls[0].get("name") != "ask_clarification":
            raise DataHarnessError("The clarify node expects one ask_clarification call.")
        call = calls[0]
        started = time.perf_counter()

        def finish_with(message: ToolMessage) -> dict[str, Any]:
            next_node = "agent" if step < config.max_steps else "finalize"
            return {"messages": [message], "next_node": next_node}

        try:
            payload = ClarificationInput.model_validate(call.get("args", {}))
        except Exception as exc:
            latency_ms = round((time.perf_counter() - started) * 1000, 2)
            return finish_with(
                _tool_call_error(
                    runtime,
                    step=step,
                    call=call,
                    message=_error_text(exc),
                    executed=True,
                    latency_ms=latency_ms,
                )
            )

        if not config.enable_clarification:
            latency_ms = round((time.perf_counter() - started) * 1000, 2)
            return finish_with(
                _tool_call_error(
                    runtime,
                    step=step,
                    call=call,
                    message="Clarification is disabled for this run.",
                    executed=False,
                    latency_ms=latency_ms,
                )
            )

        if runtime.clarifier is None:
            latency_ms = round((time.perf_counter() - started) * 1000, 2)
            return finish_with(
                _tool_call_error(
                    runtime,
                    step=step,
                    call=call,
                    message=(
                        "Clarification is not available in this run. Do not ask again; "
                        "proceed using a clearly stated assumption or call finish "
                        "explaining what cannot be answered."
                    ),
                    executed=False,
                    latency_ms=latency_ms,
                )
            )

        request = {"question": payload.question, "options": payload.options}
        response = interrupt(request)
        latency_ms = round((time.perf_counter() - started) * 1000, 2)

        failure: str | None = None
        if isinstance(response, dict):
            answer_text = str(response.get("answer") or "").strip()
            failure = str(response.get("error") or "") or None
        else:
            answer_text = str(response or "").strip()

        if not answer_text:
            return finish_with(
                _tool_call_error(
                    runtime,
                    step=step,
                    call=call,
                    message=failure or "No clarification answer was provided.",
                    executed=True,
                    latency_ms=latency_ms,
                )
            )

        runtime.clarifications.append(
            {"question": payload.question, "options": payload.options, "answer": answer_text}
        )
        result_obj = {"ok": True, "answer": answer_text}
        content, recorded, _ = _render_result(result_obj, config.max_tool_output_chars)
        runtime.tracer.emit(
            "tool_call",
            step=step,
            tool="ask_clarification",
            args=call.get("args", {}),
            call_id=call.get("id", ""),
            ok=True,
            executed=True,
            latency_ms=latency_ms,
            result=recorded,
            error=None,
        )
        return finish_with(
            ToolMessage(
                content=content,
                tool_call_id=call.get("id", ""),
                name="ask_clarification",
                status="success",
            )
        )

    def check_node(state: AgentState) -> dict[str, Any]:
        finish_payload = state.get("finish")
        if not finish_payload:
            return {"next_node": "finalize"}
        step = int(state.get("step_count", 0))
        repair_count = int(state.get("repair_count", 0))
        charts = _charts_for(runtime, finish_payload)
        evaluation = evaluate_checks(
            question=runtime.question,
            dataset=runtime.dataset,
            answer=finish_payload["answer"],
            assumptions=list(finish_payload.get("assumptions", [])),
            charts=charts,
            evidence=runtime.evidence,
            run_dir=runtime.run_dir,
        )
        verdict = evaluation["verdict"]
        checks = evaluation["checks"]
        runtime.tracer.emit(
            "checks",
            step=step,
            verdict=verdict,
            checks=checks,
            failed=evaluation["failed"],
            warnings=evaluation["warnings"],
            repair_count=repair_count,
        )
        can_repair = (
            bool(evaluation["failed"])
            and config.enable_repair
            and repair_count < config.max_repair_attempts
            and step < config.max_steps
        )
        return {
            "checks": checks,
            "verdict": verdict,
            "next_node": "repair" if can_repair else "finalize",
        }

    def repair_node(state: AgentState) -> dict[str, Any]:
        step = int(state.get("step_count", 0))
        repair_count = int(state.get("repair_count", 0)) + 1
        checks = list(state.get("checks", []))
        failed = [check for check in checks if check.get("status") == "fail"]
        lines = [f"- {check['name']}: {check['detail']}" for check in failed]
        message_text = (
            "Deterministic checks failed for your last finish submission:\n"
            + "\n".join(lines)
            + "\nDo not repeat the same unsupported answer. Fix the issue using tools "
            "if needed: every number in the answer must appear in a tool result, and "
            "statistical claims need a run_python result. Then call finish again as "
            "the only tool call in your turn. If the data cannot support the claim, "
            "say so in finish. "
            f"This is repair attempt {repair_count} of {config.max_repair_attempts}."
        )
        runtime.tracer.emit(
            "repair",
            step=step,
            repair_count=repair_count,
            failed_checks=[check["name"] for check in failed],
            details=[check["detail"] for check in failed],
            message=message_text,
        )
        return {
            "messages": [HumanMessage(content=message_text)],
            "finish": None,
            "repair_count": repair_count,
            "status": "running",
            "next_node": "agent",
        }

    def finalize_node(state: AgentState) -> dict[str, Any]:
        finish_payload = state.get("finish")
        steps = int(state.get("step_count", 0) or 0)
        repair_count = int(state.get("repair_count", 0) or 0)
        runtime.steps = steps
        chart_ids: list[str] = []
        charts: list[dict[str, Any]] = []
        assumptions: list[str] = []
        checks = list(state.get("checks", [])) if config.enable_checks else []
        verdict = (
            state.get("verdict") or "not_evaluated"
            if config.enable_checks
            else "unchecked"
        )

        if finish_payload:
            status: RunStatus = "finished"
            answer: str | None = finish_payload["answer"]
            assumptions = list(finish_payload.get("assumptions", []))
            chart_ids = list(finish_payload.get("chart_ids", []))
            charts = _charts_for(runtime, finish_payload)
            error = None
        else:
            answer = None
            raw_error = state.get("error")
            if state.get("status") == "error":
                status = "error"
                error = raw_error or "The run failed before producing an answer."
            else:
                status = "incomplete"
                error = raw_error or (
                    f"Stopped after {steps} model step(s) without a final answer "
                    f"(limit: {config.max_steps})."
                )

        report: dict[str, Any] = {
            "run_id": runtime.run_id,
            "created_at": utc_now(),
            "question": runtime.question,
            "status": status,
            "verdict": verdict,
            "answer": answer,
            "assumptions": assumptions,
            "chart_ids": chart_ids,
            "charts": charts,
            "checks": checks,
            "repair_count": repair_count,
            "clarifications": list(runtime.clarifications),
            "error": error,
            "steps": steps,
            "max_steps": config.max_steps,
            "model": runtime.model_name,
            "features": {
                "checks": config.enable_checks,
                "repair": config.enable_repair,
                "clarification": config.enable_clarification,
            },
        }
        report_path = runtime.report_path
        report_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        runtime.tracer.emit(
            "run_end",
            run_id=runtime.run_id,
            status=status,
            verdict=verdict,
            steps=steps,
            repair_count=repair_count,
            error=error,
            answer=answer,
            chart_ids=chart_ids,
            failed_checks=[c["name"] for c in checks if c.get("status") == "fail"],
        )
        return {
            "status": status,
            "report": report,
            "finish": finish_payload,
            "checks": checks,
            "verdict": verdict,
            "error": error,
            "next_node": "end",
        }

    def route_after_agent(state: AgentState) -> str:
        return state.get("next_node", "finalize")

    def route_after_tools(state: AgentState) -> str:
        return state.get("next_node", "finalize")

    def route_after_clarify(state: AgentState) -> str:
        return state.get("next_node", "finalize")

    def route_after_check(state: AgentState) -> str:
        return state.get("next_node", "finalize")

    workflow = StateGraph(AgentState)
    workflow.add_node("agent", agent_node)
    workflow.add_node("tools", tools_node)
    workflow.add_node("clarify", clarify_node)
    workflow.add_node("check", check_node)
    workflow.add_node("repair", repair_node)
    workflow.add_node("finalize", finalize_node)
    workflow.add_edge(START, "agent")
    workflow.add_conditional_edges(
        "agent",
        route_after_agent,
        {
            "agent": "agent",
            "tools": "tools",
            "clarify": "clarify",
            "finalize": "finalize",
        },
    )
    workflow.add_conditional_edges(
        "tools",
        route_after_tools,
        {"agent": "agent", "check": "check", "finalize": "finalize"},
    )
    workflow.add_conditional_edges(
        "clarify",
        route_after_clarify,
        {"agent": "agent", "finalize": "finalize"},
    )
    workflow.add_conditional_edges(
        "check",
        route_after_check,
        {"repair": "repair", "finalize": "finalize"},
    )
    workflow.add_edge("repair", "agent")
    workflow.add_edge("finalize", END)
    return workflow.compile(checkpointer=InMemorySaver())


def _fallback_report(runtime: _Runtime, error: str) -> dict[str, Any]:
    verdict = "not_evaluated" if runtime.config.enable_checks else "unchecked"
    return {
        "run_id": runtime.run_id,
        "created_at": utc_now(),
        "question": runtime.question,
        "status": "error",
        "verdict": verdict,
        "answer": None,
        "assumptions": [],
        "chart_ids": [],
        "charts": [],
        "checks": [],
        "repair_count": 0,
        "clarifications": list(runtime.clarifications),
        "error": error,
        "steps": runtime.steps,
        "max_steps": runtime.config.max_steps,
        "model": runtime.model_name,
        "features": {
            "checks": runtime.config.enable_checks,
            "repair": runtime.config.enable_repair,
            "clarification": runtime.config.enable_clarification,
        },
    }


def run_analysis(
    question: str,
    dataset: Dataset,
    model: Any,
    config: HarnessConfig | None = None,
    *,
    model_name: str | None = None,
    clarifier: Clarifier | None = None,
) -> RunResult:
    """Run the agent loop on one question and return the report and artifact paths.

    When clarification is enabled and the model calls ``ask_clarification``, the
    graph pauses via LangGraph ``interrupt()`` and ``clarifier`` is called with
    the request (``{"question": ..., "options": [...]}``). Its return value is
    sent back into the graph. Without a clarifier the tool returns an error and
    the model is told to proceed with an explicit assumption.
    """

    if not question or not question.strip():
        raise ValueError("question must not be empty")
    config = config or HarnessConfig()
    resolved_model_name = model_name or getattr(model, "model_name", None) or "unknown"

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_id = f"{timestamp}-{uuid.uuid4().hex[:6]}"
    runs_dir = Path(config.runs_dir).expanduser().resolve()
    run_dir = runs_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    trace_path = run_dir / "trace.jsonl"
    report_path = run_dir / "report.json"

    tracer = Tracer(trace_path)
    ctx = ToolContext(dataset=dataset, config=config, run_dir=run_dir)
    tools = build_tools(ctx, include_clarification=config.enable_clarification)
    runtime = _Runtime(
        run_id=run_id,
        question=question,
        model_name=resolved_model_name,
        model=model,
        config=config,
        dataset=dataset,
        ctx=ctx,
        tools=tools,
        tracer=tracer,
        run_dir=run_dir,
        report_path=report_path,
        clarifier=clarifier,
    )

    tracer.emit(
        "run_start",
        run_id=run_id,
        question=question,
        model=resolved_model_name,
        tables=dataset.names,
        max_steps=config.max_steps,
        features={
            "checks": config.enable_checks,
            "repair": config.enable_repair,
            "clarification": config.enable_clarification,
        },
    )

    initial_state: AgentState = {
        "messages": [
            SystemMessage(content=build_system_prompt(dataset)),
            HumanMessage(content=question),
        ],
        "step_count": 0,
        "repair_count": 0,
        "finish": None,
        "status": "running",
        "error": None,
        "next_node": "agent",
        "report": None,
        "checks": [],
        "verdict": None,
    }

    report: dict[str, Any] | None = None
    try:
        runtime.bound_model = model.bind_tools(list(tools.values()))
        workflow = _build_workflow(runtime)
        graph_config = {
            "configurable": {"thread_id": run_id},
            "recursion_limit": max(30, config.max_steps * 3 + 20),
        }
        next_input: Any = initial_state
        while True:
            final_state = workflow.invoke(next_input, config=graph_config)
            interrupts = (
                final_state.get("__interrupt__")
                if isinstance(final_state, dict)
                else None
            )
            if not interrupts:
                break
            first = interrupts[0]
            payload = getattr(first, "value", first)
            if not isinstance(payload, dict):
                payload = {"question": str(payload), "options": []}
            request = {
                "question": str(payload.get("question") or ""),
                "options": [str(item) for item in payload.get("options", [])],
            }
            runtime.tracer.emit(
                "clarification_request",
                step=runtime.steps,
                question=request["question"],
                options=request["options"],
            )
            if runtime.clarifier is None:
                resume_value: dict[str, Any] = {
                    "answer": "",
                    "error": "Clarification is not available in this run.",
                }
            else:
                try:
                    answer_value = runtime.clarifier(dict(request))
                except Exception as exc:
                    resume_value = {
                        "answer": "",
                        "error": f"Could not collect a clarification answer: {_error_text(exc)}",
                    }
                else:
                    resume_value = {
                        "answer": "" if answer_value is None else str(answer_value)
                    }
            next_input = Command(resume=resume_value)

        candidate = final_state.get("report")
        if not isinstance(candidate, dict):
            raise DataHarnessError("The agent graph ended without producing a report.")
        report = candidate
    except Exception as exc:  # configuration, provider binding, or graph failure
        error = _error_text(exc)
        report = _fallback_report(runtime, error)
        try:
            report_path.write_text(
                json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )
        except OSError:
            pass
        tracer.emit(
            "run_end",
            run_id=run_id,
            status="error",
            verdict=report["verdict"],
            steps=runtime.steps,
            repair_count=int(report.get("repair_count", 0)),
            error=error,
            answer=None,
            chart_ids=[],
            failed_checks=[],
        )

    return RunResult(
        run_id=run_id,
        status=report["status"],
        answer=report.get("answer"),
        error=report.get("error"),
        steps=int(report.get("steps", 0)),
        assumptions=list(report.get("assumptions", [])),
        charts=list(report.get("charts", [])),
        run_dir=run_dir,
        trace_path=trace_path,
        report_path=report_path,
        report=report,
        verdict=str(report.get("verdict", "unchecked")),
        checks=list(report.get("checks", [])),
        repair_count=int(report.get("repair_count", 0)),
        clarifications=list(report.get("clarifications", [])),
    )
