"""Command-line interface: python -m dataharness run <csv> "<question>"."""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

from dataharness.config import HarnessConfig, LlmConfig
from dataharness.dataset import load_dataset
from dataharness.errors import ConfigError, DataLoadError
from dataharness.graph import run_analysis
from dataharness.llm import build_chat_model
from dataharness.models import RunResult


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dataharness",
        description="Ask a question about CSV data with a traced data-analysis agent.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="Analyse a CSV and answer one question.")
    run_parser.add_argument("csv", type=Path, help="Path to the main CSV file (table name: data).")
    run_parser.add_argument(
        "question",
        nargs="+",
        help="Question about the data. Quote it in PowerShell so it stays one argument.",
    )
    run_parser.add_argument(
        "--table",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="Optional extra CSV loaded as a named table, for joins. Repeat for more tables.",
    )
    run_parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Maximum number of model calls for this run (default: 8).",
    )
    run_parser.add_argument(
        "--python-timeout",
        type=float,
        default=None,
        metavar="SECONDS",
        help="Timeout for each run_python call (default: 20).",
    )
    run_parser.add_argument(
        "--sql-timeout",
        type=float,
        default=None,
        metavar="SECONDS",
        help="Timeout for each run_sql call (default: 10).",
    )
    run_parser.add_argument(
        "--runs-dir",
        type=Path,
        default=None,
        help="Directory for run artifacts (default: runs).",
    )
    run_parser.add_argument(
        "--env-file",
        type=Path,
        default=Path(".env"),
        help="Path to the .env file with OPENROUTER_API_KEY and OPENROUTER_MODEL.",
    )
    run_parser.add_argument(
        "--no-checks",
        action="store_true",
        help="Skip deterministic checks and the verdict (also disables repair).",
    )
    run_parser.add_argument(
        "--no-repair",
        action="store_true",
        help="Run checks but do not send a rejected answer back to the model.",
    )
    run_parser.add_argument(
        "--no-clarify",
        action="store_true",
        help="Do not let the model ask the user clarifying questions.",
    )
    return parser


def _parse_extra_tables(items: list[str]) -> dict[str, Path]:
    extras: dict[str, Path] = {}
    for item in items:
        if "=" not in item:
            raise ConfigError(f"Invalid --table value {item!r}. Use NAME=PATH.")
        name, raw_path = item.split("=", 1)
        name = name.strip()
        raw_path = raw_path.strip()
        if not name or not raw_path:
            raise ConfigError(f"Invalid --table value {item!r}. Use NAME=PATH.")
        if name in extras:
            raise ConfigError(f"Table name {name!r} was given more than once.")
        extras[name] = Path(raw_path)
    return extras


def _absolute_chart_path(result: RunResult, relative_path: str) -> Path:
    return (result.run_dir / relative_path).resolve()


def _interactive_clarifier(request: dict[str, object]) -> str:
    question = str(request.get("question") or "")
    options = [str(item) for item in request.get("options", [])]  # type: ignore[union-attr]
    print("\nClarification needed:", question)
    for index, option in enumerate(options, start=1):
        print(f"  {index}. {option}")
    try:
        return input("Your answer: ")
    except EOFError:
        return ""


def format_result(result: RunResult) -> str:
    lines = [
        f"Run: {result.run_id}",
        f"Status: {result.status}",
        f"Verdict: {result.verdict}",
        f"Model: {result.report.get('model', 'unknown')}",
        f"Steps: {result.steps}",
    ]
    if result.repair_count:
        lines.append(f"Repairs: {result.repair_count}")
    lines.extend(
        [
            f"Trace: {result.trace_path}",
            f"Report: {result.report_path}",
        ]
    )
    if result.checks:
        lines.extend(["", "Checks:"])
        for check in result.checks:
            lines.append(
                f"- [{str(check.get('status', '')).upper()}] "
                f"{check.get('name')}: {check.get('detail')}"
            )
    if result.clarifications:
        lines.extend(["", "Clarifications:"])
        for item in result.clarifications:
            lines.append(f"- Q: {item.get('question')}\n  A: {item.get('answer')}")
    if result.status == "finished":
        lines.extend(["", "Answer:", result.answer or ""])
        if result.assumptions:
            lines.extend(["", "Assumptions:"])
            lines.extend(f"- {item}" for item in result.assumptions)
        if result.charts:
            lines.extend(["", "Charts:"])
            for chart in result.charts:
                path = _absolute_chart_path(result, chart["path"])
                lines.append(f"- {chart['chart_id']}: {path} ({chart.get('title', '')})")
    else:
        lines.extend(["", "No final answer.", f"Reason: {result.error}"])
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command != "run":  # pragma: no cover - argparse enforces the choices
        parser.error("Unknown command.")

    try:
        llm_config = LlmConfig.from_env(args.env_file)
        overrides: dict[str, object] = {}
        if args.max_steps is not None:
            overrides["max_steps"] = args.max_steps
        if args.python_timeout is not None:
            overrides["python_timeout_s"] = args.python_timeout
        if args.sql_timeout is not None:
            overrides["sql_timeout_s"] = args.sql_timeout
        if args.runs_dir is not None:
            overrides["runs_dir"] = args.runs_dir
        enable_checks = not args.no_checks
        overrides["enable_checks"] = enable_checks
        overrides["enable_repair"] = enable_checks and not args.no_repair
        overrides["enable_clarification"] = not args.no_clarify
        config = replace(HarnessConfig(), **overrides)
        extras = _parse_extra_tables(args.table)
        dataset = load_dataset(args.csv, extras)
    except (ConfigError, DataLoadError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    try:
        model = build_chat_model(llm_config)
    except Exception as exc:
        print(f"Error: could not configure the chat model: {exc}", file=sys.stderr)
        return 2

    question = " ".join(args.question).strip()
    result = run_analysis(
        question,
        dataset,
        model,
        config,
        model_name=llm_config.model,
        clarifier=_interactive_clarifier if config.enable_clarification else None,
    )
    print(format_result(result))
    return 0 if result.status == "finished" and result.verdict != "rejected" else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
