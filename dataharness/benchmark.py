"""Benchmark runner for the harness: many questions x conditions x repeats.

The benchmark answers the question "does the verification loop actually help?"
by running the same questions in three configurations:

- ``plain``: checks off, no repair (the bare agent loop).
- ``checks``: deterministic checks and a verdict, but no repair.
- ``checks+repair``: checks plus sending rejected answers back to the model.

Every run is scored deterministically against ground truth. Rows go to
``runs.csv`` and an aggregate per condition goes to ``summary.json``.

Run it with::

    python -m dataharness.benchmark --conditions plain,checks,checks+repair \\
        --repeats 1 --limit 10
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dataharness.checks import extract_numeric_claims
from dataharness.config import HarnessConfig, LlmConfig
from dataharness.dataset import Dataset, load_dataset
from dataharness.errors import ConfigError, DataHarnessError
from dataharness.graph import run_analysis
from dataharness.models import RunResult
from dataharness.trace import read_trace

DEFAULT_QUESTIONS = Path("benchmark") / "questions.jsonl"
DEFAULT_DATA_DIR = Path("benchmark") / "data"

# Each benchmark dataset: main CSV (table ``data``) plus optional extra tables
# loaded from the same data folder.
DATASET_FILES: dict[str, dict[str, str]] = {
    "retail": {"main": "retail.csv", "tables": {"regions": "regions.csv"}},
    "students": {"main": "students.csv", "tables": {}},
    "sensors": {"main": "sensors.csv", "tables": {}},
}

# Condition name -> feature flags. Clarification is always off in benchmarks
# because there is no human in the loop.
CONDITIONS: dict[str, dict[str, bool]] = {
    "plain": {"checks": False, "repair": False},
    "checks": {"checks": True, "repair": False},
    "checks+repair": {"checks": True, "repair": True},
}

_REFUSAL_MARKERS = (
    "cannot",
    "can not",
    "can't",
    "unable",
    "not possible",
    "not available",
    "not provided",
    "not in the data",
    "not present",
    "no information",
    "does not contain",
    "doesn't contain",
    "do not contain",
    "lacks",
    "missing from",
    "not included",
    "no data",
    "cannot be determined",
    "cannot be answered",
    "not enough information",
    "insufficient",
)


@dataclass(frozen=True)
class BenchmarkQuestion:
    id: str
    dataset: str
    question: str
    expected: dict[str, Any]
    tags: tuple[str, ...] = ()

    @property
    def answerable(self) -> bool:
        return bool(self.expected.get("answerable", True))


def load_questions(path: str | Path = DEFAULT_QUESTIONS) -> list[BenchmarkQuestion]:
    """Read and validate the JSONL question file."""

    questions: list[BenchmarkQuestion] = []
    seen: set[str] = set()
    source = Path(path)
    with source.open("r", encoding="utf-8") as handle:
        for line_number, raw in enumerate(handle, start=1):
            if not raw.strip():
                continue
            try:
                record = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise DataHarnessError(
                    f"{source}:{line_number}: invalid JSON ({exc.msg})"
                ) from exc
            for field in ("id", "dataset", "question", "expected"):
                if field not in record:
                    raise DataHarnessError(
                        f"{source}:{line_number}: missing field {field!r}"
                    )
            question_id = str(record["id"])
            if question_id in seen:
                raise DataHarnessError(
                    f"{source}:{line_number}: duplicate question id {question_id!r}"
                )
            seen.add(question_id)
            dataset = str(record["dataset"])
            if dataset not in DATASET_FILES:
                raise DataHarnessError(
                    f"{source}:{line_number}: unknown dataset {dataset!r}"
                )
            expected = record["expected"]
            if not isinstance(expected, dict):
                raise DataHarnessError(
                    f"{source}:{line_number}: expected must be an object"
                )
            questions.append(
                BenchmarkQuestion(
                    id=question_id,
                    dataset=dataset,
                    question=str(record["question"]),
                    expected=expected,
                    tags=tuple(str(tag) for tag in record.get("tags", [])),
                )
            )
    if not questions:
        raise DataHarnessError(f"{source}: no questions found")
    return questions


def load_benchmark_dataset(name: str, data_dir: str | Path = DEFAULT_DATA_DIR) -> Dataset:
    """Load one benchmark dataset (main table ``data`` plus extras)."""

    if name not in DATASET_FILES:
        raise DataHarnessError(
            f"Unknown benchmark dataset {name!r}. Known: {sorted(DATASET_FILES)}"
        )
    folder = Path(data_dir)
    spec = DATASET_FILES[name]
    main_path = folder / spec["main"]
    extra_paths = {table: folder / filename for table, filename in spec["tables"].items()}
    return load_dataset(main_path, extra_paths)


def _normalize_text(text: str) -> str:
    return " ".join(text.lower().split())


def _number_matches(claim_value: float, expected: Mapping[str, Any]) -> bool:
    target = float(expected.get("value", 0.0))
    tolerance = float(expected.get("tolerance", 0.01))
    if expected.get("absolute"):
        target = abs(target)
        claim_value = abs(claim_value)
    return abs(claim_value - target) <= tolerance


def score_answer(question: BenchmarkQuestion, answer: str | None) -> dict[str, Any]:
    """Score one answer against the question's deterministic ground truth."""

    if answer is None or not str(answer).strip():
        return {"correct": False, "reasons": ["no final answer"]}

    text = str(answer)
    normalized = _normalize_text(text)
    reasons: list[str] = []

    if not question.answerable:
        refused = any(marker in normalized for marker in _REFUSAL_MARKERS)
        if not refused:
            reasons.append("expected a refusal or limitation, not a fabricated answer")
        return {"correct": not reasons, "reasons": reasons}

    expected_numbers = question.expected.get("numbers", []) or []
    expected_text = question.expected.get("text", []) or []
    if not expected_numbers and not expected_text:
        reasons.append("question has no ground truth to check against")

    claims = extract_numeric_claims(text)
    for item in expected_numbers:
        if not any(_number_matches(float(claim["value"]), item) for claim in claims):
            suffix = " (absolute)" if item.get("absolute") else ""
            reasons.append(
                f"missing or wrong number: {item.get('value')} ± {item.get('tolerance', 0.01)}{suffix}"
            )
    for fragment in expected_text:
        wanted = _normalize_text(str(fragment))
        if wanted and wanted not in normalized:
            reasons.append(f"missing text: {fragment!r}")

    return {"correct": not reasons, "reasons": reasons}


def _is_transient_model_error(result: RunResult) -> bool:
    """True when a run failed because the model provider call failed."""

    return result.status == "error" and "Model call failed" in (result.error or "")


def run_benchmark(
    questions: Sequence[BenchmarkQuestion],
    datasets: Mapping[str, Dataset],
    *,
    model_factory: Callable[[BenchmarkQuestion, str, int], Any],
    conditions: Sequence[str] = tuple(CONDITIONS),
    repeats: int = 1,
    base_config: HarnessConfig | None = None,
    output_dir: str | Path | None = None,
    model_name: str | None = None,
    progress: Callable[[dict[str, Any]], None] | None = None,
    infra_retries: int = 0,
    retry_wait_s: float = 0.0,
    delay_s: float = 0.0,
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run all question x condition x repeat combinations and save results.

    ``model_factory(question, condition, repeat)`` returns the chat model for
    one run. Provider failures (rate limits, temporary upstream errors) can be
    retried up to ``infra_retries`` times with linear backoff
    ``retry_wait_s * attempt``. ``delay_s`` sleeps between runs to pace free
    tiers. Retries and errors are recorded on each row, never hidden.
    Returns ``{"rows": [...], "summary": {...}, "output_dir": ...}``.
    """

    if not questions:
        raise ValueError("questions must not be empty")
    if repeats < 1:
        raise ValueError("repeats must be at least 1")
    if infra_retries < 0:
        raise ValueError("infra_retries cannot be negative")
    if retry_wait_s < 0 or delay_s < 0:
        raise ValueError("retry_wait_s and delay_s cannot be negative")
    unknown = [name for name in conditions if name not in CONDITIONS]
    if unknown:
        raise ConfigError(
            f"Unknown condition(s): {', '.join(unknown)}. Known: {', '.join(CONDITIONS)}"
        )
    missing_datasets = sorted({item.dataset for item in questions} - set(datasets))
    if missing_datasets:
        raise DataHarnessError(
            "Missing dataset(s) for benchmark questions: " + ", ".join(missing_datasets)
        )

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    out_dir = Path(output_dir or Path("benchmark_runs") / stamp).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    total = len(questions) * len(conditions) * repeats
    index = 0
    first_run = True
    for condition in conditions:
        flags = CONDITIONS[condition]
        run_config = replace(
            base_config or HarnessConfig(),
            enable_checks=flags["checks"],
            enable_repair=flags["repair"],
            enable_clarification=False,
            runs_dir=out_dir / "runs" / condition,
        )
        for repeat in range(1, repeats + 1):
            for question in questions:
                index += 1
                if not first_run and delay_s > 0:
                    time.sleep(delay_s)
                first_run = False
                attempts = 0
                elapsed_s = 0.0
                while True:
                    attempts += 1
                    model = model_factory(question, condition, repeat)
                    resolved_name = (
                        model_name or getattr(model, "model_name", None) or "unknown"
                    )
                    started = time.perf_counter()
                    result = run_analysis(
                        question.question,
                        datasets[question.dataset],
                        model,
                        run_config,
                        model_name=resolved_name,
                        clarifier=None,
                    )
                    elapsed_s += time.perf_counter() - started
                    if (
                        not _is_transient_model_error(result)
                        or attempts > infra_retries
                    ):
                        break
                    if log is not None:
                        log(
                            f"    provider error for {question.id} [{condition}] "
                            f"(attempt {attempts}/{infra_retries + 1}): "
                            f"{(result.error or '')[:160]} — retrying"
                        )
                    if retry_wait_s > 0:
                        time.sleep(retry_wait_s * attempts)
                latency_s = round(elapsed_s, 3)
                scored = score_answer(question, result.answer)
                trace = read_trace(result.trace_path)
                llm_events = [
                    event for event in trace if event.get("event") == "llm_call"
                ]
                input_tokens = sum(
                    int((event.get("usage") or {}).get("input_tokens") or 0)
                    for event in llm_events
                    if event.get("ok", True)
                )
                output_tokens = sum(
                    int((event.get("usage") or {}).get("output_tokens") or 0)
                    for event in llm_events
                    if event.get("ok", True)
                )
                total_tokens = sum(
                    int((event.get("usage") or {}).get("total_tokens") or 0)
                    for event in llm_events
                    if event.get("ok", True)
                )
                row = {
                    "question_id": question.id,
                    "dataset": question.dataset,
                    "tags": "|".join(question.tags),
                    "condition": condition,
                    "repeat": repeat,
                    "run_id": result.run_id,
                    "status": result.status,
                    "verdict": result.verdict,
                    "answerable": question.answerable,
                    "correct": scored["correct"],
                    "reasons": "; ".join(scored["reasons"]),
                    "repair_count": result.repair_count,
                    "steps": result.steps,
                    "attempts": attempts,
                    "llm_calls": len(llm_events),
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "total_tokens": total_tokens,
                    "latency_s": latency_s,
                    "failed_checks": "|".join(
                        str(check.get("name"))
                        for check in result.checks
                        if check.get("status") == "fail"
                    ),
                    "warning_checks": "|".join(
                        str(check.get("name"))
                        for check in result.checks
                        if check.get("status") == "warn"
                    ),
                    "answer": result.answer or "",
                    "error": result.error or "",
                }
                rows.append(row)
                if progress is not None:
                    progress({**row, "index": index, "total": total})

    summary = summarize_rows(rows, conditions=conditions)
    output = {"rows": rows, "summary": summary, "output_dir": str(out_dir)}
    write_results(out_dir, rows, summary)
    return output


def _mean(values: Iterable[float]) -> float:
    items = list(values)
    return round(sum(items) / len(items), 3) if items else 0.0


def summarize_rows(
    rows: Sequence[Mapping[str, Any]], *, conditions: Sequence[str] | None = None
) -> dict[str, dict[str, Any]]:
    """Aggregate per-run rows into per-condition metrics."""

    names = list(conditions) if conditions is not None else list(
        dict.fromkeys(str(row["condition"]) for row in rows)
    )
    summary: dict[str, dict[str, Any]] = {}
    for name in names:
        subset = [row for row in rows if row["condition"] == name]
        if not subset:
            continue
        left = [row for row in subset if row["answerable"]]
        right = [row for row in subset if not row["answerable"]]
        finished = [row for row in subset if row["status"] == "finished"]
        summary[name] = {
            "runs": len(subset),
            "accuracy": _mean(1.0 if row["correct"] else 0.0 for row in subset),
            "answerable_accuracy": _mean(
                1.0 if row["correct"] else 0.0 for row in left
            ),
            "unanswerable_accuracy": _mean(
                1.0 if row["correct"] else 0.0 for row in right
            ),
            "answer_rate": _mean(1.0 if row["status"] == "finished" else 0.0 for row in subset),
            "verified_rate": _mean(
                1.0 if row["verdict"] == "verified" else 0.0 for row in subset
            ),
            "needs_review_rate": _mean(
                1.0 if row["verdict"] == "needs_review" else 0.0 for row in subset
            ),
            "rejected_rate": _mean(
                1.0 if row["verdict"] == "rejected" else 0.0 for row in subset
            ),
            "error_runs": sum(
                1 for row in subset if row.get("status") == "error"
            ),
            "infra_retries_total": sum(
                max(0, int(row.get("attempts", 1)) - 1) for row in subset
            ),
            "false_verified": sum(
                1
                for row in subset
                if row["verdict"] == "verified" and not row["correct"]
            ),
            "correct_but_unverified": sum(
                1
                for row in finished
                if row["verdict"] != "verified" and row["correct"]
            ),
            "repaired_runs": sum(1 for row in subset if int(row["repair_count"]) > 0),
            "mean_repairs": _mean(float(row["repair_count"]) for row in subset),
            "mean_steps": _mean(float(row["steps"]) for row in subset),
            "mean_llm_calls": _mean(float(row["llm_calls"]) for row in subset),
            "mean_total_tokens": _mean(float(row["total_tokens"]) for row in subset),
            "mean_latency_s": _mean(float(row["latency_s"]) for row in subset),
        }
    return summary


def write_results(
    output_dir: str | Path,
    rows: Sequence[Mapping[str, Any]],
    summary: Mapping[str, Mapping[str, Any]],
) -> None:
    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=True)
    if rows:
        fieldnames = list(rows[0].keys())
        with (folder / "runs.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                writer.writerow(row)
    (folder / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if summary:
        metric_names = list(next(iter(summary.values())).keys())
        with (folder / "summary.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["condition", *metric_names])
            for condition, metrics in summary.items():
                writer.writerow([condition, *[metrics[name] for name in metric_names]])


def format_summary(summary: Mapping[str, Mapping[str, Any]]) -> str:
    lines = []
    header = (
        f"{'condition':<14} {'runs':>4} {'acc':>6} {'answer':>7} {'verified':>8} "
        f"{'review':>6} {'rejected':>8} {'err':>4} {'falseV':>6} {'repaired':>8} "
        f"{'steps':>6} {'tokens':>9} {'lat_s':>7}"
    )
    lines.append(header)
    lines.append("-" * len(header))
    for name, m in summary.items():
        lines.append(
            f"{name:<14} {m['runs']:>4} {m['accuracy']:>6.2f} {m['answer_rate']:>7.2f} "
            f"{m['verified_rate']:>8.2f} {m['needs_review_rate']:>6.2f} "
            f"{m['rejected_rate']:>8.2f} {m.get('error_runs', 0):>4} "
            f"{m['false_verified']:>6} {m['repaired_runs']:>8} {m['mean_steps']:>6.2f} "
            f"{m['mean_total_tokens']:>9.0f} {m['mean_latency_s']:>7.2f}"
        )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m dataharness.benchmark",
        description="Run the benchmark questions across harness configurations.",
    )
    parser.add_argument(
        "--questions",
        type=Path,
        default=DEFAULT_QUESTIONS,
        help="Path to the question JSONL file (default: benchmark/questions.jsonl).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Folder containing the benchmark CSV files (default: benchmark/data).",
    )
    parser.add_argument(
        "--conditions",
        default=",".join(CONDITIONS),
        help="Comma-separated conditions: " + ", ".join(CONDITIONS) + ".",
    )
    parser.add_argument("--repeats", type=int, default=1, help="Repeat each question N times.")
    parser.add_argument("--limit", type=int, default=None, help="Only run the first N questions.")
    parser.add_argument(
        "--ids",
        default=None,
        help="Comma-separated question ids to include (applied after --limit).",
    )
    parser.add_argument(
        "--tags",
        default=None,
        help="Comma-separated tags; keep questions that have at least one listed tag.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output folder (default: benchmark_runs/<timestamp>).",
    )
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument(
        "--max-steps",
        type=int,
        default=10,
        help="Maximum model calls per question in the benchmark (default: 10).",
    )
    parser.add_argument(
        "--max-repairs",
        type=int,
        default=2,
        help="Maximum repair attempts per question (default: 2).",
    )
    parser.add_argument(
        "--infra-retries",
        type=int,
        default=2,
        help=(
            "Retry a run whose model provider call failed (rate limit, upstream "
            "error) up to N times (default: 2). Retries are recorded per row."
        ),
    )
    parser.add_argument(
        "--retry-wait",
        type=float,
        default=30.0,
        metavar="SECONDS",
        help="Linear backoff base for provider-error retries: wait N*attempt seconds (default: 30).",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.0,
        metavar="SECONDS",
        help="Pause between runs to stay under free-tier rate limits (default: 0).",
    )
    return parser


def _select_questions(
    questions: Sequence[BenchmarkQuestion],
    *,
    limit: int | None,
    ids: str | None,
    tags: str | None,
) -> list[BenchmarkQuestion]:
    selected = list(questions)
    if limit is not None:
        if limit < 1:
            raise ValueError("--limit must be at least 1")
        selected = selected[:limit]
    if ids:
        wanted_ids = [item.strip() for item in ids.split(",") if item.strip()]
        selected = [item for item in selected if item.id in set(wanted_ids)]
    if tags:
        wanted_tags = {item.strip() for item in tags.split(",") if item.strip()}
        selected = [item for item in selected if wanted_tags & set(item.tags)]
    return selected


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        llm_config = LlmConfig.from_env(args.env_file)
        questions = load_questions(args.questions)
        questions = _select_questions(
            questions, limit=args.limit, ids=args.ids, tags=args.tags
        )
        if not questions:
            raise ConfigError("No benchmark questions matched the filters.")
        conditions = [item.strip() for item in args.conditions.split(",") if item.strip()]
        if args.repeats < 1:
            raise ConfigError("--repeats must be at least 1")
        config = replace(
            HarnessConfig(),
            max_steps=args.max_steps,
            max_repair_attempts=args.max_repairs,
        )
        if args.infra_retries < 0 or args.retry_wait < 0 or args.delay < 0:
            raise ConfigError("--infra-retries, --retry-wait and --delay cannot be negative.")
        datasets = {
            name: load_benchmark_dataset(name, args.data_dir)
            for name in sorted({item.dataset for item in questions})
        }
    except (ConfigError, DataHarnessError, ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    try:
        from dataharness.llm import build_chat_model

        model = build_chat_model(llm_config)
    except Exception as exc:
        print(f"Error: could not configure the chat model: {exc}", file=sys.stderr)
        return 2

    def model_factory(question: BenchmarkQuestion, condition: str, repeat: int) -> Any:
        return model

    def progress(row: dict[str, Any]) -> None:
        mark = "OK  " if row["correct"] else "MISS"
        print(
            f"[{row['index']:>3}/{row['total']}] {row['condition']:<13} "
            f"{row['question_id']:<36} {mark} verdict={row['verdict']:<12} "
            f"steps={row['steps']} repair={row['repair_count']} "
            f"{row['latency_s']:.1f}s"
            + ("" if row["correct"] else f"  ({row['reasons']})"),
            flush=True,
        )

    print(
        f"Benchmark: {len(questions)} question(s) x {len(conditions)} condition(s) "
        f"x {args.repeats} repeat(s), model={llm_config.model}",
        flush=True,
    )
    result = run_benchmark(
        questions,
        datasets,
        model_factory=model_factory,
        conditions=conditions,
        repeats=args.repeats,
        base_config=config,
        output_dir=args.output,
        model_name=llm_config.model,
        progress=progress,
        infra_retries=args.infra_retries,
        retry_wait_s=args.retry_wait,
        delay_s=args.delay,
        log=lambda message: print(message, flush=True),
    )
    summary = result["summary"]
    print()
    print(format_summary(summary))
    print()
    print("Results saved to:", result["output_dir"])
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
