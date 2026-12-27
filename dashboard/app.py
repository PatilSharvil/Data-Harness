"""DataHarness dashboard (Streamlit).

Run from the project root::

    streamlit run dashboard/app.py

The dashboard is a thin UI over the same ``dataharness`` package the CLI uses:
it loads a CSV into a Dataset, runs ``run_analysis`` and renders the saved
report and trace. Streamlit never enters the harness package itself.
"""

from __future__ import annotations

import hashlib
import re
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dashboard.helpers import (  # noqa: E402
    flatten_trace,
    list_benchmark_results,
    list_runs,
    load_report,
    trace_metrics,
)
from dataharness.config import HarnessConfig, LlmConfig  # noqa: E402
from dataharness.dataset import Dataset, load_dataset  # noqa: E402
from dataharness.errors import ConfigError, DataHarnessError  # noqa: E402
from dataharness.graph import run_analysis  # noqa: E402
from dataharness.llm import build_chat_model  # noqa: E402

RUNS_DIR = ROOT / "runs"
BENCHMARK_DIR = ROOT / "benchmark_runs"
UPLOADS_DIR = ROOT / "dashboard_uploads"
ENV_FILE = ROOT / ".env"

PRESETS: dict[str, dict[str, Any]] = {
    "Sales example (single CSV)": {
        "main": "examples/sales.csv",
        "tables": {},
        "samples": [
            "Which region has the highest total revenue, and how much is it?",
            "How many orders are there, and what is the total revenue?",
            "Show a bar chart of total revenue by product.",
        ],
    },
    "Retail orders + regions (two tables)": {
        "main": "benchmark/data/retail.csv",
        "tables": {"regions": "benchmark/data/regions.csv"},
        "samples": [
            "Which region has the highest total revenue, and how much is it?",
            "Which manager's region has the highest total revenue, and how much is it?",
            "Create a bar chart showing total revenue by region, and state which region has the highest total revenue and how much it is.",
        ],
    },
    "Students": {
        "main": "benchmark/data/students.csv",
        "tables": {},
        "samples": [
            "What is the average exam score across all students? Round to two decimal places.",
            "What is the Pearson correlation coefficient between study_hours and exam_score?",
            "Which program has the highest average exam score, and what is that average?",
        ],
    },
    "Sensors (missing values, duplicates)": {
        "main": "benchmark/data/sensors.csv",
        "tables": {},
        "samples": [
            "What is the mean temperature across all non-missing readings? Round to two decimal places.",
            "What is the mean temperature after removing duplicate rows? Round to two decimal places.",
            "How many missing cells are there in the sensors table in total?",
        ],
    },
}
UPLOAD_SOURCE = "Upload CSV"
SAMPLE_PLACEHOLDER = "— write my own —"

VERDICT_STYLES = {
    "verified": (
        "success",
        "Verified — every deterministic check passed.",
    ),
    "needs_review": (
        "warning",
        "Needs review — no check failed, but at least one warning was raised.",
    ),
    "rejected": (
        "error",
        "Rejected — at least one deterministic check failed.",
    ),
    "unchecked": (
        "info",
        "Unchecked — deterministic checks were disabled for this run.",
    ),
    "not_evaluated": (
        "info",
        "Not evaluated — the run stopped before a final answer.",
    ),
}

CHECK_STATUS_LABELS = {
    "pass": "PASS",
    "warn": "WARN",
    "fail": "FAIL",
}


def _apply_sample() -> None:
    choice = st.session_state.get("sample_choice")
    if choice and choice != SAMPLE_PLACEHOLDER:
        st.session_state["question_input"] = choice


def _save_upload(upload: Any) -> Path:
    raw = upload.getvalue()
    if not raw:
        raise DataHarnessError(f"Uploaded file {upload.name!r} is empty.")
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(upload.name).name) or "upload.csv"
    digest = hashlib.sha256(raw).hexdigest()[:12]
    path = UPLOADS_DIR / f"{digest}_{safe_name}"
    path.write_bytes(raw)
    return path


def _resolve_dataset(
    source: str,
    main_upload: Any,
    extra_upload: Any,
    extra_name: str,
) -> Dataset:
    if source in PRESETS:
        spec = PRESETS[source]
        return load_dataset(
            ROOT / spec["main"],
            {name: ROOT / path for name, path in spec["tables"].items()},
        )
    if main_upload is None:
        raise DataHarnessError("Choose a CSV file to upload before running.")
    main_path = _save_upload(main_upload)
    extras: dict[str, Path] = {}
    if extra_upload is not None:
        table = (extra_name or "").strip()
        if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", table):
            raise DataHarnessError(
                "Extra table name must start with a letter or underscore and contain "
                "only letters, digits or underscores."
            )
        if table == "data":
            raise DataHarnessError(
                "Extra table name cannot be 'data' (that is the main table)."
            )
        extras[table] = _save_upload(extra_upload)
    return load_dataset(main_path, extras)


def render_run(report: dict[str, Any], run_dir: Path) -> None:
    """Render one run: verdict, answer, checks, charts and trace."""

    run_dir = Path(run_dir)
    trace_path = run_dir / "trace.jsonl"
    verdict = str(report.get("verdict") or "unchecked")
    status = str(report.get("status") or "")
    level, message = VERDICT_STYLES.get(
        verdict, ("info", f"Verdict: {verdict}.")
    )
    banner = getattr(st, level)
    banner(f"**{verdict.upper()}** — {message}")

    metrics = trace_metrics(trace_path)
    columns = st.columns(6)
    columns[0].metric("Status", status)
    columns[1].metric("Verdict", verdict)
    columns[2].metric("Steps", int(report.get("steps") or 0))
    columns[3].metric("Repairs", int(report.get("repair_count") or 0))
    columns[4].metric("LLM calls", metrics["llm_calls"])
    columns[5].metric("Total tokens", metrics["total_tokens"])
    st.caption(
        f"Run `{report.get('run_id', run_dir.name)}` · model `{report.get('model', 'unknown')}`"
        f" · created {report.get('created_at', '')}"
    )

    st.markdown("#### Answer")
    answer = report.get("answer")
    if answer:
        st.markdown(str(answer))
    else:
        st.info("No final answer was produced.")
    if report.get("error"):
        st.error(f"Reason: {report.get('error')}")
    assumptions = report.get("assumptions") or []
    if assumptions:
        st.markdown("**Assumptions and limitations**")
        for item in assumptions:
            st.markdown(f"- {str(item).replace(chr(10), ' ')}")

    clarifications = report.get("clarifications") or []
    if clarifications:
        st.markdown("**Clarifications**")
        for item in clarifications:
            st.markdown(
                f"- **Q:** {item.get('question', '')}  \n"
                f"  **A:** {item.get('answer', '')}"
            )

    checks = report.get("checks") or []
    st.markdown("#### Checks")
    if checks:
        rows = [
            {
                "Status": CHECK_STATUS_LABELS.get(
                    str(check.get("status")), str(check.get("status")).upper()
                ),
                "Check": str(check.get("name", "")),
                "Detail": str(check.get("detail", "")),
            }
            for check in checks
        ]
        st.table(pd.DataFrame(rows))
    else:
        st.caption("No deterministic checks were recorded for this run.")

    charts = report.get("charts") or []
    if charts:
        st.markdown("#### Charts")
        for chart in charts:
            relative = str(chart.get("path", ""))
            chart_path = run_dir / relative
            caption = f"{chart.get('chart_id', 'chart')}: {chart.get('title', '')}"
            if chart_path.is_file():
                st.image(str(chart_path), caption=caption)
            else:
                st.warning(f"Chart file is missing: {relative}")

    with st.expander(f"Trace ({metrics['llm_calls']} LLM calls, {metrics['tool_calls']} tool calls)"):
        trace_rows = flatten_trace(trace_path)
        if trace_rows:
            st.table(pd.DataFrame(trace_rows))
            st.download_button(
                "Download trace.jsonl",
                data=trace_path.read_bytes(),
                file_name=f"{report.get('run_id', run_dir.name)}-trace.jsonl",
                mime="application/x-ndjson",
            )
        else:
            st.caption("No trace file found.")
        st.caption(f"Report: {run_dir / 'report.json'} · Trace: {trace_path}")


def render_run_tab() -> None:
    st.subheader("Ask a question about a CSV")
    source = st.selectbox("Data source", [*PRESETS, UPLOAD_SOURCE])

    main_upload = None
    extra_upload = None
    extra_name = "extra"
    if source in PRESETS:
        spec = PRESETS[source]
        tables = ["data (main)"] + [
            f"{name} ({path})" for name, path in spec["tables"].items()
        ]
        st.caption("Files: " + ", ".join(tables) + f" · {spec['main']}")
        samples = spec["samples"]
    else:
        main_upload = st.file_uploader("Main CSV file", type=["csv"], key="main_upload")
        with st.expander("Optional extra table (for joins)"):
            extra_upload = st.file_uploader(
                "Extra CSV file", type=["csv"], key="extra_upload"
            )
            extra_name = st.text_input(
                "Extra table name", value="extra", key="extra_name"
            )
        samples = [
            "How many rows are in the data?",
            "What is the total of the first numeric column?",
        ]

    st.selectbox(
        "Sample question",
        [SAMPLE_PLACEHOLDER, *samples],
        key="sample_choice",
        on_change=_apply_sample,
    )
    st.text_area(
        "Question",
        key="question_input",
        height=100,
        placeholder="e.g. Which region has the highest total revenue, and how much is it?",
    )

    with st.expander("Run settings", expanded=True):
        col_a, col_b, col_c = st.columns(3)
        checks_on = col_a.checkbox(
            "Run deterministic checks",
            value=True,
            key="enable_checks",
            help="Verify grounding, evidence, statistical support, charts, data quality and output limits.",
        )
        repair_on = col_b.checkbox(
            "Repair rejected answers",
            value=True,
            key="enable_repair",
            disabled=not checks_on,
            help="Send an answer that failed a check back to the model, up to the repair budget.",
        )
        clarify_on = col_c.checkbox(
            "Allow clarifying questions",
            value=False,
            key="enable_clarification",
            help="Let the model ask one short question. The dashboard cannot pause mid-run, so the reply below is used if it asks.",
        )
        clarification_reply = ""
        if clarify_on:
            clarification_reply = st.text_input(
                "Clarification reply (used only if the agent asks)",
                key="clarification_reply",
                placeholder="Leave empty to let the agent continue with an explicit assumption.",
            )
        advanced_a, advanced_b = st.columns(2)
        max_steps = advanced_a.number_input(
            "Max model steps", min_value=1, max_value=20, value=8, step=1
        )
        max_repairs = advanced_b.number_input(
            "Max repair attempts",
            min_value=0,
            max_value=5,
            value=2,
            step=1,
            disabled=not repair_on,
        )

    run_clicked = st.button("Run analysis", type="primary", key="run_button")
    if run_clicked:
        question = (st.session_state.get("question_input") or "").strip()
        if not question:
            st.error("Enter a question before running the analysis.")
        else:
            try:
                llm_config = LlmConfig.from_env(ENV_FILE)
                config = replace(
                    HarnessConfig(),
                    runs_dir=RUNS_DIR,
                    max_steps=int(max_steps),
                    max_repair_attempts=int(max_repairs) if repair_on else 0,
                    enable_checks=bool(checks_on),
                    enable_repair=bool(repair_on and checks_on),
                    enable_clarification=bool(clarify_on),
                )
                dataset = _resolve_dataset(
                    source, main_upload, extra_upload, extra_name
                )
                model = build_chat_model(llm_config)
                clarifier = None
                if clarify_on:
                    reply_text = (clarification_reply or "").strip()

                    def clarifier(request: dict[str, Any]) -> str:
                        return reply_text

                with st.spinner("Running analysis… this normally takes 10–60 seconds."):
                    result = run_analysis(
                        question,
                        dataset,
                        model,
                        config,
                        model_name=llm_config.model,
                        clarifier=clarifier,
                    )
                st.session_state["last_run_dir"] = str(result.run_dir)
                st.session_state["last_run_id"] = result.run_id
            except (ConfigError, DataHarnessError, ValueError, OSError) as exc:
                st.error(f"Could not start the run: {exc}")
            except Exception as exc:  # pragma: no cover - provider/graph failures
                st.error(f"Run failed: {type(exc).__name__}: {exc}")

    last_dir = st.session_state.get("last_run_dir")
    if last_dir:
        report = load_report(last_dir)
        if report is not None:
            st.divider()
            render_run(report, Path(last_dir))
        else:
            st.warning(f"Could not read the last run's report in {last_dir}.")


def render_history_tab() -> None:
    st.subheader("Run history")
    if st.button("Refresh history", key="refresh_history"):
        st.rerun()
    runs = list_runs(RUNS_DIR)
    if not runs:
        st.info(
            "No saved runs yet. Run an analysis from the first tab; every run is "
            f"saved under {RUNS_DIR}."
        )
        return

    counts = {name: 0 for name in ("verified", "needs_review", "rejected", "unchecked")}
    for run in runs:
        counts[run["verdict"]] = counts.get(run["verdict"], 0) + 1
    columns = st.columns(5)
    columns[0].metric("Runs", len(runs))
    columns[1].metric("Verified", counts["verified"])
    columns[2].metric("Needs review", counts["needs_review"])
    columns[3].metric("Rejected", counts["rejected"])
    columns[4].metric("Unchecked", counts["unchecked"])

    overview = pd.DataFrame(
        [
            {
                "Created (UTC)": run["created_at"][:19].replace("T", " "),
                "Run": run["run_id"],
                "Status": run["status"],
                "Verdict": run["verdict"],
                "Steps": run["steps"],
                "Repairs": run["repair_count"],
                "Question": run["question"],
            }
            for run in runs
        ]
    )
    st.dataframe(overview, hide_index=True, width="stretch")

    by_dir = {run["run_dir"]: run for run in runs}
    selected = st.selectbox(
        "Inspect run",
        list(by_dir),
        format_func=lambda path: (
            f"{by_dir[path]['created_at'][:19].replace('T', ' ')} · "
            f"{by_dir[path]['run_id']} · {by_dir[path]['verdict']} · "
            f"{by_dir[path]['question'][:70]}"
        ),
        key="history_run",
    )
    run = by_dir.get(selected)
    if run is not None:
        report = load_report(run["run_dir"])
        if report is not None:
            st.divider()
            render_run(report, Path(run["run_dir"]))


def render_benchmark_tab() -> None:
    st.subheader("Benchmark results")
    st.caption(
        "Saved benchmark runs from `python -m dataharness.benchmark` under "
        f"{BENCHMARK_DIR}."
    )
    results = list_benchmark_results(BENCHMARK_DIR)
    if not results:
        st.info(
            "No benchmark results found yet. Run:\n\n"
            "`python -m dataharness.benchmark --conditions plain,checks,checks+repair`"
        )
        return

    selected_index = st.selectbox(
        "Benchmark result",
        list(range(len(results))),
        format_func=lambda index: (
            f"{results[index]['name']} · {len(results[index]['runs'])} runs · "
            f"{', '.join(results[index]['summary'].keys())}"
        ),
        key="benchmark_result",
    )
    selected = results[int(selected_index)]
    summary: dict[str, dict[str, Any]] = selected["summary"]
    table = pd.DataFrame(summary).T
    table.index.name = "condition"
    headline_columns = [
        name
        for name in (
            "runs",
            "accuracy",
            "answerable_accuracy",
            "unanswerable_accuracy",
            "answer_rate",
            "verified_rate",
            "rejected_rate",
            "error_runs",
            "repaired_runs",
            "mean_steps",
            "mean_total_tokens",
        )
        if name in table.columns
    ]
    st.table(table[headline_columns].reset_index())
    chart_columns = [
        name for name in ("accuracy", "verified_rate", "answer_rate") if name in table.columns
    ]
    if chart_columns:
        st.bar_chart(table[chart_columns].astype(float))
    with st.expander("All summary metrics (JSON)"):
        st.json(summary)

    rows = selected["runs"]
    if rows:
        conditions = list(dict.fromkeys(str(row.get("condition", "")) for row in rows))
        col_a, col_b = st.columns([3, 1])
        chosen = col_a.multiselect(
            "Conditions",
            conditions,
            default=conditions,
            key="benchmark_conditions",
        )
        only_wrong = col_b.checkbox(
            "Only incorrect runs", value=False, key="benchmark_only_wrong"
        )
        filtered = [
            row
            for row in rows
            if (not chosen or str(row.get("condition")) in chosen)
            and (not only_wrong or not row.get("correct"))
        ]
        display_columns = [
            "question_id",
            "dataset",
            "condition",
            "repeat",
            "correct",
            "verdict",
            "status",
            "repair_count",
            "steps",
            "total_tokens",
            "failed_checks",
            "reasons",
            "answer",
        ]
        frame = pd.DataFrame(filtered)
        present = [name for name in display_columns if name in frame.columns]
        st.dataframe(frame[present] if present else frame, hide_index=True, width="stretch")
        st.caption(f"Benchmark folder: {selected['path']}")
    else:
        st.caption("This benchmark folder has no runs.csv.")


def main() -> None:
    st.set_page_config(
        page_title="DataHarness",
        page_icon="📊",
        layout="wide",
    )
    st.title("📊 DataHarness")
    st.caption(
        "A data-analysis agent that checks its own work, repairs failed checks and "
        "reports a deterministic verdict."
    )

    with st.sidebar:
        st.header("Setup")
        try:
            llm_config = LlmConfig.from_env(ENV_FILE)
            st.success(f"Model: `{llm_config.model}`")
            st.caption(f"OpenRouter endpoint: {llm_config.base_url}")
        except ConfigError as exc:
            st.error(str(exc))
            st.caption("Add OPENROUTER_API_KEY and OPENROUTER_MODEL to .env (see .env.example).")
        st.divider()
        st.caption(f"Runs folder: {RUNS_DIR}")
        st.caption(f"Benchmark folder: {BENCHMARK_DIR}")
        st.caption(
            "Checks are deterministic: analysis evidence, numeric grounding, "
            "statistical support, chart files, data quality disclosure and output limits."
        )

    tab_run, tab_history, tab_benchmark = st.tabs(
        ["Run analysis", "History", "Benchmark"]
    )
    with tab_run:
        render_run_tab()
    with tab_history:
        render_history_tab()
    with tab_benchmark:
        render_benchmark_tab()


main()
