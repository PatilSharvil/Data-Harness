# DataHarness

A local data-analysis agent built around an explicit LangGraph state machine. It takes CSV files and a question, calls data tools, records a full trace, checks its own answer deterministically, repairs failed checks, and returns a verdict alongside the evidence.

**Status: all five phases implemented.** The agent loop, deterministic checks and verdict, repair loop, clarification via interrupt/resume, benchmark runner, Streamlit dashboard, Playwright end-to-end script and GitHub Actions CI workflow exist. The offline test suite (`pytest -q`) passes without an API key or network access.

## How it works

```text
START -> agent -> tools -> agent -> ... -> finish -> check -> finalize -> END
             \-> clarify (interrupt/resume) -> agent         |
             \-> finish / step limit ----------------------->|
             \-> provider error ---------------------------> finalize
                                           check -> repair -> agent
                                                 \-> finalize (pass / warn / no budget)
```

- `dataharness/graph.py` builds a LangGraph `StateGraph` with six nodes: `agent`, `tools`, `clarify`, `check`, `repair` and `finalize`. We do not use a prebuilt ReAct agent, so prompts, routing and limits stay visible.
- `agent` calls the model with tools bound, increments the step count and logs the call. If the model answers in plain text without a tool call, it gets one correction message. Calls with malformed arguments also go back to the model with the parse error.
- `tools` validates and runs requested tools, returns results (or errors) as tool messages, and routes to `check` only after a valid `finish` call. `finish` must be called alone.
- `check` runs the deterministic checks and computes a verdict. Failures route to `repair` while repair is enabled, repair budget remains and steps remain; warnings do not trigger repair.
- `repair` appends the failed check details to the conversation so the model can fix or remove unsupported claims, then loops back to `agent`.
- `clarify` handles `ask_clarification` (which must be the only tool call in a turn). The node calls LangGraph `interrupt()`, the runner pauses, collects an answer through the `clarifier` callback, and resumes with `Command(resume=...)`. Errors, empty answers or a missing clarifier become tool errors and the model is told to continue with an explicit assumption.
- `finalize` writes `report.json` and ends the run. Reaching the step limit without a valid finish produces status `incomplete`; a provider error produces status `error`; both produce no answer.
- Graph state holds messages, counters and small results only. DataFrames live in tool closures so they are not serialized into checkpoints.
- `dataharness/llm.py` uses `ChatOpenAI` pointed at OpenRouter with `max_retries=0`. Retries and repairs are explicit and traced, never hidden by the client.

## Setup (Windows PowerShell)

Python 3.11+ is required. These steps were tested with Python 3.11.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `.env` and set:

```dotenv
OPENROUTER_API_KEY=your_key
OPENROUTER_MODEL=a_model_that_supports_tool_calling
```

`OPENROUTER_BASE_URL` is optional and defaults to `https://openrouter.ai/api/v1`. Values in `.env` take precedence over variables in your shell; a shell variable is only used if the file does not define it. The key is read by the parent process only and is never passed to generated code or written to the trace.

For the browser end-to-end test only, install the extra and Chromium:

```powershell
python -m pip install -e ".[e2e]"
python -m playwright install chromium
```

## Command line

The files in `examples/` are synthetic data for demos.

```powershell
# Single-table analysis
python -m dataharness run examples/sales.csv "Which region has the highest total revenue, and how much is it?"

# A join using an extra named table
python -m dataharness run examples/sales.csv "Which manager's region has the highest total revenue?" --table regions=examples/regions.csv

# A question that should produce a chart
python -m dataharness run examples/sales.csv "Show total revenue by region as a bar chart."
```

Useful flags: `--max-steps`, `--python-timeout`, `--sql-timeout`, `--runs-dir`, `--env-file`, `--table NAME=PATH`, `--no-checks`, `--no-repair`, `--no-clarify`.

- Checked runs exit `0` only when status is `finished` and the verdict is not `rejected`; otherwise the exit code is `1`. Configuration and data-load errors exit `2`.
- With clarification enabled (the default), the CLI prompts in the terminal when the model calls `ask_clarification`.
- `--no-checks` produces verdict `unchecked` and disables repair. `--no-repair` keeps checks and verdicts but does not send rejected answers back to the model.

Every run creates `runs/<run_id>/` containing:

- `trace.jsonl` — one JSON object per model call, tool call, check, repair, clarification, error or run event, with timings and token usage where the API reports it.
- `report.json` — question, status, verdict, answer, assumptions, checks, repair count, clarifications, attached charts, features and error if any.
- `artifacts/` — PNG charts.

## Checks and verdicts

`dataharness/checks.py` runs six deterministic checks; it never calls a model.

| Check | What it verifies |
|---|---|
| `analysis_performed` | At least one successful data tool call (`profile_data`, `run_sql`, `run_python` or `make_chart`) produced evidence before `finish`. |
| `numeric_grounding` | Every number in the answer appears in a successful tool result (within a small tolerance; user-supplied numbers in the question are also allowed, and percentages may match scaled tool values). Otherwise it fails and lists the ungrounded numbers. |
| `statistical_support` | Statistical or inferential wording (correlation, p-value, significance, confidence interval, regression, hypothesis test, t-test) requires at least one successful `run_python` call. Otherwise it fails. |
| `charts_exist` | Every chart attached to `finish` exists on disk and is non-empty. Otherwise it fails. |
| `data_quality` | Missing cells or duplicate rows in loaded tables must be noted in the answer or assumptions. If not, it warns (does not fail). |
| `output_limits` | Truncated tool output, capped rows or dropped rows with missing values must be disclosed in the answer or assumptions. If not, it warns (does not fail). |

Verdicts:

- `verified` — every check passed.
- `needs_review` — no failures, at least one warning. Warnings do not trigger repair.
- `rejected` — at least one check failed. May be repaired; if still failing when the repair/step budget runs out, the run ends with `rejected`.
- `unchecked` — checks were disabled (`--no-checks` / `enable_checks=False`).
- `not_evaluated` — checks were enabled but no final answer was checked (incomplete, error, or steps ran out).

Feature switches live on `HarnessConfig`: `enable_checks`, `enable_repair` (requires checks), `enable_clarification`, `max_repair_attempts`. On the CLI they are `--no-checks`, `--no-repair`, `--no-clarify`.

## Benchmark

`benchmark/` contains deterministic synthetic data and 42 questions with ground truth:

- `retail` (22 questions, joins with `regions`): revenue, grouping, filtering, dates, correlation, chart, and an unanswerable question about profit.
- `students` (12 questions): averages, correlation, hypothesis test, rankings, and an unanswerable question about student email.
- `sensors` (8 questions): missing values, duplicate rows, cleaning, correlation.

There are 40 answerable questions and 2 unanswerable ones. Generated CSVs live in `benchmark/data/` and are regenerated deterministically with:

```powershell
python benchmark/make_data.py
```

`tests/test_benchmark.py` recomputes ground-truth values from the CSVs so drift is caught offline.

Run the benchmark against the live model:

```powershell
# Full 42 questions x 3 conditions x 1 repeat
python -m dataharness.benchmark --conditions plain,checks,checks+repair --repeats 1 --output benchmark_runs/full

# A subset, paced for the free tier
python -m dataharness.benchmark --ids retail_total_revenue,retail_top_region,sensors_dedup_mean_temp `
  --conditions plain,checks,checks+repair --repeats 1 --max-steps 10 `
  --infra-retries 2 --retry-wait 30 --delay 8 --output benchmark_runs/subset
```

Conditions (clarification is always off because there is no human in the loop):

| Condition | Checks | Repair |
|---|---|---|
| `plain` | off | off |
| `checks` | on | off |
| `checks+repair` | on | on |

Scoring is deterministic against each question's `expected` values: numbers with tolerance, required text substrings, and refusal markers for unanswerable questions. Answers are scored only after the run finishes.

Useful flags: `--questions`, `--data-dir`, `--conditions`, `--repeats`, `--limit`, `--ids`, `--tags`, `--output`, `--env-file`, `--max-steps`, `--max-repairs`, `--infra-retries`, `--retry-wait`, `--delay`.

- Provider failures (rate limits, upstream errors) are retried up to `--infra-retries` with linear backoff `--retry-wait * attempt`; `--delay` pauses between runs. Attempt counts are recorded on each row, and `error_runs` / `infra_retries_total` appear in the summary. Retries never hide a persistent failure.
- Outputs: `runs.csv` (one row per question x condition x repeat, including answer, verdict, correctness, reasons, steps, repairs, tokens, latency, attempts and error), `summary.json`, `summary.csv`.
- Summary metrics: accuracy (overall, answerable, unanswerable), answer rate, verified / needs-review / rejected rates, `error_runs`, `infra_retries_total`, `false_verified` (verdict `verified` but incorrect), `correct_but_unverified`, `repaired_runs`, mean repairs, mean steps, mean LLM calls, mean total tokens and mean latency.

Live model calls are non-deterministic and the free OpenRouter tier enforces per-minute rate limits. An unpaced 12-question subset run initially hit 25 model-provider `429` errors out of 36 runs, which is why the retry/delay flags above exist; that run is kept under `benchmark_runs/live-subset/` and is not a valid accuracy comparison.

### Recorded live subset results

Run on 2026-12-27 with `openrouter/free`, 8 question ids × 3 conditions × 1 repeat, `--max-steps 10 --delay 8 --infra-retries 2 --retry-wait 30` (`benchmark_runs/live-subset-v2/`). All 24 runs finished with no provider errors and no infrastructure retries.

| Condition | Runs | Accuracy | Verified | Needs review | Rejected | Errors | False verified | Repaired runs | Mean steps | Mean tokens | Mean latency (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `plain` | 8 | 1.00 | 0.00 (unchecked) | 0.00 | 0.00 | 0 | 0 | 0 | 4.00 | 12,493 | 20.7 |
| `checks` | 8 | 0.88 | 0.75 | 0.00 | 0.25 | 0 | 0 | 0 | 4.00 | 12,920 | 34.5 |
| `checks+repair` | 8 | 1.00 | 1.00 | 0.00 | 0.00 | 0 | 0 | 1 | 3.75 | 12,468 | 38.9 |

What happened in that run:

- Under `checks`, `retail_units_revenue_correlation` answered correctly but failed `numeric_grounding`, so it was correctly `rejected` rather than verified. `retail_profit_margin` (unanswerable: the data has no profit or cost column) returned revenue-vs-target percentages; it failed `numeric_grounding` and was `rejected` and scored incorrect.
- Under `checks+repair`, `retail_units_revenue_correlation` was sent back to the model once after the failed check and finished `verified` with repair count 1; the zero-repair `retail_profit_margin` run declined the profit-margin question and was `verified` and correct.
- `plain` also happened to answer the unanswerable question correctly with a refusal-style caveat, but it has no verdicts. The checks never marked a wrong answer as verified (`false_verified = 0`).

Questions used in the subset: `retail_total_revenue`, `retail_top_region`, `retail_top_manager`, `retail_units_revenue_correlation`, `retail_profit_margin`, `retail_chart_top_region`, `students_top_student`, `sensors_dedup_mean_temp`.

This is a single repeat of a small subset with a non-deterministic free model, so the conditions follow different model trajectories and the numbers are an illustration, not a controlled estimate. Live-run artifacts are in `benchmark_runs/` locally (ignored by git).

## Dashboard (Streamlit)

The dashboard is a thin UI over the same `dataharness` package. Streamlit stays outside the harness package (`dataharness/` never imports it); reusable helpers live in `dashboard/helpers.py`.

```powershell
streamlit run dashboard/app.py
```

Tabs:

- **Run analysis** — choose a preset (Sales example, Retail orders + regions join, Students, Sensors) or upload a main CSV with an optional extra table. Pick or edit a question, toggle checks / repair / clarification, set max steps and repairs, and run. The result view shows the verdict banner, metrics (status, verdict, steps, repairs, LLM calls, total tokens), answer, assumptions, clarifications, checks table, charts and an expandable trace table with a `trace.jsonl` download.
- **History** — lists saved runs under `runs/`, counts verdicts, and re-renders any selected run.
- **Benchmark** — reads saved benchmark folders under `benchmark_runs/`, shows the per-condition summary table, bar chart, all metrics JSON and a filterable runs table (condition filter and "Only incorrect runs").

Dashboard caveats:

- A Streamlit run cannot pause for interactive input mid-run. If clarification is enabled, the reply typed in the "Clarification reply" box is passed to the clarifier; leave it empty and the agent continues with an explicit assumption after the tool reports no answer. The CLI and Python API support a real interactive callback.
- Run analysis blocks while the live model works (typically 10–60 seconds).
- Uploaded files are saved under `dashboard_uploads/` and runs under `runs/`; both are local, ignored by git, and the dashboard has no authentication — run it locally only.

### Browser end-to-end test (Playwright)

`scripts/dashboard_e2e.py` starts Streamlit on a free port, opens it in headless Chromium and checks:

1. Initial page: tabs, sidebar model config.
2. Empty-question validation, feature toggle behavior (checks disable repair; clarification reveals the reply box).
3. A live analysis on the Sales preset: `VERIFIED` verdict, East / 1,080 answer, checks table, trace expander with events and download.
4. Sample-question dropdown → a live chart question: Gadget / 1,500 answer, `charts_exist` check, rendered PNG image loaded and chart artifact on disk.
5. History tab lists the runs and re-renders the latest one.
6. Benchmark tab shows saved summary and filters (skipped if no benchmark results exist).
7. Upload CSV flow: uploads `examples/sales.csv`, runs a live analysis and verifies the answer, saved upload and verdict.

```powershell
python scripts/dashboard_e2e.py
```

It makes three real OpenRouter calls, saves screenshots under `dashboard_screenshots/`, and cleans up the Streamlit process. It is not part of the offline pytest suite. On machines where Playwright's expected browser revision is missing, the script falls back to an installed `chrome-headless-shell` under `%LOCALAPPDATA%\ms-playwright`.

## Tests

```powershell
pytest -q
```

The default suite is offline: it uses scripted fake models, needs no API key, makes no network calls and spends no credits. It covers the graph, tool errors and recovery, step limits, trace fields, each tool, the Python guard, the CLI, deterministic checks and verdicts, repair and clarification loops, interrupt/resume, feature flags, benchmark loading/scoring/retries/ground-truth drift, and dashboard helpers (including a check that the helpers do not import Streamlit). Live OpenRouter calls and browser tests are deliberately excluded from the default suite.

GitHub Actions runs the offline suite on every push and pull request via `.github/workflows/ci.yml` (Python 3.11, `ubuntu-latest`). Test failures fail the job; a final step adds an error annotation and a job-summary note pointing to the logs.

## Tools

| Tool | What it does |
|---|---|
| `profile_data` | Row/column counts, dtypes, missing counts, duplicate rows, numeric summary, five sample rows |
| `run_sql` | One read-only DuckDB `SELECT` over loaded tables, capped row output and timeout |
| `run_python` | One short script in a fresh guarded child process; final JSON value goes in `result` |
| `make_chart` | Validated bar, line, scatter or histogram spec saved as a PNG; returns the plotted data and a `chart_id` |
| `finish` | Final answer, assumptions and attached chart IDs; must be the only tool call that turn |
| `ask_clarification` | One short question with optional choices; only when clarification is enabled and it is the only tool call that turn |

## Generated-code guard: what it does and does not do

`run_python` is a **guarded subprocess, not a security sandbox**.

What is enforced:

- Each call gets a fresh child process and a fresh folder under `runs/<run_id>/work/`. Input CSVs are copied there as `<table>.csv`, with the main table as `data.csv`.
- The timeout kills the process tree. Captured output and result size are capped, and code/result must use simple JSON types.
- The child gets a minimal environment with no API key or `.env`. Temporary/home/cache variables point inside the job folder.
- Generated code runs with restricted builtins and an import allowlist (pandas, numpy, scipy, and harmless standard-library modules). Direct imports of `os`, `socket`, `subprocess`, `ctypes`, etc. are refused.
- A Python audit hook blocks normal file access outside the job folder, normal socket/HTTP use, process creation and shell commands, directory changes and links. This also catches paths reached indirectly through allowed libraries.
- `run_sql` accepts one `SELECT`/CTE statement, uses an in-memory DuckDB connection with external access and extension loading disabled, and only registers loaded tables.

What it does **not** protect against:

- A determined escape. Native extensions, interpreter bugs or unguarded library internals can bypass Python-level guards. Restricted builtins and audit hooks are guardrails, not a security boundary.
- Memory or CPU exhaustion beyond the timeout. A process can still consume significant resources before it is killed.
- Anything deliberately copied into the job folder, or prompt injection in CSV text.
- Network blocking at the operating-system level. It is not a firewall.

That level is reasonable for a local single-user minor project analysing your own CSVs. If DataHarness is ever exposed to untrusted users or files, the parent runner should be replaced by a real sandbox such as a no-network container or Windows Sandbox with only the job folder mounted.

## Project layout

```text
dataharness/
  cli.py, __main__.py       command line
  config.py                 limits, feature flags and .env configuration
  dataset.py                CSV loading into named tables
  prompts.py                system prompt
  llm.py                    OpenRouter chat model
  graph.py                  LangGraph nodes/edges, check/repair/clarify, run_analysis()
  checks.py                 deterministic checks and verdict
  benchmark.py              benchmark runner, scoring and summaries
  models.py                 RunResult and status types
  trace.py                  JSONL trace and message serialization
  tools/                    profile_data, run_sql, run_python, make_chart, finish, ask_clarification
  execution/                parent runner + guarded child worker
dashboard/
  app.py                    Streamlit dashboard (outside the harness package)
  helpers.py                pure helpers for reports, traces and benchmark results
benchmark/
  make_data.py              deterministic benchmark CSV generator
  data/                     generated benchmark CSVs
  questions.jsonl           42 questions with ground truth
scripts/
  dashboard_e2e.py          Playwright end-to-end browser test
tests/                      offline scripted-model tests
examples/                   synthetic sales and regions CSVs
.github/workflows/ci.yml    pytest CI on push and pull request
```

## Limitations

- The checks are heuristics: numeric grounding matches numbers against tool output text/values, and statistical support checks that `run_python` ran, not that the statistical method was appropriate. `needs_review` and `rejected` exist because the verdict is not a proof.
- The agent uses a free OpenRouter model whose behaviour varies between runs; benchmark numbers from a single repeat are noisy.
- Benchmark coverage is 42 questions over three synthetic datasets and two unanswerable questions; it is not a general NL-to-SQL benchmark.
- The dashboard is local-only, single-user and has no login.
- The Python guard is a guardrail, as described above, not a sandbox.
