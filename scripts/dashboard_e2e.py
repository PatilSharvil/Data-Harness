"""End-to-end browser test of the Streamlit dashboard using Playwright.

What it does:
1. Starts ``streamlit run dashboard/app.py`` on a free local port.
2. Opens it in headless Chromium and checks the first paint.
3. Checks empty-question validation and the feature toggles.
4. Runs one real analysis on the Sales preset and checks the answer, verdict,
   checks table and trace table.
5. Uses the sample-question dropdown to run a chart question, checks the
   answer and that the rendered PNG image actually loaded.
6. Opens the History and Benchmark tabs and checks the saved views.
7. Switches to Upload CSV, uploads examples/sales.csv, runs a third real
   analysis and checks the answer and saved upload.
8. Saves screenshots to ``dashboard_screenshots/``.

The three analyses are live OpenRouter calls using .env (no fake model). Run from
the project root after installing the e2e extra and browser::

    pip install -e .[e2e]
    playwright install chromium
    python scripts/dashboard_e2e.py
"""

from __future__ import annotations

import os
import re
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import Page, sync_playwright

ROOT = Path(__file__).resolve().parent.parent
APP = ROOT / "dashboard" / "app.py"
SCREENSHOTS = ROOT / "dashboard_screenshots"
UPLOAD_CSV = ROOT / "examples" / "sales.csv"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_healthy(url: str, proc: subprocess.Popen, timeout: float = 90.0) -> None:
    deadline = time.time() + timeout
    last_error = ""
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"Streamlit exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(url + "/_stcore/health", timeout=5) as response:
                if response.status == 200:
                    return
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_error = str(exc)
        time.sleep(0.5)
    raise RuntimeError(f"Streamlit did not become healthy: {last_error}")


def _launch_browser(playwright):
    try:
        return playwright.chromium.launch(headless=True)
    except PlaywrightError:
        local = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData/Local"))
        folder = local / "ms-playwright"
        candidates = sorted(
            folder.glob(
                "chromium_headless_shell-*/chrome-headless-shell-win64/chrome-headless-shell.exe"
            ),
            reverse=True,
        )
        if not candidates:
            candidates = sorted(folder.glob("chromium-*/chrome-win*/chrome.exe"), reverse=True)
        if candidates:
            print("Using installed browser:", candidates[0])
            return playwright.chromium.launch(headless=True, executable_path=str(candidates[0]))
        raise


def _visible_panel(page: Page):
    return page.locator('[role="tabpanel"]:visible').first


def _panel_text(page: Page) -> str:
    try:
        return _visible_panel(page).inner_text()
    except PlaywrightError:
        return ""


def _wait_for_text(
    page: Page,
    must_match: re.Pattern[str],
    *,
    timeout: float = 240.0,
    fail_on_error: bool = True,
) -> str:
    deadline = time.time() + timeout
    text = ""
    while time.time() < deadline:
        text = _panel_text(page)
        if fail_on_error and any(
            marker in text
            for marker in (
                "Could not start the run:",
                "Run failed:",
                "Could not read the last run's report",
            )
        ):
            raise AssertionError(f"Dashboard reported an error:\n{text[:1500]}")
        if must_match.search(text):
            return text
        page.wait_for_timeout(1000)
    raise AssertionError(
        f"Timed out after {timeout:.0f}s waiting for {must_match.pattern!r}. "
        f"Panel text tail:\n{text[-1500:]}"
    )


def _fill_question(page: Page, question: str) -> None:
    box = page.get_by_role("textbox", name="Question", exact=True)
    box.wait_for(state="visible", timeout=30000)
    box.fill(question)
    box.press("Tab")
    page.wait_for_timeout(900)


def _choose_combobox(page: Page, label: str, option: str) -> None:
    combo = page.get_by_role("combobox", name=label, exact=True)
    combo.wait_for(state="visible", timeout=30000)
    combo.scroll_into_view_if_needed()
    page.wait_for_timeout(400)
    combo.click()
    choice = page.get_by_role("option", name=option, exact=True)
    try:
        choice.wait_for(state="visible", timeout=15000)
    except PlaywrightError:
        # The dropdown occasionally closes on the first click after a scroll
        # caused by another interaction; reopen it once.
        combo.click()
        choice.wait_for(state="visible", timeout=15000)
    choice.click()
    page.wait_for_timeout(900)


def _run_and_wait(page: Page, pattern: re.Pattern[str], timeout: float = 240.0) -> str:
    button = page.get_by_role("button", name="Run analysis")
    button.wait_for(state="visible", timeout=30000)
    button.click()
    return _wait_for_text(page, pattern, timeout=timeout)


def _scroll_to(page: Page, locator, pause_ms: int = 500) -> None:
    locator.scroll_into_view_if_needed()
    page.wait_for_timeout(pause_ms)


def main() -> int:
    SCREENSHOTS.mkdir(parents=True, exist_ok=True)
    for old in SCREENSHOTS.glob("*.png"):
        old.unlink()
    port = _free_port()
    url = f"http://127.0.0.1:{port}"
    log_path = SCREENSHOTS / "streamlit_server.log"
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    log_handle = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(APP),
            "--server.headless",
            "true",
            "--server.port",
            str(port),
            "--browser.gatherUsageStats",
            "false",
        ],
        cwd=str(ROOT),
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        env=env,
    )
    try:
        _wait_healthy(url, proc)
        with sync_playwright() as playwright:
            browser = _launch_browser(playwright)
            page = browser.new_page(viewport={"width": 1440, "height": 1000})
            page.set_default_timeout(30000)
            page_errors: list[str] = []
            console_errors: list[str] = []
            page.on("pageerror", lambda exc: page_errors.append(str(exc)))
            page.on(
                "console",
                lambda msg: console_errors.append(msg.text)
                if msg.type == "error"
                else None,
            )

            page.goto(url, wait_until="domcontentloaded")
            page.get_by_role("tab", name="Run analysis").wait_for(timeout=60000)
            _visible_panel(page).get_by_text("Ask a question about a CSV").wait_for()
            page.get_by_text("Model:").wait_for()
            assert "openrouter" in page.locator('[data-testid="stSidebar"]').inner_text().lower(), (
                "Sidebar should show the configured OpenRouter model"
            )
            print("[ok] initial page rendered with tabs and sidebar config")
            page.screenshot(path=str(SCREENSHOTS / "01_initial.png"), full_page=True)

            # Empty question validation.
            page.get_by_role("button", name="Run analysis").click()
            page.get_by_text("Enter a question before running the analysis.").wait_for()
            print("[ok] empty-question validation message shown")

            # Feature toggles.
            checks_box = page.get_by_role(
                "checkbox", name="Run deterministic checks", exact=True
            )
            repair_box = page.get_by_role(
                "checkbox", name="Repair rejected answers", exact=True
            )
            assert checks_box.is_checked() and repair_box.is_checked()
            page.get_by_text("Run deterministic checks", exact=True).click()
            page.wait_for_timeout(800)
            checks_box = page.get_by_role(
                "checkbox", name="Run deterministic checks", exact=True
            )
            repair_box = page.get_by_role(
                "checkbox", name="Repair rejected answers", exact=True
            )
            assert not checks_box.is_checked()
            assert repair_box.is_disabled()
            page.get_by_text("Run deterministic checks", exact=True).click()
            page.wait_for_timeout(800)
            checks_box = page.get_by_role(
                "checkbox", name="Run deterministic checks", exact=True
            )
            repair_box = page.get_by_role(
                "checkbox", name="Repair rejected answers", exact=True
            )
            assert checks_box.is_checked() and repair_box.is_checked()

            clarify_box = page.get_by_role(
                "checkbox", name="Allow clarifying questions", exact=True
            )
            assert not clarify_box.is_checked()
            page.get_by_text("Allow clarifying questions", exact=True).click()
            page.wait_for_timeout(800)
            reply = page.get_by_role(
                "textbox", name="Clarification reply (used only if the agent asks)", exact=True
            )
            reply.wait_for(state="visible")
            page.get_by_text("Allow clarifying questions", exact=True).click()
            page.wait_for_timeout(800)
            assert reply.count() == 0 or not reply.first.is_visible()
            print("[ok] checks disable repair; clarification reveals its reply box")

            # Live run 1: preset question.
            question_one = "Which region has the highest total revenue, and how much is it?"
            _fill_question(page, question_one)
            text = _run_and_wait(page, re.compile(r"VERIFIED|REJECTED|NEEDS REVIEW"))
            assert "VERIFIED" in text, f"Expected verified run, got:\n{text[:1500]}"
            assert "East" in text, "Answer should name East"
            assert re.search(r"1,?080", text), "Answer should include 1080"
            for needle in (
                "finished",
                "numeric_grounding",
                "analysis_performed",
                "PASS",
                "Checks",
                "Answer",
            ):
                assert needle in text, f"Missing {needle!r} in result view"
            assert "Could not start" not in text and "Run failed" not in text
            panel = _visible_panel(page)
            _scroll_to(page, panel.get_by_text("VERIFIED", exact=False).first)
            page.screenshot(path=str(SCREENSHOTS / "02_run_verified.png"))
            panel.get_by_text("Checks", exact=True).first.scroll_into_view_if_needed()
            page.wait_for_timeout(400)
            page.screenshot(path=str(SCREENSHOTS / "03_run_checks.png"))
            print("[ok] live preset run shown as VERIFIED with checks and answer")

            # Trace expander contains the flattened trace table.
            panel.get_by_text("Trace (", exact=False).first.click()
            panel.get_by_text("llm_call", exact=True).first.wait_for(timeout=15000)
            trace_text = panel.inner_text()
            for event_name in ("run_start", "llm_call", "tool_call", "run_end"):
                assert event_name in trace_text, f"Trace table missing {event_name}"
            assert "Download trace.jsonl" in trace_text
            _scroll_to(page, panel.get_by_text("run_end", exact=True).first)
            page.screenshot(path=str(SCREENSHOTS / "04_trace.png"))
            print("[ok] trace expander lists events and exposes download")

            # Live run 2: pick the chart sample question and check the PNG renders.
            _choose_combobox(
                page, "Sample question", "Show a bar chart of total revenue by product."
            )
            question_box = page.get_by_role("textbox", name="Question", exact=True)
            assert (
                question_box.input_value()
                == "Show a bar chart of total revenue by product."
            ), "Sample question should fill the question box"
            _fill_question(
                page,
                "Show a bar chart of total revenue by product, and state which product "
                "has the highest total revenue and how much it is.",
            )
            text = _run_and_wait(
                page, re.compile(r"(?s)(?=.*Gadget)(?=.*1,?500)")
            )
            assert "VERIFIED" in text, f"Expected verified chart run, got:\n{text[:1500]}"
            assert "Gadget" in text and re.search(r"1,?500", text)
            assert "Charts" in text and "charts_exist" in text
            run_panel = _visible_panel(page)
            chart_image = run_panel.locator('[data-testid="stImage"] img').first
            chart_image.wait_for(state="visible", timeout=15000)
            assert chart_image.evaluate("img => img.naturalWidth") > 0, "Chart image failed to load"
            _scroll_to(page, run_panel.get_by_text("Charts", exact=True).first)
            page.screenshot(path=str(SCREENSHOTS / "05_chart_run.png"))
            chart_artifacts = list((ROOT / "runs").glob("*/artifacts/*.png"))
            assert chart_artifacts, "Chart PNG should be saved under runs/<id>/artifacts/"
            print("[ok] sample question, chart PNG rendering and charts_exist verified")

            # History tab.
            page.get_by_role("tab", name="History").click()
            page.wait_for_timeout(1000)
            history_panel = _visible_panel(page)
            history_panel.get_by_text("Run history").wait_for()
            history_text = history_panel.inner_text()
            for needle in ("Runs", "Verified", "Inspect run", "Checks", "charts_exist", "Gadget"):
                assert needle in history_text, f"History view missing {needle!r}"
            page.screenshot(path=str(SCREENSHOTS / "06_history.png"))
            _scroll_to(page, history_panel.get_by_text("charts_exist", exact=True).first)
            page.screenshot(path=str(SCREENSHOTS / "07_history_detail.png"))
            print("[ok] history tab lists runs and inspects the latest run")

            # Benchmark tab (needs saved results under benchmark_runs/).
            page.get_by_role("tab", name="Benchmark").click()
            page.wait_for_timeout(1000)
            benchmark_panel = _visible_panel(page)
            benchmark_panel.get_by_text("Benchmark results").wait_for()
            benchmark_text = benchmark_panel.inner_text()
            benchmark_dirs = list((ROOT / "benchmark_runs").glob("*/summary.json"))
            if benchmark_dirs:
                for needle in ("condition", "accuracy", "verified_rate", "repaired_runs"):
                    assert needle in benchmark_text, f"Benchmark view missing {needle!r}"
                assert "Only incorrect runs" in benchmark_text
                print("[ok] benchmark tab shows saved summary and filters")
            else:
                print("[skip] benchmark tab has no saved results to show yet")
            page.screenshot(path=str(SCREENSHOTS / "08_benchmark.png"))

            # Live run 3: upload a CSV from the browser.
            page.get_by_role("tab", name="Run analysis").click()
            page.wait_for_timeout(800)
            _choose_combobox(page, "Data source", "Upload CSV")
            run_panel = _visible_panel(page)
            run_panel.get_by_text("Main CSV file").wait_for(timeout=15000)
            upload_input = page.locator('input[type="file"]').first
            upload_input.set_input_files(str(UPLOAD_CSV))
            run_panel.get_by_text("sales.csv", exact=False).first.wait_for(timeout=15000)
            _fill_question(
                page, "How many rows are in the data, and what is the total revenue?"
            )
            page.screenshot(path=str(SCREENSHOTS / "09_upload_form.png"))
            text = _run_and_wait(
                page, re.compile(r"(?s)(?=.*\brows\b)(?=.*2,?850)")
            )
            assert "VERIFIED" in text, f"Expected verified upload run, got:\n{text[:1500]}"
            assert "12" in text, "Upload answer should include the 12 rows"
            assert re.search(r"2,?850", text), "Upload answer should include total 2850"
            assert "numeric_grounding" in text
            run_panel = _visible_panel(page)
            _scroll_to(page, run_panel.get_by_text("VERIFIED", exact=False).first)
            page.screenshot(path=str(SCREENSHOTS / "10_upload_run.png"))
            uploads = list((ROOT / "dashboard_uploads").glob("*sales.csv"))
            assert uploads, "Uploaded CSV should be saved under dashboard_uploads/"
            print("[ok] uploaded CSV analysed live and shown as VERIFIED")

            browser.close()

            assert not page_errors, f"Uncaught page errors: {page_errors}"
            relevant_console = [
                item
                for item in console_errors
                if "favicon" not in item.lower()
                and "net::err" not in item.lower()
            ]
            assert not relevant_console, f"Console errors: {relevant_console[:5]}"
            print("[ok] no uncaught page errors or relevant console errors")
    finally:
        log_handle.close()
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
    print("Dashboard e2e passed. Screenshots in", SCREENSHOTS)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
