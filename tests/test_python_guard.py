from __future__ import annotations

import json
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import pytest

from dataharness.errors import ToolExecutionError
from dataharness.execution.runner import WORKER_PATH, _child_environment
from dataharness.tools import build_tools
from dataharness.tools.context import ToolContext

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _context(dataset, config, tmp_path, name="run"):
    return ToolContext(dataset=dataset, config=config, run_dir=tmp_path / name)


def _run(ctx, code: str) -> dict:
    return build_tools(ctx)["run_python"].invoke({"code": code})


def _combined(result: dict) -> str:
    return f"{result.get('error', '')}\n{result.get('traceback', '')}\n{result.get('stderr', '')}".lower()


def test_run_python_allows_pandas_numpy_scipy_files_and_extra_tables(
    make_dataset, sales_frame, regions_frame, config, tmp_path
):
    dataset = make_dataset(sales_frame, {"regions": regions_frame})
    ctx = _context(dataset, config, tmp_path)
    code = """
import numpy as np
import pandas as pd
from scipy import stats

sales = pd.read_csv("data.csv")
regions = pd.read_csv("regions.csv")
merged = sales.merge(regions, on="region", how="left")
sales.to_csv("copy.csv", index=False)
print("rows", len(merged))
result = {
    "rows": int(len(merged)),
    "missing_manager": int(merged["manager"].isna().sum()),
    "total": float(merged["revenue"].sum()),
    "mean": float(np.mean(merged["revenue"])),
    "north_count": int((merged["region"] == "North").sum()),
    "array": np.array([1, 2]),
    "p": float(stats.ttest_1samp(merged["revenue"], 0).pvalue),
}
"""
    started = time.perf_counter()
    result = _run(ctx, code)
    elapsed = time.perf_counter() - started

    assert result["ok"] is True, result.get("traceback")
    assert result["stdout"] == "rows 4\n"
    assert result["stderr"] == ""
    assert result["stdout_truncated"] is False
    assert result["result"]["rows"] == 4
    assert result["result"]["missing_manager"] == 0
    assert result["result"]["total"] == 320.0
    assert result["result"]["mean"] == 80.0
    assert result["result"]["north_count"] == 2
    assert result["result"]["array"] == [1, 2]
    assert isinstance(result["result"]["p"], float)
    assert 0.0 <= result["result"]["p"] <= 1.0
    assert elapsed < 15.0

    copies = list(ctx.work_dir.glob("py-*/copy.csv"))
    assert len(copies) == 1
    written = copies[0].read_text(encoding="utf-8")
    assert written.startswith("order_id,region,product,revenue")


def test_missing_result_is_reported_without_faking_one(sales_dataset, config, tmp_path):
    result = _run(_context(sales_dataset, config, tmp_path), "x = 1 + 1")
    assert result["ok"] is False
    assert "without assigning a value to the variable 'result'" in result["error"]
    assert "result" not in result


def test_runtime_error_captures_stdout_error_and_traceback(sales_dataset, config, tmp_path):
    code = 'print("before failure")\nresult = 1 / 0\n'
    result = _run(_context(sales_dataset, config, tmp_path), code)

    assert result["ok"] is False
    assert "ZeroDivisionError" in result["error"]
    assert result["stdout"] == "before failure\n"
    assert "ZeroDivisionError" in result["traceback"]
    assert "line 2" in result["traceback"]


def test_syntax_error_is_reported(sales_dataset, config, tmp_path):
    result = _run(_context(sales_dataset, config, tmp_path), "def broken(:\n    pass\n")
    assert result["ok"] is False
    assert "SyntaxError" in result["error"]


def test_non_serializable_result_is_rejected(sales_dataset, config, tmp_path):
    result = _run(_context(sales_dataset, config, tmp_path), "result = object()")
    assert result["ok"] is False
    assert "TypeError" in result["error"]
    assert "JSON-serializable" in result["error"]


def test_result_size_limit_is_enforced(sales_dataset, config, tmp_path):
    small = replace(config, max_python_result_chars=40)
    result = _run(_context(sales_dataset, small, tmp_path), 'result = {"text": "x" * 200}')
    assert result["ok"] is False
    assert "too large" in result["error"]
    assert "limit is 40" in result["error"]


def test_stdout_is_truncated_at_configured_limit(sales_dataset, config, tmp_path):
    small = replace(config, max_python_output_chars=20)
    result = _run(
        _context(sales_dataset, small, tmp_path),
        'print("x" * 100)\nprint("more")\nresult = "ok"',
    )
    assert result["ok"] is True
    assert result["stdout"] == "x" * 20
    assert result["stdout_truncated"] is True
    assert result["result"] == "ok"


def test_code_and_empty_input_limits(sales_dataset, config, tmp_path):
    ctx = _context(sales_dataset, replace(config, max_python_code_chars=20), tmp_path)
    with pytest.raises(ToolExecutionError) as too_long:
        _run(ctx, "result = '" + "x" * 50 + "'")
    assert "too long" in str(too_long.value).lower()

    with pytest.raises(ToolExecutionError) as empty:
        _run(ctx, "   ")
    assert "no code" in str(empty.value).lower()


def test_infinite_loop_is_stopped_by_timeout(sales_dataset, config, tmp_path):
    short = replace(config, python_timeout_s=1.0)
    started = time.perf_counter()
    result = _run(_context(sales_dataset, short, tmp_path), "while True:\n    pass\n")
    elapsed = time.perf_counter() - started

    assert result["ok"] is False
    assert "timed out" in result["error"].lower()
    assert "1 seconds" in result["error"]
    assert elapsed < 8.0


@pytest.mark.parametrize("module", ["os", "socket", "subprocess", "ctypes", "pathlib"])
def test_disallowed_imports_are_blocked(sales_dataset, config, tmp_path, module):
    result = _run(
        _context(sales_dataset, config, tmp_path),
        f"import {module}\nresult = 'should not run'\n",
    )
    assert result["ok"] is False
    assert "ImportError" in result["error"]
    assert "not allowed" in result["error"]


def test_reading_outside_the_working_folder_is_blocked(sales_dataset, config, tmp_path):
    secret = tmp_path / "outside-secret.csv"
    secret.write_text("secret\nvalue\n", encoding="utf-8")
    code = (
        "import pandas as pd\n"
        f"result = pd.read_csv({str(secret)!r}).to_dict()\n"
    )
    result = _run(_context(sales_dataset, config, tmp_path), code)

    assert result["ok"] is False
    assert "blocked" in _combined(result)


def test_writing_outside_the_working_folder_is_blocked(sales_dataset, config, tmp_path):
    outside = tmp_path / "escaped.csv"
    code = (
        "import pandas as pd\n"
        f"pd.DataFrame({{'a': [1]}}).to_csv({str(outside)!r})\n"
        "result = 'done'\n"
    )
    result = _run(_context(sales_dataset, config, tmp_path), code)

    assert result["ok"] is False
    assert "blocked" in _combined(result)
    assert not outside.exists()


def test_network_request_from_allowed_library_is_blocked(sales_dataset, config, tmp_path):
    code = (
        "import pandas as pd\n"
        "result = pd.read_csv('http://127.0.0.1:9/never.csv').to_dict()\n"
    )
    result = _run(_context(sales_dataset, config, tmp_path), code)

    assert result["ok"] is False
    assert "network access is blocked" in _combined(result)


def test_audit_hook_blocks_os_system_socket_and_chdir(tmp_path):
    job_dir = tmp_path / "job"
    job_dir.mkdir()
    probe = f"""
import importlib.util, json, os, socket

spec = importlib.util.spec_from_file_location("dh_worker_probe", {str(WORKER_PATH)!r})
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

os.chdir({str(job_dir)!r})
module._install_guard(os.getcwd())

out = {{}}
cases = [
    ("system", lambda: os.system("echo should-not-run")),
    ("socket", lambda: socket.socket()),
    ("chdir", lambda: os.chdir("..")),
]
for name, action in cases:
    try:
        value = action()
    except PermissionError as exc:
        out[name] = "blocked: " + str(exc)
    else:
        if name == "socket" and hasattr(value, "close"):
            value.close()
        out[name] = "NOT BLOCKED"
print("PROBE:" + json.dumps(out))
"""
    completed = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=job_dir,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
    )

    assert completed.returncode == 0, completed.stderr
    assert "should-not-run" not in completed.stdout
    probe_lines = [
        line[len("PROBE:") :] for line in completed.stdout.splitlines() if line.startswith("PROBE:")
    ]
    assert len(probe_lines) == 1
    outcome = json.loads(probe_lines[0])
    assert outcome["system"] == "blocked: Running system commands is blocked."
    assert outcome["socket"] == "blocked: Network access is blocked."
    assert outcome["chdir"] == "blocked: Changing the working directory is blocked."


def test_child_environment_drops_secrets_and_points_temp_inside_job(
    tmp_path, monkeypatch
):
    job_dir = tmp_path / "job"
    job_dir.mkdir()
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-should-not-leak")
    monkeypatch.setenv("SOME_RANDOM_SECRET", "do-not-pass-me")
    monkeypatch.setenv("MY_PROJECT_SETTING", "not-for-child")

    env = _child_environment(job_dir)

    assert "OPENROUTER_API_KEY" not in env
    assert "SOME_RANDOM_SECRET" not in env
    assert "MY_PROJECT_SETTING" not in env
    assert env["TEMP"] == str(job_dir)
    assert env["TMP"] == str(job_dir)
    assert env["HOME"] == str(job_dir)
    assert "sk-or-should-not-leak" not in json.dumps(env)
