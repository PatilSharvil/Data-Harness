"""Parent side of generated-code execution: folder, subprocess, timeout, kill."""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any

from dataharness.config import HarnessConfig
from dataharness.dataset import Dataset, Table
from dataharness.errors import ToolExecutionError

RESULT_MARKER = "__DATAHARNESS_RESULT__"
WORKER_PATH = Path(__file__).with_name("worker.py")


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n...[truncated {len(text) - limit} characters]"


def _child_environment(job_dir: Path) -> dict[str, str]:
    """A small environment with no API key or other project secrets."""

    env: dict[str, str] = {}
    for key in ("SYSTEMROOT", "WINDIR", "PATH", "COMSPEC", "PATHEXT"):
        value = os.environ.get(key)
        if value:
            env[key] = value
    env.update(
        {
            "TEMP": str(job_dir),
            "TMP": str(job_dir),
            "TMPDIR": str(job_dir),
            "HOME": str(job_dir),
            "USERPROFILE": str(job_dir),
            "MPLCONFIGDIR": str(job_dir / ".matplotlib"),
            "XDG_CACHE_HOME": str(job_dir / ".cache"),
            # Keep numerical libraries from spawning a thread per CPU core.
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
        }
    )
    return env


def _kill_process_tree(process: subprocess.Popen[str]) -> None:
    if process.poll() is not None:
        return
    if os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            pass
    else:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except (OSError, ProcessLookupError):
            pass
    try:
        process.kill()
    except OSError:
        pass


def _failure(error: str, *, stdout: str = "", stderr: str = "") -> dict[str, Any]:
    return {
        "ok": False,
        "error": error,
        "stdout": stdout,
        "stderr": stderr,
        "stdout_truncated": False,
        "stderr_truncated": False,
    }


class PythonRunner:
    """Execute generated code in a fresh child process per call."""

    def __init__(self, config: HarnessConfig) -> None:
        self.config = config

    def run(
        self,
        code: str,
        dataset: Dataset,
        work_root: str | Path,
    ) -> dict[str, Any]:
        if not code.strip():
            raise ToolExecutionError("No code was provided.")
        if len(code) > self.config.max_python_code_chars:
            raise ToolExecutionError(
                f"Code is too long ({len(code)} characters); the limit is "
                f"{self.config.max_python_code_chars}."
            )

        call_id = f"py-{uuid.uuid4().hex[:10]}"
        job_dir = Path(work_root).resolve() / call_id
        job_dir.mkdir(parents=True, exist_ok=False)

        for table in dataset.tables.values():
            shutil.copyfile(table.path, job_dir / f"{table.name}.csv")

        request = {
            "code": code,
            "max_output_chars": self.config.max_python_output_chars,
            "max_result_chars": self.config.max_python_result_chars,
        }

        command = [sys.executable, "-I", "-B", "-X", "utf8", str(WORKER_PATH)]
        popen_kwargs: dict[str, Any] = {
            "cwd": str(job_dir),
            "env": _child_environment(job_dir),
            "stdin": subprocess.PIPE,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
        }
        if os.name == "nt":
            popen_kwargs["creationflags"] = getattr(
                subprocess, "CREATE_NEW_PROCESS_GROUP", 0
            )
        else:
            popen_kwargs["start_new_session"] = True

        started = time.perf_counter()
        try:
            process = subprocess.Popen(command, **popen_kwargs)
        except OSError as exc:
            raise ToolExecutionError(f"Could not start the Python worker: {exc}") from exc

        try:
            stdout, stderr = process.communicate(
                json.dumps(request, ensure_ascii=True),
                timeout=self.config.python_timeout_s,
            )
        except subprocess.TimeoutExpired:
            _kill_process_tree(process)
            try:
                stdout, stderr = process.communicate(timeout=5)
            except (subprocess.TimeoutExpired, OSError, ValueError):
                stdout, stderr = "", ""
            elapsed = time.perf_counter() - started
            return _failure(
                f"Execution timed out after {self.config.python_timeout_s:g} seconds "
                f"(ran for {elapsed:.2f}s) and was stopped.",
                stdout=_truncate(stdout or "", self.config.max_python_output_chars),
                stderr=_truncate(stderr or "", self.config.max_python_output_chars),
            )

        for line in reversed((stdout or "").splitlines()):
            if line.startswith(RESULT_MARKER):
                try:
                    payload = json.loads(line[len(RESULT_MARKER) :])
                except json.JSONDecodeError as exc:
                    return _failure(
                        f"The Python worker returned malformed JSON: {exc}",
                        stdout=_truncate(stdout, self.config.max_python_output_chars),
                        stderr=_truncate(stderr or "", self.config.max_python_output_chars),
                    )
                if isinstance(payload, dict):
                    return payload

        return _failure(
            f"The Python worker exited with code {process.returncode} without a result.",
            stdout=_truncate(stdout or "", self.config.max_python_output_chars),
            stderr=_truncate(stderr or "", self.config.max_python_output_chars),
        )
