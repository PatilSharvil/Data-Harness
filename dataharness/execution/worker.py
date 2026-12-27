"""Child process that executes one block of generated Python.

This is a guardrail for accidental or ordinary misbehaviour, NOT a security
boundary. The parent process is responsible for the timeout, the working
folder and a stripped environment.

Protocol:
  stdin  -> JSON {"code": str, "max_output_chars": int, "max_result_chars": int}
  stdout -> a single line starting with RESULT_MARKER followed by JSON
"""

from __future__ import annotations

import builtins
import json
import math
import os
import sys
import traceback

RESULT_MARKER = "__DATAHARNESS_RESULT__"

_ALLOWED_IMPORT_ROOTS = frozenset(
    {
        "collections",
        "dataclasses",
        "datetime",
        "decimal",
        "fractions",
        "functools",
        "itertools",
        "json",
        "math",
        "numpy",
        "pandas",
        "random",
        "re",
        "scipy",
        "statistics",
        "string",
        "typing",
        "warnings",
    }
)

_SAFE_BUILTIN_NAMES = (
    "abs",
    "all",
    "any",
    "bool",
    "dict",
    "divmod",
    "enumerate",
    "filter",
    "float",
    "format",
    "frozenset",
    "int",
    "isinstance",
    "issubclass",
    "len",
    "list",
    "map",
    "max",
    "min",
    "next",
    "pow",
    "print",
    "range",
    "repr",
    "reversed",
    "round",
    "set",
    "slice",
    "sorted",
    "str",
    "sum",
    "tuple",
    "type",
    "zip",
    "object",
    "__build_class__",
    "Exception",
    "ValueError",
    "TypeError",
    "KeyError",
    "IndexError",
    "ZeroDivisionError",
    "RuntimeError",
    "ArithmeticError",
    "LookupError",
    "AttributeError",
    "NameError",
)

_BLOCKED_EVENT_PREFIXES = (
    "subprocess.",
    "os.system",
    "os.exec",
    "os.spawn",
    "os.posix_spawn",
    "os.startfile",
    "os.fork",
    "os.kill",
    "pty.",
    "socket.",
    "urllib.",
    "http.client.",
    "ftplib.",
    "smtplib.",
    "poplib.",
    "imaplib.",
    "telnetlib.",
    "webbrowser.",
)

_PATH_EVENTS_ANY_WRITE = {
    "os.remove",
    "os.rmdir",
    "os.mkdir",
    "os.chmod",
    "os.chown",
    "os.truncate",
    "os.rename",
    "os.replace",
    "shutil.rmtree",
}
_PATH_EVENTS_NO_LINKS = {"os.symlink", "os.link"}
_PATH_EVENTS_LIST = {"os.listdir", "os.scandir"}


class ResultError(Exception):
    """The generated code did not produce a usable result."""


class _LimitedText:
    """Capture text up to a limit, then discard the rest."""

    encoding = "utf-8"
    errors = "replace"

    def __init__(self, limit: int) -> None:
        self._limit = max(0, int(limit))
        self._parts: list[str] = []
        self._size = 0
        self.truncated = False

    def write(self, text: str) -> int:
        if not isinstance(text, str):
            text = str(text)
        remaining = self._limit - self._size
        if remaining > 0:
            kept = text[:remaining]
            self._parts.append(kept)
            self._size += len(kept)
        if len(text) > remaining:
            self.truncated = True
        return len(text)

    def flush(self) -> None:
        return None

    def isatty(self) -> bool:
        return False

    def getvalue(self) -> str:
        return "".join(self._parts)


def _real(path: str | bytes | os.PathLike[str]) -> str:
    value = os.fspath(path)
    if isinstance(value, bytes):
        value = os.fsdecode(value)
    return os.path.normcase(os.path.realpath(value))


def _within(path: str, root: str) -> bool:
    try:
        return os.path.commonpath([path, root]) == root
    except ValueError:
        return False


def _library_read_roots() -> tuple[str, ...]:
    candidates = [sys.prefix, sys.base_prefix, os.path.dirname(sys.executable)]
    candidates.extend(entry for entry in sys.path if entry)
    roots = {_real(item) for item in candidates if item and os.path.exists(item)}
    return tuple(roots)


def _is_write_open(mode: object, flags: object) -> bool:
    if isinstance(mode, str):
        return any(character in mode for character in "wax+")
    if isinstance(flags, int):
        bits = (
            os.O_WRONLY
            | os.O_RDWR
            | os.O_CREAT
            | os.O_TRUNC
            | os.O_APPEND
        )
        return bool(flags & bits)
    return True  # fail closed for unusual opens


def _resolve_for_policy(raw_path: object, job_dir: str) -> str | None:
    if not isinstance(raw_path, (str, bytes, os.PathLike)):
        return None
    return _real(raw_path if os.path.isabs(os.fspath(raw_path)) else os.path.join(job_dir, os.fspath(raw_path)))


def _install_guard(job_dir: str) -> None:
    read_roots = _library_read_roots()

    def allowed_read(path: str) -> bool:
        if _within(path, job_dir):
            return True
        return any(_within(path, root) for root in read_roots)

    def deny(message: str) -> None:
        raise PermissionError(message)

    def audit(event: str, args: tuple[object, ...]) -> None:
        if event == "open":
            raw_path, mode, flags = (tuple(args) + (None, None, None))[:3]
            path = _resolve_for_policy(raw_path, job_dir)
            if path is None:
                deny("Opening file descriptors directly is blocked.")
            if _is_write_open(mode, flags):
                if not _within(path, job_dir):
                    deny("Writing outside the working folder is blocked.")
            elif not allowed_read(path):
                deny("Reading files outside the working folder is blocked.")
            return

        if event == "os.chdir":
            deny("Changing the working directory is blocked.")

        if event in _PATH_EVENTS_NO_LINKS:
            deny("Creating links is blocked.")

        if event in _PATH_EVENTS_ANY_WRITE:
            # Event arguments differ slightly; position 0 is a path, and
            # rename/replace have a second path in position 1.
            paths = [args[0]] if args else []
            if event in {"os.rename", "os.replace"} and len(args) > 1:
                paths.append(args[1])
            for raw_path in paths:
                path = _resolve_for_policy(raw_path, job_dir)
                if path is None or not _within(path, job_dir):
                    deny("Changing paths outside the working folder is blocked.")
            return

        if event in _PATH_EVENTS_LIST:
            if not args or args[0] is None:
                return  # listing the current (job) folder is fine
            path = _resolve_for_policy(args[0], job_dir)
            if path is None or not allowed_read(path):
                deny("Listing folders outside the working folder is blocked.")
            return

        if event.startswith(_BLOCKED_EVENT_PREFIXES):
            if event.startswith("socket.") or event.startswith(
                ("urllib.", "http.client.", "ftplib.", "smtplib.", "poplib.", "imaplib.", "telnetlib.", "webbrowser.")
            ):
                deny("Network access is blocked.")
            deny("Running system commands is blocked.")

    sys.addaudithook(audit)


def _safe_import(
    name: str,
    globals_: dict[str, object] | None = None,
    locals_: dict[str, object] | None = None,
    fromlist: tuple[str, ...] = (),
    level: int = 0,
) -> object:
    if level != 0:
        raise ImportError("Relative imports are not allowed in generated code.")
    root = name.split(".", 1)[0]
    if root not in _ALLOWED_IMPORT_ROOTS:
        raise ImportError(
            f"Import of {name!r} is not allowed. Allowed libraries include "
            "pandas, numpy, scipy, math, statistics, json, re, datetime and collections."
        )
    return builtins.__import__(name, globals_, locals_, fromlist, level)


def _restricted_builtins() -> dict[str, object]:
    allowed: dict[str, object] = {
        name: getattr(builtins, name) for name in _SAFE_BUILTIN_NAMES
    }
    allowed["__import__"] = _safe_import
    allowed["__name__"] = "__main__"
    return allowed


def _wire_default(value: object) -> object:
    value_type = type(value)
    module = value_type.__module__
    if module.startswith("numpy"):
        if hasattr(value, "tolist"):
            return value.tolist()
        if hasattr(value, "item"):
            return value.item()
    if module.startswith("pandas"):
        if value_type.__name__ in {"NAType", "NaTType"}:
            return None
        if hasattr(value, "isoformat"):
            return value.isoformat()
        if hasattr(value, "tolist"):
            return value.tolist()
        if hasattr(value, "to_dict"):
            return value.to_dict()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    raise TypeError(
        f"Value of type {value_type.__name__} is not JSON-serializable. "
        "Return plain Python numbers, strings, lists and dicts in 'result'."
    )


def _dump_result(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, default=_wire_default)


def main() -> None:
    request = json.loads(sys.stdin.read())
    code = str(request["code"])
    max_output_chars = int(request["max_output_chars"])
    max_result_chars = int(request["max_result_chars"])

    job_dir = _real(os.getcwd())
    real_stdout = sys.stdout

    out_buffer = _LimitedText(max_output_chars)
    err_buffer = _LimitedText(max_output_chars)

    _install_guard(job_dir)

    success = False
    result_json = ""
    error: str | None = None
    trace: str | None = None

    sys.stdout = out_buffer
    sys.stderr = err_buffer
    try:
        compiled = compile(code, "<generated>", "exec")
        namespace: dict[str, object] = {
            "__builtins__": _restricted_builtins(),
            "__name__": "__main__",
        }
        exec(compiled, namespace, namespace)
        if "result" not in namespace:
            raise ResultError(
                "Code finished without assigning a value to the variable 'result'."
            )
        result_json = _dump_result(namespace["result"])
        if len(result_json) > max_result_chars:
            raise ResultError(
                f"result is too large ({len(result_json)} characters); "
                f"the limit is {max_result_chars}. Return a smaller summary."
            )
        success = True
    except BaseException as exc:  # noqa: BLE001 - report every failure to the parent
        error = f"{type(exc).__name__}: {exc}"
        if len(error) > 600:
            error = error[:600] + "..."
        trace = traceback.format_exc()
        if len(trace) > 4000:
            trace = "..." + trace[-4000:]
    finally:
        sys.stdout = sys.__stdout__
        sys.stderr = sys.__stderr__

    payload: dict[str, object] = {
        "ok": success,
        "stdout": out_buffer.getvalue(),
        "stderr": err_buffer.getvalue(),
        "stdout_truncated": out_buffer.truncated,
        "stderr_truncated": err_buffer.truncated,
    }
    if success:
        payload["result"] = json.loads(result_json)
    else:
        payload["error"] = error
        payload["traceback"] = trace

    real_stdout.write(
        RESULT_MARKER + json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n"
    )
    real_stdout.flush()


if __name__ == "__main__":
    main()
