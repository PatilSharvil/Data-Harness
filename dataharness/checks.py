"""Deterministic checks over an answer, its tool evidence and the loaded data.

The checks never call a model. They turn the evidence collected during a run
into a small set of pass / warn / fail results and a deterministic verdict:

- ``verified``: every check passed.
- ``needs_review``: no failures, but at least one warning.
- ``rejected``: at least one check failed. The graph may send the answer back
  to the model for repair when repair is enabled and budget remains.
- ``unchecked``: checks were disabled for the run.
"""

from __future__ import annotations

import math
import re
from typing import Any

from dataharness.dataset import Dataset

DATA_TOOLS = frozenset({"profile_data", "run_sql", "run_python", "make_chart"})

_NUMBER_RE = re.compile(
    r"(?<![\w./-])"
    r"(?P<sign>-)?"
    r"(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"(?P<percent>\s*(?:%|percent\b))?"
    r"(?![\w/-])"
    r"(?!\.\d)",
    re.IGNORECASE,
)
_STRICT_NUMBER_RE = re.compile(r"^-?\d+(?:\.\d+)?$")
_STATISTICAL_RE = re.compile(
    r"\b("
    r"p-?values?|statistically\s+significant|significance|"
    r"correlat(?:ion|ed|ate)|confidence\s+interval|regression|"
    r"t-?tests?|hypothesis\s+test"
    r")\b",
    re.IGNORECASE,
)
_DISCLOSURE_WORDS = (
    "missing",
    "duplicate",
    "null",
    "blank",
    "drop",
    "exclud",
    "truncat",
    "limit",
    "partial",
    "incomplete",
    "caveat",
    "clean",
)


def extract_numeric_claims(text: str) -> list[dict[str, Any]]:
    """Pull number-like claims out of prose.

    Hyphenated identifiers (``chart-1``) and dates (``2026-01-05``) are skipped
    so they are not mistaken for quantitative claims.
    """

    claims: list[dict[str, Any]] = []
    for match in _NUMBER_RE.finditer(text or ""):
        raw_number = match.group("num")
        plain = raw_number.replace(",", "")
        try:
            value = float(plain)
        except ValueError:  # pragma: no cover - regex only matches digits
            continue
        if match.group("sign"):
            value = -value
        claims.append(
            {
                "raw": match.group(0).strip(),
                "value": value,
                "is_percent": bool(match.group("percent")),
                "is_integer": "." not in plain,
            }
        )
    return claims


def collect_numeric_values(value: Any) -> list[float]:
    """Recursively collect finite numbers from tool results."""

    numbers: list[float] = []

    def visit(item: Any) -> None:
        if isinstance(item, bool) or item is None:
            return
        if isinstance(item, (int, float)):
            if math.isfinite(item):
                numbers.append(float(item))
            return
        if isinstance(item, str):
            text = item.strip()
            if _STRICT_NUMBER_RE.match(text):
                try:
                    parsed = float(text)
                except ValueError:  # pragma: no cover
                    return
                if math.isfinite(parsed):
                    numbers.append(parsed)
            return
        if isinstance(item, dict):
            for child in item.values():
                visit(child)
            return
        if isinstance(item, (list, tuple)):
            for child in item:
                visit(child)

    visit(value)
    return numbers


def _matches(
    claim: dict[str, Any], value: float, *, allow_scaled_percent: bool = True
) -> bool:
    target = float(claim["value"])
    candidates = [value]
    if claim["is_percent"] and allow_scaled_percent:
        candidates.append(value * 100.0)
    abs_tol = 0.5 if claim["is_integer"] else 0.005
    for candidate in candidates:
        if math.isclose(target, candidate, rel_tol=0.005, abs_tol=abs_tol):
            return True
    return False


def _check(
    name: str, status: str, detail: str, *, data: dict[str, Any] | None = None
) -> dict[str, Any]:
    return {
        "name": name,
        "status": status,
        "detail": detail,
        "data": data or {},
    }


def _check_analysis_performed(evidence: list[dict[str, Any]]) -> dict[str, Any]:
    used = sorted(
        {
            str(item.get("tool"))
            for item in evidence
            if item.get("ok", True) and item.get("tool") in DATA_TOOLS
        }
    )
    if not used:
        return _check(
            "analysis_performed",
            "fail",
            "The final answer was submitted without a successful data-analysis tool call.",
            data={"tools": []},
        )
    return _check(
        "analysis_performed",
        "pass",
        "Evidence came from: " + ", ".join(used) + ".",
        data={"tools": used},
    )


def _check_numeric_grounding(
    question: str, answer: str, evidence: list[dict[str, Any]]
) -> dict[str, Any]:
    claims = extract_numeric_claims(answer)
    if not claims:
        return _check(
            "numeric_grounding",
            "pass",
            "The answer makes no numeric claims to verify.",
            data={"claims": []},
        )

    allowed: list[float] = []
    for item in evidence:
        if not item.get("ok", True):
            continue
        allowed.extend(collect_numeric_values(item.get("result")))
    # Numbers the user supplied in the question may be repeated in the answer.
    allowed.extend(claim["value"] for claim in extract_numeric_claims(question))

    ungrounded: list[dict[str, Any]] = []
    for claim in claims:
        if not any(_matches(claim, value) for value in allowed):
            ungrounded.append({"raw": claim["raw"], "value": claim["value"]})

    if ungrounded:
        raws = ", ".join(item["raw"] for item in ungrounded[:10])
        return _check(
            "numeric_grounding",
            "fail",
            f"{len(ungrounded)} numeric claim(s) do not appear in any tool result: {raws}. "
            "Compute derived numbers with a tool or remove them.",
            data={
                "claims": claims,
                "ungrounded": ungrounded,
                "grounded_count": len(claims) - len(ungrounded),
            },
        )
    return _check(
        "numeric_grounding",
        "pass",
        f"All {len(claims)} numeric claim(s) match values returned by tools.",
        data={"claims": claims, "ungrounded": [], "grounded_count": len(claims)},
    )


def _check_statistical_support(
    answer: str, assumptions: list[str], evidence: list[dict[str, Any]]
) -> dict[str, Any]:
    text = "\n".join([answer, *assumptions])
    terms = sorted({match.group(0).lower() for match in _STATISTICAL_RE.finditer(text)})
    if not terms:
        return _check(
            "statistical_support",
            "pass",
            "The answer makes no statistical or inferential claims.",
            data={"terms": []},
        )
    has_python = any(
        item.get("tool") == "run_python" and item.get("ok", True) for item in evidence
    )
    if not has_python:
        return _check(
            "statistical_support",
            "fail",
            "The answer makes statistical claims ("
            + ", ".join(terms)
            + ") without a successful run_python analysis. Use run_python, or remove "
            "the statistical claim.",
            data={"terms": terms, "run_python": False},
        )
    return _check(
        "statistical_support",
        "pass",
        "Statistical claims are backed by a run_python analysis.",
        data={"terms": terms, "run_python": True},
    )


def _check_charts(charts: list[dict[str, Any]], run_dir: Any) -> dict[str, Any]:
    if not charts:
        return _check(
            "charts_exist",
            "pass",
            "No charts are attached to the answer.",
            data={"charts": []},
        )
    missing: list[str] = []
    verified: list[str] = []
    for chart in charts:
        chart_id = str(chart.get("chart_id", ""))
        relative = str(chart.get("path", ""))
        path = run_dir / relative
        try:
            valid = path.is_file() and path.stat().st_size > 0
        except OSError:
            valid = False
        if valid:
            verified.append(chart_id)
        else:
            missing.append(chart_id or relative or "<unknown>")
    if missing:
        return _check(
            "charts_exist",
            "fail",
            "Attached chart file(s) are missing or empty: " + ", ".join(missing) + ".",
            data={"verified": verified, "missing": missing},
        )
    return _check(
        "charts_exist",
        "pass",
        f"All {len(verified)} attached chart file(s) exist.",
        data={"verified": verified, "missing": []},
    )


def _check_data_quality(
    dataset: Dataset,
    answer: str,
    assumptions: list[str],
) -> dict[str, Any]:
    missing_cells = 0
    duplicate_rows = 0
    rows = 0
    for table in dataset.tables.values():
        frame = table.frame
        rows += int(len(frame))
        missing_cells += int(frame.isna().to_numpy().sum())
        duplicate_rows += int(frame.duplicated().sum())

    if missing_cells == 0 and duplicate_rows == 0:
        return _check(
            "data_quality",
            "pass",
            f"No missing cells or duplicate rows in {rows} loaded row(s).",
            data={
                "rows": rows,
                "missing_cells": 0,
                "duplicate_rows": 0,
                "disclosed": True,
            },
        )

    text = "\n".join([answer, *assumptions]).lower()
    disclosed = any(word in text for word in _DISCLOSURE_WORDS)
    detail = (
        f"Loaded tables have {missing_cells} missing cell(s) and {duplicate_rows} "
        f"duplicate row(s)."
    )
    if disclosed:
        return _check(
            "data_quality",
            "pass",
            detail + " The answer or assumptions note this.",
            data={
                "rows": rows,
                "missing_cells": missing_cells,
                "duplicate_rows": duplicate_rows,
                "disclosed": True,
            },
        )
    return _check(
        "data_quality",
        "warn",
        detail + " The answer and assumptions do not mention missing values or duplicates.",
        data={
            "rows": rows,
            "missing_cells": missing_cells,
            "duplicate_rows": duplicate_rows,
            "disclosed": False,
        },
    )


def _check_output_limits(
    evidence: list[dict[str, Any]], answer: str, assumptions: list[str]
) -> dict[str, Any]:
    issues: list[str] = []
    for item in evidence:
        tool = str(item.get("tool", "tool"))
        result = item.get("result")
        if not isinstance(result, dict):
            continue
        if item.get("truncated"):
            issues.append(f"{tool} output was truncated before reaching the model")
        if result.get("truncated") is True:
            issues.append(f"{tool} result was capped by the row limit")
        if result.get("rows_dropped", 0):
            issues.append(f"{tool} dropped {result['rows_dropped']} row(s) with missing values")
        if result.get("stdout_truncated") or result.get("stderr_truncated"):
            issues.append(f"{tool} output was truncated")

    if not issues:
        return _check(
            "output_limits",
            "pass",
            "No tool output was truncated or dropped rows.",
            data={"issues": []},
        )

    text = "\n".join([answer, *assumptions]).lower()
    disclosed = any(word in text for word in _DISCLOSURE_WORDS)
    unique_issues = list(dict.fromkeys(issues))
    if disclosed:
        return _check(
            "output_limits",
            "pass",
            "Partial results were disclosed: " + "; ".join(unique_issues) + ".",
            data={"issues": unique_issues, "disclosed": True},
        )
    return _check(
        "output_limits",
        "warn",
        "Some outputs were partial and this was not disclosed: "
        + "; ".join(unique_issues)
        + ".",
        data={"issues": unique_issues, "disclosed": False},
    )


def evaluate_checks(
    *,
    question: str,
    dataset: Dataset,
    answer: str,
    assumptions: list[str],
    charts: list[dict[str, Any]],
    evidence: list[dict[str, Any]],
    run_dir: Any,
) -> dict[str, Any]:
    """Run all deterministic checks and return checks plus a verdict."""

    checks = [
        _check_analysis_performed(evidence),
        _check_numeric_grounding(question, answer, evidence),
        _check_statistical_support(answer, assumptions, evidence),
        _check_charts(charts, run_dir),
        _check_data_quality(dataset, answer, assumptions),
        _check_output_limits(evidence, answer, assumptions),
    ]
    failed = [check["name"] for check in checks if check["status"] == "fail"]
    warned = [check["name"] for check in checks if check["status"] == "warn"]
    if failed:
        verdict = "rejected"
    elif warned:
        verdict = "needs_review"
    else:
        verdict = "verified"
    return {
        "verdict": verdict,
        "checks": checks,
        "failed": failed,
        "warnings": warned,
    }
