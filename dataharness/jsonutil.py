"""Small helpers for turning tool results into strict JSON."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from datetime import date, datetime, time
from decimal import Decimal
from typing import Any


def jsonable(value: Any) -> Any:
    """Convert common pandas/numpy/Python values to plain JSON types.

    NaN and infinity become ``None`` so strict JSON never contains them.
    Unknown objects fall back to ``str``; it is better than crashing a trace
    write, and callers that need strictness validate before returning results.
    """

    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Decimal):
        return float(value) if value.is_finite() else None
    if isinstance(value, (datetime, date, time)):
        return value.isoformat()
    if type(value).__name__ in {"NAType", "NaTType"}:
        return None

    module = type(value).__module__
    if module.startswith("numpy"):
        if hasattr(value, "tolist"):
            return jsonable(value.tolist())
        if hasattr(value, "item"):
            return jsonable(value.item())

    if isinstance(value, Mapping):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [jsonable(item) for item in value]

    return str(value)


def json_dumps(value: Any, *, indent: int | None = None) -> str:
    """Serialize a value as strict JSON (no NaN/Infinity)."""

    return json.dumps(
        jsonable(value),
        ensure_ascii=False,
        allow_nan=False,
        indent=indent,
    )
