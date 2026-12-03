"""Recursive JSON sanitizer converting numpy/pandas values into clean JSON-safe Python primitives."""

import math
from typing import Any

import numpy as np
import pandas as pd


def sanitize_json(obj: Any) -> Any:
    """Convert NaN/Inf -> None, numpy scalars/arrays -> Python primitives/lists, DataFrames -> records."""
    if obj is None or isinstance(obj, (str, bool)):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return [sanitize_json(x) for x in obj.tolist()]
    if isinstance(obj, pd.DataFrame):
        return [sanitize_json(rec) for rec in obj.to_dict(orient="records")]
    if isinstance(obj, pd.Series):
        return {str(k): sanitize_json(v) for k, v in obj.to_dict().items()}
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [sanitize_json(v) for v in obj]
    if hasattr(obj, "item") and callable(obj.item):
        try:
            return sanitize_json(obj.item())
        except Exception:
            pass
    return obj
