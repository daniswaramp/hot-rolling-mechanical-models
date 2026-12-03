"""Pure-Python in-app refit engine with melt-grouped GroupShuffleSplit and .joblib serialization."""

from datetime import datetime
import io
import os
import sys

import joblib
import numpy as np
import pandas as pd

APP_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "app")
REPO_ROOT = os.path.dirname(APP_DIR)
for _p in (APP_DIR, REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import model_loader as ml  # noqa: E402

from api.core.physics_ext import feature_matrix, prepare_frame  # noqa: E402
from api.core.specs import TARGET_LABEL, spec_map  # noqa: E402


def run_retrain(mill: str, frame: pd.DataFrame, target_col: str, family: str, test_share: float = 0.2):
    """Fit Ridge, Random forest, or XGBoost on an uploaded campaign sheet.

    Returns (result_dict, joblib_bytes). Raises ValueError on invalid schema/row counts.
    """
    missing_inputs = [c for c in spec_map(mill) if c not in frame.columns]
    if missing_inputs:
        raise ValueError(
            "These input columns are missing from the sheet: " + ", ".join(missing_inputs)
        )
    if len(frame) > 50000:
        raise ValueError(f"{len(frame):,} rows is above the 50,000-row limit for an interactive refit.")
    if target_col not in frame.columns:
        raise ValueError(f"Target column {target_col!r} not found in sheet.")

    y = pd.to_numeric(frame[target_col], errors="coerce")
    lowered = target_col.lower()
    if "pct" in lowered or lowered.startswith("el"):
        lo, hi = 0.0, 70.0
    elif "impact" in lowered or "charpy" in lowered:
        lo, hi = 0.0, 500.0
    else:
        lo, hi = 100.0, 1500.0
    plausible = y.between(lo, hi)
    dropped = int((y.notna() & ~plausible).sum())
    ok = y.notna() & plausible
    if ok.sum() < 120:
        raise ValueError(f"Only {int(ok.sum())} usable measured rows (minimum 120 required).")

    X = feature_matrix(mill, prepare_frame(mill, frame.loc[ok])).fillna(0.0)
    y = y[ok]
    groups = frame.loc[ok, "Heat_ID"] if "Heat_ID" in frame else pd.Series(np.arange(ok.sum()))

    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import GroupShuffleSplit, train_test_split
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from xgboost import XGBRegressor

    if groups.nunique() > 50:
        tr, te = next(GroupShuffleSplit(n_splits=1, test_size=test_share, random_state=42).split(X, y, groups))
        split_note = f"grouped by Heat_ID · {groups.nunique():,} melts"
    else:
        tr, te = train_test_split(np.arange(len(y)), test_size=test_share, random_state=42)
        split_note = "random row split (<=50 distinct Heat_ID; R² may be optimistic)"

    if family == "Ridge":
        model = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 20)))
    elif family == "Random forest":
        model = RandomForestRegressor(n_estimators=300, min_samples_leaf=2, n_jobs=-1, random_state=42)
    elif family == "XGBoost":
        model = XGBRegressor(
            n_estimators=500, max_depth=5, learning_rate=0.04,
            subsample=0.85, colsample_bytree=0.85, tree_method="hist",
            n_jobs=-1, random_state=42,
        )
    else:
        raise ValueError(f"Unsupported retrain model family: {family!r}")

    model.fit(X.iloc[tr], y.iloc[tr])
    pred = model.predict(X.iloc[te])
    denom = float(((y.iloc[te] - y.iloc[te].mean()) ** 2).sum())
    r2 = float(1.0 - ((y.iloc[te] - pred) ** 2).sum() / denom) if denom > 0 else 0.0
    rmse = float(np.sqrt(((y.iloc[te] - pred) ** 2).mean()))

    lb = ml.get_leaderboard_data(mill)
    first_key = list(TARGET_LABEL[mill])[0]
    ref_r2 = None
    if not lb.empty and "Target" in lb.columns:
        ref_row = lb[lb["Target"] == first_key]
        if not ref_row.empty and "Final_Val_R2" in ref_row.columns and pd.notna(ref_row["Final_Val_R2"].values[0]):
            ref_r2 = float(ref_row["Final_Val_R2"].values[0])

    buf = io.BytesIO()
    joblib.dump(
        {"model": model, "feature_names": list(X.columns), "target": target_col,
         "mill": mill, "holdout_r2": r2},
        buf,
    )
    entry = {
        "when": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "mill": mill,
        "target": target_col,
        "model": family,
        "rows": int(len(y)),
        "melts": int(groups.nunique()),
        "r2": round(r2, 3),
        "rmse": round(rmse, 2),
        "split": split_note,
    }
    meta = {
        **entry,
        "holdout_r2": r2,
        "holdout_rmse": rmse,
        "ref_r2": ref_r2,
        "dropped_outliers": dropped,
        "outlier_bounds": [lo, hi],
    }
    return meta, buf.getvalue()
