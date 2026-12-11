"""Artifacts behind the non-joblib scoring engines: the fitted OLS/Ridge families, the NLR
constitutive equations and the native boosted GBDT models (``models/boosted_out``), plus the
Champion plan and its feature importances. Loaders are cached per process."""

import json
import os

import numpy as np
import streamlit as st

from core import paths
from core.mill_config import TARGET_LABEL


@st.cache_resource(show_spinner=False)
def linear_families(mill):
    path = os.path.join(paths.REPO_ROOT, "models", "linear_families.json")
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh).get(mill, {})
    except (OSError, ValueError):
        return {}


@st.cache_resource(show_spinner=False)
def nlr_models(mill):
    path = os.path.join(paths.REPO_ROOT, "models", "nlr_models.json")
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh).get(mill, {})
    except (OSError, ValueError):
        return {}


@st.cache_resource(show_spinner=False)
def boosted_index(mill):
    """Which boosted artifacts exist for this route, and their holdout scores."""
    base = os.path.join(paths.REPO_ROOT, "models", "boosted_out")
    try:
        with open(os.path.join(base, "boosted_metrics.json"), "r", encoding="utf-8") as fh:
            metrics = json.load(fh)
    except (OSError, ValueError):
        return {}
    index = {}
    for key, meta in metrics.items():
        m, target, family = key.split("|")
        if m == mill:
            index.setdefault(family, {})[target] = meta
    return index


@st.cache_resource(show_spinner=False)
def boosted_model(mill, family, target):
    base = os.path.join(paths.REPO_ROOT, "models", "boosted_out")
    stem = os.path.join(base, f"{mill}_{target}_{family}")
    try:
        if family == "xgb":
            from xgboost import XGBRegressor
            model = XGBRegressor()
            model.load_model(stem + ".ubj")
        elif family == "lgbm":
            import lightgbm as lgb
            model = lgb.Booster(model_file=stem + ".txt")
        else:
            from catboost import CatBoostRegressor
            model = CatBoostRegressor()
            model.load_model(stem + ".cbm")
        return model
    except Exception:
        return None


@st.cache_resource(show_spinner=False)
def champion_plan(mill):
    """Determines the champion model family (by grouped-CV R2, else holdout R2) and holdout stats per target.

    Targets without a boosted artifact get None here; predict_champion then falls back
    to the shipped joblib bundle and reports the leaderboard's own numbers. Never
    invent a score for a target the artifacts cannot back.
    """
    index = boosted_index(mill)
    plan = {}
    for target in TARGET_LABEL[mill]:
        present = [fam for fam in ("cat", "xgb", "lgbm") if fam in index and target in index[fam]]
        # Champion = highest grouped-CV R2 when every family of the target carries it (a single
        # 80/20 holdout is noise on the small-n targets); otherwise the holdout R2. Ties at the
        # stored precision keep the cat, xgb, lgbm order (first one wins, strict >).
        use_cv = bool(present) and all(index[fam][target].get("cv_r2") is not None for fam in present)
        key = "cv_r2" if use_cv else "r2"
        best_fam, best_score = None, -999.0
        for fam in present:
            score = round(float(index[fam][target].get(key, -999.0)), 4)
            if score > best_score:
                best_score, best_fam = score, fam
        if best_fam is not None:
            meta = index[best_fam][target]
            plan[target] = {"family": best_fam, "r2": float(meta.get("r2", -999.0)),
                            "rmse": float(meta.get("rmse", 0.0)),
                            "cv_r2": (float(meta["cv_r2"]) if meta.get("cv_r2") is not None else None)}
        else:
            plan[target] = None
    return plan


def _importance_array(value):
    """Accept only a 1-D numeric, finite, non-empty array; anything else is unusable."""
    try:
        arr = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        return None
    if arr.ndim != 1 or arr.size == 0 or not np.isfinite(arr).all():
        return None
    return arr


def _read_importances(model):
    """First usable importance array a native model exposes, or None.

    CatBoost's sklearn shim exposes feature_importances_ but raises on models loaded
    from .cbm: numpy swallows that raise and hands back a 0-d object array, so each
    accessor's output is validated and an unusable one falls through to the next.
    """
    for accessor in ("feature_importances_", "get_feature_importance", "feature_importance"):
        try:
            value = getattr(model, accessor)
            arr = _importance_array(value() if callable(value) else value)
        except Exception:
            continue
        if arr is not None:
            return arr
    return None


@st.cache_data(show_spinner=False)
def champion_importances(mill):
    """Split importances computed from the shipped champion artifacts, per target.

    Reads whatever importance API the native model exposes (sklearn-style
    feature_importances_, CatBoost's get_feature_importance, LightGBM's Booster
    feature_importance) and normalises to a share of total. A target whose artifact
    exposes nothing usable is left out of the dict entirely, so the UI never has to
    invent a number.
    """
    plan = champion_plan(mill)
    out = {}
    for target, cfg in plan.items():
        fam = (cfg or {}).get("family")
        if fam not in ("cat", "xgb", "lgbm"):
            continue
        model = boosted_model(mill, fam, target)
        if model is None:
            continue
        raw = _read_importances(model)
        if raw is None:
            continue
        cols = boosted_index(mill).get(fam, {}).get(target, {}).get("features")
        if cols is None or len(cols) != raw.size or raw.size == 0:
            continue
        if not np.isfinite(raw).all() or raw.sum() <= 0:
            continue
        shares = raw / raw.sum()
        out[target] = sorted(zip(cols, shares.tolist()), key=lambda pair: pair[1])
    return out
