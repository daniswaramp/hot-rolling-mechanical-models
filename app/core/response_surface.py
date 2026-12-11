"""Response-surface helpers: sweep-frame synchronisation, the out-of-distribution mask, iso-lines
against a specification, the header-sweep monotone guardrail and the cached 1-D slice scorer."""

import numpy as np
import pandas as pd
import streamlit as st

from core import optimizer
from core import physics
from core import scoring
from core import spec_checker as sc


def iso_line_value(mill, label, target, thickness, rolling_type="AR"):
    """Spec-required minimum for `target` at a merged spec+grade tier (pure helper).

    Resolves the picker label ("ASTM A 572 50") through spec_checker.spec_grade_options and
    reads the tier's requirements via optimizer.spec_requirements (chemistry=None: the limit
    itself does not depend on the candidate chemistry). Returns float(required) for the
    FIRST min-type requirement of the drawn target, or None when the tier is unmatched or
    carries no min-type requirement for it. Max-type ceilings (CE, S, P, and range specs'
    upper TS bounds) are deliberately skipped: an iso-line of a ceiling is drawn as a
    "keep-out" region, not a spec floor, and the overlay targets floor compliance only.
    """
    _labels, lookup = sc.spec_grade_options()
    pair = lookup.get(label)
    if pair is None:
        return None
    spec, grade = pair
    try:
        reqs, _info = optimizer.spec_requirements(spec, grade, float(thickness), mill,
                                                  rolling_type=rolling_type, chemistry=None)
    except Exception:  # noqa: BLE001 - a malformed workbook row must never break the surface
        return None
    for req in reqs:
        if req.get("key") == target and req.get("direction") == "min":
            try:
                val = float(req.get("required"))
            except (TypeError, ValueError):
                continue
            if np.isfinite(val):
                return val
    return None


def _sync_tb_thickness_frame(mill, frame, swept_keys, raw_has_ratio=False):
    """Update derived transfer-bar thickness when sweeping TB_Ratio or gauge."""
    gauge_col = "Plate_T_mm" if mill == "Plate" else "Coil_T_mm"
    tb_col = "TB_Thickness_mm" if mill == "Plate" else "TB_Thick_mm"
    swept = set(swept_keys or ())
    if "TB_Ratio" in frame.columns and gauge_col in frame.columns and (
        "TB_Ratio" in swept or (gauge_col in swept and raw_has_ratio)
    ):
        frame[tb_col] = (
            pd.to_numeric(frame["TB_Ratio"], errors="coerce")
            * pd.to_numeric(frame[gauge_col], errors="coerce")
        )
    return frame


def surface_ood_mask(mill, xs, ys, x_key, y_key, base):
    """Out-of-envelope boolean mask over the 2-D contour grid (pure helper).

    True where a grid point sweeps either axis outside the historical P01-P99 envelope of
    models/applicability_domain.json — the same source view_simulator checks through
    explainer.check_applicability_domain / optimizer.ood_mask. All-False when the domain
    carries no usable entry for the swept axes, so callers can skip the shading silently.
    """
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    nx, ny = len(xs), len(ys)
    frame = pd.DataFrame([dict(base) for _ in range(nx * ny)])
    frame[x_key] = np.repeat(xs, ny)
    frame[y_key] = np.tile(ys, nx)
    has_ratio = "TB_Ratio" in (base or {})
    _sync_tb_thickness_frame(mill, frame, (x_key, y_key), raw_has_ratio=has_ratio)
    ood_keys = [x_key, y_key]
    gauge_col = "Plate_T_mm" if mill == "Plate" else "Coil_T_mm"
    tb_col = "TB_Thickness_mm" if mill == "Plate" else "TB_Thick_mm"
    if tb_col in frame.columns and ("TB_Ratio" in (x_key, y_key) or (gauge_col in (x_key, y_key) and has_ratio)):
        ood_keys.append(tb_col)
    mask = optimizer.ood_mask(mill, frame, ood_keys)
    return mask.to_numpy(dtype=bool).reshape(nx, ny)


HEADER_SWEEP_SIGN = {"TS_BN": 1, "YS_BN": 1, "EL_BN": -1, "TS_AN": -1, "YS_AN": -1,
                     "EL_AN": 1, "Impact_0C": 1, "Impact_m20C": 1, "Impact_m40C": 1}


def monotone_guardrail(scores, x_key, mill):
    """Isotonic correction of a header sweep: residual GBDT tree noise removed per
    physically-defensible sign. Targets with an ambiguous sign are left untouched."""
    if mill != "Plate" or x_key != "ACC_Laminar_Header":
        return scores
    from scipy.optimize import isotonic_regression
    out = scores.copy()
    for key, sign in HEADER_SWEEP_SIGN.items():
        if key not in out.columns:
            continue
        y = pd.to_numeric(out[key], errors="coerce").to_numpy(dtype=float)
        fit = isotonic_regression(y, increasing=(sign > 0))
        out[key] = fit.x if hasattr(fit, "x") else fit
    return out


@st.cache_data(show_spinner=False)
def _slice_scores(mill, x_key, xs, engine, raw_tuple, couple_post=False):
    """One vectorised pass: sweep X, hold everything else, score every target."""
    raw_dict = dict(raw_tuple)
    frame = pd.DataFrame([raw_dict for _ in range(len(xs))])
    frame[x_key] = np.asarray(xs, dtype=float)
    _sync_tb_thickness_frame(mill, frame, (x_key,), raw_has_ratio=("TB_Ratio" in raw_dict))
    if mill == "Plate" and couple_post and x_key == "ACC_Laminar_Header":
        frame["ACC_Temp_Post_Laminar"] = physics.post_laminar_temp(
            frame["FM_Finish_Temp"], frame[x_key], frame["Plate_T_mm"],
            width=frame["Plate_W_mm"] if "Plate_W_mm" in frame.columns else None,
            speed=(frame[physics.LAMINAR_SPEED_KEY]
                   if physics.LAMINAR_SPEED_KEY in frame.columns else None))
    scores = scoring.score_frame(mill, frame, engine=engine)
    return monotone_guardrail(scores, x_key, mill)
