"""Pure-Python Monte Carlo capability resampling, template generation, and batch notes."""

import io
import math
import os
import sys

import numpy as np
import pandas as pd

APP_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "app")
REPO_ROOT = os.path.dirname(APP_DIR)
for _p in (APP_DIR, REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import explainer  # noqa: E402

from api.core.physics_ext import _sync_tb_thickness_frame  # noqa: E402
from api.core.scoring import get_target_interval_half, score_frame  # noqa: E402
from api.core.specs import SPECS, TARGET_LABEL  # noqa: E402


def template_bytes(mill):
    cols = [row[1] for row in SPECS[mill]]
    blank = pd.DataFrame([{c: row[6] for c, row in zip(cols, SPECS[mill])}])
    buf = io.BytesIO()
    blank.to_excel(buf, index=False, engine="openpyxl")
    return buf.getvalue()


def retrain_template_bytes(mill):
    cols = ["Heat_ID"] + [row[1] for row in SPECS[mill]] + ["Measured"]
    row = {"Heat_ID": "HEAT-0001", "Measured": ""}
    row.update({row_[1]: row_[6] for row_ in SPECS[mill]})
    buf = io.BytesIO()
    pd.DataFrame([row], columns=cols).to_excel(buf, index=False, engine="openpyxl")
    return buf.getvalue()


def capability_resample(mill, raw, target, lsl, usl, samples, bands,
                        engine="Champion GBDT (Recommended)", scorer=None):
    """Monte-Carlo capability study over the drifting band, as one plain result dict."""
    label, unit = TARGET_LABEL[mill].get(target, (target, ""))
    bands = {str(key): float(band) for key, band in (bands or {}).items()}
    samples = max(int(samples), 1)
    lsl, usl = float(lsl), float(usl)
    blank = {
        "error": None, "points": pd.DataFrame(), "scored": np.array([], dtype=float),
        "mean": np.nan, "sd": np.nan, "cp": np.nan, "cpk": np.nan, "oos": np.nan,
        "sigma_model": np.nan, "cpk_total": np.nan, "target": target, "unit": unit,
        "lsl": lsl, "usl": usl, "bands": dict(bands), "n_points": 0,
    }

    rng = np.random.default_rng(42)
    frame = pd.DataFrame([dict(raw) for _ in range(samples)])
    band_items = list(bands.items())
    if len(band_items) >= 2:
        thermal_keys = {
            "FM_Temp_Before_Rolling", "FM_Finish_Temp", "ACC_Temp_Post_Laminar",
            "Temp_Transfer_Bar_C", "Temp_FT_Avg_C", "Temp_CT_Top_C", "Temp_CT_Bot_C",
        } | {row[1] for row in SPECS.get(mill, ()) if row[3] == "C"}
        keys = [k for k, _ in band_items]
        d = len(keys)
        corr = np.eye(d, dtype=float)
        for i in range(d):
            for j in range(i + 1, d):
                rho = 0.55 if (keys[i] in thermal_keys and keys[j] in thermal_keys) else 0.30
                corr[i, j] = rho
                corr[j, i] = rho
        chol = np.linalg.cholesky(corr)
        z = rng.standard_normal((samples, d)) @ chol.T
        erf_vec = np.frompyfunc(math.erf, 1, 1)
        u = 0.5 * (1.0 + erf_vec(z / math.sqrt(2.0)).astype(float))
        u = np.clip(u, 0.0, 1.0)
        for idx, (key, band) in enumerate(band_items):
            centre = float(raw[key])
            frame[key] = centre + (2.0 * u[:, idx] - 1.0) * band
    else:
        for key, band in band_items:
            centre = float(raw[key])
            frame[key] = rng.uniform(centre - band, centre + band, samples)
    _sync_tb_thickness_frame(mill, frame, bands.keys(), raw_has_ratio=("TB_Ratio" in raw))
    score_fn = scorer or score_frame
    scored_frame = score_fn(mill, frame, engine=engine)
    if target not in scored_frame.columns:
        return dict(
            blank,
            error=f"{label} cannot be scored with the {engine} engine "
                  "(no linear fit clears the R² floor for it). Switch engine or property.",
        )
    scored_all = np.asarray(pd.to_numeric(scored_frame[target], errors="coerce"), dtype=float)
    keep = np.isfinite(scored_all)
    scored = scored_all[keep]
    if scored.size < 30:
        return dict(blank, error="Too few scoring points came back: widen the band or change property.")
    points = frame.loc[keep, [key for key in bands if key in frame.columns]].reset_index(drop=True)

    mean, sd = float(np.mean(scored)), float(np.std(scored, ddof=1))
    cp = (usl - lsl) / (6 * sd) if sd > 0 else float("inf")
    cpk = min(usl - mean, mean - lsl) / (3 * sd) if sd > 0 else float("inf")
    oos = float(np.mean((scored < lsl) | (scored > usl)) * 100)
    sigma_model = get_target_interval_half(mill, target) / 1.96
    sigma_total = float(np.sqrt(sd ** 2 + sigma_model ** 2))
    cpk_total = min(usl - mean, mean - lsl) / (3 * sigma_total) if sigma_total > 0 else float("inf")

    return {
        "error": None, "points": points, "scored": scored, "mean": mean, "sd": sd,
        "cp": float(cp), "cpk": float(cpk), "oos": oos, "sigma_model": float(sigma_model),
        "cpk_total": float(cpk_total), "target": target, "unit": unit,
        "lsl": lsl, "usl": usl, "bands": dict(bands), "n_points": int(scored.size),
    }


def _batch_frame_notes(mill, frame):
    notes = []
    check_frame = frame
    tb_col = "TB_Thickness_mm" if mill == "Plate" else "TB_Thick_mm"
    gauge_col = "Plate_T_mm" if mill == "Plate" else "Coil_T_mm"
    if tb_col not in check_frame.columns and "TB_Ratio" in check_frame.columns and gauge_col in check_frame.columns:
        check_frame = frame.copy()
        check_frame[tb_col] = (
            pd.to_numeric(check_frame["TB_Ratio"], errors="coerce")
            * pd.to_numeric(check_frame[gauge_col], errors="coerce")
        )
    domain = explainer.get_applicability_domain().get(mill, {})
    if domain:
        outside = pd.Series(0, index=check_frame.index)
        for param, bounds in domain.items():
            if param not in check_frame.columns:
                continue
            p01, p99 = bounds.get("p01"), bounds.get("p99")
            if p01 is None or p99 is None:
                continue
            values = pd.to_numeric(check_frame[param], errors="coerce")
            outside = outside + ((values < p01) | (values > p99)).fillna(False).astype(int)
        ood_rows = int((outside > 0).sum())
        if ood_rows:
            notes.append((
                "warning",
                f"{ood_rows:,} of {len(frame):,} rows sit outside the "
                f"historical P01–P99 envelope on at least one input: those "
                f"predictions are extrapolation and should be read as such.",
            ))

    chem_cols = [c for c in frame.columns if c.startswith("Chem_")]
    if chem_cols:
        blank_chem = int(frame[chem_cols].isna().all(axis=1).sum())
        if blank_chem:
            notes.append((
                "warning",
                f"{blank_chem:,} row(s) carry no chemistry at all: every "
                f"element was imputed, so those predictions describe a "
                f"hypothetical heat, not one you measured. Fill the "
                f"chemistry columns before certifying anything.",
            ))
    return notes
