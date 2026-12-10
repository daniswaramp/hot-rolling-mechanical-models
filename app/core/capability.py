"""Monte-Carlo capability study (Cp / Cpk) as one plain, seeded result dict. Pure apart from
``scoring.score_frame``; the Capability tab and the Modal function run this same body."""

import math

import numpy as np
import pandas as pd

from core import response_surface
from core import scoring
from core.mill_config import SPECS, TARGET_LABEL


def capability_resample(mill, raw, target, lsl, usl, samples, bands,
                        engine="Champion GBDT (Recommended)"):
    """Monte-Carlo capability study over the drifting band, as one plain result dict.

    Resamples each named input uniformly inside ± band, scores every sampled schedule
    through the mill's feature module, and returns the capability summary. It is pure
    apart from score_frame (no Streamlit calls), so the Capability tab and the Modal
    function in modal_app.py run this same body: the reported Cp/Cpk cannot drift between
    the local and the remote path. The RNG is seeded, so the sampled schedule is identical
    wherever the study runs.

    Keys: error (str or None), points (the sampled inputs that scored, one column per
    band), scored (the scored values), mean, sd, cp, cpk, oos (out-of-spec percent),
    sigma_model, cpk_total, target, unit, lsl, usl, bands, n_points.
    """
    label, unit = TARGET_LABEL[mill].get(target, (target, ""))
    bands = {str(key): float(band) for key, band in (bands or {}).items()}
    samples = max(int(samples), 1)
    lsl, usl = float(lsl), float(usl)
    blank = {"error": None, "points": pd.DataFrame(), "scored": np.array([], dtype=float),
             "mean": np.nan, "sd": np.nan, "cp": np.nan, "cpk": np.nan, "oos": np.nan,
             "sigma_model": np.nan, "cpk_total": np.nan, "target": target, "unit": unit,
             "lsl": lsl, "usl": usl, "bands": dict(bands), "n_points": 0}

    rng = np.random.default_rng(42)
    frame = pd.DataFrame([dict(raw) for _ in range(samples)])
    band_items = list(bands.items())
    if len(band_items) >= 2:
        # Gaussian copula so co-varying mill temperatures (rho=0.55) and process/chemistry
        # variables (rho=0.30) drift together while preserving exact uniform [-band, +band] marginals.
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
    response_surface._sync_tb_thickness_frame(mill, frame, bands.keys(), raw_has_ratio=("TB_Ratio" in raw))
    scored_frame = scoring.score_frame(mill, frame, engine=engine)
    if target not in scored_frame.columns:
        return dict(blank, error=f"{label} cannot be scored with the {engine} engine "
                                 "(no linear fit clears the R² floor for it). Switch engine "
                                 "or property.")
    scored_all = np.asarray(pd.to_numeric(scored_frame[target], errors="coerce"), dtype=float)
    keep = np.isfinite(scored_all)
    scored = scored_all[keep]
    if scored.size < 30:
        return dict(blank, error="Too few scoring points came back: widen the band or "
                                 "change property.")
    points = frame.loc[keep, [key for key in bands if key in frame.columns]].reset_index(drop=True)

    mean, sd = float(np.mean(scored)), float(np.std(scored, ddof=1))
    cp = (usl - lsl) / (6 * sd) if sd > 0 else float("inf")
    cpk = min(usl - mean, mean - lsl) / (3 * sd) if sd > 0 else float("inf")
    oos = float(np.mean((scored < lsl) | (scored > usl)) * 100)
    # the sampled band only carries process drift; the model's own residual is a separate
    # source of spread and belongs in a certification decision
    sigma_model = scoring.get_target_interval_half(mill, target) / 1.96
    sigma_total = float(np.sqrt(sd ** 2 + sigma_model ** 2))
    cpk_total = min(usl - mean, mean - lsl) / (3 * sigma_total) if sigma_total > 0 else float("inf")

    return {"error": None, "points": points, "scored": scored, "mean": mean, "sd": sd,
            "cp": float(cp), "cpk": float(cpk), "oos": oos, "sigma_model": float(sigma_model),
            "cpk_total": float(cpk_total), "target": target, "unit": unit,
            "lsl": lsl, "usl": usl, "bands": dict(bands), "n_points": int(scored.size)}
