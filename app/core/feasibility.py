"""Ranged Process Feasibility (Monte Carlo) engine and interactive Streamlit tab.

Evaluates joint multi-property feasibility (YS_BN, TS_BN, EL_BN) across user-defined
process and geometry ranges using stratified Latin Hypercube Sampling and a single
vectorized call to ``scoring.score_frame``.

Supports both Heavy Plate (``Plate``) and Steckel Coil (``HRC``) routes cleanly:
- Plate: ``TB_Thickness_mm = TB_Ratio * Plate_T_mm`` per sample, integer-uniform
  ``ACC_Laminar_Header`` counts, and physically coupled ``ACC_Temp_Post_Laminar``
  via ``physics.post_laminar_temp(FRT, headers, plate_t, width, speed)``.
- HRC: ``TB_Thick_mm = TB_Ratio * Coil_T_mm`` per sample and symmetric coiling
  coupling ``Temp_CT_Bot_C = Temp_CT_Top_C`` when bottom CT is not separately ranged.

Import invariant: NEVER import ``modal`` or ``streamlit_app`` at module level.
"""


import numpy as np
import pandas as pd


from core import physics  # noqa: E402
from core import scoring  # noqa: E402
from core import spec_checker as sc  # noqa: E402
from core.mill_config import SPECS, defaults  # noqa: E402


FAILURE_MODES = ("PASS", "YS fail", "TS fail", "EL fail", "Multi fail")
FAIL_ONLY_MODES = ("YS fail", "TS fail", "EL fail", "Multi fail")
TARGET_KEYS = ("YS_BN", "TS_BN", "EL_BN")


PROCESS_PARAMS = {
    "Plate": [
        ("FM_Temp_Before_Rolling", "Entry temperature", "°C", 850.0, 1150.0, 5.0, "continuous"),
        ("FM_Finish_Temp", "Finishing temperature", "°C", 700.0, 1050.0, 5.0, "continuous"),
        ("ACC_Laminar_Header", "Laminar headers", "count", 0.0, 8.0, 1.0, "int"),
    ],
    "HRC": [
        ("Temp_Transfer_Bar_C", "Transfer bar temperature", "°C", 850.0, 1150.0, 5.0, "continuous"),
        ("Temp_FT_Avg_C", "Finishing temperature", "°C", 750.0, 1000.0, 5.0, "continuous"),
        ("Temp_CT_Top_C", "Coiling temperature", "°C", 400.0, 750.0, 5.0, "continuous"),
    ],
}

GEOMETRY_PARAMS = {
    "Plate": [
        ("Plate_T_mm", "Plate thickness", "mm", 6.0, 120.0, 0.5, "continuous"),
        ("Plate_W_mm", "Plate width", "mm", 1000.0, 4000.0, 25.0, "continuous"),
        ("TB_Ratio", "Transfer bar ratio (TB:t)", "×", 1.1, 8.0, 0.05, "continuous"),
    ],
    "HRC": [
        ("Coil_T_mm", "Coil thickness", "mm", 1.8, 16.0, 0.2, "continuous"),
        ("Coil_W_mm", "Coil width", "mm", 700.0, 1600.0, 25.0, "continuous"),
        ("TB_Ratio", "Transfer bar ratio (TB:t)", "×", 1.2, 15.0, 0.1, "continuous"),
    ],
}


def _safe_float(val, default=None):
    if val is None:
        return default
    try:
        out = float(val)
        return out if np.isfinite(out) else default
    except (TypeError, ValueError):
        return default


def _infer_tb_ratio(mill, raw):
    """Resolve transfer bar ratio from raw dict with legacy thickness fallback."""
    ratio = _safe_float((raw or {}).get("TB_Ratio"))
    if ratio is not None and ratio > 0.0:
        return ratio
    if mill == "Plate":
        t_val = max(_safe_float((raw or {}).get("Plate_T_mm"), 16.0), 1.0)
        tb_val = _safe_float((raw or {}).get("TB_Thickness_mm"), 41.0)
        return tb_val / t_val
    t_val = max(_safe_float((raw or {}).get("Coil_T_mm"), 6.0), 1.0)
    tb_val = _safe_float((raw or {}).get("TB_Thick_mm"), 24.8)
    return tb_val / t_val


def _normalize_range(val, fallback, is_int=False):
    """Normalize a scalar or (lo, hi) range into ordered numeric bounds."""
    if isinstance(val, (tuple, list, np.ndarray)):
        lo = _safe_float(val[0], fallback) if len(val) > 0 else float(fallback)
        hi = _safe_float(val[1], lo) if len(val) > 1 else lo
    else:
        lo = _safe_float(val, fallback)
        hi = lo
    if lo > hi:
        lo, hi = hi, lo
    if is_int:
        ilo = max(0, int(round(lo)))
        ihi = max(ilo, int(round(hi)))
        return (ilo, ihi)
    return (float(lo), float(hi))


def _normalize_targets(targets):
    """Extract canonical BN target thresholds; TS_BN_max <= 0 or None is unconstrained."""
    t = dict(targets or {})
    ys_min = _safe_float(t.get("YS_BN_min"), None)
    ts_min = _safe_float(t.get("TS_BN_min"), None)
    ts_max = _safe_float(t.get("TS_BN_max"), None)
    el_min = _safe_float(t.get("EL_BN_min"), None)
    if ts_max is not None and ts_max <= 0.0:
        ts_max = None
    return {
        "YS_BN_min": ys_min,
        "TS_BN_min": ts_min,
        "TS_BN_max": ts_max,
        "EL_BN_min": el_min,
    }


def _lhs_unit(n, d, rng):
    """Stratified Latin Hypercube samples in [0, 1) with shape (n, d)."""
    out = np.empty((n, d), dtype=float)
    for j in range(d):
        perm = rng.permutation(n)
        jitter = rng.random(n)
        out[:, j] = (perm + jitter) / float(n)
    return out


def _param_label_map(mill):
    labels = {}
    for key, lbl, _unit, _lo, _hi, _step, _kind in PROCESS_PARAMS[mill] + GEOMETRY_PARAMS[mill]:
        labels[key] = lbl
    labels["Temp_CT_Bot_C"] = "Coiling temperature, bottom"
    labels["ACC_Temp_Post_Laminar"] = "Post-laminar temperature"
    return labels


def _empty_result(mill, engine, n_samples, include_conformal, targets, process_ranges, geometry_ranges, error):
    return {
        "error": error,
        "mill": mill,
        "engine": engine,
        "n_samples": int(n_samples),
        "include_conformal": bool(include_conformal),
        "targets": targets,
        "process_ranges": process_ranges,
        "geometry_ranges": geometry_ranges,
        "summary": {
            "joint_pass_rate_pct": 0.0,
            "conformal_pass_rate_pct": 0.0,
            "point_pass_rate_pct": 0.0,
            "ys_pass_rate_pct": 0.0,
            "ts_pass_rate_pct": 0.0,
            "el_pass_rate_pct": 0.0,
            "dominant_failure": "None",
            "failure_counts": {m: 0 for m in FAILURE_MODES},
            "target_quantiles": {},
            "conformal_half_widths": {},
        },
        "sensitivity": [],
        "samples_df": pd.DataFrame(),
    }


def run_ranged_feasibility(
    mill,
    raw,
    process_ranges,
    geometry_ranges,
    targets,
    samples=1000,
    engine="Champion GBDT (Recommended)",
    include_conformal=False,
    couple_post=True,
    seed=42,
):
    """Monte Carlo feasibility study across ranged process and geometry windows.

    Draws ``samples`` stratified Latin Hypercube samples using ``np.random.default_rng(seed)``
    across the 6 ranged variables (plus any extra explicitly ranged variables), propagates
    coupled geometry (``TB_Thickness_mm = TB_Ratio * Plate_T_mm`` on Plate;
    ``TB_Thick_mm = TB_Ratio * Coil_T_mm`` on HRC) and cooling physics, scores all rows in
    ONE vectorized call to ``app.score_frame(mill, frame, engine=engine)``, and computes
    point & conservative 95% conformal pass rates, failure breakdown, target quantiles, and
    parameter sensitivity.
    """
    norm_targets = _normalize_targets(targets)
    if mill not in ("Plate", "HRC"):
        return _empty_result(
            mill, engine, 0, include_conformal, norm_targets,
            dict(process_ranges or {}), dict(geometry_ranges or {}),
            f"Unsupported route: {mill!r}",
        )

    base_raw = dict(defaults(mill))
    if raw:
        for k, v in dict(raw).items():
            if v is not None:
                base_raw[k] = v
    base_raw["TB_Ratio"] = _infer_tb_ratio(mill, base_raw)

    n = max(1, int(samples))
    proc_in = dict(process_ranges or {})
    geom_in = dict(geometry_ranges or {})

    proc_norm = {}
    proc_kinds = {}
    for key, _lbl, _unit, f_lo, _f_hi, _step, kind in PROCESS_PARAMS[mill]:
        fb = float(base_raw.get(key, f_lo))
        proc_norm[key] = _normalize_range(proc_in.get(key, (fb, fb)), fb, is_int=(kind == "int"))
        proc_kinds[key] = kind
    for extra_key, extra_val in proc_in.items():
        if extra_key not in proc_norm:
            fb = _safe_float(base_raw.get(extra_key), 0.0)
            proc_norm[extra_key] = _normalize_range(extra_val, fb, is_int=False)
            proc_kinds[extra_key] = "continuous"

    geom_norm = {}
    for key, _lbl, _unit, f_lo, _f_hi, _step, _kind in GEOMETRY_PARAMS[mill]:
        fb = float(base_raw.get(key, f_lo))
        geom_norm[key] = _normalize_range(geom_in.get(key, (fb, fb)), fb, is_int=False)
    for extra_key, extra_val in geom_in.items():
        if extra_key not in geom_norm:
            fb = _safe_float(base_raw.get(extra_key), 0.0)
            geom_norm[extra_key] = _normalize_range(extra_val, fb, is_int=False)

    # Canonical sampling list: 3 process + any extra process + 3 geometry + any extra geometry
    sample_specs = []
    for k, bounds in proc_norm.items():
        sample_specs.append((k, bounds, proc_kinds.get(k, "continuous")))
    for k, bounds in geom_norm.items():
        sample_specs.append((k, bounds, "continuous"))

    rng = np.random.default_rng(seed)
    u_mat = _lhs_unit(n, len(sample_specs), rng)

    frame = pd.DataFrame([dict(base_raw) for _ in range(n)])
    for j, (key, (lo, hi), kind) in enumerate(sample_specs):
        u = u_mat[:, j]
        if kind == "int":
            ilo, ihi = int(lo), int(hi)
            if ihi <= ilo:
                arr = np.full(n, ilo, dtype=int)
            else:
                arr = np.minimum(ihi, ilo + np.floor(u * (ihi - ilo + 1)).astype(int))
            frame[key] = arr
        else:
            if hi <= lo:
                frame[key] = np.full(n, float(lo), dtype=float)
            else:
                frame[key] = float(lo) + u * (float(hi) - float(lo))

    if mill == "Plate":
        plate_t = np.asarray(frame["Plate_T_mm"], dtype=float)
        tb_ratio = np.asarray(frame["TB_Ratio"], dtype=float)
        frame["TB_Thickness_mm"] = tb_ratio * plate_t
        headers = np.asarray(frame["ACC_Laminar_Header"], dtype=float)
        frame["ACC_Headers_n"] = headers
        frame["ACC_Active"] = (headers > 0).astype(float)
        if couple_post:
            frt = np.asarray(frame["FM_Finish_Temp"], dtype=float)
            width = (np.asarray(frame["Plate_W_mm"], dtype=float)
                     if "Plate_W_mm" in frame.columns else None)
            speed = (np.asarray(frame[physics.LAMINAR_SPEED_KEY], dtype=float)
                     if physics.LAMINAR_SPEED_KEY in frame.columns else None)  # None -> gauge standard
            frame["ACC_Temp_Post_Laminar"] = physics.post_laminar_temp(
                frt, headers, plate_t, width=width, speed=speed)
    else:
        coil_t = np.asarray(frame["Coil_T_mm"], dtype=float)
        tb_ratio = np.asarray(frame["TB_Ratio"], dtype=float)
        frame["TB_Thick_mm"] = tb_ratio * coil_t
        if "Temp_CT_Bot_C" not in proc_in:
            frame["Temp_CT_Bot_C"] = np.asarray(frame["Temp_CT_Top_C"], dtype=float)

    try:
        scored = scoring.score_frame(mill, frame, engine=engine)
    except Exception as exc:  # noqa: BLE001
        return _empty_result(
            mill, engine, n, include_conformal, norm_targets, proc_norm, geom_norm,
            f"Model scoring failed with {engine}: {type(exc).__name__}: {exc}",
        )

    pred_arrays = {}
    for tgt in TARGET_KEYS:
        if tgt in scored.columns:
            pred_arrays[tgt] = pd.to_numeric(scored[tgt], errors="coerce").to_numpy(dtype=float)
        else:
            pred_arrays[tgt] = np.full(n, np.nan, dtype=float)

    # Validate that every constrained target actually returned finite predictions
    constrained_targets = []
    if norm_targets["YS_BN_min"] is not None:
        constrained_targets.append("YS_BN")
    if norm_targets["TS_BN_min"] is not None or norm_targets["TS_BN_max"] is not None:
        constrained_targets.append("TS_BN")
    if norm_targets["EL_BN_min"] is not None:
        constrained_targets.append("EL_BN")

    missing_targets = [t for t in constrained_targets if not np.isfinite(pred_arrays[t]).any()]
    if missing_targets:
        return _empty_result(
            mill, engine, n, include_conformal, norm_targets, proc_norm, geom_norm,
            f"Target(s) {', '.join(missing_targets)} could not be scored with {engine}.",
        )

    halves = {t: max(float(scoring.get_target_interval_half(mill, t)), 1e-6) for t in TARGET_KEYS}
    ys = pred_arrays["YS_BN"]
    ts = pred_arrays["TS_BN"]
    el = pred_arrays["EL_BN"]

    ys_min = norm_targets["YS_BN_min"]
    ts_min = norm_targets["TS_BN_min"]
    ts_max = norm_targets["TS_BN_max"]
    el_min = norm_targets["EL_BN_min"]

    pt_ys = (np.isfinite(ys) & (ys >= ys_min)) if ys_min is not None else np.ones(n, dtype=bool)
    cf_ys = (np.isfinite(ys) & ((ys - halves["YS_BN"]) >= ys_min)) if ys_min is not None else np.ones(n, dtype=bool)

    pt_ts = np.ones(n, dtype=bool)
    cf_ts = np.ones(n, dtype=bool)
    if ts_min is not None:
        pt_ts &= np.isfinite(ts) & (ts >= ts_min)
        cf_ts &= np.isfinite(ts) & ((ts - halves["TS_BN"]) >= ts_min)
    if ts_max is not None:
        pt_ts &= np.isfinite(ts) & (ts <= ts_max)
        cf_ts &= np.isfinite(ts) & ((ts + halves["TS_BN"]) <= ts_max)

    pt_el = (np.isfinite(el) & (el >= el_min)) if el_min is not None else np.ones(n, dtype=bool)
    cf_el = (np.isfinite(el) & ((el - halves["EL_BN"]) >= el_min)) if el_min is not None else np.ones(n, dtype=bool)

    pt_joint = pt_ys & pt_ts & pt_el
    cf_joint = cf_ys & cf_ts & cf_el

    if include_conformal:
        pass_ys, pass_ts, pass_el, joint_pass = cf_ys, cf_ts, cf_el, cf_joint
    else:
        pass_ys, pass_ts, pass_el, joint_pass = pt_ys, pt_ts, pt_el, pt_joint

    pt_ratios = []
    cf_ratios = []
    if ys_min is not None:
        r_ys = np.where(np.isfinite(ys), (ys - ys_min) / halves["YS_BN"], -np.inf)
        pt_ratios.append(r_ys)
        cf_ratios.append(r_ys - 1.0)
    if ts_min is not None:
        r_ts_lo = np.where(np.isfinite(ts), (ts - ts_min) / halves["TS_BN"], -np.inf)
        pt_ratios.append(r_ts_lo)
        cf_ratios.append(r_ts_lo - 1.0)
    if ts_max is not None:
        r_ts_hi = np.where(np.isfinite(ts), (ts_max - ts) / halves["TS_BN"], -np.inf)
        pt_ratios.append(r_ts_hi)
        cf_ratios.append(r_ts_hi - 1.0)
    if el_min is not None:
        r_el = np.where(np.isfinite(el), (el - el_min) / halves["EL_BN"], -np.inf)
        pt_ratios.append(r_el)
        cf_ratios.append(r_el - 1.0)

    if pt_ratios:
        active_ratios = cf_ratios if include_conformal else pt_ratios
        worst_margin_ratio = np.min(np.vstack(active_ratios), axis=0)
    else:
        worst_margin_ratio = np.zeros(n, dtype=float)

    fail_ys = ~pass_ys
    fail_ts = ~pass_ts
    fail_el = ~pass_el
    n_fail = fail_ys.astype(int) + fail_ts.astype(int) + fail_el.astype(int)
    failure_mode = np.where(
        n_fail == 0,
        "PASS",
        np.where(
            n_fail > 1,
            "Multi fail",
            np.where(fail_ys, "YS fail", np.where(fail_ts, "TS fail", "EL fail")),
        ),
    )

    failure_counts = {mode: int(np.sum(failure_mode == mode)) for mode in FAILURE_MODES}
    max_fail_cnt = max(failure_counts[m] for m in FAIL_ONLY_MODES)
    dominant_failure = (
        "None"
        if max_fail_cnt == 0
        else max(FAIL_ONLY_MODES, key=lambda m: failure_counts[m])
    )

    target_quantiles = {}
    for tgt in TARGET_KEYS:
        arr = pred_arrays[tgt]
        fin = arr[np.isfinite(arr)]
        if fin.size > 0:
            target_quantiles[tgt] = {
                "p05": float(np.percentile(fin, 5)),
                "p50": float(np.percentile(fin, 50)),
                "p95": float(np.percentile(fin, 95)),
                "mean": float(np.mean(fin)),
                "std": float(np.std(fin, ddof=1) if fin.size > 1 else 0.0),
            }
        else:
            target_quantiles[tgt] = {
                "p05": float("nan"),
                "p50": float("nan"),
                "p95": float("nan"),
                "mean": float("nan"),
                "std": float("nan"),
            }

    joint_rate_pct = float(np.mean(joint_pass) * 100.0)
    summary = {
        "joint_pass_rate_pct": joint_rate_pct,
        "conformal_pass_rate_pct": float(np.mean(cf_joint) * 100.0),
        "point_pass_rate_pct": float(np.mean(pt_joint) * 100.0),
        "ys_pass_rate_pct": float(np.mean(pass_ys) * 100.0),
        "ts_pass_rate_pct": float(np.mean(pass_ts) * 100.0),
        "el_pass_rate_pct": float(np.mean(pass_el) * 100.0),
        "dominant_failure": dominant_failure,
        "failure_counts": failure_counts,
        "target_quantiles": target_quantiles,
        "conformal_half_widths": halves,
    }

    # Build clean samples_df keeping ranged inputs, coupled geometry/temp, predictions & flags
    ordered_cols = list(proc_norm.keys()) + list(geom_norm.keys())
    if mill == "Plate":
        for c in ("TB_Thickness_mm", "ACC_Temp_Post_Laminar"):
            if c not in ordered_cols:
                ordered_cols.append(c)
    else:
        for c in ("TB_Thick_mm", "Temp_CT_Bot_C"):
            if c not in ordered_cols:
                ordered_cols.append(c)

    samples_df = frame[ordered_cols].copy()
    samples_df["YS_BN"] = ys
    samples_df["TS_BN"] = ts
    samples_df["EL_BN"] = el
    samples_df["pass_ys"] = pass_ys
    samples_df["pass_ts"] = pass_ts
    samples_df["pass_el"] = pass_el
    samples_df["joint_pass"] = joint_pass
    samples_df["conformal_joint_pass"] = cf_joint
    samples_df["failure_mode"] = failure_mode
    samples_df["worst_margin_ratio"] = worst_margin_ratio

    # Sensitivity analysis across ranged variables
    label_map = _param_label_map(mill)
    sensitivity = []
    fin_margin = np.isfinite(worst_margin_ratio)
    for key, _bounds, _kind in sample_specs:
        x = np.asarray(samples_df[key], dtype=float)
        if np.ptp(x) <= 1e-12:
            corr = 0.0
            lo_pct = joint_rate_pct
            hi_pct = joint_rate_pct
        else:
            valid = fin_margin & np.isfinite(x)
            if np.sum(valid) >= 2:
                xv = x[valid]
                yv = worst_margin_ratio[valid]
                if np.std(xv) > 1e-12 and np.std(yv) > 1e-12:
                    xc = xv - np.mean(xv)
                    yc = yv - np.mean(yv)
                    corr = float(np.clip(np.dot(xc, yc) / np.sqrt(np.dot(xc, xc) * np.dot(yc, yc)), -1.0, 1.0))
                else:
                    corr = 0.0
            else:
                corr = 0.0

            med = float(np.median(x))
            lo_mask = x <= med
            hi_mask = x > med
            if not hi_mask.any() or not lo_mask.any():
                lo_mask = x < med
                hi_mask = x >= med
            if lo_mask.any() and hi_mask.any():
                lo_pct = float(np.mean(joint_pass[lo_mask]) * 100.0)
                hi_pct = float(np.mean(joint_pass[hi_mask]) * 100.0)
            else:
                lo_pct = joint_rate_pct
                hi_pct = joint_rate_pct

        sensitivity.append({
            "param": key,
            "label": label_map.get(key, key),
            "corr_worst_margin": corr,
            "low_half_pass_pct": lo_pct,
            "high_half_pass_pct": hi_pct,
            "pass_lift_pct": hi_pct - lo_pct,
        })

    sensitivity.sort(
        key=lambda d: (abs(d["pass_lift_pct"]), abs(d["corr_worst_margin"])),
        reverse=True,
    )

    return {
        "error": None,
        "mill": mill,
        "engine": engine,
        "n_samples": n,
        "include_conformal": bool(include_conformal),
        "targets": norm_targets,
        "process_ranges": proc_norm,
        "geometry_ranges": geom_norm,
        "summary": summary,
        "sensitivity": sensitivity,
        "samples_df": samples_df,
    }


def extract_spec_targets(spec, grade, thickness, mill="Plate"):
    """Read YS_BN, TS_BN, and EL_BN mechanical limits for a specification tier at ``thickness``."""
    row, info = sc.find_matching_spec_row(spec, grade, float(thickness))
    if row is None:
        return None, info
    mech = sc.evaluate_mechanical(row, {}, mill, "AR")
    targets = {"YS_BN_min": None, "TS_BN_min": None, "TS_BN_max": None, "EL_BN_min": None}
    for chk in mech.get("checks", []):
        k = chk.get("key")
        if k == "YS_BN" and chk.get("limit_min") is not None:
            targets["YS_BN_min"] = float(chk["limit_min"])
        elif k == "TS_BN":
            if chk.get("limit_min") is not None:
                targets["TS_BN_min"] = float(chk["limit_min"])
            if chk.get("limit_max") is not None:
                targets["TS_BN_max"] = float(chk["limit_max"])
        elif k == "EL_BN" and chk.get("limit_min") is not None:
            targets["EL_BN_min"] = float(chk["limit_min"])
    return targets, info


# ----------------------------------------------------------------------------- UI helpers & charts
def _spec_bounds_for_param(mill, key, fallback_lo, fallback_hi):
    for row in SPECS.get(mill, ()):
        if len(row) >= 6 and row[1] == key:
            lo = _safe_float(row[4], fallback_lo)
            hi = _safe_float(row[5], fallback_hi)
            if hi > lo:
                return lo, hi
    return float(fallback_lo), float(fallback_hi)


def _default_window(mill, key, cur_val, lo, hi, kind):
    if kind == "int":
        cur_i = int(round(cur_val))
        ilo = max(int(round(lo)), cur_i - 4)
        ihi = min(int(round(hi)), cur_i + 2)
        if ihi <= ilo and int(round(hi)) > int(round(lo)):
            ilo, ihi = int(round(lo)), int(round(hi))
        return float(ilo), float(ihi)
    if key in ("FM_Temp_Before_Rolling", "FM_Finish_Temp", "Temp_Transfer_Bar_C", "Temp_FT_Avg_C", "Temp_CT_Top_C"):
        return max(lo, round(cur_val - 25.0, 1)), min(hi, round(cur_val + 25.0, 1))
    if key in ("Plate_T_mm", "Coil_T_mm"):
        return max(lo, round(cur_val * 0.85, 1)), min(hi, round(cur_val * 1.15, 1))
    if key in ("Plate_W_mm", "Coil_W_mm"):
        return max(lo, round(cur_val - 200.0, -1)), min(hi, round(cur_val + 200.0, -1))
    return max(lo, round(cur_val - 0.5, 2)), min(hi, round(cur_val + 0.5, 2))


