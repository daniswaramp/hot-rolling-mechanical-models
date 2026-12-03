"""Metallurgy physics endpoints: Precipitation, Pass Schedule, and Furnace Normalizing."""

from fastapi import APIRouter
import numpy as np

import normalizing_physics as nphys
import pass_schedule as ps
from api.core import precipitation_math as pm
from api.core.json_sanitize import sanitize_json
from api.core.physics_ext import infer_rolling_route
from api.core.scoring import predict_selected_engine
from api.schemas.physics import (
    NormalizingPredictRequest,
    NormalizingWindowRequest,
    PassScheduleRequest,
    PrecipitationRequest,
)

router = APIRouter(prefix="/physics", tags=["physics"])


@router.post("/precipitation")
def compute_precipitation(req: PrecipitationRequest):
    raw = dict(req.raw)
    chem = pm._chem(raw)
    temps = pm._route_temps(req.mill, raw)
    frt = float(temps["frt"])
    hold_temp_c = float(req.hold_temp_c if req.hold_temp_c is not None else frt)
    ternary_temp_c = float(req.ternary_temp_c if req.ternary_temp_c is not None else frt)

    # 1. Solution temperatures for all 7 systems
    solution_temps = {}
    for label, sysd in pm.SOLUBILITY.items():
        m_el = sysd["metal"][5:]
        x_el = sysd["inter"][5:]
        M0, X0 = chem[m_el], chem[x_el]
        t_k = pm.solution_temperature(M0, X0, sysd["A"], sysd["B"])
        t_c = (t_k - 273.15) if t_k is not None else None
        solution_temps[label] = {
            "t_sol_c": t_c,
            "dissolved_at_frt": (t_c is None or frt >= t_c),
            "m_wt": M0,
            "x_wt": X0,
            "source": sysd["source"],
        }

    # 2. Solubility lines (1000/T)
    T_k = np.linspace(1100.0, 1550.0, 160)
    inv_t = 1000.0 / T_k
    sol_curves = {
        label: {
            "x": inv_t,
            "y": sysd["A"] - sysd["B"] / T_k,
            "level": (float(np.log10(chem[sysd["metal"][5:]] * chem[sysd["inter"][5:]]))
                      if chem[sysd["metal"][5:]] > 0 and chem[sysd["inter"][5:]] > 0 else None),
        }
        for label, sysd in pm.SOLUBILITY.items()
    }

    # 3. Undissolved fraction vs temperature + pancaking points
    t_lo = max(400.0, min(800.0, temps["entry"], frt, temps["exit"]) - 15.0)
    Tc = np.linspace(t_lo, 1400.0, 201)
    undissolved_curves = {}
    pancaking = {}
    for metal in ("Nb", "Ti", "V", "Al"):
        undissolved_curves[metal] = {
            "t_c": Tc,
            "fraction": pm.undissolved_fraction(metal, Tc, chem[metal], chem["C"], chem["N"]),
        }
        pancaking[metal] = {
            "entry": pm.undissolved_fraction(metal, temps["entry"], chem[metal], chem["C"], chem["N"]),
            "frt": pm.undissolved_fraction(metal, frt, chem[metal], chem["C"], chem["N"]),
            "exit": pm.undissolved_fraction(metal, temps["exit"], chem[metal], chem["C"], chem["N"]),
        }

    # 4. Ternary simplex grid for selected metal
    metal_t = req.ternary_metal if req.ternary_metal in ("Nb", "Ti", "V") else "Nb"
    m_max = pm.TERNARY_MAX[metal_t]
    a = np.linspace(0.0, 1.0, 29)
    A, B = np.meshgrid(a, a)
    keep = A + B <= 1.0 + 1e-9
    a_n, b_n = A[keep], B[keep]
    c_n = 1.0 - a_n - b_n
    me_wt = a_n * m_max
    c_wt = b_n * pm.TERNARY_MAX["C"]
    n_wt = c_n * pm.TERNARY_MAX["N"]
    t_frac = pm.undissolved_fraction(metal_t, ternary_temp_c, me_wt, c_wt, n_wt)
    ternary = {
        "metal": metal_t,
        "temp_c": ternary_temp_c,
        "a": a_n, "b": b_n, "c": c_n,
        "me_wt": me_wt, "c_wt": c_wt, "n_wt": n_wt,
        "undissolved": t_frac,
        "max_axes": {"me": m_max, "C": pm.TERNARY_MAX["C"], "N": pm.TERNARY_MAX["N"]},
    }

    # 5. Zener pinning at FRT
    mass_fracs = {}
    vol_fracs = {}
    total_fv = 0.0
    total_fmass = 0.0
    for metal in ("Nb", "Ti", "V", "Al"):
        mf = pm.precipitate_mass_fractions(metal, frt, chem[metal], chem["C"], chem["N"])
        for lbl, val in mf.items():
            vf = pm.volume_fraction(val, pm.RHO_PPT[lbl])
            mass_fracs[lbl] = val
            vol_fracs[lbl] = vf
            total_fmass += val
            total_fv += vf
    pz_at_r = pm.zener_pinning_mpa(total_fv, req.zener_radius_nm)
    radii = np.linspace(5.0, 100.0, 120)
    pz_curve = 3.0 * total_fv * pm.GAMMA_GB / (2.0 * radii * 1e-9) / 1.0e6

    # 6. JMAK kinetics at hold time & temp
    kinetics = {}
    for metal in ("Nb", "Ti", "V", "Al"):
        eq = pm.undissolved_fraction(metal, hold_temp_c, chem[metal], chem["C"], chem["N"])
        t50 = pm.kinetics_t50(metal, hold_temp_c, chem[metal], chem["C"], chem["N"])
        xj = pm.jmak_fraction(req.hold_time_s, t50)
        actual = pm.precipitated_fraction_at(metal, hold_temp_c, req.hold_time_s, chem[metal], chem["C"], chem["N"])
        kinetics[metal] = {"t50_s": t50, "jmak_x": xj, "equilibrium": eq, "precipitated": actual}

    # 7. Rolling stage path
    stages = req.stages if req.stages else pm.rolling_stages(req.mill, raw)
    stage_pairs = [(t_c, dt) for _lbl, t_c, dt in stages]
    paths = {
        metal: pm.stage_path(metal, stage_pairs, chem[metal], chem["C"], chem["N"])
        for metal in ("Nb", "Ti", "V", "Al")
    }

    return sanitize_json({
        "mill": req.mill,
        "chem": chem,
        "temps": temps,
        "solution_temps": solution_temps,
        "solubility_curves": sol_curves,
        "undissolved_curves": undissolved_curves,
        "pancaking": pancaking,
        "ternary": ternary,
        "zener": {
            "total_mass_fraction": total_fmass,
            "total_volume_fraction": total_fv,
            "mass_fractions": mass_fracs,
            "volume_fractions": vol_fracs,
            "pz_mpa": pz_at_r,
            "radius_nm": req.zener_radius_nm,
            "driving_pressure_mpa": req.driving_pressure_mpa,
            "radii": radii,
            "pz_curve": pz_curve,
        },
        "kinetics": {"hold_time_s": req.hold_time_s, "hold_temp_c": hold_temp_c, "metals": kinetics},
        "stages": [{"label": lbl, "t_c": t_c, "time_s": dt} for lbl, t_c, dt in stages],
        "paths": paths,
    })


@router.post("/pass-schedule")
def compute_pass_schedule(req: PassScheduleRequest):
    raw = dict(req.raw)
    chem = ps.chem_from_raw(raw)
    drafts, err = ps.draft_sequence(
        req.tb_mm, req.n_passes, req.mode,
        req.equal_draft if req.equal_draft is not None else max((req.tb_mm - req.gauge_mm) / req.n_passes, 0.1),
        req.custom_drafts or [],
        req.gauge_mm,
    )
    if err:
        return sanitize_json({"error": err, "passes": [], "summary": None})

    cr_k_s, sigma_ss_mpa = ps._schedule_micro_params(req.mill, raw)
    res = ps.compute_schedule(
        req.tb_mm, drafts, req.t1_c, req.dt_c, req.t_int_s, req.pass_duration_s,
        req.roll_radius_mm, req.d0_um, chem,
        cooling_rate_k_s=cr_k_s, sigma_ss_mpa=sigma_ss_mpa,
    )
    res["error"] = None
    return sanitize_json(res)


@router.post("/normalizing/predict")
def normalizing_predict(req: NormalizingPredictRequest):
    raw = dict(req.raw)
    if req.mill == "Plate":
        raw.setdefault("Rolling_Type", infer_rolling_route(raw))

    ml_preds = {}
    try:
        full_preds = predict_selected_engine(req.mill, raw, req.engine)
        ml_preds = {k: v for k, v in full_preds.items() if k in ("YS_BN", "TS_BN", "EL_BN", "YS_AN", "TS_AN", "EL_AN", "Impact_0C")}
    except Exception:
        ml_preds = {}

    rate = float(req.heating_rate_min_per_mm)
    res = nphys.predict_normalizing_properties(
        raw,
        req.t_soak_c,
        req.residence_min,
        ml_preds=ml_preds,
        heating_rate_min_per_mm=rate,
        cooling_mode=req.cooling_mode,
    )
    if req.include_curves:
        res["solubility_curves"] = nphys.solubility_curves(raw)
        res["kinetics_series"] = nphys.kinetics_time_series(raw, req.t_soak_c, req.residence_min)

    # Also compute 1D sensitivity sweeps across T_soak and residence_min for subtab 4
    cal = nphys.load_calibration()
    t_sweep = np.linspace(780.0, 1020.0, 25)
    r_sweep = np.linspace(10.0, 180.0, 25)
    t_curve = [
        nphys.predict_normalizing_properties(
            raw, float(ts), req.residence_min, ml_preds=ml_preds, calib=cal,
            heating_rate_min_per_mm=rate, cooling_mode=req.cooling_mode,
        )
        for ts in t_sweep
    ]
    r_curve = [
        nphys.predict_normalizing_properties(
            raw, req.t_soak_c, float(rm), ml_preds=ml_preds, calib=cal,
            heating_rate_min_per_mm=rate, cooling_mode=req.cooling_mode,
        )
        for rm in r_sweep
    ]
    res["sensitivity_t_soak"] = {
        "t_soak_c": t_sweep,
        "hybrid_ys": [c["hybrid"]["ys_hybrid_mpa"] for c in t_curve],
        "hybrid_ts": [c["hybrid"]["ts_hybrid_mpa"] for c in t_curve],
        "hybrid_el": [c["hybrid"]["el_hybrid_pct"] for c in t_curve],
        "physics_ys": [c["physics"]["ys_phys_mpa"] for c in t_curve],
        "physics_ts": [c["physics"]["ts_phys_mpa"] for c in t_curve],
        "physics_el": [c["physics"]["el_phys_pct"] for c in t_curve],
    }
    res["sensitivity_residence"] = {
        "residence_min": r_sweep,
        "hybrid_ys": [c["hybrid"]["ys_hybrid_mpa"] for c in r_curve],
        "hybrid_ts": [c["hybrid"]["ts_hybrid_mpa"] for c in r_curve],
        "hybrid_el": [c["hybrid"]["el_hybrid_pct"] for c in r_curve],
        "physics_ys": [c["physics"]["ys_phys_mpa"] for c in r_curve],
        "physics_ts": [c["physics"]["ts_phys_mpa"] for c in r_curve],
        "physics_el": [c["physics"]["el_phys_pct"] for c in r_curve],
    }
    res["calibration_full"] = cal
    res["ml_preds"] = ml_preds
    return sanitize_json(res)


@router.post("/normalizing/window")
def normalizing_window(req: NormalizingWindowRequest):
    raw = dict(req.raw)
    if req.mill == "Plate":
        raw.setdefault("Rolling_Type", infer_rolling_route(raw))

    ml_preds = {}
    try:
        full_preds = predict_selected_engine(req.mill, raw, req.engine)
        ml_preds = {k: v for k, v in full_preds.items() if k in ("YS_BN", "TS_BN", "EL_BN", "YS_AN", "TS_AN", "EL_AN", "Impact_0C")}
    except Exception:
        ml_preds = {}

    win = nphys.normalizing_process_window(
        raw,
        ml_preds=ml_preds,
        t_min=req.t_min, t_max=req.t_max,
        r_min=req.r_min, r_max=req.r_max,
        nt=req.nt, nr=req.nr,
        heating_rate_min_per_mm=req.heating_rate_min_per_mm,
        cooling_mode=req.cooling_mode,
    )
    return sanitize_json(win)
