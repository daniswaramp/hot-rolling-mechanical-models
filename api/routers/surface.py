"""Response Surface (1D slice, 2D contour, 3D surface) with optional +/- input deviations."""

from fastapi import APIRouter
import numpy as np
import pandas as pd

import constraints as cons
import model_loader as ml
import physics
import surface_deviations as sdev
import trend_stats as tst
from api.core.json_sanitize import sanitize_json
from api.core.physics_ext import _sync_tb_thickness_frame
from api.core.scoring import (
    _slice_scores,
    iso_line_value,
    monotone_guardrail,
    predict_selected_engine,
    score_frame,
    single_target,
    surface_ood_mask,
)
from api.core.specs import HEADER_SWEEP_SIGN, TARGET_LABEL
from api.schemas.surface import SurfaceGridRequest, SurfaceSliceRequest

router = APIRouter(prefix="/surface", tags=["surface"])


@router.post("/slice")
def surface_slice(req: SurfaceSliceRequest):
    raw = dict(req.raw)
    xs = np.asarray(req.xs, dtype=float)
    active_devs = sdev.active_deviations(req.deviations or {})
    use_devs = bool(active_devs)

    if use_devs:
        slice_devs = sdev.score_slice_with_deviations(
            req.mill, raw, req.x_key, xs, req.y_keys, active_devs,
            engine=req.engine, n_draws=req.n_draws, couple_post=req.couple_post, seed=req.seed,
        )
        scores = pd.DataFrame({k: slice_devs[k]["nominal"] for k in slice_devs})
    else:
        slice_devs = {}
        scores = _slice_scores(
            req.mill, req.x_key, tuple(xs.tolist()), req.engine,
            tuple(sorted(raw.items())), couple_post=req.couple_post,
        )

    conf = ml.get_conformal_intervals(req.mill)
    gauge_key = "Plate_T_mm" if req.mill == "Plate" else "Coil_T_mm"
    observed = tst.bins_for(req.mill, req.x_key, raw.get(gauge_key)) if req.include_trends else []

    point = cons.clamp_raw(req.mill, raw, req.limits or {})[0]
    op = predict_selected_engine(req.mill, point, req.engine)

    series = {}
    for key in req.y_keys:
        if key not in scores.columns:
            continue
        hw = None
        if conf is not None and not conf.empty and "Target" in conf.columns:
            row = conf[conf["Target"] == key]
            if not row.empty and "Conformal_Half_Width_95" in row.columns:
                hw = float(row["Conformal_Half_Width_95"].values[0])

        pt_dev = None
        if use_devs:
            pt_dev = sdev.evaluate_point_with_deviations(
                req.mill, point, key, active_devs,
                engine=req.engine, n_draws=max(24, req.n_draws), couple_post=req.couple_post,
            )

        pts = [(b["x"], b["targets"][key]) for b in observed if key in b.get("targets", {})]
        series[key] = {
            "label": TARGET_LABEL[req.mill][key][0],
            "unit": TARGET_LABEL[req.mill][key][1],
            "nominal": scores[key].to_numpy(dtype=float),
            "p05": slice_devs[key]["p05"] if key in slice_devs else None,
            "p50": slice_devs[key]["p50"] if key in slice_devs else None,
            "p95": slice_devs[key]["p95"] if key in slice_devs else None,
            "std": slice_devs[key]["std"] if key in slice_devs else None,
            "conformal_half_width": hw,
            "operating_pred": op.get(key, {}).get("pred"),
            "operating_dev": pt_dev,
            "observed_bins": [
                {"x": p[0], "mean": p[1]["mean"], "se": p[1]["se"], "n": p[1]["n"]} for p in pts
            ],
        }

    return sanitize_json({
        "mill": req.mill,
        "x_key": req.x_key,
        "xs": xs,
        "operating_x": float(point.get(req.x_key, xs[len(xs) // 2])),
        "monotone_guardrail_applied": (
            req.mill == "Plate" and req.x_key == "ACC_Laminar_Header"
            and any(k in HEADER_SWEEP_SIGN for k in req.y_keys)
        ),
        "use_deviations": use_devs,
        "series": series,
    })


@router.post("/grid")
def surface_grid(req: SurfaceGridRequest):
    raw = dict(req.raw)
    xs = np.asarray(req.xs, dtype=float)
    ys = np.asarray(req.ys, dtype=float)
    nx, ny = len(xs), len(ys)
    active_devs = sdev.active_deviations(req.deviations or {})
    use_devs = bool(active_devs)

    if use_devs:
        grid_res = sdev.score_grid_with_deviations(
            req.mill, raw, req.x_key, req.y_key, xs, ys, req.target, active_devs,
            engine=req.engine, n_draws=req.n_draws, couple_post=req.couple_post, seed=req.seed,
        )
        point_dev = sdev.evaluate_point_with_deviations(
            req.mill, raw, req.target, active_devs,
            engine=req.engine, n_draws=max(24, req.n_draws), couple_post=req.couple_post,
        )
    else:
        frame = pd.DataFrame([dict(raw) for _ in range(nx * ny)])
        frame[req.x_key] = np.repeat(xs, ny)
        frame[req.y_key] = np.tile(ys, nx)
        _sync_tb_thickness_frame(req.mill, frame, (req.x_key, req.y_key), raw_has_ratio=("TB_Ratio" in raw))
        if req.mill == "Plate" and req.couple_post:
            if req.x_key == "ACC_Laminar_Header" or req.y_key == "ACC_Laminar_Header":
                frame["ACC_Temp_Post_Laminar"] = physics.post_laminar_temp(
                    frame["FM_Finish_Temp"], frame["ACC_Laminar_Header"], frame["Plate_T_mm"]
                )
        scored = score_frame(req.mill, frame, engine=req.engine)
        if req.mill == "Plate" and req.target in HEADER_SWEEP_SIGN and "ACC_Laminar_Header" in (req.x_key, req.y_key):
            # Apply isotonic guardrail along the header axis slices
            vals = scored[req.target].to_numpy(dtype=float).reshape(nx, ny)
            if req.x_key == "ACC_Laminar_Header":
                for j in range(ny):
                    sub = pd.DataFrame({req.target: vals[:, j]})
                    vals[:, j] = monotone_guardrail(sub, "ACC_Laminar_Header", "Plate")[req.target].to_numpy()
            else:
                for i in range(nx):
                    sub = pd.DataFrame({req.target: vals[i, :]})
                    vals[i, :] = monotone_guardrail(sub, "ACC_Laminar_Header", "Plate")[req.target].to_numpy()
            nominal = vals
        else:
            nominal = scored[req.target].to_numpy(dtype=float).reshape(nx, ny) if req.target in scored.columns else np.full((nx, ny), np.nan)
        grid_res = {"nominal": nominal, "p05": None, "p50": None, "p95": None, "spread": None}
        point_dev = None

    here, here_err = single_target(req.mill, raw, req.engine, req.target)
    ood = surface_ood_mask(req.mill, xs, ys, req.x_key, req.y_key, raw)

    iso_val = None
    if req.spec_label and req.spec_label != "None":
        gauge_key = "Plate_T_mm" if req.mill == "Plate" else "Coil_T_mm"
        iso_val = iso_line_value(
            req.mill, req.spec_label, req.target, float(raw.get(gauge_key, 16.0)),
            rolling_type=req.rolling_type,
        )

    return sanitize_json({
        "mill": req.mill,
        "target": req.target,
        "label": TARGET_LABEL[req.mill][req.target][0],
        "unit": TARGET_LABEL[req.mill][req.target][1],
        "x_key": req.x_key,
        "y_key": req.y_key,
        "xs": xs,
        "ys": ys,
        "nominal": grid_res["nominal"].T if grid_res["nominal"] is not None else None,
        "p05": grid_res["p05"].T if grid_res.get("p05") is not None else None,
        "p50": grid_res["p50"].T if grid_res.get("p50") is not None else None,
        "p95": grid_res["p95"].T if grid_res.get("p95") is not None else None,
        "spread": grid_res["spread"].T if grid_res.get("spread") is not None else None,
        "ood_mask": ood.T,
        "iso_line": iso_val,
        "operating_x": float(raw.get(req.x_key, xs[len(xs) // 2])),
        "operating_y": float(raw.get(req.y_key, ys[len(ys) // 2])),
        "operating_z": here,
        "operating_err": here_err,
        "point_dev": point_dev,
        "use_deviations": use_devs,
    })
