"""Batch scoring, 4D Atlas, Digital Shadow, Retrain, and Artifact download endpoints."""

import io
import json

from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import Response
import numpy as np
import pandas as pd

import atlas as atlas_mod
import remote_jobs
import shadow as shadow_mod
from api.core.capability import _batch_frame_notes, retrain_template_bytes, template_bytes
from api.core.json_sanitize import sanitize_json
from api.core.retrain import run_retrain
from api.core.scoring import get_target_interval_half, score_frame
from api.core.specs import SPECS, TARGET_LABEL, spec_map
from api.job_runner import (
    append_training_log,
    load_artifact,
    load_atlas_bytes,
    load_shadow_record,
    read_training_log,
    save_artifact,
    save_atlas_bytes,
    save_shadow_record,
    submit_job,
)
from api.schemas.common import MillRoute
from api.schemas.jobs import JobSubmittedResponse
from api.schemas.surface import AtlasBuildRequest, AtlasSliceRequest, ShadowPreviewRequest

router = APIRouter(tags=["operations"])

_MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB safety limit


def _read_tabular_upload(content: bytes, filename: str) -> pd.DataFrame:
    if len(content) > _MAX_UPLOAD_BYTES:
        raise ValueError("Uploaded file exceeds 25 MB size cap.")
    if filename.lower().endswith(".xlsx"):
        return pd.read_excel(io.BytesIO(content))
    return pd.read_csv(io.BytesIO(content))


# --------------------------------------------------------------------------- Batch
def run_batch_worker(mill: str, content: bytes, filename: str, engine: str) -> dict:
    frame = _read_tabular_upload(content, filename)
    missing_inputs = [row[1] for row in SPECS[mill] if row[1] not in frame.columns]
    if missing_inputs:
        raise ValueError("Missing required input columns: " + ", ".join(missing_inputs))
    if len(frame) > 20000:
        raise ValueError(f"{len(frame):,} rows exceeds the 20,000-row limit.")

    notes = [{"level": lvl, "text": txt} for lvl, txt in _batch_frame_notes(mill, frame)]
    scored = score_frame(mill, frame, engine=engine)
    table = pd.concat(
        [frame[[c for c in frame.columns if c in spec_map(mill)]].reset_index(drop=True),
         scored.add_prefix("pred_").reset_index(drop=True)],
        axis=1,
    )
    for key in scored.columns:
        half = get_target_interval_half(mill, key)
        table[f"pred_{key}_lo"] = (table[f"pred_{key}"] - half).round(2)
        table[f"pred_{key}_hi"] = (table[f"pred_{key}"] + half).round(2)

    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        table.to_excel(writer, index=False, sheet_name="scored")
    artifact_id = save_artifact(
        buf.getvalue(),
        filename=f"{mill.lower()}_scored.xlsx",
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
    return {
        "mill": mill,
        "engine": engine,
        "n_rows": int(len(frame)),
        "notes": notes,
        "columns": list(table.columns),
        "preview_rows": table.head(200).to_dict(orient="records"),
        "artifact_id": artifact_id,
    }


@router.post("/batch/score", status_code=202, response_model=JobSubmittedResponse)
async def submit_batch_score(
    mill: MillRoute = Form(...),
    engine: str = Form("Champion GBDT (Recommended)"),
    file: UploadFile = File(...),
):
    content = await file.read()
    job_id = submit_job("worker_batch", run_batch_worker, mill, content, file.filename or "upload.xlsx", engine)
    return JobSubmittedResponse(job_id=job_id, status="pending")


@router.get("/batch/template/{mill}")
def download_batch_template(mill: MillRoute, format: str = Query(default="xlsx")):
    if format == "csv":
        cols = [row[1] for row in SPECS[mill]]
        df = pd.DataFrame([{c: row[6] for c, row in zip(cols, SPECS[mill])}])
        return Response(
            content=df.to_csv(index=False).encode("utf-8"),
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="{mill.lower()}_template.csv"'},
        )
    return Response(
        content=template_bytes(mill),
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": f'attachment; filename="{mill.lower()}_template.xlsx"'},
    )


@router.get("/artifacts/{artifact_id}")
def download_artifact(artifact_id: str):
    loaded = load_artifact(artifact_id)
    if loaded is None:
        raise HTTPException(status_code=404, detail="Artifact not found or expired")
    data, filename, media_type = loaded
    return Response(
        content=data,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


# --------------------------------------------------------------------------- Atlas
def _atlas_meta_from_bytes(mill: str, payload: bytes) -> dict:
    order = atlas_mod.AXES[mill]
    _frame, grid, cube = atlas_mod.parse_atlas(payload, order)
    labels = atlas_mod.axis_labels(mill)
    units = atlas_mod.axis_units(mill)
    targets = [k for k in TARGET_LABEL[mill] if k in cube]
    return {
        "exists": True,
        "mill": mill,
        "atlas_id": atlas_mod._digest(payload),
        "axes": order,
        "axis_labels": labels,
        "axis_units": units,
        "axis_steps": {k: atlas_mod.axis_steps(mill, k) for k in order},
        "grid": {k: np.asarray(v, dtype=float).tolist() for k, v in grid.items()},
        "targets": [{"key": k, "label": TARGET_LABEL[mill][k][0], "unit": TARGET_LABEL[mill][k][1]}
                    for k in targets],
        "n_nodes": int(np.prod([len(grid[k]) for k in order])),
    }


def run_atlas_worker(payload: dict) -> dict:
    req = AtlasBuildRequest(**payload)
    axes = req.axes or atlas_mod.AXES[req.mill]
    sizes = req.grid_sizes or atlas_mod.GRID_SIZES[req.mill]
    parquet_bytes = remote_jobs.atlas_bytes_at(req.mill, dict(req.raw), axes, sizes, engine=req.engine)
    save_atlas_bytes(req.mill, parquet_bytes)
    meta = _atlas_meta_from_bytes(req.mill, parquet_bytes)
    meta["engine"] = req.engine
    meta["built"] = pd.Timestamp.utcnow().strftime("%Y-%m-%d %H:%M UTC")
    return meta


@router.post("/atlas/build", status_code=202, response_model=JobSubmittedResponse)
def submit_atlas_build(req: AtlasBuildRequest):
    job_id = submit_job("worker_atlas", run_atlas_worker, req.model_dump())
    return JobSubmittedResponse(job_id=job_id, status="pending")


@router.get("/atlas/{mill}/meta")
def get_atlas_meta(mill: MillRoute):
    payload = load_atlas_bytes(mill)
    if not payload:
        return sanitize_json({"exists": False, "mill": mill})
    return sanitize_json(_atlas_meta_from_bytes(mill, payload))


@router.post("/atlas/{mill}/slice")
def slice_atlas(mill: MillRoute, req: AtlasSliceRequest):
    payload = load_atlas_bytes(mill)
    if not payload:
        raise HTTPException(status_code=404, detail=f"No stored atlas for {mill}")
    order = atlas_mod.AXES[mill]
    _frame, grid, cube = atlas_mod.parse_atlas(payload, order)
    if req.target not in cube:
        raise HTTPException(status_code=400, detail=f"Target {req.target!r} missing from atlas")
    grids_tuple = tuple(np.asarray(grid[k], dtype=float) for k in order)
    xs, ys, z = atlas_mod._slice_cached(
        atlas_mod._digest(payload),
        cube[req.target],
        grids_tuple,
        tuple(order),
        req.x_axis,
        req.y_axis,
        tuple(sorted((k, float(v)) for k, v in req.fixed.items())),
        req.n,
    )
    return sanitize_json({
        "mill": mill,
        "atlas_id": atlas_mod._digest(payload),
        "target": req.target,
        "label": TARGET_LABEL[mill][req.target][0],
        "unit": TARGET_LABEL[mill][req.target][1],
        "x_axis": req.x_axis,
        "y_axis": req.y_axis,
        "xs": xs,
        "ys": ys,
        "z": z,
    })


# --------------------------------------------------------------------------- Shadow
def run_shadow_worker(mill: str, csv_bytes: bytes, engine: str) -> dict:
    record = remote_jobs.shadow_calibration(mill, csv_bytes, engine=engine)
    save_shadow_record(mill, record)
    return {"exists": True, "record": record}


@router.post("/shadow/update", status_code=202, response_model=JobSubmittedResponse)
async def submit_shadow_update(
    mill: MillRoute = Form(...),
    engine: str = Form("Champion GBDT (Recommended)"),
    file: UploadFile = File(...),
):
    content = await file.read()
    job_id = submit_job("worker_shadow", run_shadow_worker, mill, content, engine)
    return JobSubmittedResponse(job_id=job_id, status="pending")


@router.get("/shadow/{mill}")
def get_shadow(mill: MillRoute):
    record = load_shadow_record(mill)
    if not record:
        return sanitize_json({"exists": False, "record": None})
    return sanitize_json({"exists": True, "record": record})


@router.post("/shadow/{mill}/preview")
def preview_shadow(mill: MillRoute, req: ShadowPreviewRequest):
    record = load_shadow_record(mill)
    if not record:
        raise HTTPException(status_code=404, detail=f"No stored shadow calibration for {mill}")
    cal = record.get("calibration") or {}
    by_grade = record.get("by_grade") or {}
    active_cal, scope_label = shadow_mod._resolve_preview_calibration(cal, by_grade, req.scope)
    scored = score_frame(mill, pd.DataFrame([dict(req.raw)]), engine=req.engine)
    rows = shadow_mod._build_preview_rows(TARGET_LABEL[mill], scored, active_cal)
    return sanitize_json({"scope_label": scope_label, "rows": rows})


@router.get("/shadow/template/{mill}")
def download_shadow_template(mill: MillRoute):
    return Response(
        content=shadow_mod.template_bytes(mill),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="shadow_template_{mill}.csv"'},
    )


# --------------------------------------------------------------------------- Retrain
def run_retrain_worker(mill: str, content: bytes, filename: str, target: str, family: str, test_share: float) -> dict:
    frame = _read_tabular_upload(content, filename)
    meta, joblib_bytes = run_retrain(mill, frame, target, family, test_share=float(test_share))
    artifact_id = save_artifact(
        joblib_bytes,
        filename=f"{mill.lower()}_{target}_refit.joblib",
        media_type="application/octet-stream",
    )
    log_rows = append_training_log({
        "when": meta["when"],
        "mill": meta["mill"],
        "target": meta["target"],
        "model": meta["model"],
        "rows": meta["rows"],
        "melts": meta["melts"],
        "r2": meta["r2"],
        "rmse": meta["rmse"],
        "split": meta["split"],
    })
    meta["artifact_id"] = artifact_id
    meta["log"] = log_rows[-12:][::-1]
    return meta


@router.post("/retrain", status_code=202, response_model=JobSubmittedResponse)
async def submit_retrain(
    mill: MillRoute = Form(...),
    target: str = Form(...),
    family: str = Form("Ridge"),
    test_share: float = Form(0.2),
    file: UploadFile = File(...),
):
    content = await file.read()
    job_id = submit_job(
        "worker_retrain",
        run_retrain_worker,
        mill, content, file.filename or "retrain.xlsx", target, family, float(test_share),
    )
    return JobSubmittedResponse(job_id=job_id, status="pending")


@router.get("/retrain/template/{mill}")
def download_retrain_template(mill: MillRoute):
    return Response(
        content=retrain_template_bytes(mill),
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": f'attachment; filename="{mill.lower()}_retrain_template.xlsx"'},
    )


@router.get("/retrain/log")
def get_retrain_log():
    rows = read_training_log()
    return sanitize_json({"rows": rows[-12:][::-1]})
