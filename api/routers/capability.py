"""Capability (Single-Target Cp/Cpk & Ranged LHS Monte Carlo Feasibility) endpoints."""

from fastapi import APIRouter

import feasibility
from api.core.capability import capability_resample
from api.core.json_sanitize import sanitize_json
from api.schemas.surface import CapabilityRangedRequest, CapabilitySingleRequest

router = APIRouter(prefix="/capability", tags=["capability"])


@router.post("/single")
def capability_single(req: CapabilitySingleRequest):
    res = capability_resample(
        req.mill, dict(req.raw), req.target, req.lsl, req.usl,
        req.samples, req.bands, engine=req.engine,
    )
    return sanitize_json(res)


@router.post("/ranged")
def capability_ranged(req: CapabilityRangedRequest):
    res = feasibility.run_ranged_feasibility(
        req.mill,
        dict(req.raw),
        req.process_ranges,
        req.geometry_ranges,
        req.targets,
        samples=req.samples,
        engine=req.engine,
        include_conformal=req.include_conformal,
        couple_post=req.couple_post,
        seed=req.seed,
    )
    if not req.include_samples and "samples_df" in res:
        res = {k: v for k, v in res.items() if k != "samples_df"}
    return sanitize_json(res)
