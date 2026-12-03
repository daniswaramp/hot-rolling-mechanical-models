"""Async Inverse Optimizer endpoints (Best recipe, Pareto frontier, Robust CVaR, Ladle triage)."""

from fastapi import APIRouter

import grade_templates as gt
import optimizer
from api.job_runner import submit_job
from api.schemas.jobs import JobSubmittedResponse
from api.schemas.optimizer import (
    OptimizerBaseRequest,
    OptimizerParetoRequest,
    OptimizerRecipeRequest,
    OptimizerRobustRequest,
    OptimizerTriageRequest,
)

router = APIRouter(prefix="/optimizer", tags=["optimizer"])


def _resolve_search_inputs(req: OptimizerBaseRequest):
    raw = dict(req.raw)
    derived_chemistry = False
    chem_constraints_text = None

    if req.slab_choice == optimizer.AUTO_CHEMISTRY:
        chemistries = optimizer.lean_chemistries()
        if not chemistries:
            chemistries = [
                ("simulator chemistry", {c: float(raw.get(c, 0.0)) for c in raw if str(c).startswith("Chem_")})
            ]
        if req.chem_constraints:
            cc = req.chem_constraints.model_dump()
            if any(v is not None for v in cc.values()):
                filtered, derived, err = optimizer.apply_chemistry_constraints(chemistries, **cc)
                if err:
                    raise ValueError(err)
                chemistries = list(filtered)
                if derived is not None:
                    chemistries.append(derived)
                    derived_chemistry = True
                chem_constraints_text = optimizer.chemistry_constraints_text(**cc)
    else:
        chem = gt.chemistry(req.slab_choice) or {}
        if chem:
            chemistries = [(req.slab_choice, chem)]
        else:
            chemistries = [
                ("simulator chemistry", {c: float(raw.get(c, 0.0)) for c in raw if str(c).startswith("Chem_")})
            ]

    match_info = {}
    if req.requirements:
        requirements = req.requirements
    elif req.spec and req.grade:
        requirements, match_info = optimizer.spec_requirements(
            req.spec, req.grade, float(req.thickness), req.mill,
            rolling_type=req.rolling_type, chemistry=chemistries[0][1],
        )
        if not requirements:
            raise ValueError("This specification tier carries no readable YS/TS/EL/CE limits.")
    elif req.preset_spec:
        requirements = optimizer.preset_requirements(req.mill, req.preset_spec)
    else:
        raise ValueError("Provide either spec+grade, preset_spec, or explicit requirements.")

    search_raw = dict(raw)
    search_raw["Rolling_Type"] = req.rolling_type
    meta = {
        "spec": req.spec or req.preset_spec or "Custom",
        "grade": req.grade or "",
        "thickness": float(req.thickness),
        "rolling_type": req.rolling_type,
        "match_info": match_info,
        "derived_chemistry": derived_chemistry,
        "chemistry_constraints": chem_constraints_text,
    }
    return search_raw, requirements, chemistries, meta


def run_recipe_worker(payload: dict) -> dict:
    req = OptimizerRecipeRequest(**payload)
    try:
        search_raw, requirements, chemistries, meta = _resolve_search_inputs(req)
    except ValueError as exc:
        return {"error": str(exc)}
    res = optimizer.run_recipe_search(
        req.mill, search_raw, float(req.thickness), requirements, chemistries,
        req.entry_range, req.finish_range,
        cooling=req.cooling, headers_range=req.headers_range,
        ct_range=req.ct_range, k=float(req.k), step=float(req.step),
    )
    return {
        "mode": "best",
        "error": res.get("error"),
        "chosen": res.get("chosen"),
        "ladder": list(res.get("ladder") or []),
        "rejected": list(res.get("rejected") or []),
        "n_evaluated": int(res.get("n_evaluated") or 0),
        "k": float(req.k),
        "requirements": requirements,
        "half_widths": res.get("half_widths") or {},
        "_meta": meta,
    }


def run_pareto_worker(payload: dict) -> dict:
    req = OptimizerParetoRequest(**payload)
    try:
        search_raw, requirements, chemistries, meta = _resolve_search_inputs(req)
    except ValueError as exc:
        return {"error": str(exc)}
    res = optimizer.pareto_frontier(
        req.mill, search_raw, float(req.thickness), requirements, chemistries,
        req.entry_range, req.finish_range,
        cooling=req.cooling, headers_range=req.headers_range,
        ct_range=req.ct_range, k=float(req.k), step=float(req.step),
        max_points=int(req.max_points),
    )
    res["mode"] = "pareto"
    res["k"] = float(req.k)
    res["requirements"] = requirements
    res["_meta"] = meta
    return res


def run_robust_worker(payload: dict) -> dict:
    req = OptimizerRobustRequest(**payload)
    try:
        search_raw, requirements, chemistries, meta = _resolve_search_inputs(req)
    except ValueError as exc:
        return {"error": str(exc)}
    res = optimizer.robust_recipe(
        req.mill, search_raw, float(req.thickness), requirements, chemistries,
        req.entry_range, req.finish_range,
        cooling=req.cooling, headers_range=req.headers_range,
        ct_range=req.ct_range, k=float(req.k), step=float(req.step),
        alpha=float(req.alpha), n_samples=int(req.n_samples),
        seed=int(req.seed), n_candidates=int(req.n_candidates),
    )
    res["mode"] = "robust"
    res["k"] = float(req.k)
    res["requirements"] = requirements
    res["_meta"] = meta
    return res


def run_triage_worker(payload: dict) -> dict:
    req = OptimizerTriageRequest(**payload)
    gauge_key = "Plate_T_mm" if req.mill == "Plate" else "Coil_T_mm"
    thickness = float(req.thickness if req.thickness is not None else req.raw.get(gauge_key, 16.0))
    rows = optimizer.triage_specs_for_heat(
        req.mill, dict(req.raw), thickness=thickness,
        k=float(req.k), max_specs=int(req.max_specs), step=float(req.step),
    )
    return {
        "rows": rows,
        "thickness": thickness,
        "k": float(req.k),
        "ce_iiw": float(optimizer.chemistry_ce_iiw(req.raw)),
    }


@router.post("/recipe", status_code=202, response_model=JobSubmittedResponse)
def submit_recipe(req: OptimizerRecipeRequest):
    job_id = submit_job("worker_recipe", run_recipe_worker, req.model_dump())
    return JobSubmittedResponse(job_id=job_id, status="pending")


@router.post("/pareto", status_code=202, response_model=JobSubmittedResponse)
def submit_pareto(req: OptimizerParetoRequest):
    job_id = submit_job("worker_pareto", run_pareto_worker, req.model_dump())
    return JobSubmittedResponse(job_id=job_id, status="pending")


@router.post("/robust", status_code=202, response_model=JobSubmittedResponse)
def submit_robust(req: OptimizerRobustRequest):
    job_id = submit_job("worker_robust", run_robust_worker, req.model_dump())
    return JobSubmittedResponse(job_id=job_id, status="pending")


@router.post("/triage", status_code=202, response_model=JobSubmittedResponse)
def submit_triage(req: OptimizerTriageRequest):
    job_id = submit_job("worker_triage", run_triage_worker, req.model_dump())
    return JobSubmittedResponse(job_id=job_id, status="pending")
