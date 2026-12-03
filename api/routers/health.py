"""Health, schema, grade templates, specs, training stats, trend stats, and diagnostics."""

import json
import os

from fastapi import APIRouter, Query

import constraints as cons
import explainer
import feasibility
import grade_templates as gt
import model_loader as ml
import spec_checker as sc
import training_stats as ts
import trend_stats as tst
from api.core.json_sanitize import sanitize_json
from api.core.scoring import (
    boot_check,
    boosted_index,
    champion_importances,
    champion_plan,
    linear_families,
    load_val_predictions,
    nlr_models,
)
from api.core.specs import (
    BUILD,
    ENGINES,
    FEATURE_LABELS,
    REPO_ROOT,
    SPECS,
    SURFACE,
    TARGET_GROUPS,
    TARGET_LABEL,
    defaults,
    surface_keys,
)
from api.schemas.common import MillRoute
from api.schemas.simulator import VariableStatsRequest

router = APIRouter(tags=["metadata"])


@router.get("/health")
def health(quick: bool = Query(default=False)):
    if quick:
        return sanitize_json({
            "status": "ok",
            "build": BUILD,
            "mills": {"Plate": {"ok": True}, "HRC": {"ok": True}},
            "engines": ENGINES,
        })
    mills_out = {}
    for m in ("Plate", "HRC"):
        res = boot_check(m).get(m, (0, 0, ""))
        mills_out[m] = {"good": res[0], "total": res[1], "error": res[2], "ok": res[0] > 0}
    return sanitize_json({
        "status": "ok",
        "build": BUILD,
        "mills": mills_out,
        "engines": ENGINES,
    })


@router.get("/schema/{mill}")
def get_schema(mill: MillRoute):
    spec_rows = SPECS[mill]
    specs_structured = [
        {
            "group": row[0],
            "key": row[1],
            "label": row[2],
            "unit": row[3],
            "min": row[4],
            "max": row[5],
            "default": row[6],
            "step": row[7],
        }
        for row in spec_rows
    ]
    engines = list(ENGINES)
    if not linear_families(mill):
        engines = [e for e in engines if e != "OLS / Linear"]

    domain = explainer.get_applicability_domain().get(mill, {})
    return sanitize_json({
        "mill": mill,
        "build": BUILD,
        "specs": specs_structured,
        "defaults": defaults(mill),
        "surface_keys": surface_keys(mill),
        "surface_preferred": SURFACE[mill],
        "target_groups": [{"group": g, "keys": ks} for g, ks in TARGET_GROUPS[mill]],
        "target_labels": {k: {"label": v[0], "unit": v[1], "tol": ml.TARGET_CONFIG[mill][k]["tol"]}
                          for k, v in TARGET_LABEL[mill].items()},
        "feature_labels": FEATURE_LABELS,
        "engines": engines,
        "limits_default": cons.defaults_from_training(mill, spec_rows),
        "limits_hardware": cons.defaults_from_spec(mill, spec_rows),
        "bound_source": cons.bound_source(mill, spec_rows),
        "chem_cap_defaults": cons.CHEM_DEFAULTS,
        "applicability_domain": domain,
    })


@router.get("/templates/grades")
def get_grade_templates():
    data = gt.load()
    grades_raw = data.get("grades", {})
    grades = []
    for name, rec in grades_raw.items():
        chem = {f"Chem_{el}": val for el, val in rec.get("median", {}).items()}
        grades.append({
            "name": name,
            "min": rec.get("min", {}),
            "max": rec.get("max", {}),
            "median": rec.get("median", {}),
            "chemistry": chem,
        })
    return sanitize_json({"elements": data.get("elements", []), "grades": grades})


@router.get("/specs")
def get_specs(q: str = Query(default="")):
    available = sc.spec_available()
    labels, lookup = sc.spec_grade_options()
    q_low = q.strip().lower()
    options = []
    for lbl in labels:
        if q_low and q_low not in lbl.lower():
            continue
        spec, grade = lookup[lbl]
        options.append({"label": lbl, "spec": spec, "grade": grade})
    return sanitize_json({"available": available, "options": options, "specs": sc.get_available_specs()})


@router.get("/specs/targets")
def get_spec_targets(spec: str, grade: str, thickness: float, mill: MillRoute = "Plate"):
    targets, info = feasibility.extract_spec_targets(spec, grade, thickness, mill)
    return sanitize_json({"matched": targets is not None, "match_info": info, "targets": targets})


@router.post("/stats/variable")
def get_variable_stats(req: VariableStatsRequest):
    row = next((r for r in SPECS[req.mill] if r[1] == req.key), None)
    if row is None:
        return sanitize_json({"stats": None})
    bounds = (float(row[4]), float(row[5]))
    stats = ts.variable_stats(req.mill, req.key, req.raw, step=req.step or float(row[7]), bounds=bounds)
    return sanitize_json({"stats": stats})


@router.get("/stats/trends")
def get_trend_bins(mill: MillRoute, x_key: str, thickness: float | None = None):
    return sanitize_json({"bins": tst.bins_for(mill, x_key, thickness)})


@router.get("/diagnostics/{mill}")
def get_diagnostics(mill: MillRoute):
    audit_path = os.path.join(REPO_ROOT, "models", "data_audit.json")
    registry_path = os.path.join(REPO_ROOT, "models", "registry.json")
    ablation_path = os.path.join(REPO_ROOT, "models", "rolling_type_ablation.json")

    def _read_json(path):
        try:
            with open(path, "r", encoding="utf-8") as fh:
                return json.load(fh)
        except (OSError, ValueError):
            return {}

    audit = _read_json(audit_path).get(mill, {})
    registry_raw = _read_json(registry_path)
    registry_models = [m for m in registry_raw.get("models", []) if m.get("mill") == mill]
    ablation = _read_json(ablation_path) if mill == "Plate" else {}

    val_df = load_val_predictions(mill)
    # Keep parity payload compact (up to 1,200 points sampled deterministically if larger)
    if len(val_df) > 1200:
        val_df = val_df.sample(n=1200, random_state=42)

    return sanitize_json({
        "mill": mill,
        "audit": audit,
        "registry_version": registry_raw.get("version"),
        "registry_models": registry_models,
        "ablation": ablation,
        "leaderboard": ml.get_leaderboard_data(mill),
        "ci": ml.get_ci_data(mill),
        "conformal": ml.get_conformal_intervals(mill),
        "nlr_models": nlr_models(mill),
        "linear_families": linear_families(mill),
        "boosted_index": boosted_index(mill),
        "champion_plan": champion_plan(mill),
        "champion_importances": champion_importances(mill),
        "target_labels": {k: {"label": v[0], "unit": v[1], "tol": ml.TARGET_CONFIG[mill][k]["tol"]}
                          for k, v in TARGET_LABEL[mill].items()},
        "validation_predictions": val_df,
    })
