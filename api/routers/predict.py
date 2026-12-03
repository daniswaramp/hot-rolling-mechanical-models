"""Real-time Simulator, TreeSHAP Explainability, Spec Check, Charpy DBTT, and Setup Card endpoints."""

from fastapi import APIRouter
from fastapi.responses import HTMLResponse
import pandas as pd

import explainer
import model_loader as ml
import spec_checker as sc
from api.core.json_sanitize import sanitize_json
from api.core.physics_ext import feature_matrix, infer_rolling_route, prepare_frame, prepared
from api.core.scoring import (
    _scaled_interval,
    champion_plan,
    physical,
    predict_boosted,
    predict_linear,
    predict_nlr,
    predict_one,
    predict_selected_engine,
)
from api.core.setup_card import build_mill_setup_card_html
from api.core.specs import TARGET_GROUPS, TARGET_LABEL
from api.schemas.simulator import (
    CharpyDbttRequest,
    PredictRequest,
    SetupCardRequest,
    ShapRequest,
    SpecCheckRequest,
)

router = APIRouter(tags=["simulator"])


def _shap_family_for_engine(mill: str, target: str, engine: str) -> str | None:
    if engine == "CatBoost":
        return "cat"
    if engine == "XGBoost":
        return "xgb"
    if engine == "LightGBM":
        return "lgbm"
    if engine == "Champion GBDT (Recommended)":
        cfg = (champion_plan(mill).get(target) or {})
        return cfg.get("family")
    return None


@router.post("/predict")
def predict(req: PredictRequest):
    raw = dict(req.raw)
    if req.mill == "Plate":
        raw.setdefault("Rolling_Type", infer_rolling_route(raw))

    preds = predict_selected_engine(req.mill, raw, req.engine)
    ind = physical(raw, req.mill)
    ar3_val = ind.get("ar3") if isinstance(ind, dict) else None
    cqr_mult, cqr_reason = explainer.adaptive_conformal_multiplier(req.mill, raw, ar3=ar3_val)
    ood_warnings, domain_notices = explainer.check_applicability_domain(req.mill, raw)

    enriched = {}
    for key, res in preds.items():
        item = dict(res)
        lo, hi = _scaled_interval(item, key, cqr_mult)
        item["scaled_ci_low"] = lo
        item["scaled_ci_high"] = hi
        item["tol"] = ml.TARGET_CONFIG.get(req.mill, {}).get(key, {}).get("tol")
        enriched[key] = item

    also_fit_out = {}
    for extra_name in req.also_fit:
        if extra_name == "OLS":
            also_fit_out[extra_name] = predict_linear(req.mill, raw, "OLS")
        elif extra_name == "Ridge":
            also_fit_out[extra_name] = predict_linear(req.mill, raw, "Ridge")
        elif extra_name == "NLR":
            also_fit_out[extra_name] = predict_nlr(req.mill, raw)
        elif extra_name == "Ensemble (.joblib)":
            also_fit_out[extra_name] = predict_one(req.mill, raw)
        elif extra_name in ("XGBoost", "LightGBM", "CatBoost"):
            fam = {"XGBoost": "xgb", "LightGBM": "lgbm", "CatBoost": "cat"}[extra_name]
            also_fit_out[extra_name] = predict_boosted(req.mill, raw, fam)

    shap_out = None
    if req.include_shap:
        tgt = req.shap_target or (
            "TS_BN" if "TS_BN" in TARGET_LABEL[req.mill] else list(TARGET_LABEL[req.mill])[0]
        )
        frame = prepare_frame(req.mill, pd.DataFrame([prepared(raw, req.mill)]))
        X_row = feature_matrix(req.mill, frame)
        fam = _shap_family_for_engine(req.mill, tgt, req.engine)
        shap_out = explainer.compute_tree_shap_attribution(req.mill, tgt, X_row, family=fam)

    return sanitize_json({
        "mill": req.mill,
        "engine": req.engine,
        "inferred_rolling_route": raw.get("Rolling_Type") if req.mill == "Plate" else None,
        "predictions": enriched,
        "also_fit_predictions": also_fit_out,
        "physical_indicators": ind,
        "ood_warnings": ood_warnings,
        "domain_notices": domain_notices,
        "conformal_multiplier": cqr_mult,
        "conformal_reason": cqr_reason,
        "target_groups": [{"group": g, "keys": ks} for g, ks in TARGET_GROUPS[req.mill]],
        "shap": shap_out,
    })


@router.post("/explain/shap")
def explain_shap(req: ShapRequest):
    raw = dict(req.raw)
    if req.mill == "Plate":
        raw.setdefault("Rolling_Type", infer_rolling_route(raw))
    frame = prepare_frame(req.mill, pd.DataFrame([prepared(raw, req.mill)]))
    X_row = feature_matrix(req.mill, frame)
    fam = _shap_family_for_engine(req.mill, req.target, req.engine)
    attr = explainer.compute_tree_shap_attribution(req.mill, req.target, X_row, family=fam)
    return sanitize_json(attr)


@router.post("/spec-check")
def spec_check(req: SpecCheckRequest):
    raw = dict(req.raw)
    if req.mill == "Plate":
        raw.setdefault("Rolling_Type", infer_rolling_route(raw))
    preds = req.predictions or predict_selected_engine(req.mill, raw, req.engine)
    ind = physical(raw, req.mill)
    eval_res = sc.evaluate_all(
        spec=req.spec,
        grade=req.grade,
        thickness=req.thickness,
        raw_inputs=raw,
        predictions=preds,
        physical_indicators=ind,
        mill=req.mill,
    )
    eval_res["predictions"] = preds
    eval_res["physical_indicators"] = ind
    return sanitize_json(eval_res)


@router.post("/charpy/dbtt")
def charpy_dbtt(req: CharpyDbttRequest):
    res = sc.interpolate_charpy_dbtt(req.predictions, req.temperature, direction=req.direction)
    return sanitize_json({"result": res})


@router.post("/setup-card/html", response_class=HTMLResponse)
def setup_card_html(req: SetupCardRequest):
    raw = dict(req.raw)
    if req.mill == "Plate":
        raw.setdefault("Rolling_Type", infer_rolling_route(raw))
    preds = predict_selected_engine(req.mill, raw, req.engine)
    ind = physical(raw, req.mill)
    html = build_mill_setup_card_html(req.mill, raw, preds, ind, engine=req.engine)
    return HTMLResponse(
        content=html,
        headers={
            "Content-Disposition": f'attachment; filename="{req.mill.lower()}_mill_setup_card.html"'
        },
    )
