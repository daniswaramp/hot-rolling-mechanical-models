"""Streamlit-free multi-engine scoring, champion selection, conformal scaling, and sweep helpers."""

import os
import sys
import json

for _thread_cap in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_thread_cap, "2")

import numpy as np
import pandas as pd

APP_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "app")
REPO_ROOT = os.path.dirname(APP_DIR)
for _p in (APP_DIR, REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import model_loader as ml  # noqa: E402
import physics  # noqa: E402
import spec_checker as sc  # noqa: E402

from api.core.cache import cache_data, cache_resource  # noqa: E402
from api.core.physics_ext import (  # noqa: E402
    _sync_tb_thickness_frame,
    align,
    candidate_columns,
    feature_matrix,
    infer_rolling_route,
    prepare_frame,
    prepared,
)
from api.core.specs import (  # noqa: E402
    HEADER_SWEEP_SIGN,
    TARGET_LABEL,
    defaults,
)

NLR_TERM_NAMES = {
    "t": "t",
    "sigma_ss": "σ<sub>ss</sub>",
    "CE": "CE",
    "CoolingRate": "CR",
    "eps_total": "ε<sub>total</sub>",
}


@cache_resource(show_spinner=False)
def bundles(mill):
    return {k: ml.load_model_bundle(mill, k) for k in TARGET_LABEL[mill]}


@cache_resource(show_spinner=False)
def linear_families(mill):
    path = os.path.join(REPO_ROOT, "models", "linear_families.json")
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh).get(mill, {})
    except (OSError, ValueError):
        return {}


@cache_resource(show_spinner=False)
def nlr_models(mill):
    path = os.path.join(REPO_ROOT, "models", "nlr_models.json")
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh).get(mill, {})
    except (OSError, ValueError):
        return {}


@cache_resource(show_spinner=False)
def boosted_index(mill):
    """Which boosted artifacts exist for this route, and their holdout scores."""
    base = os.path.join(REPO_ROOT, "models", "boosted_out")
    try:
        with open(os.path.join(base, "boosted_metrics.json"), "r", encoding="utf-8") as fh:
            metrics = json.load(fh)
    except (OSError, ValueError):
        return {}
    index = {}
    for key, meta in metrics.items():
        m, target, family = key.split("|")
        if m == mill:
            index.setdefault(family, {})[target] = meta
    return index


@cache_resource(show_spinner=False)
def boosted_model(mill, family, target):
    base = os.path.join(REPO_ROOT, "models", "boosted_out")
    stem = os.path.join(base, f"{mill}_{target}_{family}")
    try:
        if family == "xgb":
            from xgboost import XGBRegressor
            model = XGBRegressor()
            model.load_model(stem + ".ubj")
        elif family == "lgbm":
            import lightgbm as lgb
            model = lgb.Booster(model_file=stem + ".txt")
        else:
            from catboost import CatBoostRegressor
            model = CatBoostRegressor()
            model.load_model(stem + ".cbm")
        return model
    except Exception:
        return None


@cache_resource(show_spinner=False)
def champion_plan(mill):
    """Determines the champion model family and holdout stats per target."""
    index = boosted_index(mill)
    plan = {}
    for target in TARGET_LABEL[mill]:
        best_fam, best_r2, best_rmse = None, -999.0, None
        for fam in ("cat", "xgb", "lgbm"):
            if fam in index and target in index[fam]:
                r2 = float(index[fam][target].get("r2", -999.0))
                if r2 > best_r2:
                    best_r2 = r2
                    best_fam = fam
                    best_rmse = float(index[fam][target].get("rmse", 0.0))
        if best_fam is not None:
            plan[target] = {"family": best_fam, "r2": best_r2, "rmse": best_rmse}
        else:
            plan[target] = None
    return plan


def _importance_array(value):
    try:
        arr = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        return None
    if arr.ndim != 1 or arr.size == 0 or not np.isfinite(arr).all():
        return None
    return arr


def _read_importances(model):
    for accessor in ("feature_importances_", "get_feature_importance", "feature_importance"):
        try:
            value = getattr(model, accessor)
            arr = _importance_array(value() if callable(value) else value)
        except Exception:
            continue
        if arr is not None:
            return arr
    return None


@cache_data(show_spinner=False)
def champion_importances(mill):
    plan = champion_plan(mill)
    out = {}
    for target, cfg in plan.items():
        fam = (cfg or {}).get("family")
        if fam not in ("cat", "xgb", "lgbm"):
            continue
        model = boosted_model(mill, fam, target)
        if model is None:
            continue
        raw = _read_importances(model)
        if raw is None:
            continue
        cols = boosted_index(mill).get(fam, {}).get(target, {}).get("features")
        if cols is None or len(cols) != raw.size or raw.size == 0:
            continue
        if not np.isfinite(raw).all() or raw.sum() <= 0:
            continue
        shares = raw / raw.sum()
        out[target] = sorted(zip(cols, shares.tolist()), key=lambda pair: pair[1])
    return out


def _holdout_r2(mill, key):
    try:
        ci = ml.get_ci_data(mill)
        if not ci.empty and "Target" in ci.columns:
            row = ci[ci["Target"] == key]
            if not row.empty and "Val_R2" in row.columns and pd.notna(row["Val_R2"].values[0]):
                return float(row["Val_R2"].values[0])
        lb = ml.get_leaderboard_data(mill)
        if not lb.empty and "Target" in lb.columns:
            row = lb[lb["Target"] == key]
            if not row.empty and "Final_Val_R2" in row.columns and pd.notna(row["Final_Val_R2"].values[0]):
                return float(row["Final_Val_R2"].values[0])
    except Exception:
        pass
    return None


def _nlr_scores(mill, frame):
    """Vectorised NLR: the same five terms predict_nlr builds, for a whole frame."""
    table = nlr_models(mill)
    out = pd.DataFrame(index=frame.index)
    if not table:
        return out
    thick = pd.to_numeric(
        frame.get("Plate_T_mm" if mill == "Plate" else "Coil_T_mm"),
        errors="coerce",
    ).fillna(16.0 if mill == "Plate" else 6.0).clip(lower=1.0)
    slab = pd.to_numeric(
        frame.get("Slab_T_mm" if mill == "Plate" else "TB_Thick_mm"),
        errors="coerce",
    ).fillna(218.0 if mill == "Plate" else 32.0).clip(lower=1.0)
    headers = (
        pd.to_numeric(frame.get("ACC_Laminar_Header"), errors="coerce").fillna(0.0)
        if mill == "Plate"
        else pd.Series(0.0, index=frame.index)
    )

    def num(col, default):
        return pd.to_numeric(frame.get(col), errors="coerce").fillna(default)

    terms = {
        "t": thick,
        "sigma_ss": (
            32 * num("Chem_Mn", .9) + 84 * num("Chem_Si", .2)
            + 38 * num("Chem_Cu", .02) + 32 * num("Chem_Ni", .02)
        ),
        "CE": (
            num("Chem_C", .16) + num("Chem_Mn", .9) / 6
            + (num("Chem_Cr", .02) + num("Chem_Mo", .01) + num("Chem_V", .005)) / 5
            + (num("Chem_Ni", .02) + num("Chem_Cu", .02)) / 15
        ),
        "CoolingRate": (headers + 0.1) / thick ** 1.5,
        "eps_total": np.log(slab / thick),
    }
    for key, model in table.items():
        value = pd.Series(float(model["intercept"]), index=frame.index)
        for term in model["terms"]:
            values = terms.get(term["var"])
            if values is None:
                continue
            value = value + term["coef"] * values ** term["power"]
        out[key] = value
    return out


def score_frame(mill, frame, engine="Champion GBDT (Recommended)"):
    """Vectorised scoring: features once, then every target."""
    frame = prepare_frame(mill, frame)
    X = feature_matrix(mill, frame)
    out = pd.DataFrame(index=frame.index)
    if engine == "OLS / Linear":
        for key, spec in linear_families(mill).items():
            if spec["ols"]["r2"] < 0.15:
                continue
            missing = [c for c in spec["features"] if c not in X.columns]
            if missing:
                continue
            values = X[spec["features"]].to_numpy(dtype=float)
            values = np.nan_to_num(values, nan=0.0)
            out[key] = spec["ols"]["intercept"] + values @ np.asarray(spec["ols"]["coef"], dtype=float)
    elif engine == "NLR":
        out = _nlr_scores(mill, frame)
    elif engine in ("Champion GBDT (Recommended)", "CatBoost", "XGBoost", "LightGBM"):
        plan = champion_plan(mill)
        idx = boosted_index(mill)
        for key in TARGET_LABEL[mill]:
            if engine == "Champion GBDT (Recommended)":
                cfg = plan.get(key) or {}
                fam = cfg.get("family")
            else:
                fam = {"CatBoost": "cat", "XGBoost": "xgb", "LightGBM": "lgbm"}[engine]
            model = boosted_model(mill, fam, key) if fam in ("cat", "xgb", "lgbm") else None
            if model is not None and fam in idx and key in idx[fam]:
                cols = idx[fam][key].get("features") or list(X.columns)
                aligned = pd.DataFrame(
                    {c: (X[c] if c in X.columns else 0.0) for c in cols},
                    index=X.index,
                ).to_numpy(dtype=float)
                try:
                    out[key] = np.asarray(model.predict(aligned)).ravel()
                    continue
                except Exception:
                    pass
            for use_tuned in (True, False):
                bundle = ml.load_model_bundle(mill, key, use_tuned=use_tuned)
                if bundle is None:
                    continue
                filled = False
                for cols in candidate_columns(bundle, X):
                    try:
                        out[key] = bundle["model"].predict(align(X, cols))
                        filled = True
                        break
                    except Exception:
                        continue
                if filled:
                    break
    elif engine == "Ensemble (.joblib)":
        for key, bundle in bundles(mill).items():
            if bundle is None:
                continue
            out[key] = np.nan
            for cols in candidate_columns(bundle, X):
                try:
                    out[key] = bundle["model"].predict(align(X, cols))
                    break
                except Exception:
                    continue
    else:
        raise ValueError(f"Unsupported scoring engine: {engine!r}")

    if mill == "Plate" and "TS_BN" in out.columns and "TS_AN" in out.columns:
        delta_ts, delta_ys, delta_el = ml.plate_softening_deltas_frame(frame)
        ts_cap = out["TS_BN"] - delta_ts
        out["TS_AN"] = out["TS_AN"].mask(out["TS_AN"].notna() & (out["TS_AN"] > ts_cap), ts_cap)
        if "YS_BN" in out.columns and "YS_AN" in out.columns:
            ys_cap = out["YS_BN"] - delta_ys
            out["YS_AN"] = out["YS_AN"].mask(out["YS_AN"].notna() & (out["YS_AN"] > ys_cap), ys_cap)
        if "EL_BN" in out.columns and "EL_AN" in out.columns:
            el_floor = out["EL_BN"] + delta_el
            out["EL_AN"] = out["EL_AN"].mask(out["EL_AN"].notna() & (out["EL_AN"] < el_floor), el_floor)
    return out


def get_target_interval_half(mill, key, default_rmse=None):
    """Returns the 95% split-conformal prediction interval half-width."""
    conf = pd.DataFrame()
    try:
        if hasattr(ml, "get_conformal_intervals"):
            conf = ml.get_conformal_intervals(mill)
        else:
            conf_path = os.path.join(REPO_ROOT, mill, "reports", "conformal_intervals.csv")
            if os.path.exists(conf_path):
                conf = pd.read_csv(conf_path)
    except Exception:
        conf = pd.DataFrame()

    if not conf.empty and "Target" in conf.columns:
        row = conf[conf["Target"] == key]
        if not row.empty and "Conformal_Half_Width_95" in row.columns and pd.notna(row["Conformal_Half_Width_95"].values[0]):
            return float(row["Conformal_Half_Width_95"].values[0])
    if default_rmse and default_rmse > 0:
        return float(1.96 * default_rmse)
    try:
        ci = ml.get_ci_data(mill)
        if not ci.empty and "Target" in ci.columns:
            row = ci[ci["Target"] == key]
            if not row.empty and "Val_RMSE" in row.columns and pd.notna(row["Val_RMSE"].values[0]):
                return float(1.96 * float(row["Val_RMSE"].values[0]))
    except Exception:
        pass
    try:
        return float(ml.TARGET_CONFIG[mill][key]["tol"] * 0.5)
    except Exception:
        return 15.0


def predict_one(mill, raw):
    frame = prepare_frame(mill, pd.DataFrame([prepared(raw, mill)]))
    X = feature_matrix(mill, frame)
    out, last_error = {}, {}
    for key, bundle in bundles(mill).items():
        if bundle is None:
            continue
        value = np.nan
        for cols in candidate_columns(bundle, X):
            try:
                value = float(bundle["model"].predict(align(X, cols))[0])
                last_error.pop(key, None)
                break
            except Exception as exc:
                last_error[key] = f"{type(exc).__name__}: {exc}"
        half = get_target_interval_half(mill, key)
        r2_val = _holdout_r2(mill, key)
        label, unit = TARGET_LABEL[mill].get(key, (key, ""))
        out[key] = {
            "name": label,
            "pred": round(value, 2) if np.isfinite(value) else float("nan"),
            "unit": unit,
            "ci_low": round(value - half, 2) if np.isfinite(value) else float("nan"),
            "ci_high": round(value + half, 2) if np.isfinite(value) else float("nan"),
            "r2": r2_val,
            "error": last_error.get(key, ""),
        }
    return out


def physical(raw, mill):
    merged = dict(raw)
    merged.setdefault("ACC_Headers_n", raw.get("ACC_Laminar_Header", 8.0))
    merged.setdefault("FM_Entry_Temp", raw.get("FM_Temp_Before_Rolling", 985.0))
    return ml.compute_physical_indicators(merged, mill)


def predict_nlr(mill, raw):
    table = nlr_models(mill)
    if not table:
        return {}
    frame = prepare_frame(mill, pd.DataFrame([prepared(raw, mill)]))
    scores = _nlr_scores(mill, frame)
    out = {}
    for key, model in table.items():
        if key in scores and np.isfinite(scores[key].iloc[0]):
            out[key] = {"pred": float(scores[key].iloc[0]), "r2": float(model.get("r2", 0.0))}
    return out


def predict_boosted(mill, raw, family):
    index = boosted_index(mill)
    if family not in index:
        return {}
    frame = prepare_frame(mill, pd.DataFrame([prepared(raw, mill)]))
    X = feature_matrix(mill, frame)
    out = {}
    for target, meta in index[family].items():
        model = boosted_model(mill, family, target)
        if model is None:
            continue
        cols = meta.get("features") or list(X.columns)
        aligned = pd.DataFrame(
            {c: (X[c] if c in X.columns else 0.0) for c in cols},
            index=X.index,
        ).to_numpy(dtype=float)
        out[target] = {
            "pred": float(np.asarray(model.predict(aligned)).ravel()[0]),
            "r2": float(meta.get("r2", 0.0)),
        }
    return out


def predict_linear(mill, raw, family):
    table = linear_families(mill)
    if not table:
        return {}
    frame = prepare_frame(mill, pd.DataFrame([prepared(raw, mill)]))
    X = feature_matrix(mill, frame)
    row = X.iloc[0]
    out = {}
    for key, spec in table.items():
        values = np.array(
            [float(row[c]) if c in row.index and np.isfinite(row[c]) else 0.0 for c in spec["features"]],
            dtype=float,
        )
        if family == "OLS":
            value = spec["ols"]["intercept"] + float(np.dot(spec["ols"]["coef"], values))
            r2 = spec["ols"]["r2"]
        else:
            z = (values - np.array(spec["ridge"]["scaler_mean"])) / np.array(spec["ridge"]["scaler_scale"])
            value = spec["ridge"]["intercept"] + float(np.dot(spec["ridge"]["coef"], z))
            r2 = spec["ridge"]["r2"]
        if r2 < 0.15:
            continue
        out[key] = {"pred": float(value), "r2": float(r2)}
    return out


def predict_champion(mill, raw):
    frame = prepare_frame(mill, pd.DataFrame([prepared(raw, mill)]))
    X = feature_matrix(mill, frame)
    plan = champion_plan(mill)
    out = {}
    for key in TARGET_LABEL[mill]:
        label, unit = TARGET_LABEL[mill].get(key, (key, ""))
        cfg = plan.get(key) or {}
        fam = cfg.get("family")
        value = np.nan
        err = ""
        if fam in ("xgb", "lgbm", "cat"):
            model = boosted_model(mill, fam, key)
            if model is not None:
                meta = boosted_index(mill).get(fam, {}).get(key, {})
                cols = meta.get("features") or list(X.columns)
                aligned = pd.DataFrame(
                    {c: (X[c] if c in X.columns else 0.0) for c in cols},
                    index=X.index,
                ).to_numpy(dtype=float)
                try:
                    value = float(np.asarray(model.predict(aligned)).ravel()[0])
                except Exception as exc:
                    err = f"{type(exc).__name__}: {exc}"
        if not np.isfinite(value):
            bundle = ml.load_model_bundle(mill, key)
            if bundle is not None:
                for cols in candidate_columns(bundle, X):
                    try:
                        value = float(bundle["model"].predict(align(X, cols))[0])
                        err = ""
                        fam = "ensemble"
                        break
                    except Exception as exc:
                        err = f"{type(exc).__name__}: {exc}"
        if not np.isfinite(value) and not err:
            err = "no scoring artifact for this target"
        half = get_target_interval_half(mill, key, default_rmse=cfg.get("rmse"))
        out[key] = {
            "name": label,
            "pred": round(value, 2) if np.isfinite(value) else float("nan"),
            "unit": unit,
            "ci_low": round(value - half, 2) if np.isfinite(value) else float("nan"),
            "ci_high": round(value + half, 2) if np.isfinite(value) else float("nan"),
            "family": fam,
            "r2": cfg.get("r2", _holdout_r2(mill, key)),
            "error": err,
        }
    return out


def predict_selected_engine(mill, raw, engine):
    if engine == "Champion GBDT (Recommended)":
        out = predict_champion(mill, raw)
    elif engine == "Ensemble (.joblib)":
        out = predict_one(mill, raw)
    elif engine in ("CatBoost", "XGBoost", "LightGBM"):
        fam_key = {"CatBoost": "cat", "XGBoost": "xgb", "LightGBM": "lgbm"}[engine]
        boosted = predict_boosted(mill, raw, fam_key)
        frame = prepare_frame(mill, pd.DataFrame([prepared(raw, mill)]))
        X = feature_matrix(mill, frame)
        index = boosted_index(mill).get(fam_key, {})
        out = {}
        for key in TARGET_LABEL[mill]:
            label, unit = TARGET_LABEL[mill].get(key, (key, ""))
            if key in boosted and np.isfinite(boosted[key].get("pred", np.nan)):
                value = boosted[key]["pred"]
                meta = index.get(key, {})
                half = get_target_interval_half(mill, key, default_rmse=meta.get("rmse"))
                out[key] = {
                    "name": label,
                    "pred": round(value, 2),
                    "unit": unit,
                    "ci_low": round(value - half, 2),
                    "ci_high": round(value + half, 2),
                    "family": fam_key,
                    "r2": meta.get("r2", 0.0),
                    "error": "",
                }
            else:
                bundle = ml.load_model_bundle(mill, key)
                value = np.nan
                if bundle is not None:
                    for cols in candidate_columns(bundle, X):
                        try:
                            value = float(bundle["model"].predict(align(X, cols))[0])
                            break
                        except Exception:
                            continue
                half = ml.TARGET_CONFIG[mill][key]["tol"] * 0.5
                out[key] = {
                    "name": label,
                    "pred": round(value, 2) if np.isfinite(value) else float("nan"),
                    "unit": unit,
                    "ci_low": round(value - half, 2) if np.isfinite(value) else float("nan"),
                    "ci_high": round(value + half, 2) if np.isfinite(value) else float("nan"),
                    "family": "ensemble",
                    "r2": 0.0,
                    "error": "" if np.isfinite(value) else f"Not available in {engine}",
                }
    elif engine == "OLS / Linear":
        lin_table = linear_families(mill)
        lin = predict_linear(mill, raw, "OLS")
        champ = predict_champion(mill, raw)
        out = {}
        for key in TARGET_LABEL[mill]:
            label, unit = TARGET_LABEL[mill].get(key, (key, ""))
            if key in lin and np.isfinite(lin[key].get("pred", np.nan)):
                val = lin[key]["pred"]
                r2 = lin[key]["r2"]
                half = ml.TARGET_CONFIG[mill][key]["tol"] * 0.5
                out[key] = {
                    "name": label,
                    "pred": round(val, 2),
                    "unit": unit,
                    "ci_low": round(val - half, 2),
                    "ci_high": round(val + half, 2),
                    "family": "OLS",
                    "r2": r2,
                    "error": "",
                }
            else:
                item = dict(champ[key])
                item["error"] = (
                    "no linear family is shipped for this route"
                    if not lin_table
                    else "Linear R2 < 0.15 (showing Champion GBDT)"
                )
                out[key] = item
    else:
        out = predict_champion(mill, raw)

    if mill == "Plate":
        out = ml.apply_plate_normalizing_coupling(raw, out)
    return out


def single_target(mill, raw, engine, key):
    try:
        preds = predict_selected_engine(mill, raw, engine)
    except Exception as exc:
        return np.nan, f"{type(exc).__name__}: {exc}"
    res = preds.get(key)
    if not res:
        return np.nan, f"{engine} returned no result for {key}"
    value = res.get("pred", np.nan)
    if not np.isfinite(value):
        return np.nan, res.get("error") or f"{engine} could not score {key}"
    return float(value), ""


def _scaled_interval(res, key, mult=1.0):
    lo = float(res["ci_low"])
    hi = float(res["ci_high"])
    pred = float(res["pred"])
    mult = float(mult)
    if abs(mult - 1.0) < 1e-9 or not (np.isfinite(pred) and np.isfinite(lo) and np.isfinite(hi)):
        return lo, hi
    adj_lo = pred - max(0.0, pred - lo) * mult
    adj_hi = pred + max(0.0, hi - pred) * mult
    if key.startswith(("EL_", "Impact_", "Z_")):
        adj_lo = max(0.0, adj_lo)
    return round(adj_lo, 2), round(adj_hi, 2)


def iso_line_value(mill, label, target, thickness, rolling_type="AR"):
    import optimizer  # noqa: PLC0415

    _labels, lookup = sc.spec_grade_options()
    pair = lookup.get(label)
    if pair is None:
        return None
    spec, grade = pair
    try:
        reqs, _info = optimizer.spec_requirements(
            spec, grade, float(thickness), mill, rolling_type=rolling_type, chemistry=None
        )
    except Exception:
        return None
    for req in reqs:
        if req.get("key") == target and req.get("direction") == "min":
            try:
                val = float(req.get("required"))
            except (TypeError, ValueError):
                continue
            if np.isfinite(val):
                return val
    return None


def surface_ood_mask(mill, xs, ys, x_key, y_key, base):
    import optimizer  # noqa: PLC0415

    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    nx, ny = len(xs), len(ys)
    frame = pd.DataFrame([dict(base) for _ in range(nx * ny)])
    frame[x_key] = np.repeat(xs, ny)
    frame[y_key] = np.tile(ys, nx)
    has_ratio = "TB_Ratio" in (base or {})
    _sync_tb_thickness_frame(mill, frame, (x_key, y_key), raw_has_ratio=has_ratio)
    ood_keys = [x_key, y_key]
    gauge_col = "Plate_T_mm" if mill == "Plate" else "Coil_T_mm"
    tb_col = "TB_Thickness_mm" if mill == "Plate" else "TB_Thick_mm"
    if tb_col in frame.columns and ("TB_Ratio" in (x_key, y_key) or (gauge_col in (x_key, y_key) and has_ratio)):
        ood_keys.append(tb_col)
    mask = optimizer.ood_mask(mill, frame, ood_keys)
    return mask.to_numpy(dtype=bool).reshape(nx, ny)


def monotone_guardrail(scores, x_key, mill):
    if mill != "Plate" or x_key != "ACC_Laminar_Header":
        return scores
    from scipy.optimize import isotonic_regression
    out = scores.copy()
    for key, sign in HEADER_SWEEP_SIGN.items():
        if key not in out.columns:
            continue
        y = pd.to_numeric(out[key], errors="coerce").to_numpy(dtype=float)
        fit = isotonic_regression(y, increasing=(sign > 0))
        out[key] = fit.x if hasattr(fit, "x") else fit
    return out


@cache_data(show_spinner=False)
def _slice_scores(mill, x_key, xs, engine, raw_tuple, couple_post=False):
    raw_dict = dict(raw_tuple)
    frame = pd.DataFrame([raw_dict for _ in range(len(xs))])
    frame[x_key] = np.asarray(xs, dtype=float)
    _sync_tb_thickness_frame(mill, frame, (x_key,), raw_has_ratio=("TB_Ratio" in raw_dict))
    if mill == "Plate" and couple_post and x_key == "ACC_Laminar_Header":
        frame["ACC_Temp_Post_Laminar"] = physics.post_laminar_temp(
            frame["FM_Finish_Temp"], frame[x_key], frame["Plate_T_mm"]
        )
    scores = score_frame(mill, frame, engine=engine)
    return monotone_guardrail(scores, x_key, mill)


@cache_resource(show_spinner=False)
def boot_check(mill):
    try:
        raw = defaults(mill)
        if mill == "Plate":
            raw["Rolling_Type"] = infer_rolling_route(raw)
        out = predict_champion(mill, raw)
        scored = {k: v["pred"] for k, v in out.items()}
        good = sum(1 for v in scored.values() if np.isfinite(v))
        first_error = next((v["error"] for v in out.values() if v.get("error")), "")
        return {mill: (good, len(scored), first_error)}
    except Exception as exc:
        return {mill: (0, 0, f"{type(exc).__name__}: {exc}")}


@cache_data
def load_val_predictions(mill):
    fname = "validation_predictions.csv" if mill == "Plate" else "hrc_validation_predictions.csv"
    p = os.path.join(REPO_ROOT, mill, "reports", fname)
    if os.path.exists(p):
        try:
            return pd.read_csv(p)
        except Exception:
            return pd.DataFrame()
    return pd.DataFrame()
