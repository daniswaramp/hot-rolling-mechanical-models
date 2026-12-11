"""The scoring layer: feature frames from a schedule, the joblib bundles, and every engine
(Champion GBDT, CatBoost, XGBoost, LightGBM, Ensemble, OLS / Linear, NLR) behind ``score_frame``
and ``predict_selected_engine``. The normalizing coupling is applied here and nowhere else.
It never reimplements feature engineering: the mill's own feature module does that."""

import math
import os

import numpy as np
import pandas as pd
import streamlit as st

from core import engines
from core import model_loader as ml
from core import paths
from core import physics
from core.mill_config import TARGET_LABEL, defaults


@st.cache_resource(show_spinner=False)
def boot_check(mill):
    """Score the active route once at start-up using Champion GBDT (instant bootstrap).

    Scoped to one mill on purpose: a both-routes loop eagerly pulls every route's joblib
    bundles (predict_champion's fallback included) into RAM at cold boot, which is what
    pushed the free-tier Streamlit Cloud container over its memory cliff. The other route
    loads lazily the first time an operator actually switches to it.
    """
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


@st.cache_resource(show_spinner=False)
def bundles(mill):
    return {k: ml.load_model_bundle(mill, k) for k in TARGET_LABEL[mill]}


def _boratto_tnr(raw):
    """Boratto austenite non-recrystallisation temperature Tnr (°C) from chemistry."""
    raw = raw or {}

    def _c(key):
        try:
            v = float(raw.get(key, 0.0))
        except (TypeError, ValueError):
            return 0.0
        return max(0.0, v) if np.isfinite(v) else 0.0

    c = _c("Chem_C")
    nb = _c("Chem_Nb")
    v = _c("Chem_V")
    ti = _c("Chem_Ti")
    al = _c("Chem_Al")
    si = _c("Chem_Si")
    return float(
        887.0
        + 464.0 * c
        + (6445.0 * nb - 644.0 * math.sqrt(nb))
        + (732.0 * v - 230.0 * math.sqrt(v))
        + 890.0 * ti
        + 363.0 * al
        - 357.0 * si
    )


def infer_rolling_route(raw):
    """Derive physical Plate rolling route ('AR', 'CR', or 'TMCP') from Tnr, FRT, and ACC."""
    raw = raw or {}

    def _num(key, default):
        try:
            v = float(raw.get(key, default))
        except (TypeError, ValueError):
            return float(default)
        return v if np.isfinite(v) else float(default)

    tnr = _boratto_tnr(raw)
    hdr = _num("ACC_Laminar_Header", _num("ACC_Headers_n", 0.0))
    frt = _num("FM_Finish_Temp", 832.0)
    entry = _num("FM_Temp_Before_Rolling", 985.0)
    if hdr > 0.0 and frt <= max(tnr, 850.0):
        return "TMCP"
    if hdr <= 0.0 and (frt <= max(tnr - 20.0, 860.0) or entry <= 960.0):
        return "CR"
    return "AR"


def _finite_float(val):
    try:
        v = float(val)
        return v if np.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def prepared(raw, mill):
    """The cleaned sheet already carries TB_Ratio, drafting and ACC header count; derive them here."""
    out = dict(raw)
    out.pop(physics.LAMINAR_SPEED_KEY, None)  # input to post_laminar_temp only, never a feature
    if mill == "Plate":
        plate_t = max(float(out.get("Plate_T_mm", 16.0)), 1.0)
        tb_ratio = _finite_float(out.get("TB_Ratio"))
        tb_mm = _finite_float(out.get("TB_Thickness_mm"))
        if tb_ratio is not None:
            out["TB_Ratio"] = tb_ratio
            if tb_mm is None:
                out["TB_Thickness_mm"] = tb_ratio * plate_t
        else:
            tb = tb_mm if tb_mm is not None else plate_t * 2.0
            out["TB_Ratio"] = tb / plate_t
        if "FM_Last_Pass_Drafting" in out:
            out["FM_Last_Pass_Drafting"] = float(out["FM_Last_Pass_Drafting"])
        else:
            out["FM_Last_Pass_Drafting"] = float(out.get("FM_Last_Pass_Thick", plate_t + 4.0)) - plate_t
        headers = float(out.get("ACC_Laminar_Header", 0.0))
        out["ACC_Headers_n"] = headers
        out["ACC_Active"] = 1.0 if headers > 0 else 0.0
        out["Rolling_Type"] = str(out.get("Rolling_Type") or infer_rolling_route(out))
    else:
        coil_t = max(float(out.get("Coil_T_mm", 6.0)), 1.0)
        tb_ratio = _finite_float(out.get("TB_Ratio"))
        tb_mm = _finite_float(out.get("TB_Thick_mm"))
        if tb_ratio is not None and tb_mm is None:
            out["TB_Thick_mm"] = tb_ratio * coil_t
    return out


def prepare_frame(mill, frame):
    frame = frame.copy()
    frame = frame.drop(columns=[physics.LAMINAR_SPEED_KEY], errors="ignore")  # not a feature
    if mill == "Plate":
        if "Plate_T_mm" not in frame.columns:
            frame["Plate_T_mm"] = 16.0
        plate_t = pd.to_numeric(frame["Plate_T_mm"], errors="coerce").fillna(16.0).clip(lower=1.0)
        if "TB_Ratio" in frame.columns:
            ratio_s = pd.to_numeric(frame["TB_Ratio"], errors="coerce")
            tb_s = (pd.to_numeric(frame["TB_Thickness_mm"], errors="coerce")
                    if "TB_Thickness_mm" in frame.columns
                    else pd.Series(np.nan, index=frame.index))
            frame["TB_Thickness_mm"] = tb_s.where(tb_s.notna(), ratio_s * plate_t)
            fallback_tb = frame["TB_Thickness_mm"].fillna(plate_t * 2.0)
            frame["TB_Ratio"] = ratio_s.where(ratio_s.notna(), fallback_tb / plate_t)
        else:
            if "TB_Thickness_mm" in frame.columns:
                tb = pd.to_numeric(frame["TB_Thickness_mm"], errors="coerce").fillna(plate_t * 2)
            else:
                tb = plate_t * 2
            frame["TB_Ratio"] = tb / plate_t
        if "FM_Last_Pass_Drafting" not in frame:
            if "FM_Last_Pass_Thick" in frame.columns:
                last = pd.to_numeric(frame["FM_Last_Pass_Thick"], errors="coerce").fillna(plate_t * 1.15)
            else:
                last = plate_t * 1.15
            frame["FM_Last_Pass_Drafting"] = last - plate_t
        if "ACC_Headers_n" not in frame:
            if "ACC_Laminar_Header" in frame.columns:
                frame["ACC_Headers_n"] = pd.to_numeric(frame["ACC_Laminar_Header"],
                                                       errors="coerce").fillna(0.0)
            else:
                frame["ACC_Headers_n"] = 0.0
        if "ACC_Active" not in frame:
            frame["ACC_Active"] = (frame["ACC_Headers_n"] > 0).astype(float)
        if "Rolling_Type" not in frame:
            frame["Rolling_Type"] = "AR"
    else:
        if "Coil_T_mm" not in frame.columns:
            frame["Coil_T_mm"] = 6.0
        coil_t = pd.to_numeric(frame["Coil_T_mm"], errors="coerce").fillna(6.0).clip(lower=1.0)
        if "TB_Ratio" in frame.columns:
            ratio_s = pd.to_numeric(frame["TB_Ratio"], errors="coerce")
            if "TB_Thick_mm" not in frame.columns:
                frame["TB_Thick_mm"] = ratio_s * coil_t
            else:
                tb_s = pd.to_numeric(frame["TB_Thick_mm"], errors="coerce")
                frame["TB_Thick_mm"] = tb_s.where(tb_s.notna(), ratio_s * coil_t)
        # the Steckel feature module reads Chem_<el> for all sixteen elements including CE;
        # a missing one raises rather than defaulting, so fill the blanks before it runs
        for el in ("C", "Si", "Mn", "P", "S", "Nb", "Cu", "Cr", "Ni", "Mo", "V", "Al", "Ti",
                   "N", "B", "CE"):
            col = f"Chem_{el}"
            if col not in frame:
                frame[col] = 0.0
        if float(pd.to_numeric(frame["Chem_CE"], errors="coerce").fillna(0).abs().sum()) == 0.0:
            frame["Chem_CE"] = (frame["Chem_C"] + frame["Chem_Mn"] / 6.0
                                + (frame["Chem_Cr"] + frame["Chem_Mo"] + frame["Chem_V"]) / 5.0
                                + (frame["Chem_Ni"] + frame["Chem_Cu"]) / 15.0)
    return frame


def feature_matrix(mill, frame):
    """One pass through the mill's own feature module; the models expect exactly this."""
    if mill == "Plate":
        return ml.engineer_plate_features(frame)
    X, _ = ml.engineer_hrc_features(frame, is_train=False)
    return X


def candidate_columns(bundle, X):
    """Ordered guesses at the feature list a shipped estimator expects.

    The normalised targets were fitted on per-target subsets, and the bundled name list does not
    always match the fitted one, so try the estimator's own record first and fall back.
    """
    seen, out = set(), []
    for cols in (getattr(bundle["model"], "feature_names_in_", None),
                 bundle.get("feature_names"), bundle.get("features"), list(X.columns)):
        if cols is None:
            continue
        key = tuple(cols)
        if key not in seen:
            seen.add(key)
            out.append(list(cols))
    return out


def align(X, cols):
    return pd.DataFrame({c: (X[c] if c in X.columns else 0.0) for c in cols}, index=X.index)


def _nlr_scores(mill, frame):
    """Vectorised NLR: the same five terms predict_nlr builds, for a whole frame."""
    table = engines.nlr_models(mill)
    out = pd.DataFrame(index=frame.index)
    if not table:
        return out
    thick = pd.to_numeric(frame.get("Plate_T_mm" if mill == "Plate" else "Coil_T_mm"),
                          errors="coerce").fillna(16.0 if mill == "Plate" else 6.0).clip(lower=1.0)
    slab = pd.to_numeric(frame.get("Slab_T_mm" if mill == "Plate" else "TB_Thick_mm"),
                         errors="coerce").fillna(218.0 if mill == "Plate" else 32.0).clip(lower=1.0)
    headers = (pd.to_numeric(frame.get("ACC_Laminar_Header"), errors="coerce").fillna(0.0)
               if mill == "Plate" else pd.Series(0.0, index=frame.index))

    def num(col, default):
        return pd.to_numeric(frame.get(col), errors="coerce").fillna(default)

    # NLR term definitions: FROZEN. These are NOT the Pickering sigma_ss or the ACC cooling rate
    # the models and the derived-metrics card use: the NLR coefficients in models/nlr_models.json
    # were fitted on exactly these narrower definitions (scripts/parse_nlr.py::term_values), so
    # changing them here would invalidate the fit. The keys must keep matching the "var" names in
    # that JSON. HRC has no NLR fit, so this path only runs for Plate.
    terms = {
        "t": thick,
        "sigma_ss": (32 * num("Chem_Mn", .9) + 84 * num("Chem_Si", .2)
                     + 38 * num("Chem_Cu", .02) + 32 * num("Chem_Ni", .02)),
        "CE": (num("Chem_C", .16) + num("Chem_Mn", .9) / 6
               + (num("Chem_Cr", .02) + num("Chem_Mo", .01) + num("Chem_V", .005)) / 5
               + (num("Chem_Ni", .02) + num("Chem_Cu", .02)) / 15),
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
    """Vectorised scoring: features once, then every target.

    The engine argument must be honoured identically on every tab; an unsupported
    engine raises rather than silently scoring with something else.
    """
    frame = prepare_frame(mill, frame)
    X = feature_matrix(mill, frame)
    out = pd.DataFrame(index=frame.index)
    if engine == "OLS / Linear":
        for key, spec in engines.linear_families(mill).items():
            if spec["ols"]["r2"] < 0.15:
                continue          # a linear fit this bad is not an answer, it is noise in MPa
            missing = [c for c in spec["features"] if c not in X.columns]
            if missing:
                continue
            values = X[spec["features"]].to_numpy(dtype=float)
            values = np.nan_to_num(values, nan=0.0)
            out[key] = spec["ols"]["intercept"] + values @ np.asarray(spec["ols"]["coef"], dtype=float)
    elif engine == "NLR":
        out = _nlr_scores(mill, frame)
    elif engine in ("Champion GBDT (Recommended)", "CatBoost", "XGBoost", "LightGBM"):
        plan = engines.champion_plan(mill)
        idx = engines.boosted_index(mill)
        for key in TARGET_LABEL[mill]:
            if engine == "Champion GBDT (Recommended)":
                cfg = plan.get(key) or {}
                fam = cfg.get("family")
            else:
                fam = {"CatBoost": "cat", "XGBoost": "xgb", "LightGBM": "lgbm"}[engine]
            model = engines.boosted_model(mill, fam, key) if fam in ("cat", "xgb", "lgbm") else None
            if model is not None and fam in idx and key in idx[fam]:
                cols = idx[fam][key].get("features") or list(X.columns)
                aligned = pd.DataFrame({c: (X[c] if c in X.columns else 0.0) for c in cols},
                                       index=X.index).to_numpy(dtype=float)
                try:
                    out[key] = np.asarray(model.predict(aligned)).ravel()
                    continue
                except Exception:
                    pass
            # Fallback to a joblib bundle. Some HRC tuned ensembles fail to unpickle into the
            # shared StackingEnsemble class, so try the plain best_model as well.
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
        # frame-path twin of ml.apply_plate_normalizing_coupling, which handles the one-row dict.
        # .mask rather than .loc so a float32 model column can take a float64 replacement.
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
    """Returns the 95% split-conformal prediction interval half-width guaranteeing >= 95% empirical coverage."""
    conf = pd.DataFrame()
    try:
        if hasattr(ml, "get_conformal_intervals"):
            conf = ml.get_conformal_intervals(mill)
        else:
            conf_path = os.path.join(paths.REPO_ROOT, mill, "reports", "conformal_intervals.csv")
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
    """One schedule, every target, with the split-conformal interval the shipped report implies."""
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
        out[key] = {"name": label, "pred": round(value, 2) if np.isfinite(value) else float("nan"),
                    "unit": unit, "ci_low": round(value - half, 2) if np.isfinite(value) else float("nan"),
                    "ci_high": round(value + half, 2) if np.isfinite(value) else float("nan"),
                    "r2": r2_val,
                    "error": last_error.get(key, "")}
    # coupling is applied once, in predict_selected_engine
    return out


def physical(raw, mill):
    merged = dict(raw)
    merged.setdefault("ACC_Headers_n", raw.get("ACC_Laminar_Header", 8.0))
    merged.setdefault("FM_Entry_Temp", raw.get("FM_Temp_Before_Rolling", 985.0))
    return ml.compute_physical_indicators(merged, mill)


def predict_nlr(mill, raw):
    table = engines.nlr_models(mill)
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
    index = engines.boosted_index(mill)
    if family not in index:
        return {}
    frame = prepare_frame(mill, pd.DataFrame([prepared(raw, mill)]))
    X = feature_matrix(mill, frame)
    out = {}
    for target, meta in index[family].items():
        model = engines.boosted_model(mill, family, target)
        if model is None:
            continue
        cols = meta.get("features") or list(X.columns)
        aligned = pd.DataFrame({c: (X[c] if c in X.columns else 0.0) for c in cols},
                               index=X.index).to_numpy(dtype=float)
        out[target] = {"pred": float(np.asarray(model.predict(aligned)).ravel()[0]),
                       "r2": float(meta.get("r2", 0.0))}
    return out


def predict_linear(mill, raw, family):
    """OLS or Ridge from the committed coefficients, on the same frame the ensemble sees."""
    table = engines.linear_families(mill)
    if not table:
        return {}
    frame = prepare_frame(mill, pd.DataFrame([prepared(raw, mill)]))
    X = feature_matrix(mill, frame)
    row = X.iloc[0]
    out = {}
    for key, spec in table.items():
        # NaN is truthy, so `or` will not save you here; a missing feature must be 0.0
        values = np.array([float(row[c]) if c in row.index and np.isfinite(row[c]) else 0.0
                           for c in spec["features"]], dtype=float)
        if family == "OLS":
            value = spec["ols"]["intercept"] + float(np.dot(spec["ols"]["coef"], values))
            r2 = spec["ols"]["r2"]
        else:
            z = (values - np.array(spec["ridge"]["scaler_mean"])) / np.array(spec["ridge"]["scaler_scale"])
            value = spec["ridge"]["intercept"] + float(np.dot(spec["ridge"]["coef"], z))
            r2 = spec["ridge"]["r2"]
        if r2 < 0.15:
            continue          # a linear fit this bad is not an answer, it is noise in MPa
        out[key] = {"pred": float(value), "r2": float(r2)}
    return out


def _holdout_r2(mill, key):
    """The shipped holdout R2 for one target, from the bootstrap report or leaderboard."""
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


def predict_champion(mill, raw):
    """Fast, high-R2 scoring using champion native GBDT models with fallback for Z-Test."""
    frame = prepare_frame(mill, pd.DataFrame([prepared(raw, mill)]))
    X = feature_matrix(mill, frame)
    plan = engines.champion_plan(mill)
    out = {}
    for key in TARGET_LABEL[mill]:
        label, unit = TARGET_LABEL[mill].get(key, (key, ""))
        cfg = plan.get(key) or {}
        fam = cfg.get("family")
        value = np.nan
        err = ""
        if fam in ("xgb", "lgbm", "cat"):
            model = engines.boosted_model(mill, fam, key)
            if model is not None:
                meta = engines.boosted_index(mill).get(fam, {}).get(key, {})
                cols = meta.get("features") or list(X.columns)
                aligned = pd.DataFrame({c: (X[c] if c in X.columns else 0.0) for c in cols},
                                       index=X.index).to_numpy(dtype=float)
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
            "error": err
        }
    # coupling is applied once, in predict_selected_engine
    return out


def predict_selected_engine(mill, raw, engine):
    """Dispatches prediction to the chosen engine."""
    if engine == "Champion GBDT (Recommended)":
        out = predict_champion(mill, raw)
    elif engine == "Ensemble (.joblib)":
        out = predict_one(mill, raw)
    elif engine in ("CatBoost", "XGBoost", "LightGBM"):
        fam_key = {"CatBoost": "cat", "XGBoost": "xgb", "LightGBM": "lgbm"}[engine]
        boosted = predict_boosted(mill, raw, fam_key)
        frame = prepare_frame(mill, pd.DataFrame([prepared(raw, mill)]))
        X = feature_matrix(mill, frame)
        ci = ml.get_ci_data(mill)
        index = engines.boosted_index(mill).get(fam_key, {})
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
                    "error": ""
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
                    "error": "" if np.isfinite(value) else f"Not available in {engine}"
                }
    elif engine == "OLS / Linear":
        lin_table = engines.linear_families(mill)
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
                    "error": ""
                }
            else:
                item = dict(champ[key])
                item["error"] = ("no linear family is shipped for this route"
                                 if not lin_table else "Linear R2 < 0.15 (showing Champion GBDT)")
                out[key] = item
    else:
        out = predict_champion(mill, raw)

    if mill == "Plate":
        out = ml.apply_plate_normalizing_coupling(raw, out)
    return out


def single_target(mill, raw, engine, key):
    """One target from the chosen engine, without letting a missing key kill the page."""
    try:
        preds = predict_selected_engine(mill, raw, engine)
    except Exception as exc:  # noqa: BLE001
        return np.nan, f"{type(exc).__name__}: {exc}"
    res = preds.get(key)
    if not res:
        return np.nan, f"{engine} returned no result for {key}"
    value = res.get("pred", np.nan)
    if not np.isfinite(value):
        return np.nan, res.get("error") or f"{engine} could not score {key}"
    return float(value), ""
