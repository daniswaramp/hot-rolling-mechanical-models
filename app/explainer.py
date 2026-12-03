"""
Explainability & Applicability Domain Module.
Provides native TreeSHAP feature attributions, metallurgical factor groupings,
and historical P01-P99 out-of-distribution (OOD) envelope monitoring.
"""

import os
import json
import sys
import numpy as np
import pandas as pd

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from api.core.cache import cache_data  # noqa: E402

# NOTE: xgboost / lightgbm / catboost are intentionally NOT imported at module
# level — each adds hundreds of MB of committed private memory and only the
# TreeSHAP attribution path needs them. They are imported inside
# compute_tree_shap_attribution on first use (Python caches them per process).

APP_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(APP_DIR)
MODELS_DIR = os.path.join(REPO_ROOT, "models")
BOOSTED_DIR = os.path.join(MODELS_DIR, "boosted_out")


@cache_data
def get_applicability_domain():
    """Loads historical P01, P99, min, max envelopes for Plate and HRC."""
    path = os.path.join(MODELS_DIR, "applicability_domain.json")
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


@cache_data
def get_boosted_metrics():
    """Loads feature index and champion performance metadata."""
    path = os.path.join(BOOSTED_DIR, "boosted_metrics.json")
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def _effective_domain_inputs(mill: str, raw_inputs: dict) -> dict:
    """Shallow copy of raw_inputs with derived TB thickness from TB_Ratio when absent."""
    eff = dict(raw_inputs or {})
    if mill == "Plate" and ("TB_Thickness_mm" not in eff or eff.get("TB_Thickness_mm") is None) and "TB_Ratio" in eff:
        try:
            ratio = float(eff["TB_Ratio"])
            gauge = float(eff.get("Plate_T_mm", 16.0))
            if np.isfinite(ratio) and np.isfinite(gauge):
                eff["TB_Thickness_mm"] = ratio * gauge
        except (TypeError, ValueError):
            pass
    elif mill == "HRC" and ("TB_Thick_mm" not in eff or eff.get("TB_Thick_mm") is None) and "TB_Ratio" in eff:
        try:
            ratio = float(eff["TB_Ratio"])
            gauge = float(eff.get("Coil_T_mm", 6.0))
            if np.isfinite(ratio) and np.isfinite(gauge):
                eff["TB_Thick_mm"] = ratio * gauge
        except (TypeError, ValueError):
            pass
    return eff


def check_applicability_domain(mill: str, raw_inputs: dict) -> tuple[list[dict], list[str]]:
    """
    Checks whether the input schedule extrapolates outside historical 98% mill envelope (P01 - P99).
    Also checks metallurgy domain constraints (e.g. SA 516 Gr 70 boiler domain for Normalized Plate).

    Plate TB_Thickness_mm caveat: the training stats bundle (models/training_stats.json) ships
    quartiles, not percentiles, so this envelope uses the historical min/max (15.7 - 80 mm) in
    place of P01/P99. The extrapolation warning therefore fires outside the full historical
    range, not outside a P01-P99 band.
    """
    domain = get_applicability_domain().get(mill, {})
    eff = _effective_domain_inputs(mill, raw_inputs)
    warnings = []
    notices = []

    # 1. Parameter Quantile Checks
    for param, bounds in domain.items():
        if param in eff:
            try:
                val = float(eff[param])
                p01 = bounds.get("p01")
                p99 = bounds.get("p99")
                if p01 is None or p99 is None or not (np.isfinite(p01) and np.isfinite(p99)):
                    continue
                if val < p01:
                    warnings.append({
                        "param": param,
                        "val": val,
                        "bound": p01,
                        "direction": "below historical 1st percentile"
                    })
                elif val > p99:
                    warnings.append({
                        "param": param,
                        "val": val,
                        "bound": p99,
                        "direction": "above historical 99th percentile"
                    })
            except (ValueError, TypeError):
                continue

    # 2. Metallurgy Physical Domain Notice: Plate Normalizing
    if mill == "Plate":
        c = float(eff.get("Chem_C", 0.15))
        mn = float(eff.get("Chem_Mn", 0.90))
        cr = float(eff.get("Chem_Cr", 0.02))
        mo = float(eff.get("Chem_Mo", 0.005))
        v = float(eff.get("Chem_V", 0.005))
        ni = float(eff.get("Chem_Ni", 0.02))
        cu = float(eff.get("Chem_Cu", 0.02))
        ce = c + (mn / 6.0) + ((cr + mo + v) / 5.0) + ((ni + cu) / 15.0)

        if ce < 0.38:
            notices.append(
                f"**Domain Notice (Alloy Class)**: Slab Carbon Equivalent (CE_IIW = {ce:.3f} < 0.38) "
                f"matches commodity mild structural steel (SS400 / A36 / SM400). "
                f"In plant practice, these grades are delivered strictly As-Rolled / TMCP. "
                f"Furnace normalizing is standard for pressure vessel boiler grades (SA 516 Gr 70, CE ≥ 0.38). "
                f"Predicted normalized properties show physical equilibrium softening if furnace-normalized."
            )

    return warnings, notices


def _core_bounds(bounds: dict) -> tuple:
    """Return the core (lo, hi) envelope for a domain entry.

    Prefers explicit P10-P90 if present; otherwise uses P05-P95 (which models/applicability_domain.json
    ships, avoiding false tail flags on zero-inflated microalloys); falls back to a 10%-inset P01-P99.
    """
    p10, p90 = bounds.get("p10"), bounds.get("p90")
    if p10 is not None and p90 is not None and np.isfinite(p10) and np.isfinite(p90):
        return float(p10), float(p90)
    p05, p95 = bounds.get("p05"), bounds.get("p95")
    if p05 is not None and p95 is not None and np.isfinite(p05) and np.isfinite(p95):
        return float(p05), float(p95)
    p01, p99 = bounds.get("p01"), bounds.get("p99")
    if p01 is not None and p99 is not None and np.isfinite(p01) and np.isfinite(p99):
        span = float(p99) - float(p01)
        return float(p01) + 0.10 * span, float(p99) - 0.10 * span
    return None, None


def adaptive_conformal_multiplier(mill: str, raw: dict, ar3: float = None) -> tuple:
    """Compute a locally adaptive conformal interval multiplier in [0.85, 1.35].

    Widens intervals for P01-P99 OOD extrapolation (+0.10 per OOD input) and for
    intercritical finishing near or below Ar3 (+0.12 when FRT - Ar3 < 25 K), and
    tightens to 0.90 when all monitored inputs sit comfortably in the core envelope
    with sufficient austenite finishing margin (FRT - Ar3 >= 40 K when Ar3 is given).
    """
    raw = raw or {}
    eff = _effective_domain_inputs(mill, raw)
    warnings, _notices = check_applicability_domain(mill, eff)
    n_ood = len(warnings)

    mult = 1.0
    reasons = []

    if n_ood > 0:
        mult += 0.10 * n_ood
        reasons.append(f"widened for OOD extrapolation ({n_ood} input{'s' if n_ood != 1 else ''} outside P01-P99)")

    frt_key = "FM_Finish_Temp" if mill == "Plate" else "Temp_FT_Avg_C"
    frt_margin = None
    ar3_val = None
    if ar3 is not None:
        try:
            ar3_candidate = float(ar3)
            frt_candidate = float(eff[frt_key])
            if np.isfinite(ar3_candidate) and np.isfinite(frt_candidate):
                ar3_val = ar3_candidate
                frt_margin = frt_candidate - ar3_val
        except (KeyError, TypeError, ValueError):
            frt_margin = None

    if frt_margin is not None and frt_margin < 25.0:
        mult += 0.12
        reasons.append(f"widened for intercritical scatter near Ar3 (FRT - Ar3 = {frt_margin:+.1f} K)")

    if not reasons:
        domain = get_applicability_domain().get(mill, {})
        all_in_core = True
        checked = 0
        for param, bounds in domain.items():
            if param not in eff:
                continue
            lo, hi = _core_bounds(bounds)
            if lo is None or hi is None:
                continue
            try:
                val = float(eff[param])
            except (TypeError, ValueError):
                all_in_core = False
                break
            if not np.isfinite(val) or not (lo <= val <= hi):
                all_in_core = False
                break
            checked += 1

        ar3_ok = (ar3 is None) or (frt_margin is not None and frt_margin >= 40.0)
        if checked > 0 and all_in_core and ar3_ok:
            mult = 0.90
            reasons.append("tightened for core in-domain schedule")

    mult = round(float(min(1.35, max(0.85, mult))), 4)
    if not reasons:
        return mult, "standard in-domain conformal envelope"
    return mult, "; ".join(reasons)


def compute_tree_shap_attribution(mill: str, target_key: str, X_row: pd.DataFrame, family: str = None) -> dict:
    """
    Computes exact TreeSHAP additive feature attributions:
    Prediction = Base_Value + Sum(SHAP_values)

    Pass the family the active engine actually scored with (streamlit_app.champion_plan); when it
    is omitted the lowest-RMSE family is used, which is a different definition of "champion" than
    the app's highest-R2 pick and can describe a different model than the number on screen.
    """
    metrics = get_boosted_metrics()

    # Identify champion family
    best_fam = None
    best_rmse = 999999.0
    best_feats = None
    for fam in ["xgb", "lgbm", "cat"]:
        k = f"{mill}|{target_key}|{fam}"
        if k not in metrics:
            continue
        if family is not None:
            if fam == family:
                best_fam, best_feats = fam, metrics[k].get("features", [])
                break
            continue
        if metrics[k]["rmse"] < best_rmse:
            best_rmse = metrics[k]["rmse"]
            best_fam = fam
            best_feats = metrics[k].get("features", [])

    if not best_fam or not best_feats:
        return {}

    # Align features
    X_aligned = pd.DataFrame(index=X_row.index)
    for col in best_feats:
        X_aligned[col] = X_row[col] if col in X_row.columns else 0.0

    try:
        if best_fam == "xgb":
            import xgboost as xgb
            m_path = os.path.join(BOOSTED_DIR, f"{mill}_{target_key}_xgb.ubj")
            if not os.path.exists(m_path):
                return {}
            model = xgb.XGBRegressor()
            model.load_model(m_path)
            contribs = model.get_booster().predict(xgb.DMatrix(X_aligned), pred_contribs=True)[0]
            base_val = float(contribs[-1])
            shap_vals = contribs[:-1]

        elif best_fam == "cat":
            from catboost import CatBoostRegressor, Pool
            m_path = os.path.join(BOOSTED_DIR, f"{mill}_{target_key}_cat.cbm")
            if not os.path.exists(m_path):
                return {}
            model = CatBoostRegressor()
            model.load_model(m_path)
            contribs = model.get_feature_importance(Pool(X_aligned), type="ShapValues")[0]
            base_val = float(contribs[-1])
            shap_vals = contribs[:-1]

        elif best_fam == "lgbm":
            import lightgbm as lgb
            m_path = os.path.join(BOOSTED_DIR, f"{mill}_{target_key}_lgbm.txt")
            if not os.path.exists(m_path):
                return {}
            booster = lgb.Booster(model_file=m_path)
            contribs = booster.predict(X_aligned, pred_contrib=True)[0]
            base_val = float(contribs[-1])
            shap_vals = contribs[:-1]

        else:
            return {}

        feature_series = pd.Series(shap_vals, index=best_feats)

        # Metallurgical Grouping
        groups = {
            "Chemistry & Solid Solution": ["Chem_C", "Chem_Mn", "Chem_Si", "Chem_Cu", "Chem_Ni", "Chem_Cr", "Chem_Mo", "Chem_N", "sigma_ss", "CE_IIW", "P_cm", "Chem_P", "Chem_S"],
            "Microalloy Precipitation": ["Chem_Nb", "Chem_V", "Chem_Ti", "Chem_Al", "Microalloy_Total", "Nb_eff", "Ti_to_N_ratio"],
            "Hall-Petch & Geometry": ["Plate_T_mm", "Coil_T_mm", "Plate_W_mm", "Coil_W_mm", "Slab_T_mm", "TB_Ratio", "TB_Thick_mm", "inv_sqrt_t", "W_over_T", "d_alpha_est", "HP_term"],
            "Thermomechanical & Cooling": ["FM_Finish_Temp", "Temp_FT_Avg_C", "ACC_Temp_Post_Laminar", "Temp_CT_Top_C", "Temp_CT_Bot_C", "ACC_Headers_n", "ACC_Active", "Cooling_Rate_Proxy", "Ar3", "Tnr", "FRT_minus_Ar3", "FRT_minus_Tnr", "Tpost_minus_Ar3", "eps_total", "eps_FM", "eps_last_pass", "FM_Last_Pass_Drafting"]
        }

        grouped_contribs = {}
        for grp_name, col_list in groups.items():
            val = float(feature_series[feature_series.index.isin(col_list)].sum())
            grouped_contribs[grp_name] = round(val, 2)

        return {
            "target": target_key,
            "family": best_fam,
            "base_val": round(base_val, 2),
            "pred_val": round(base_val + float(feature_series.sum()), 2),
            "features": feature_series.sort_values(ascending=False).to_dict(),
            "grouped": grouped_contribs
        }

    except Exception as e:
        return {"error": str(e)}


def render_feature_contributions_ui(mill: str, target_key: str, X_row: pd.DataFrame,
                                    unit: str = "MPa", family: str = None):
    """
    Renders an interactive feature attribution breakdown card in Streamlit.
    """
    import streamlit as st  # noqa: PLC0415

    attr = compute_tree_shap_attribution(mill, target_key, X_row, family=family)
    if not attr or "error" in attr:
        st.info("Feature attribution unavailable for this configuration.")
        return

    st.markdown(f"#### Metallurgical feature attributions ({target_key})")
    st.caption(f"Deconstructs prediction via TreeSHAP against baseline heat mean ({attr['family'].upper()} model). "
               f"Baseline: **{attr['base_val']:.1f} {unit}** → Final Predicted: **{attr['pred_val']:.1f} {unit}**")

    # 1. Grouped Metallurgical Drivers
    c1, c2, c3, c4 = st.columns(4)
    cols = [c1, c2, c3, c4]
    for idx, (grp, val) in enumerate(attr["grouped"].items()):
        color = "#065f46" if val >= 0 else "#991b1b"
        sign = "+" if val >= 0 else ""
        cols[idx].metric(label=grp, value=f"{sign}{val:.1f} {unit}")

    # 2. Top Individual Drivers (Waterfall / Table)
    top_pos = {k: v for k, v in attr["features"].items() if v > 0.5}
    top_neg = {k: v for k, v in attr["features"].items() if v < -0.5}

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**Top Positive Drivers (+)**")
        pos_items = list(top_pos.items())[:6]
        if pos_items:
            for feat, val in pos_items:
                st.markdown(f"- `{feat}`: **+{val:.2f} {unit}**")
        else:
            st.caption("No significant positive drivers.")

    with col_b:
        st.markdown("**Top Negative / Softening Drivers (−)**")
        neg_items = list(top_neg.items())[-6:]
        if neg_items:
            for feat, val in reversed(neg_items):
                st.markdown(f"- `{feat}`: **{val:.2f} {unit}**")
        else:
            st.caption("No significant softening drivers.")
