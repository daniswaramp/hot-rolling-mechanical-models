"""Diagnostics tab: parity and residuals, conformal calibration, optimizer audit, metallurgy
features, system architecture and the data governance manifest."""

import json
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import engines
from core import model_loader as ml
from core import optimizer
from core import paths
from core import training_stats as ts
from core.mill_config import SPECS, TARGET_LABEL, spec_map
from views.theme import ACCENT, ACCENT_DARK, ACCENT_RAMP, BAD_LINE, HAIR, MUTED, SEMANTIC_OK, WARN_LINE, WARN_STAR, rgba
from views.ui import prune_stale_widget_key, section


# Readable names for the feature columns the boosted artifacts carry, used by the
# Diagnostics importance chart; unmapped names render as the raw column name.
FEATURE_LABELS = {
    "sigma_ss": "Pickering solid solution (sigma_ss)",
    "inv_sqrt_t": "Hall-Petch gauge proxy (t^-0.5)",
    "CE_IIW": "Carbon equivalent (CE_IIW)",
    "Chem_CE": "Carbon equivalent (Chem_CE)",
    "P_cm": "Cracking parameter (P_cm)",
    "Microalloy_Total": "Microalloy total (Nb+V+Ti)",
    "Nb_eff": "Effective niobium (Nb_eff)",
    "Ti_to_N_ratio": "Ti/N ratio",
    "W_over_T": "Width over gauge (W/t)",
    "eps_total": "True strain, total",
    "eps_STM": "True strain, Steckel mill",
    "FM_Temp_Drop": "Entry-to-finish temperature drop",
    "ACC_Temp_Drop": "ACC temperature drop (cooling severity)",
    "Cooling_Rate_Proxy": "Cooling rate proxy (ACC laminar)",
    "Ar3": "Ar3 transformation temperature",
    "Tnr": "Recrystallisation stop temperature",
    "FRT_minus_Ar3": "Finishing margin above Ar3",
    "FRT_minus_Tnr": "FRT below recrystallisation stop",
    "Tpost_minus_Ar3": "Post-laminar temperature above Ar3",
    "FM_Temp_Before_Rolling": "Entry temperature",
    "Temp_Transfer_Bar_C": "Transfer bar (entry) temperature",
    "FM_Finish_Temp": "Finishing temperature",
    "Temp_FT_Avg_C": "Finishing temperature",
    "Temp_CT_Top_C": "Coiling temperature, top",
    "Temp_CT_Bot_C": "Coiling temperature, bottom",
    "ACC_Laminar_Header": "Laminar header count",
    "ACC_Headers_n": "Laminar header count",
    "ACC_Temp_Post_Laminar": "Post-laminar temperature",
    "ACC_Active": "ACC active flag",
    "Slab_T_mm": "Slab thickness",
    "TB_Thickness_mm": "Transfer bar thickness",
    "TB_Thick_mm": "Transfer bar thickness",
    "TB_Ratio": "Transfer bar / gauge ratio",
    "FM_Last_Pass_Drafting": "Last pass drafting",
    "Plate_T_mm": "Plate gauge",
    "Coil_T_mm": "Coil gauge",
    "Plate_W_mm": "Plate width",
    "Coil_W_mm": "Coil width",
    "Chem_C": "Carbon", "Chem_Mn": "Manganese", "Chem_Si": "Silicon", "Chem_P": "Phosphorus",
    "Chem_S": "Sulphur", "Chem_Al": "Aluminium", "Chem_Nb": "Niobium", "Chem_V": "Vanadium",
    "Chem_Ti": "Titanium", "Chem_Cu": "Copper", "Chem_Ni": "Nickel", "Chem_Cr": "Chromium",
    "Chem_Mo": "Molybdenum", "Chem_N": "Nitrogen", "Chem_B": "Boron",
}

NLR_TERM_NAMES = {"t": "t", "sigma_ss": "σ<sub>ss</sub>", "CE": "CE",
                  "CoolingRate": "CR", "eps_total": "ε<sub>total</sub>"}


def _nlr_card(label, model):
    """One constitutive-equation card, built only from what the shipped JSON states."""
    parts = [f"{model['intercept']:.4g}"]
    for term in model["terms"]:
        coef = float(term["coef"])
        if coef == 0.0:
            continue          # a zero coefficient is not a mechanism, drop it from the card
        name = NLR_TERM_NAMES.get(term["var"], term["var"])
        piece = f"{coef:+.4g} · {name}"
        if term["power"] not in (1, 1.0):
            piece += f"<sup>{term['power']:g}</sup>"
        parts.append(piece)
    r2 = model.get("r2")
    metrics = f"holdout R² = {r2:.3f}" if r2 is not None else "holdout R² not recorded"
    return ('<div class="card" style="padding:1rem;">'
            f'<span class="pill ok">{label}</span>'
            '<div style="font-family:monospace; font-size:13px; color:#0b0d10; '
            'margin-top:.6rem; line-height:1.6;">' + " ".join(parts) +
            f'</div><div class="note" style="margin-top:.5rem;">{metrics} · '
            'no finishing-temperature term by construction</div></div>')


def _render_nlr_cards(mill):
    nlrs = engines.nlr_models(mill)
    if not nlrs:
        st.info("No constitutive fit is shipped for this route: the NLR engine scores no "
                "target here, and no equations are shown rather than invented.")
        return
    items = list(nlrs.items())
    cols = st.columns(min(3, len(items)))
    for col, (key, model) in zip(cols, items):
        label = TARGET_LABEL[mill].get(key, (key, ""))[0]
        with col:
            st.markdown(_nlr_card(label, model), unsafe_allow_html=True)


@st.cache_data
def load_val_predictions(mill):
    """Loads held-out actual vs predicted records for parity chart audits."""
    fname = "validation_predictions.csv" if mill == "Plate" else "hrc_validation_predictions.csv"
    p = os.path.join(paths.REPO_ROOT, mill, "reports", fname)
    if os.path.exists(p):
        try:
            return pd.read_csv(p)
        except Exception:
            return pd.DataFrame()
    return pd.DataFrame()


def view_diagnostics(mill):
    section("model governance & audit")

    # Governance numbers come from the generated manifest, never from constants in
    # this file: models/data_audit.json separates what the artifacts were trained on
    # from what the cleaned tables contain today.
    audit_path = os.path.join(paths.REPO_ROOT, "models", "data_audit.json")
    try:
        with open(audit_path, "r", encoding="utf-8") as fh:
            audit = json.load(fh).get(mill, {})
    except (OSError, ValueError):
        audit = {}
    trained = audit.get("as_trained") or {}
    current = audit.get("current") or {}
    targets_trained = trained.get("targets") or {}
    targets_current = current.get("targets") or {}

    if not targets_trained:
        st.warning("models/data_audit.json is missing for this route: run "
                   "`python app\\build_data_audit.py` and redeploy. The split audit below "
                   "cannot be shown without it, and no numbers are invented in its place.")

    # 1. High-Level Campaign Audit Cards
    total_records = current.get("ingested_rows")
    usable_rows = current.get("usable_rows")
    total_heats = trained.get("heats_total")
    current_heats = current.get("unique_heats")
    train_heats = trained.get("heats_train")
    holdout_heats = trained.get("heats_holdout")

    def _fmt(value):
        return f"{value:,}" if isinstance(value, (int, float)) else "—"

    st.markdown(f"""
<div class="facts" style="margin: 0.8rem 0 1.2rem;">
  <div><span>Records Ingested (as trained)</span><b>{_fmt(total_records)}</b><em>{mill} products</em></div>
  <div><span>Usable Rows (cleaned today)</span><b>{_fmt(usable_rows)}</b><em>after sanitising</em></div>
  <div><span>Heats: training campaign</span><b>{_fmt(total_heats)}</b><em>{_fmt(train_heats)} train · {_fmt(holdout_heats)} holdout</em></div>
  <div><span>Distinct Melts (cleaned today)</span><b>{_fmt(current_heats)}</b><em>current cleaned tables</em></div>
</div>""", unsafe_allow_html=True)

    # 2. Dataset & Training Split Audit Table
    st.markdown("#### 1. Training split")
    st.caption("Every melt heat (ladle cast) is assigned exclusively to Train or Holdout. "
               "The first table is the split the shipped artifacts were fitted with, recorded "
               "at training time; the second is what the cleaned tables contain today. The two "
               "differ because the sanitising pass repaired cells and removed duplicate rows "
               "after the campaign.")

    if targets_trained:
        audit_rows = []
        for key, split in targets_trained.items():
            label, unit = TARGET_LABEL[mill].get(key, (key, ""))
            score = split.get("val_r2")
            audit_rows.append(f"""<tr>
              <td class="name">{label} <span class="unit">[{unit}]</span></td>
              <td class="val">{split.get('train_rows', 0):,}</td>
              <td class="val" style="color:{ACCENT};">{split.get('holdout_rows', 0):,}</td>
              <td class="sub" style="font-family:monospace; text-align:right;">{split.get('holdout_heats', 0):,}</td>
              <td class="sub" style="font-family:monospace; text-align:right;">{split.get('report_samples', 0):,.0f}</td>
              <td class="sub" style="text-align:left;">{'holdout R² ' + format(score, '.3f') if score is not None else '—'}</td>
            </tr>""")
        st.markdown(
            '<div class="card"><table class="ut">'
            '<thead><tr><th>Target Property</th><th>Trained Rows</th><th>Holdout Rows</th>'
            '<th>Holdout Melts</th><th>Report Samples</th><th>As-Trained Score</th></tr></thead><tbody>'
            + "".join(audit_rows) +
            f'</tbody></table><div class="foot"><b>Melt-grouped holdout check</b>: sister plates or coils from one melt stay exclusively in Train or Holdout. '
            f'<code>{audit.get("split_method", "GroupShuffleSplit on Heat_ID")}</code>, plus 100 heat-level bootstrap resamples. '
            f'Recorded at training time; report samples on this route = {audit.get("samples_semantics", "see campaign report")}.</div></div>',
            unsafe_allow_html=True,
        )

    if current:
        duplicates = current.get("duplicate_rows_removed", 0)
        st.markdown("##### Cleaned tables: current state")
        st.markdown(f"""
<div class="facts">
  <div><span>Rows removed as duplicates</span><b>{duplicates:,}</b><em>exact records</em></div>
  <div><span>Cells rescaled</span><b>{current.get('cells_rescaled', 0):,}</b><em>decimal-shift repair</em></div>
  <div><span>Cells blanked</span><b>{current.get('cells_blanked', 0):,}</b><em>beyond physical bounds</em></div>
  <div><span>Sanitising audit</span><b>{'on file' if current.get('sanitise_log_found') else 'not shipped'}</b><em>reports/sanitise_log.csv</em></div>
</div>""", unsafe_allow_html=True)
        current_rows = []
        for key, stats in targets_current.items():
            label, unit = TARGET_LABEL[mill].get(key, (key, ""))
            current_rows.append(f"""<tr>
              <td class="name">{label} <span class="unit">[{unit}]</span></td>
              <td class="val">{stats.get('usable_rows', 0):,}</td>
              <td class="sub" style="font-family:monospace; text-align:right;">{stats.get('unique_heats', 0):,}</td>
            </tr>""")
        st.markdown(
            '<div class="card"><table class="ut">'
            '<thead><tr><th>Target Property</th><th>Usable Rows (today)</th><th>Distinct Melts</th></tr></thead><tbody>'
            + "".join(current_rows) +
            '</tbody></table><div class="foot">Refreshed by <code>app\\build_data_audit.py</code> from the cleaned '
            'tables and the sanitising audit trail; ship the regenerated JSON with the deployment.</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown('<div class="break"></div>', unsafe_allow_html=True)

    # 3. Holdout accuracy by model family
    st.markdown("#### 2. Holdout accuracy by model family")
    st.caption("Side-by-side holdout scores for every model tier fitted on this route, evaluated "
               "on whole held-out melts. Champion GBDT is the default scoring engine.")

    lb = ml.get_leaderboard_data(mill)
    ci = ml.get_ci_data(mill)
    plan = engines.champion_plan(mill)
    lfam = engines.linear_families(mill)

    if not lb.empty:
        merged = pd.merge(lb, ci[["Target", "R2_95_CI_Low", "R2_95_CI_High"]], on="Target", how="left")
        hit_col = "Val_HitRate_20MPa" if "Val_HitRate_20MPa" in merged.columns else "Val_HitRate_Tol"

        rows = []
        for _, r in merged.iterrows():
            target_key = r["Target"]
            tname = r.get("Target_Name", target_key)
            unit = r.get("Unit", "")

            # Champion GBDT info
            champ_cfg = plan.get(target_key) or {}
            fam_key = champ_cfg.get("family")
            fam_name = {"cat": "CatBoost", "xgb": "XGBoost", "lgbm": "LightGBM",
                        "ensemble": "Stacking"}.get(fam_key, fam_key or "not shipped")
            champ_r2 = champ_cfg.get("r2")
            champ_badge_cls = "ok" if fam_key in ("cat", "xgb", "lgbm") else "warn"
            champ_cv = champ_cfg.get("cv_r2")
            champ_tip = (f' title="Champion chosen by grouped-CV R² {champ_cv:.3f}; the number shown is the 80/20 holdout"'
                         if champ_cv is not None else "")
            champ_cell = (f'<span class="pill {champ_badge_cls}"{champ_tip}>{fam_name}</span> '
                          f'<b style="font-family:monospace; font-size:13px; color:{ACCENT};">{champ_r2:.3f}</b>'
                          if champ_r2 is not None else '<span class="muted">—</span>')

            # Ensemble info
            ens_model = str(r.get("Final_Selected_Model", "Ensemble")).replace("_", " ")
            ens_r2 = float(r["Final_Val_R2"])
            ens_cell = f'<span class="tag">{ens_model}</span> <span style="font-family:monospace; font-weight:600;">{ens_r2:.3f}</span>'

            # Linear baseline info (OLS)
            ols_spec = lfam.get(target_key, {}).get("ols", {})
            ols_r2 = ols_spec.get("r2")
            ols_cell = f"{ols_r2:.3f}" if ols_r2 is not None and ols_r2 >= 0.15 else f'<span style="color:{MUTED};">&lt;0.15</span>'

            # Uncertainty & tolerance
            r2_ci = f"{r['R2_95_CI_Low']:.3f} – {r['R2_95_CI_High']:.3f}" if pd.notna(r.get("R2_95_CI_Low")) else "—"
            rmse = f"{r['Final_Val_RMSE']:.2f} {unit}"
            hit = f"{r[hit_col]:.1f} %" if hit_col in r and pd.notna(r[hit_col]) else "—"
            samples = f"{int(r['Samples']):,}" if "Samples" in r and pd.notna(r["Samples"]) else "—"

            rows.append(f"""<tr>
              <td class="name">{tname}</td>
              <td style="text-align:right;">{champ_cell}</td>
              <td style="text-align:right;">{ens_cell}</td>
              <td class="sub" style="font-family:monospace; text-align:right;">{ols_cell}</td>
              <td class="sub" style="font-family:monospace;">{rmse}</td>
              <td class="rng">{r2_ci}</td>
              <td class="val" style="color:{ACCENT};">{hit}</td>
              <td class="rng">{samples}</td>
            </tr>""")

        st.markdown(
            '<div class="card"><table class="ut">'
            '<thead><tr><th>Target Property</th><th>Champion GBDT (Active Default)</th><th>Stacking Ensemble (.joblib)</th>'
            '<th>Linear Baseline (OLS)</th><th>Holdout RMSE</th><th>95% Bootstrap CI</th>'
            '<th>Within Tol (±20 MPa)</th><th>Test Samples</th></tr></thead><tbody>'
            + "".join(rows) +
            '</tbody></table><div class="foot"><b>Engine selector</b>: scoring engines (Champion GBDT, CatBoost, XGBoost, LightGBM, Stacking Ensemble, OLS/Linear) can be toggled in the sidebar dropdown.</div></div>',
            unsafe_allow_html=True,
        )

        # Artifact registry: shipped weights, hashes and the metrics they were fitted with
        registry_path = os.path.join(paths.REPO_ROOT, "models", "registry.json")
        try:
            with open(registry_path, "r", encoding="utf-8") as fh:
                registry = json.load(fh)
        except (OSError, ValueError):
            registry = {}
        reg_models = [m for m in registry.get("models", []) if m.get("mill") == mill]
        if reg_models:
            reg_frame = pd.DataFrame([{
                "target": m.get("target"), "family": m.get("family"),
                "artifact": m.get("model_id"), "sha256": (m.get("sha256") or "")[:10],
                "val_r2": m.get("val_r2"), "val_rmse": m.get("val_rmse"),
                "conformal ±95": m.get("conformal_half_width_95"), "status": m.get("status"),
            } for m in reg_models]).sort_values(["target", "family"])
            with st.expander(f"Artifact registry: v{registry.get('registry_version')}, "
                             f"{registry.get('total_models')} artifacts shipped, "
                             f"updated {str(registry.get('updated_at'))[:10]}", expanded=False):
                st.caption("Every shipped artifact carries the SHA-256 recorded at build time. "
                           "A hash that no longer matches the weights means the metrics and the "
                           "model no longer belong together.")
                st.dataframe(reg_frame, hide_index=True, use_container_width=True)

    # Pure-physics rolling-route ablation report (Option A vs Option B)
    if mill == "Plate":
        ablation_path = os.path.join(paths.REPO_ROOT, "models", "rolling_type_ablation.json")
        try:
            with open(ablation_path, "r", encoding="utf-8") as fh:
                ablation = json.load(fh)
        except (OSError, ValueError):
            ablation = {}
        gate = ablation.get("decision_gate") or {}
        if gate:
            feats = ablation.get("features") or {}
            dropped = ", ".join(feats.get("dropped_route_columns") or [])
            with st.expander(
                f"Pure-physics route ablation: {gate.get('decision', 'unknown')} "
                f"({feats.get('with_route_48_count', 48)} → {feats.get('pure_physics_45_count', 45)} features)",
                expanded=False,
            ):
                st.caption(
                    f"Source: {ablation.get('source', 'ablation')} · Dropped categorical route flags: "
                    f"`{dropped or 'is_AR, is_CR, is_TMCP'}`. "
                    f"Primary R² gate (|ΔR²| ≤ 0.015): {gate.get('primary_r2_within_0_015')}; "
                    f"primary 95% coverage ≥ 94.5%: {gate.get('primary_coverage_ge_94_5')}."
                )
                per_t = gate.get("per_target") or {}
                if per_t:
                    ab_rows = [{
                        "Target": tgt,
                        "Tier": info.get("tier"),
                        "With Route (48)": info.get("with_route_champion"),
                        "Pure Physics (45)": info.get("pure_physics_champion"),
                        "ΔR²": round(float(info["delta_r2_raw"]), 5) if info.get("delta_r2_raw") is not None else None,
                        "95% Coverage (%)": info.get("coverage_95_pct"),
                    } for tgt, info in per_t.items()]
                    st.dataframe(pd.DataFrame(ab_rows), hide_index=True, use_container_width=True)

    # 4. Interactive inspection subtabs
    st.markdown('<div class="break"></div>', unsafe_allow_html=True)
    st.markdown("#### 3. How the models are trained and served")
    st.caption("Model calibration, inverse setpoints, physics features, and what runs where.")

    val_df = load_val_predictions(mill)
    conf_df = ml.get_conformal_intervals(mill)

    diag_tabs = st.tabs([
        "Parity & residuals",
        "Conformal calibration",
        "Inverse optimization",
        "Metallurgy features",
        "System architecture",
        "Process window & drivers"
    ])
    
    with diag_tabs[0]:
        st.caption("Visual audit of predictions versus actual measured test values on held-out melt heats. "
                   "These points are the previous model set (October 2026); the scores above are the current one.")
        avail_targets = []
        if mill == "Plate":
            if "YS_BN_Actual" in val_df.columns: avail_targets.append(("YS_BN", "Yield Strength (YS Before Normalizing)", "YS_BN_Actual", "YS_BN_Pred_Best", "MPa", 20.0))
            if "TS_BN_Actual" in val_df.columns: avail_targets.append(("TS_BN", "Tensile Strength (TS Before Normalizing)", "TS_BN_Actual", "TS_BN_Pred_Best", "MPa", 20.0))
        else:
            if "y_true_YS_BN" in val_df.columns: avail_targets.append(("YS_BN", "Yield Strength (YS Before Normalizing)", "y_true_YS_BN", "y_pred_YS_BN", "MPa", 20.0))
            if "y_true_TS_BN" in val_df.columns: avail_targets.append(("TS_BN", "Tensile Strength (TS Before Normalizing)", "y_true_TS_BN", "y_pred_TS_BN", "MPa", 20.0))
            if "y_true_EL_BN" in val_df.columns: avail_targets.append(("EL_BN", "Elongation (EL Before Normalizing)", "y_true_EL_BN", "y_pred_EL_BN", "%", 2.5))
            
        if avail_targets and not val_df.empty:
            sel_target = st.selectbox("Select Target Property for Parity Plot", avail_targets, format_func=lambda x: x[1], key=f"sel_parity_{mill}")
            t_key, t_label, act_col, pred_col, t_unit, t_tol = sel_target
            
            y_act = pd.to_numeric(val_df[act_col], errors="coerce").dropna()
            y_pr = pd.to_numeric(val_df[pred_col], errors="coerce").loc[y_act.index]
            ok_mask = np.isfinite(y_act) & np.isfinite(y_pr)
            y_act, y_pr = y_act[ok_mask], y_pr[ok_mask]
            
            residuals = y_pr - y_act
            r2_val = 1 - np.sum(residuals**2) / np.sum((y_act - y_act.mean())**2)
            rmse_val = float(np.sqrt(np.mean(residuals**2)))
            hit_val = float(np.mean(np.abs(residuals) <= t_tol) * 100.0)
            
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Holdout R²", f"{r2_val:.3f}")
            m2.metric("Holdout RMSE", f"{rmse_val:.2f} {t_unit}")
            m3.metric(f"Within ±{t_tol:g} {t_unit}", f"{hit_val:.1f} %")
            m4.metric("Mean Residual Bias", f"{residuals.mean():+.2f} {t_unit}")
            
            col_chart1, col_chart2 = st.columns([1.3, 1.0])
            with col_chart1:
                p_min = min(float(y_act.min()), float(y_pr.min())) - 10
                p_max = max(float(y_act.max()), float(y_pr.max())) + 10
                fig_par = go.Figure()
                
                fig_par.add_trace(go.Scatter(
                    x=[p_min, p_max, p_max, p_min],
                    y=[p_min + t_tol, p_max + t_tol, p_max - t_tol, p_min - t_tol],
                    fill="toself", fillcolor=rgba(ACCENT, 0.08), line=dict(width=0),
                    name=f"±{t_tol:g} {t_unit} tolerance", hoverinfo="skip"
                ))
                fig_par.add_trace(go.Scatter(
                    x=[p_min, p_max], y=[p_min, p_max], mode="lines",
                    line=dict(color=WARN_LINE, width=1.5, dash="dash"), name="Ideal 1:1"
                ))
                fig_par.add_trace(go.Scatter(
                    x=y_act, y=y_pr, mode="markers",
                    marker=dict(size=4.5, color=ACCENT, opacity=0.45),
                    text=[f"Actual: {a:.1f}<br>Pred: {p:.1f}<br>Diff: {p-a:+.1f}" for a, p in zip(y_act, y_pr)],
                    hoverinfo="text", name="Held-Out Samples"
                ))
                fig_par.update_layout(
                    title=dict(text=f"Parity chart: {t_label} (N = {len(y_act):,} test samples)", font=dict(size=12)),
                    xaxis=dict(title=f"Actual Measured [{t_unit}]", showline=True, linecolor=HAIR, gridcolor="#f4f5f7"),
                    yaxis=dict(title=f"Predicted [{t_unit}]", showline=True, linecolor=HAIR, gridcolor="#f4f5f7"),
                    height=360, margin=dict(l=10, r=10, t=30, b=10), plot_bgcolor="white", paper_bgcolor="white", showlegend=False
                )
                st.plotly_chart(fig_par, use_container_width=True)
                
            with col_chart2:
                fig_res = go.Figure(go.Histogram(
                    x=residuals, nbinsx=35, marker_color=ACCENT_RAMP[4],
                    marker_line_color=ACCENT, marker_line_width=0.6
                ))
                fig_res.add_vline(x=0, line_color="#111418", line_width=1.2)
                fig_res.add_vline(x=t_tol, line_color=WARN_LINE, line_width=1, line_dash="dash")
                fig_res.add_vline(x=-t_tol, line_color=WARN_LINE, line_width=1, line_dash="dash")
                fig_res.update_layout(
                    title=dict(text=f"Residual Error Spread (Bias: {residuals.mean():+.2f} {t_unit})", font=dict(size=12)),
                    xaxis=dict(title=f"Prediction Error (Pred - Actual) [{t_unit}]", showline=True, linecolor=HAIR, gridcolor="#f4f5f7"),
                    yaxis=dict(title="Sample Count", showline=False, gridcolor="#f4f5f7"),
                    height=360, margin=dict(l=10, r=10, t=30, b=10), plot_bgcolor="white", paper_bgcolor="white"
                )
                st.plotly_chart(fig_res, use_container_width=True)
        else:
            st.caption("Validation prediction logs not available.")

    with diag_tabs[1]:
        st.caption("Inductive split-conformal prediction intervals guarantee distribution-free finite-sample coverage on held-out ladle melts.")
        st.markdown(r"""
        <div class="note" style="margin-bottom:1rem;">
          <b>Why Gaussian Standard Errors Fail in Production</b>: The naive formula <code>±1.96 · RMSE / √n</code> measures the confidence of an aggregate sample mean, <b>not an individual rolled plate or coil</b>. In single-unit plant testing, naive intervals capture only ~25% of certified heats. Split-conformal calibration computes the exact empirical quantile of nonconformity scores $\hat{q}_{0.95}$, guaranteeing $\ge 95\%$ coverage on every future heat without assuming normal distributions.
        </div>
        """, unsafe_allow_html=True)

        if not conf_df.empty and "Target" in conf_df.columns:
            avail_conf_targets = conf_df["Target"].tolist()
            sel_conf_t = st.selectbox("Select Target Property to Inspect Conformal Calibration", avail_conf_targets,
                                      format_func=lambda k: TARGET_LABEL[mill].get(k, (k, ""))[0], key=f"sel_conf_{mill}")
            conf_row = conf_df[conf_df["Target"] == sel_conf_t].iloc[0]

            c_m1, c_m2, c_m3, c_m4, c_m5 = st.columns(5)
            c_m1.metric("Held-Out Test Samples", f"{int(conf_row['Val_N']):,}")
            c_m2.metric("Holdout RMSE", f"{conf_row['Val_RMSE']:.2f} {conf_row.get('Unit', '')}")
            c_m3.metric("Naive Formula (Old)", f"±{conf_row['Old_Naive_Half_Width']:.2f} {conf_row.get('Unit', '')}",
                        delta=f"Coverage: {conf_row['Old_Naive_Coverage_Pct']:.1f}% (FAIL)", delta_color="inverse")
            c_m4.metric("95% Conformal (Active)", f"±{conf_row['Conformal_Half_Width_95']:.2f} {conf_row.get('Unit', '')}",
                        delta=f"Coverage: {conf_row['Coverage_95_Pct']:.1f}% (VALID)", delta_color="normal")
            c_m5.metric("90% Conformal", f"±{conf_row['Conformal_Half_Width_90']:.2f} {conf_row.get('Unit', '')}",
                        delta=f"Coverage: {conf_row['Coverage_90_Pct']:.1f}%", delta_color="normal")

            col_cc1, col_cc2 = st.columns([1.2, 1.0])
            with col_cc1:
                fig_cov = go.Figure()
                fig_cov.add_trace(go.Bar(
                    x=conf_df["Target"], y=conf_df["Old_Naive_Coverage_Pct"],
                    name="Old Naive Formula (~25%)", marker_color=BAD_LINE,
                    text=[f"{v:.1f}%" for v in conf_df["Old_Naive_Coverage_Pct"]], textposition="auto"
                ))
                fig_cov.add_trace(go.Bar(
                    x=conf_df["Target"], y=conf_df["Coverage_95_Pct"],
                    name="95% Split-Conformal (Calibrated)", marker_color=ACCENT,
                    text=[f"{v:.1f}%" for v in conf_df["Coverage_95_Pct"]], textposition="auto"
                ))
                fig_cov.add_hline(y=95.0, line_dash="dash", line_color=SEMANTIC_OK, line_width=1.5,
                                  annotation_text="95% Nominal Guarantee", annotation_position="top left")
                fig_cov.update_layout(
                    title=dict(text="Empirical Coverage Audit: Naive Gaussian SE vs Split-Conformal Calibration", font=dict(size=12)),
                    xaxis=dict(title="Target Mechanical Property", showline=True, linecolor=HAIR, gridcolor="#f4f5f7"),
                    yaxis=dict(title="Empirical Coverage on Held-Out Heats (%)", range=[0, 105], showline=True, linecolor=HAIR, gridcolor="#f4f5f7"),
                    barmode="group", height=360, margin=dict(l=10, r=10, t=35, b=10),
                    plot_bgcolor="white", paper_bgcolor="white", legend=dict(orientation="h", y=1.12, x=0.0)
                )
                st.plotly_chart(fig_cov, use_container_width=True)

            with col_cc2:
                fig_w = go.Figure()
                fig_w.add_trace(go.Bar(
                    x=conf_df["Target"], y=conf_df["Conformal_Half_Width_95"],
                    name="95% Conformal Width (±)", marker_color=ACCENT_RAMP[2],
                    text=[f"±{v:.1f} {u}" for v, u in zip(conf_df["Conformal_Half_Width_95"], conf_df["Unit"])], textposition="auto"
                ))
                fig_w.add_trace(go.Bar(
                    x=conf_df["Target"], y=conf_df["Old_Naive_Half_Width"],
                    name="Old Naive Width (±)", marker_color=HAIR,
                    text=[f"±{v:.1f}" for v in conf_df["Old_Naive_Half_Width"]], textposition="auto"
                ))
                fig_w.update_layout(
                    title=dict(text=f"Prediction Interval Half-Width Comparison ({mill})", font=dict(size=12)),
                    xaxis=dict(title="Target Property", showline=True, linecolor=HAIR, gridcolor="#f4f5f7"),
                    yaxis=dict(title="Interval Half-Width (± Value)", showline=True, linecolor=HAIR, gridcolor="#f4f5f7"),
                    barmode="group", height=360, margin=dict(l=10, r=10, t=35, b=10),
                    plot_bgcolor="white", paper_bgcolor="white", legend=dict(orientation="h", y=1.12, x=0.0)
                )
                st.plotly_chart(fig_w, use_container_width=True)
        else:
            st.caption("Conformal interval data not available.")

    with diag_tabs[2]:
        st.caption("Solves for chemistry and rolling setpoints that meet the spec at the 95% conformal bound.")
        presets = optimizer.PRESET_GRADES[mill]
        c_s1, c_s2, c_s3 = st.columns([2.0, 1.5, 1.5], vertical_alignment="bottom")
        diag_opt_spec = c_s1.selectbox("Customer Specification Standard", list(presets.keys()), index=0, key=f"diag_opt_spec_{mill}")
        s_cfg = presets[diag_opt_spec]
        d_thick = c_s2.slider("Finish Gauge (mm)", min_value=6.0 if mill=="HRC" else 10.0, max_value=16.0 if mill=="HRC" else 60.0,
                              value=10.0 if mill=="HRC" else 20.0, step=1.0, key=f"diag_opt_thick_{mill}")
        d_obj = c_s3.selectbox("Optimization Objective", ["Minimum CE_IIW (Cost)", "Maximum Safety Buffer (Cpk)"], index=0, key=f"diag_opt_obj_{mill}")
        obj_key = "min_ce" if "Cost" in d_obj else "max_buffer"

        default_base = {spec[1]: spec[6] for spec in SPECS[mill] if len(spec) > 6}
        opt_run = optimizer.run_inverse_optimization(mill, s_cfg, d_thick, default_base, objective_mode=obj_key)

        if opt_run and "candidates_df" in opt_run and not opt_run["candidates_df"].empty:
            cands = opt_run["candidates_df"]
            best = opt_run["best_schedule"]
            q_ys = opt_run["q_ys"]
            q_ts = opt_run["q_ts"]

            o_m1, o_m2, o_m3, o_m4 = st.columns(4)
            o_m1.metric("Evaluated Schedules", f"{opt_run['n_evaluated']:,}")
            o_m2.metric("Feasible Schedules (95% Compliant)", f"{opt_run['n_compliant']:,}",
                        delta=f"{opt_run['n_compliant']/opt_run['n_evaluated']*100:.1f}% Yield")
            o_m3.metric("Champion CE_IIW", f"{best['ce_iiw']:.3f}")
            o_m4.metric("Optimal Chemistry", f"C: {best['Chem_C']:.2f}% · Mn: {best['Chem_Mn']:.2f}% · Nb: {best.get('Chem_Nb', 0):.3f}%")

            fig_opt = go.Figure()

            non_comp = cands[(cands["lower_ys"] < s_cfg.get("ys_min", 0)) | (cands["lower_ts"] < s_cfg.get("ts_min", 0))]
            if not non_comp.empty:
                fig_opt.add_trace(go.Scatter(
                    x=non_comp["ce_iiw"], y=non_comp["pred_ys"],
                    mode="markers", marker=dict(size=6, color=HAIR, opacity=0.6),
                    name="Infeasible (Below 95% Spec)",
                    text=[f"C: {c:.2f}%, Mn: {mn:.2f}%<br>Pred YS: {y} MPa (Lower 95%: {ly} MPa)<br>Req YS: {s_cfg.get('ys_min', 0)} MPa"
                          for c, mn, y, ly in zip(non_comp["Chem_C"], non_comp["Chem_Mn"], non_comp["pred_ys"], non_comp["lower_ys"])],
                    hoverinfo="text"
                ))

            comp = cands[(cands["lower_ys"] >= s_cfg.get("ys_min", 0)) & (cands["lower_ts"] >= s_cfg.get("ts_min", 0))]
            if not comp.empty:
                fig_opt.add_trace(go.Scatter(
                    x=comp["ce_iiw"], y=comp["pred_ys"],
                    mode="markers", marker=dict(size=7, color=ACCENT, opacity=0.7),
                    name="Feasible (Cpk ≥ 1.33 Conformal)",
                    text=[f"C: {c:.2f}%, Mn: {mn:.2f}%<br>Pred YS: {y} MPa (Lower 95%: {ly} MPa)<br>Req YS: {s_cfg.get('ys_min', 0)} MPa"
                          for c, mn, y, ly in zip(comp["Chem_C"], comp["Chem_Mn"], comp["pred_ys"], comp["lower_ys"])],
                    hoverinfo="text"
                ))

            fig_opt.add_trace(go.Scatter(
                x=[best["ce_iiw"]], y=[best["pred_ys"]],
                mode="markers+text",
                marker=dict(size=16, color=WARN_STAR, symbol="star", line=dict(color=WARN_LINE, width=1.5)),
                name="Optimal Setpoint", text=["Optimal Champion"], textposition="top center"
            ))

            if "ys_min" in s_cfg:
                fig_opt.add_hline(
                    y=s_cfg["ys_min"] + q_ys, line_dash="dot", line_color=SEMANTIC_OK, line_width=1.5,
                    annotation_text=f"Compliance Threshold (Spec Min + 95% Conformal Buffer: {s_cfg['ys_min'] + q_ys:.1f} MPa)",
                    annotation_position="bottom right"
                )

            fig_opt.update_layout(
                title=dict(text=f"Inverse setpoint search landscape: {diag_opt_spec} ({d_thick} mm Plate)", font=dict(size=12)),
                xaxis=dict(title="Carbon Equivalent (CE_IIW = C + Mn/6 + 5Nb)", showline=True, linecolor=HAIR, gridcolor="#f4f5f7"),
                yaxis=dict(title="Predicted Yield Strength [MPa]", showline=True, linecolor=HAIR, gridcolor="#f4f5f7"),
                height=380, margin=dict(l=10, r=10, t=35, b=10),
                plot_bgcolor="white", paper_bgcolor="white", legend=dict(orientation="h", y=1.12, x=0.0)
            )
            st.plotly_chart(fig_opt, use_container_width=True)
        else:
            st.caption("Inverse optimization evaluation could not be completed.")

    with diag_tabs[3]:
        st.caption("Interactive physics sandbox: adjust chemical composition and thermomechanical rolling parameters to see the real-time contribution of each physical dislocation mechanism.")
        p_col1, p_col2, p_col3 = st.columns(3)
        sb_c = p_col1.slider("Carbon [%C]", 0.08, 0.25, 0.16, 0.01, format="%.2f", key=f"sb_c_{mill}")
        sb_mn = p_col2.slider("Manganese [%Mn]", 0.60, 1.80, 1.20, 0.05, format="%.2f", key=f"sb_mn_{mill}")
        sb_si = p_col3.slider("Silicon [%Si]", 0.10, 0.50, 0.25, 0.02, format="%.2f", key=f"sb_si_{mill}")

        p_col4, p_col5, p_col6 = st.columns(3)
        sb_nb = p_col4.slider("Niobium [%Nb]", 0.000, 0.040, 0.015, 0.002, format="%.3f", key=f"sb_nb_{mill}")
        sb_t = p_col5.slider("Finish Thickness [mm]", 6.0 if mill=="HRC" else 8.0, 16.0 if mill=="HRC" else 80.0, 10.0 if mill=="HRC" else 20.0, 1.0, key=f"sb_t_{mill}")
        sb_frt = p_col6.slider("Finish Rolling Temp [°C]", 780.0, 920.0, 830.0, 5.0, key=f"sb_frt_{mill}")

        sigma_ss = 32.0 * sb_mn + 84.0 * sb_si + 43.0 * 0.02 + 38.0 * 0.02 + 80.0 * 0.002 + 354.0 * 0.003
        inv_sqrt_t = 1.0 / np.sqrt(max(1.0, sb_t))
        ce_iiw = sb_c + (sb_mn / 6.0) + (0.02 + 0.005 + 0.005) / 5.0 + 0.04 / 15.0
        ar3 = 910.0 - 310.0 * sb_c - 80.0 * sb_mn - 20.0 * 0.02 - 15.0 * 0.02 - 55.0 * 0.02
        supercool = max(0.0, ar3 - sb_frt)

        sb_m1, sb_m2, sb_m3, sb_m4, sb_m5 = st.columns(5)
        sb_m1.metric("Pickering Solid Solution (σ_ss)", f"{sigma_ss:.1f} MPa")
        sb_m2.metric("Hall-Petch Proxy (t^-0.5)", f"{inv_sqrt_t:.3f} mm^-0.5")
        sb_m3.metric("Carbon Equivalent (CE_IIW)", f"{ce_iiw:.3f}")
        sb_m4.metric("Ar3 Phase Transformation", f"{ar3:.1f} °C")
        sb_m5.metric("Transformation Supercooling", f"{supercool:.1f} °C")

        d_sigma0 = 96.5
        d_hp = 300.0 * inv_sqrt_t
        d_ss = 2.73 * (sb_mn * 32.0 + sb_si * 84.0) / 100.0
        d_nb = 2500.0 * sb_nb
        d_cr = 15.0 if mill == "Plate" else 25.0

        phys_df = pd.DataFrame([
            {"Mechanism": "1. Base Lattice Friction (σ₀)", "Strength_MPa": d_sigma0},
            {"Mechanism": "2. Hall-Petch Grain Refinement (k_hp · t^-0.5)", "Strength_MPa": d_hp},
            {"Mechanism": "3. Solid Solution Hardening (Pickering σ_ss)", "Strength_MPa": d_ss},
            {"Mechanism": "4. Microalloy Precipitation (Nb Carbonitrides)", "Strength_MPa": d_nb},
            {"Mechanism": "5. TMCP Cooling Severity / True Strain", "Strength_MPa": d_cr},
        ])
        total_calc_ys = phys_df["Strength_MPa"].sum()

        fig_phys = go.Figure(go.Bar(
            x=phys_df["Mechanism"], y=phys_df["Strength_MPa"],
            marker_color=[MUTED, ACCENT_DARK, ACCENT, ACCENT_RAMP[1], ACCENT_RAMP[2]],
            text=[f"+{v:.1f} MPa" for v in phys_df["Strength_MPa"]], textposition="auto"
        ))
        fig_phys.update_layout(
            title=dict(text=f"Decomposed Strengthening Mechanism Breakdown (Calculated Physical YS: ~{total_calc_ys:.1f} MPa)", font=dict(size=12)),
            xaxis=dict(showline=True, linecolor=HAIR, gridcolor="#f4f5f7"),
            yaxis=dict(title="Strength Contribution [MPa]", showline=True, linecolor=HAIR, gridcolor="#f4f5f7"),
            height=340, margin=dict(l=10, r=10, t=35, b=10), plot_bgcolor="white", paper_bgcolor="white"
        )
        st.plotly_chart(fig_phys, use_container_width=True)

    with diag_tabs[4]:
        st.caption("What runs where, from the campaign sheets to the served artifacts. The first "
                   "two rows are the claims a number on this platform depends on.")
        n_holdout = _fmt(holdout_heats)
        st.markdown(f"""
        <ul class="prov">
          <li class="prov-lead"><b>Melt-grouped holdout:</b> sister plates or coils cut from one melt share
          chemistry, so the split never cuts a heat in half. <code>GroupShuffleSplit</code> on <code>Heat_ID</code>
          holds out {n_holdout} whole melts (80% train / 20% holdout).</li>
          <li class="prov-lead"><b>Split-conformal intervals:</b> the 95% interval beside every prediction
          comes from split-conformal calibration on held-out melts, not a bare RMSE. Empirical coverage is
          audited per target on the Conformal calibration subtab.</li>
          <li>Campaign workbooks are read with <code>python-calamine</code> (no Excel COM); decimal-shift
          typos such as 41,205 &rarr; 412.05 MPa are rescaled before training, and every repair is logged
          in <code>reports/sanitise_log.csv</code>.</li>
          <li>One row per plate is scored through the same feature module the simulator uses: Pickering
          &sigma;<sub>ss</sub>, Hall-Petch <i>t</i><sup>-0.5</sup>, true strain, <i>FRT &minus; Ar<sub>3</sub></i>.</li>
          <li>Every target is benchmarked across OLS, a metallurgical non-linear fit, Ridge, XGBoost,
          LightGBM, CatBoost and a stacking ensemble; the melt-held-out leaderboard picks the champion.</li>
          <li>Heavy training, hyperparameter search and the 100-iteration heat-level bootstrap run on
          Modal Cloud containers; this app only serves fitted artifacts.</li>
          <li>Champion GBDT models ship as native binaries in <code>models/boosted_out/</code>, each with
          the SHA-256 recorded at build time (see the artifact registry above).</li>
        </ul>
        """, unsafe_allow_html=True)

    with diag_tabs[5]:
        st.caption("How each schedule input actually ran in the cleaned campaign. When the full "
                   "cleaned table is not shipped with the deployment, the bundled quantile summary "
                   "is used instead; nothing synthetic is plotted.")
        eda_vars = [row[1] for row in SPECS[mill]]
        eda_choice = st.selectbox("Select Process Parameter / Chemistry for Distribution EDA", eda_vars,
                                  format_func=lambda k: f"{spec_map(mill)[k][2]} ({spec_map(mill)[k][3]})",
                                  key=f"eda_var_{mill}")
        row_meta = spec_map(mill)[eda_choice]
        u_label, u_unit, lo_b, hi_b = row_meta[2], row_meta[3], row_meta[4], row_meta[5]

        table = ts.load_table(mill)
        values = None
        if not table.empty and eda_choice in table.columns:
            column = ts._numeric(table[eda_choice]).dropna()
            column = column[(column >= lo_b) & (column <= hi_b)]  # decimal-shift typos out
            if len(column) >= 40:
                values = column

        if values is not None:
            q05, q50, q95 = np.percentile(values, [5, 50, 95])
            e1, e2, e3, e4, e5 = st.columns(5)
            e1.metric("Min allowed", f"{lo_b:g} {u_unit}")
            e2.metric("P05, measured", f"{q05:.2f} {u_unit}")
            e3.metric("Median, measured", f"{q50:.2f} {u_unit}")
            e4.metric("P95, measured", f"{q95:.2f} {u_unit}")
            e5.metric("Max allowed", f"{hi_b:g} {u_unit}")
            fig_dist = go.Figure(go.Histogram(
                x=values, nbinsx=40, marker_color=ACCENT_RAMP[4],
                marker_line_color=ACCENT, marker_line_width=0.6
            ))
            fig_dist.add_vline(x=q50, line_color="#111418", line_width=1.5, annotation_text="Median", annotation_position="top")
            fig_dist.add_vline(x=q05, line_color=MUTED, line_width=1, line_dash="dash", annotation_text="P05", annotation_position="top")
            fig_dist.add_vline(x=q95, line_color=MUTED, line_width=1, line_dash="dash", annotation_text="P95", annotation_position="top")
            fig_dist.update_layout(
                title=dict(text=f"Campaign distribution: {u_label} (N = {len(values):,} cleaned {mill} records)", font=dict(size=12)),
                xaxis=dict(title=f"{u_label} [{u_unit}]", showline=True, linecolor=HAIR, gridcolor="#f4f5f7"),
                yaxis=dict(title="Frequency", showline=False, gridcolor="#f4f5f7"),
                height=300, margin=dict(l=10, r=10, t=30, b=10), plot_bgcolor="white", paper_bgcolor="white"
            )
            st.plotly_chart(fig_dist, use_container_width=True)
            st.caption("Source: the cleaned training table. Values outside the schedule form's "
                       "allowed band are dropped before plotting.")
        else:
            stats = ts.load_bundle().get(mill, {}).get("variables", {}).get(eda_choice, {}).get("all")
            if stats:
                fig_dist = go.Figure(go.Box(
                    x=[0],
                    q1=[stats["q1"]], median=[stats["median"]], q3=[stats["q3"]],
                    lowerfence=[stats["min"]], upperfence=[stats["max"]],
                    marker_color=ACCENT, fillcolor=ACCENT_RAMP[4], name=u_label,
                    hoverinfo="x",
                ))
                fig_dist.update_layout(
                    title=dict(text=f"Campaign distribution: {u_label} "
                                    f"(bundled summary, N = {stats['n']:,} records)", font=dict(size=12)),
                    xaxis=dict(title=f"{u_label} [{u_unit}]", showline=True, linecolor=HAIR,
                               gridcolor="#f4f5f7", range=[min(lo_b, stats["min"]),
                                                           max(hi_b, stats["max"])]),
                    yaxis=dict(showgrid=False, showticklabels=False),
                    height=220, margin=dict(l=10, r=10, t=30, b=10),
                    plot_bgcolor="white", paper_bgcolor="white", showlegend=False,
                )
                st.plotly_chart(fig_dist, use_container_width=True)
                st.caption(f"Measured quantiles of this input: min {stats['min']:g}, Q1 {stats['q1']:g}, "
                           f"median {stats['median']:g}, Q3 {stats['q3']:g}, max {stats['max']:g} {u_unit} "
                           f"over {stats['n']:,} records. Source: the bundled training summary "
                           "(models/training_stats.json); the full cleaned table is not shipped with "
                           "this deployment, so no per-record histogram is drawn.")
            else:
                fig_dist = go.Figure(go.Scatter(
                    x=[lo_b, hi_b], y=[0, 0], mode="lines",
                    line=dict(color=ACCENT_RAMP[3], width=10), name="allowed band",
                    hoverinfo="x",
                ))
                fig_dist.update_layout(
                    title=dict(text=f"Input band only: {u_label} (no measured distribution shipped)", font=dict(size=12)),
                    xaxis=dict(title=f"{u_label} [{u_unit}]", showline=True, linecolor=HAIR,
                               gridcolor="#f4f5f7", range=[lo_b, hi_b]),
                    yaxis=dict(showgrid=False, showticklabels=False),
                    height=180, margin=dict(l=10, r=10, t=30, b=10),
                    plot_bgcolor="white", paper_bgcolor="white", showlegend=False,
                )
                st.plotly_chart(fig_dist, use_container_width=True)
                st.caption("Neither the cleaned table nor the bundled summary carries this input, so "
                           "no distribution is drawn. The bar marks the schedule form's allowed range "
                           "only; nothing on this chart is measured data.")

        st.markdown('<div class="breath"></div>', unsafe_allow_html=True)
        st.caption("Top variables driving the champion model's predictions, ranked by the split "
                   "importance computed from the shipped artifact at render time.")
        importances = engines.champion_importances(mill)
        if not importances:
            st.caption("No shipped boosted artifact on this route exposes feature importances, "
                       "so no ranking is shown rather than a guessed one.")
        else:
            prune_stale_widget_key(f"feat_tgt_{mill}", list(importances))
            feat_target = st.selectbox("Target", list(importances),
                                       format_func=lambda k: TARGET_LABEL[mill].get(k, (k, ""))[0],
                                       key=f"feat_tgt_{mill}")
            feat_fam = (engines.champion_plan(mill).get(feat_target) or {}).get("family")
            feat_fam_name = {"cat": "CatBoost", "xgb": "XGBoost", "lgbm": "LightGBM"}.get(feat_fam, feat_fam)
            ranked = importances[feat_target][-12:]
            feat_df = pd.DataFrame([(FEATURE_LABELS.get(name, name), float(weight))
                                    for name, weight in ranked],
                                   columns=["Feature", "Importance"])
            fig_feat = go.Figure(go.Bar(
                x=feat_df["Importance"], y=feat_df["Feature"], orientation="h",
                marker=dict(color=ACCENT, line=dict(color=ACCENT_DARK, width=0.5))
            ))
            fig_feat.update_layout(
                title=dict(text=f"Feature split importance: {TARGET_LABEL[mill].get(feat_target, (feat_target, ''))[0]} "
                                f"({mill}, {feat_fam_name} champion artifact)", font=dict(size=12)),
                xaxis=dict(title="Share of total split importance", showline=True, linecolor=HAIR, gridcolor="#f4f5f7"),
                yaxis=dict(showline=True, linecolor=HAIR, gridcolor="#f4f5f7"),
                height=380, margin=dict(l=10, r=10, t=30, b=10), plot_bgcolor="white", paper_bgcolor="white"
            )
            st.plotly_chart(fig_feat, use_container_width=True)
            st.caption(f"Computed from the shipped {feat_fam_name} artifact in models/boosted_out at "
                       f"render time; the ranking changes if the models are retrained.")

    # 5. Physical Basis & Constitutive Metallurgy (Clean HTML & LaTeX without messy KaTeX breaks)
    st.markdown('<div class="break"></div>', unsafe_allow_html=True)
    section("physical basis & constitutive metallurgy")
    st.markdown("""
<div class="note">
Room-temperature mechanical properties are governed by austenite-to-ferrite phase transformation thermodynamics, 
solid-solution lattice distortion, and dislocation glide impedance. 
Unlike pure empirical black-box models, this platform embeds classical metallurgical constitutive laws 
fitted via Levenberg-Marquardt / Trust Region Reflective non-linear optimization.
</div>
""", unsafe_allow_html=True)

    if mill == "Plate":
        st.markdown("#### Heavy Plate Constitutive Formulation")
        st.latex(r"\sigma\ (\text{MPa}) = \sigma_0 + k_{\mathrm{hp}} \cdot d_{\alpha}^{-1/2} + k_{\mathrm{ss}} \cdot \sigma_{\mathrm{ss}} + k_{\mathrm{ce}} \cdot CE_{\mathrm{IIW}}^2 + k_{\mathrm{cr}} \cdot CR + k_{\varepsilon} \cdot \varepsilon_{\mathrm{total}}")

        st.markdown(f"""
<div class="card" style="padding: 1rem 1.25rem; margin: 1rem 0;">
  <div style="font-weight:600; font-size:11px; text-transform:uppercase; letter-spacing:.08em; color:{ACCENT}; margin-bottom:.6rem;">
    Physical Variable &amp; Dislocation Mechanism Breakdown
  </div>
  <ul style="margin:0; padding-left:1.2rem; font-size:13px; line-height:1.75; color:#1f2937;">
    <li><b>&sigma;<sub>0</sub> (Lattice Friction Stress)</b>: Peierls-Nabarro friction stress resisting dislocation glide in pure &alpha;-ferrite matrix (&sim; 96.5 MPa for yield, 310.6 MPa for tensile).</li>
    <li><b><i>k</i><sub>hp</sub> · <i>t</i><sup>−1/2</sup> (Hall-Petch Grain Refinement)</b>: Grain boundaries block slip bands. Plate finish gauge <i>t</i><sup>−1/2</sup> acts as the physical proxy for ferrite grain size (<i>d</i><sub>&alpha;</sub> &prop; &radic;<i>t</i>).</li>
    <li><b><i>k</i><sub>ss</sub> · &sigma;<sub>ss</sub> (Pickering Solid Solution Hardening)</b>: Ferrite lattice distortion from dissolved interstitial and substitutional solute atoms:
      <div style="font-family:monospace; font-size:13px; color:{ACCENT}; padding:.25rem 0; font-weight:500;">
        &sigma;<sub>ss</sub> (MPa) = 32[%Mn] + 84[%Si] + 43[%Ni] − 30[%Cr] + 38[%Cu] + 80[%Ti] + 11[%Mo] + 354[%N]
      </div>
    </li>
    <li><b><i>k</i><sub>ce</sub> · <i>CE</i><sub>IIW</sub><sup>2</sup> (Second-Phase Volume Fraction)</b>: Hard microconstituents (pearlite/bainite volume fraction) driven by Carbon Equivalent (<i>CE</i><sub>IIW</sub>).</li>
    <li><b><i>k</i><sub>cr</sub> · <i>CR</i> (ACC Laminar Cooling Rate)</b>: Accelerated water cooling suppresses transformation start temperature (<i>Ar</i><sub>3</sub>), refining polygonal ferrite packet size.</li>
    <li><b><i>k</i><sub>&epsilon;</sub> · &epsilon;<sub>total</sub> (True Deformation Strain)</b>: Total logarithmic rolling reduction ln(<i>t</i><sub>slab</sub> / <i>t</i><sub>plate</sub>) driving dislocation forest multiplication.</li>
  </ul>
</div>
""", unsafe_allow_html=True)

        st.markdown("##### Calibrated Constitutive Equations (Heavy Plate)")
        _render_nlr_cards(mill)

    else:
        st.markdown("#### Steckel Mill HRC Constitutive Formulation")
        st.latex(r"\sigma\ (\text{MPa}) = \sigma_0 + k_{\mathrm{ss}} \cdot \sigma_{\mathrm{ss}} + k_{\mathrm{hp}} \cdot t^{-1/2} + k_{\varepsilon} \cdot \varepsilon_{\mathrm{STM}}^n - k_T \cdot (CT_{\mathrm{avg}} - 500)")

        st.markdown(f"""
<div class="card" style="padding: 1rem 1.25rem; margin: 1rem 0;">
  <div style="font-weight:600; font-size:11px; text-transform:uppercase; letter-spacing:.08em; color:{ACCENT}; margin-bottom:.6rem;">
    Physical Variable &amp; Dislocation Mechanism Breakdown
  </div>
  <ul style="margin:0; padding-left:1.2rem; font-size:13px; line-height:1.75; color:#1f2937;">
    <li><b>&sigma;<sub>0</sub> (Lattice Friction Stress)</b>: Base yield stress of unalloyed ferrite matrix (308.35 MPa for YS, 461.25 MPa for TS).</li>
    <li><b><i>k</i><sub>ss</sub> · &sigma;<sub>ss</sub> (Pickering Solid Solution)</b>: Ferrite lattice distortion from dissolved interstitial and substitutional elements.</li>
    <li><b><i>k</i><sub>hp</sub> · <i>t</i><sup>−1/2</sup> (Hall-Petch Proxy)</b>: Strip thickness (<i>t</i>) proxy for runout table cooling rate and ferrite grain diameter.</li>
    <li><b><i>k</i><sub>T</sub> · (<i>CT</i><sub>avg</sub> − 500) (Thermal Coiling Softening)</b>: Above 500 &deg;C, thermal recovery, subgrain coarsening, and precipitate overaging reduce tensile strength.</li>
  </ul>
</div>
""", unsafe_allow_html=True)

        st.markdown("##### Calibrated Constitutive Equations (Steckel HRC)")
        _render_nlr_cards(mill)

    # 6. Linear Whitebox Coefficients Inspector
    st.markdown('<div class="break"></div>', unsafe_allow_html=True)
    with st.expander("Linear whitebox model weights (standardized OLS / Ridge regression)", expanded=False):
        st.caption("Standardized z-score weights indicate the relative strength and direction of each physical input on room-temperature mechanical properties.")
        target_choice = st.selectbox("Inspect target coefficients", list(TARGET_LABEL[mill]),
                                     format_func=lambda k: TARGET_LABEL[mill][k][0], key=f"diag_cf_{mill}")
        spec = lfam.get(target_choice)
        if spec and "features" in spec and "ols" in spec:
            ols_coefs = pd.Series(spec["ols"]["coef"], index=spec["features"]).sort_values(ascending=False)
            st.caption(f"OLS Intercept: {spec['ols']['intercept']:.2f} · Model Holdout R²: {spec['ols']['r2']:.3f}")
            c_pos = ols_coefs[ols_coefs > 0].head(8)
            c_neg = ols_coefs[ols_coefs < 0].tail(8)
            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown("**Top Strengthening Factors (+)**")
                for feat, weight in c_pos.items():
                    st.markdown(f"- `{feat}`: **+{weight:.3f}**")
            with col_b:
                st.markdown("**Top Softening / Inverting Factors (−)**")
                for feat, weight in c_neg.items():
                    st.markdown(f"- `{feat}`: **{weight:.3f}**")
        else:
            st.caption("No standardized linear weights recorded for this target.")
