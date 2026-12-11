"""Ranged Process Feasibility (Monte Carlo) sub-tab of the Capability tab. The simulation lives in
``core.feasibility``."""

import html as html_lib

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from core import feasibility
from core import spec_checker as sc
from core.mill_config import defaults


# ----------------------------------------------------------------------------- palette & metadata
INK = "#0b0d10"

ACCENT = "#1746c8"

HAIR = "#e5e7eb"

GRID = "#f1f2f4"

MUTED = "#6b7280"

SEMANTIC_OK = "#065f46"

SEMANTIC_WARN = "#92400e"

SEMANTIC_BAD = "#991b1b"

WARN_LINE = "#b45309"


TARGET_META = {
    "YS_BN": ("Yield Strength (YS_BN)", "MPa"),
    "TS_BN": ("Tensile Strength (TS_BN)", "MPa"),
    "EL_BN": ("Elongation (EL_BN)", "%"),
}


DEFAULT_TARGETS = {
    "Plate": {"YS_BN_min": 345.0, "TS_BN_min": 450.0, "TS_BN_max": 0.0, "EL_BN_min": 18.0},
    "HRC": {"YS_BN_min": 245.0, "TS_BN_min": 400.0, "TS_BN_max": 0.0, "EL_BN_min": 21.0},
}


def _rgba(hex_color, alpha):
    hex_color = hex_color.lstrip("#")
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def _section(label):
    st.markdown(f'<div class="section"><span>{label}</span><i></i></div>', unsafe_allow_html=True)


def _prune_widget_key(key, options):
    if key in st.session_state and st.session_state[key] not in options:
        del st.session_state[key]


def _apply_spec_prefill(mill, chosen_label, lookup, median_t):
    spec, grade = lookup[chosen_label]
    targets, info = feasibility.extract_spec_targets(spec, grade, median_t, mill)
    if targets is None:
        return None, info
    ys_val = float(targets["YS_BN_min"]) if targets["YS_BN_min"] is not None else 0.0
    ts_min_val = float(targets["TS_BN_min"]) if targets["TS_BN_min"] is not None else 0.0
    ts_max_val = float(targets["TS_BN_max"]) if targets["TS_BN_max"] is not None else 0.0
    el_val = float(targets["EL_BN_min"]) if targets["EL_BN_min"] is not None else 0.0
    st.session_state[f"feas_ys_min_{mill}"] = ys_val
    st.session_state[f"feas_ts_min_{mill}"] = ts_min_val
    st.session_state[f"feas_ts_max_{mill}"] = ts_max_val
    st.session_state[f"feas_el_min_{mill}"] = el_val
    return targets, info


def _feasibility_pill(rate_pct):
    if rate_pct >= 85.0:
        return "FEASIBLE", "ok", SEMANTIC_OK, "#ecfdf5", "#a7f3d0"
    if rate_pct >= 50.0:
        return "MARGINAL", "warn", SEMANTIC_WARN, "#fffbeb", "#fde68a"
    return "HIGH RISK", "bad", SEMANTIC_BAD, "#fef2f2", "#fecaca"


def _render_kpi_strip(res):
    s = res["summary"]
    rate = float(s["joint_pass_rate_pct"])
    pill_text, pill_cls, fg, bg, bdr = _feasibility_pill(rate)
    mode_txt = "95% conformal verdict" if res["include_conformal"] else "point prediction verdict"
    pill_html = (
        f'<span class="pill {pill_cls}" '
        f'style="background:{bg};color:{fg};border:1px solid {bdr};">{pill_text}</span>'
    )
    dom = s["dominant_failure"]
    fail_n = res["n_samples"] - s["failure_counts"].get("PASS", 0)
    dom_sub = "all samples pass" if dom == "None" else f"{fail_n:,} of {res['n_samples']:,} runs fail"

    st.markdown(
        '<div class="facts">'
        f'<div class="lead"><span>Joint Pass Rate</span><b>{rate:.1f}%</b> '
        f'{pill_html}<br><em>{mode_txt} · {res["n_samples"]:,} LHS runs</em></div>'
        f'<div><span>YS Pass Rate</span><b>{s["ys_pass_rate_pct"]:.1f}%</b><em>yield</em></div>'
        f'<div><span>TS Pass Rate</span><b>{s["ts_pass_rate_pct"]:.1f}%</b><em>tensile</em></div>'
        f'<div><span>EL Pass Rate</span><b>{s["el_pass_rate_pct"]:.1f}%</b><em>elongation</em></div>'
        f'<div><span>Conformal-Safe Pass Rate</span><b>{s["conformal_pass_rate_pct"]:.1f}%</b>'
        f'<em>±95% interval buffered</em></div>'
        f'<div><span>Dominant Failure Mode</span><b>{html_lib.escape(dom)}</b>'
        f'<em>{dom_sub}</em></div>'
        '</div>',
        unsafe_allow_html=True,
    )


def _histograms_figure(res):
    df = res["samples_df"]
    targets = res["targets"]
    quantiles = res["summary"]["target_quantiles"]
    pass_mask = df["joint_pass"].to_numpy(dtype=bool)

    titles = []
    for key in feasibility.TARGET_KEYS:
        name, unit = TARGET_META[key]
        q = quantiles.get(key, {})
        titles.append(
            f"{name} [{unit}]<br>"
            f"<span style='font-size:10px;color:{MUTED};'>"
            f"P05 {q.get('p05', np.nan):.1f} · P50 {q.get('p50', np.nan):.1f} · P95 {q.get('p95', np.nan):.1f}"
            "</span>"
        )

    fig = make_subplots(rows=1, cols=3, subplot_titles=titles, horizontal_spacing=0.07)
    limit_specs = {
        "YS_BN": [(targets.get("YS_BN_min"), "YS Min")],
        "TS_BN": [(targets.get("TS_BN_min"), "TS Min"), (targets.get("TS_BN_max"), "TS Max")],
        "EL_BN": [(targets.get("EL_BN_min"), "EL Min")],
    }

    for col_idx, key in enumerate(feasibility.TARGET_KEYS, start=1):
        vals = pd.to_numeric(df[key], errors="coerce").to_numpy(dtype=float)
        pass_vals = vals[pass_mask & np.isfinite(vals)]
        fail_vals = vals[(~pass_mask) & np.isfinite(vals)]
        show_leg = col_idx == 1

        if pass_vals.size > 0:
            fig.add_trace(
                go.Histogram(
                    x=pass_vals,
                    nbinsx=26,
                    name="Joint PASS",
                    legendgroup="pass",
                    showlegend=show_leg,
                    marker=dict(color=_rgba(SEMANTIC_OK, 0.52), line=dict(color=SEMANTIC_OK, width=0.6)),
                ),
                row=1,
                col=col_idx,
            )
        if fail_vals.size > 0:
            fig.add_trace(
                go.Histogram(
                    x=fail_vals,
                    nbinsx=26,
                    name="FAIL",
                    legendgroup="fail",
                    showlegend=show_leg,
                    marker=dict(color=_rgba(SEMANTIC_BAD, 0.48), line=dict(color=SEMANTIC_BAD, width=0.6)),
                ),
                row=1,
                col=col_idx,
            )

        q = quantiles.get(key, {})
        for q_key, q_col, q_dash in (("p05", MUTED, "dot"), ("p50", INK, "solid"), ("p95", MUTED, "dot")):
            qv = q.get(q_key)
            if qv is not None and np.isfinite(qv):
                fig.add_vline(
                    x=float(qv),
                    line_color=q_col,
                    line_width=1.4 if q_key == "p50" else 1.1,
                    line_dash=q_dash,
                    row=1,
                    col=col_idx,
                )

        for lim_val, lim_lbl in limit_specs[key]:
            if lim_val is not None and np.isfinite(lim_val):
                fig.add_vline(
                    x=float(lim_val),
                    line_color=WARN_LINE,
                    line_width=2.0,
                    line_dash="dash",
                    annotation_text=f"{lim_lbl} {lim_val:g}",
                    annotation_position="top",
                    annotation_font=dict(size=10, color=WARN_LINE),
                    row=1,
                    col=col_idx,
                )

    fig.update_layout(
        barmode="overlay",
        height=350,
        plot_bgcolor="#ffffff",
        paper_bgcolor="#ffffff",
        margin=dict(l=42, r=18, t=64, b=42),
        font=dict(family="Inter, -apple-system, 'Segoe UI', sans-serif", size=11, color=INK),
        legend=dict(orientation="h", y=1.18, x=0, font=dict(size=11)),
    )
    fig.update_xaxes(showline=True, linecolor=HAIR, gridcolor=GRID, zeroline=False)
    fig.update_yaxes(showline=True, linecolor=HAIR, gridcolor=GRID, zeroline=False)
    fig.update_yaxes(title_text="Runs", row=1, col=1)
    return fig


def _scatter_figure(res, x_key, y_key, label_map, unit_map):
    df = res["samples_df"]
    pass_mask = df["joint_pass"].to_numpy(dtype=bool)

    fig = go.Figure()
    hover_tpl = (
        f"{label_map.get(x_key, x_key)}: %{{x:.2f}}<br>"
        f"{label_map.get(y_key, y_key)}: %{{y:.2f}}<br>"
        "YS %{customdata[0]:.1f} MPa · TS %{customdata[1]:.1f} MPa · EL %{customdata[2]:.1f}%<br>"
        "Status: %{customdata[3]} (margin %{customdata[4]:+.2f}×)<extra></extra>"
    )

    for mask, name, color, symbol in (
        (pass_mask, "Joint PASS", SEMANTIC_OK, "circle"),
        (~pass_mask, "FAIL", SEMANTIC_BAD, "x"),
    ):
        sub = df.loc[mask]
        if sub.empty:
            continue
        custom = list(zip(
            sub["YS_BN"].to_numpy(dtype=float),
            sub["TS_BN"].to_numpy(dtype=float),
            sub["EL_BN"].to_numpy(dtype=float),
            sub["failure_mode"].astype(str).tolist(),
            sub["worst_margin_ratio"].to_numpy(dtype=float),
        ))
        fig.add_trace(
            go.Scatter(
                x=sub[x_key],
                y=sub[y_key],
                mode="markers",
                name=f"{name} ({len(sub):,})",
                marker=dict(
                    size=7,
                    color=color,
                    symbol=symbol,
                    opacity=0.72 if name == "Joint PASS" else 0.78,
                    line=dict(color="#ffffff", width=0.5) if symbol == "circle" else dict(width=0),
                ),
                customdata=custom,
                hovertemplate=hover_tpl,
            )
        )

    x_u = unit_map.get(x_key, "")
    y_u = unit_map.get(y_key, "")
    fig.update_layout(
        title=dict(
            text=f"2D Process Window: {label_map.get(x_key, x_key)} vs {label_map.get(y_key, y_key)}",
            font=dict(size=12.5, color=INK),
            x=0,
            xanchor="left",
        ),
        height=410,
        plot_bgcolor="#ffffff",
        paper_bgcolor="#ffffff",
        margin=dict(l=54, r=20, t=48, b=46),
        font=dict(family="Inter, -apple-system, 'Segoe UI', sans-serif", size=11, color=INK),
        legend=dict(orientation="h", y=1.08, x=1.0, xanchor="right", font=dict(size=11)),
    )
    fig.update_xaxes(
        title_text=f"{label_map.get(x_key, x_key)} [{x_u}]" if x_u else label_map.get(x_key, x_key),
        showline=True, linecolor=HAIR, gridcolor=GRID, zeroline=False,
    )
    fig.update_yaxes(
        title_text=f"{label_map.get(y_key, y_key)} [{y_u}]" if y_u else label_map.get(y_key, y_key),
        showline=True, linecolor=HAIR, gridcolor=GRID, zeroline=False,
    )
    return fig


def _failure_breakdown_figure(res):
    counts = res["summary"]["failure_counts"]
    n = max(1, res["n_samples"])
    modes = list(feasibility.FAILURE_MODES)
    vals = [counts.get(m, 0) for m in modes]
    pcts = [100.0 * v / n for v in vals]
    colors = [
        SEMANTIC_OK if m == "PASS" else (SEMANTIC_WARN if m != "Multi fail" else SEMANTIC_BAD)
        for m in modes
    ]

    fig = go.Figure(
        go.Bar(
            x=modes,
            y=vals,
            marker_color=colors,
            text=[f"{v:,} ({p:.1f}%)" for v, p in zip(vals, pcts)],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{x}: %{y:,} runs<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(text="Failure Mode Breakdown", font=dict(size=12.5, color=INK), x=0, xanchor="left"),
        height=350,
        plot_bgcolor="#ffffff",
        paper_bgcolor="#ffffff",
        margin=dict(l=48, r=18, t=48, b=44),
        font=dict(family="Inter, -apple-system, 'Segoe UI', sans-serif", size=11, color=INK),
        showlegend=False,
    )
    fig.update_xaxes(showline=True, linecolor=HAIR, gridcolor=GRID, zeroline=False)
    fig.update_yaxes(
        title_text="Monte Carlo runs",
        range=[0, max(vals + [1]) * 1.18],
        showline=True, linecolor=HAIR, gridcolor=GRID, zeroline=False,
    )
    return fig


def _sensitivity_figure(res):
    sens = list(res["sensitivity"])
    ordered = list(reversed(sens))  # largest driver at top of horizontal bar chart
    labels = [
        f"{d['label']} ({d['pass_lift_pct']:+.1f}%)"
        for d in ordered
    ]
    lo_vals = [d["low_half_pass_pct"] for d in ordered]
    hi_vals = [d["high_half_pass_pct"] for d in ordered]
    corrs = [d["corr_worst_margin"] for d in ordered]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=labels,
            x=lo_vals,
            name="Low-Half Window Pass %",
            orientation="h",
            marker_color="#9ca3af",
            customdata=corrs,
            hovertemplate="%{y}<br>Low-half pass: %{x:.1f}%<br>Margin r: %{customdata:+.2f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            y=labels,
            x=hi_vals,
            name="High-Half Window Pass %",
            orientation="h",
            marker_color=ACCENT,
            customdata=corrs,
            hovertemplate="%{y}<br>High-half pass: %{x:.1f}%<br>Margin r: %{customdata:+.2f}<extra></extra>",
        )
    )
    fig.update_layout(
        barmode="group",
        title=dict(
            text="Parameter Sensitivity (Low-Half vs High-Half Pass Rate)",
            font=dict(size=12.5, color=INK),
            x=0,
            xanchor="left",
        ),
        height=350,
        plot_bgcolor="#ffffff",
        paper_bgcolor="#ffffff",
        margin=dict(l=18, r=20, t=54, b=42),
        font=dict(family="Inter, -apple-system, 'Segoe UI', sans-serif", size=11, color=INK),
        legend=dict(orientation="h", y=1.12, x=0, font=dict(size=10)),
    )
    fig.update_xaxes(title_text="Pass Rate [%]", range=[0, 105], showline=True, linecolor=HAIR, gridcolor=GRID)
    fig.update_yaxes(showline=True, linecolor=HAIR, gridcolor=GRID, automargin=True)
    return fig


def _render_feasibility_result(mill, res):
    if res.get("error"):
        st.error(res["error"])
        return

    _render_kpi_strip(res)
    st.markdown('<div class="break"></div>', unsafe_allow_html=True)

    _section("mechanical property pass/fail distributions")
    st.plotly_chart(_histograms_figure(res), use_container_width=True, config={"displayModeBar": False})
    st.caption(
        "Green bars: runs clearing all active targets simultaneously. Red bars: failing runs. "
        "Dashed amber lines mark Spec Min/Max limits; black/grey vertical lines mark P05, P50, and P95."
    )

    st.markdown('<div class="break"></div>', unsafe_allow_html=True)
    _section("2d pass/fail process window")
    param_keys = [k for k, *_ in feasibility.PROCESS_PARAMS[mill] + feasibility.GEOMETRY_PARAMS[mill]]
    label_map = {k: lbl for k, lbl, *_ in feasibility.PROCESS_PARAMS[mill] + feasibility.GEOMETRY_PARAMS[mill]}
    unit_map = {k: unit for k, _lbl, unit, *_ in feasibility.PROCESS_PARAMS[mill] + feasibility.GEOMETRY_PARAMS[mill]}

    def_x = "FM_Finish_Temp" if mill == "Plate" else "Temp_FT_Avg_C"
    def_x_idx = param_keys.index(def_x) if def_x in param_keys else 0
    _prune_widget_key(f"feas_x_{mill}", param_keys)
    c1, c2 = st.columns(2)
    x_key = c1.selectbox(
        "Horizontal axis (X)",
        param_keys,
        index=def_x_idx,
        format_func=lambda k: label_map.get(k, k),
        key=f"feas_x_{mill}",
    )
    y_opts = [k for k in param_keys if k != x_key]
    def_y = "Plate_T_mm" if mill == "Plate" else "Coil_T_mm"
    def_y_idx = y_opts.index(def_y) if def_y in y_opts else 0
    _prune_widget_key(f"feas_y_{mill}", y_opts)
    y_key = c2.selectbox(
        "Vertical axis (Y)",
        y_opts,
        index=def_y_idx,
        format_func=lambda k: label_map.get(k, k),
        key=f"feas_y_{mill}",
    )
    st.plotly_chart(
        _scatter_figure(res, x_key, y_key, label_map, unit_map),
        use_container_width=True,
        config={"displayModeBar": False},
    )

    st.markdown('<div class="break"></div>', unsafe_allow_html=True)
    _section("failure drivers & parameter sensitivity")
    left, right = st.columns(2)
    with left:
        st.plotly_chart(_failure_breakdown_figure(res), use_container_width=True, config={"displayModeBar": False})
    with right:
        st.plotly_chart(_sensitivity_figure(res), use_container_width=True, config={"displayModeBar": False})

    if res["sensitivity"]:
        top = res["sensitivity"][0]
        st.caption(
            f"Top feasibility lever: **{top['label']}** "
            f"(high-half pass {top['high_half_pass_pct']:.1f}% vs low-half {top['low_half_pass_pct']:.1f}%, "
            f"lift {top['pass_lift_pct']:+.1f}%, margin correlation r = {top['corr_worst_margin']:+.2f})."
        )

    csv_bytes = res["samples_df"].to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download Monte Carlo Samples (CSV)",
        data=csv_bytes,
        file_name=f"ranged_feasibility_{mill}_{res['n_samples']}.csv",
        mime="text/csv",
        key=f"feas_csv_{mill}",
        use_container_width=True,
    )


# ----------------------------------------------------------------------------- interactive view
def view_ranged_feasibility(mill, raw, engine="Champion GBDT (Recommended)"):
    """Interactive Ranged Process Feasibility (Monte Carlo) view for Plate and HRC."""
    if mill not in ("Plate", "HRC"):
        st.error(f"Unsupported route: {mill!r}")
        return

    raw = dict(raw or defaults(mill))
    t_key = "Plate_T_mm" if mill == "Plate" else "Coil_T_mm"
    cur_t = float(raw.get(t_key, 16.0 if mill == "Plate" else 6.0))
    tb_ratio_cur = feasibility._infer_tb_ratio(mill, raw)

    _section("ranged process feasibility (monte carlo)")
    st.markdown(
        '<div class="note">Define operating min–max windows across finishing/cooling temperatures, '
        'gauge, width, and transfer bar ratio. One vectorized pass scores a stratified Latin '
        'Hypercube ensemble to quantify joint multi-property pass rate, dominant failure modes, '
        'and high-leverage control levers.</div>',
        unsafe_allow_html=True,
    )

    # Optional spec pre-fill picker outside the form
    labels, lookup = sc.spec_grade_options()
    spec_prefill_note = None
    if labels:
        picker_opts = ["Manual / custom targets"] + labels
        c_spec, c_btn = st.columns([3.4, 1.4], vertical_alignment="bottom")
        chosen_spec_label = c_spec.selectbox(
            "Pre-fill mechanical targets from specification (optional)",
            picker_opts,
            index=0,
            key=f"feas_spec_pick_{mill}",
        )
        apply_clicked = c_btn.button(
            "Apply limits at median gauge",
            key=f"feas_spec_apply_{mill}",
            use_container_width=True,
        )
        last_key = f"feas_spec_last_{mill}"
        t_lo_ss = feasibility._safe_float(st.session_state.get(f"feas_{t_key}_lo_{mill}"), cur_t * 0.85)
        t_hi_ss = feasibility._safe_float(st.session_state.get(f"feas_{t_key}_hi_{mill}"), cur_t * 1.15)
        median_t = 0.5 * (t_lo_ss + t_hi_ss)

        if chosen_spec_label != "Manual / custom targets" and (
            chosen_spec_label != st.session_state.get(last_key) or apply_clicked
        ):
            prefilled, info = _apply_spec_prefill(mill, chosen_spec_label, lookup, median_t)
            st.session_state[last_key] = chosen_spec_label
            if prefilled is not None:
                parts = []
                if prefilled["YS_BN_min"] is not None:
                    parts.append(f"YS ≥ {prefilled['YS_BN_min']:.0f} MPa")
                if prefilled["TS_BN_min"] is not None:
                    parts.append(f"TS ≥ {prefilled['TS_BN_min']:.0f} MPa")
                if prefilled["TS_BN_max"] is not None:
                    parts.append(f"TS ≤ {prefilled['TS_BN_max']:.0f} MPa")
                if prefilled["EL_BN_min"] is not None:
                    parts.append(f"EL ≥ {prefilled['EL_BN_min']:.1f}%")
                spec_prefill_note = (
                    f"Loaded **{chosen_spec_label}** at {median_t:.1f} mm: "
                    + (", ".join(parts) if parts else "no YS/TS/EL limits listed.")
                )
                if info.get("status") == "out_of_gauge":
                    spec_prefill_note += f" ({info.get('message', '')})"
        elif chosen_spec_label == "Manual / custom targets":
            st.session_state[last_key] = chosen_spec_label

    if spec_prefill_note:
        st.caption(spec_prefill_note)

    # Form with process constraints, geometry variables, and target mechanical properties
    with st.form(key=f"feas_form_{mill}"):
        st.markdown("**1. Process Parameter Constraints (Min – Max)**")
        p_cols = st.columns(3)
        proc_ranges_form = {}
        swapped_notes = []
        for col, (key, label, unit, f_lo, f_hi, step, kind) in zip(p_cols, feasibility.PROCESS_PARAMS[mill]):
            lo_b, hi_b = feasibility._spec_bounds_for_param(mill, key, f_lo, f_hi)
            cur_v = float(raw.get(key, 0.5 * (lo_b + hi_b)))
            if key == "ACC_Laminar_Header":
                hi_b = max(hi_b, cur_v, 8.0)
            def_lo, def_hi = feasibility._default_window(mill, key, cur_v, lo_b, hi_b, kind)

            col.markdown(f"<div style='font-size:12px;font-weight:600;color:{INK};margin-bottom:.2rem;'>"
                         f"{label} [{unit}]</div>", unsafe_allow_html=True)
            k_lo = f"feas_{key}_lo_{mill}"
            k_hi = f"feas_{key}_hi_{mill}"
            if kind == "int":
                v_lo_seed = int(min(max(round(float(st.session_state.get(k_lo, def_lo))), int(lo_b)), int(hi_b)))
                v_hi_seed = int(min(max(round(float(st.session_state.get(k_hi, def_hi))), int(lo_b)), int(hi_b)))
                v_lo = col.number_input("Min", min_value=int(lo_b), max_value=int(hi_b),
                                        value=v_lo_seed, step=1, key=k_lo)
                v_hi = col.number_input("Max", min_value=int(lo_b), max_value=int(hi_b),
                                        value=v_hi_seed, step=1, key=k_hi)
            else:
                v_lo_seed = float(min(max(float(st.session_state.get(k_lo, def_lo)), lo_b), hi_b))
                v_hi_seed = float(min(max(float(st.session_state.get(k_hi, def_hi)), lo_b), hi_b))
                v_lo = col.number_input("Min", min_value=float(lo_b), max_value=float(hi_b),
                                        value=v_lo_seed, step=float(step), key=k_lo)
                v_hi = col.number_input("Max", min_value=float(lo_b), max_value=float(hi_b),
                                        value=v_hi_seed, step=float(step), key=k_hi)
            if v_hi < v_lo:
                swapped_notes.append(label)
                v_lo, v_hi = v_hi, v_lo
            proc_ranges_form[key] = (int(v_lo), int(v_hi)) if kind == "int" else (float(v_lo), float(v_hi))

        if mill == "Plate":
            st.caption("Post-laminar temperature is physically derived per sample from finishing temperature, "
                       "laminar headers, plate thickness and width (laminar speed at the gauge standard unless "
                       "set in the sidebar) (`couple_post=True`).")
        else:
            st.caption("Coiling temperature applies symmetrically to `Temp_CT_Top_C` and `Temp_CT_Bot_C`.")

        st.markdown("**2. Product Geometry Variables (Min – Max)**")
        g_cols = st.columns(3)
        geom_ranges_form = {}
        for col, (key, label, unit, f_lo, f_hi, step, kind) in zip(g_cols, feasibility.GEOMETRY_PARAMS[mill]):
            lo_b, hi_b = feasibility._spec_bounds_for_param(mill, key, f_lo, f_hi)
            cur_v = tb_ratio_cur if key == "TB_Ratio" else float(raw.get(key, 0.5 * (lo_b + hi_b)))
            cur_v = min(max(cur_v, lo_b), hi_b)
            def_lo, def_hi = feasibility._default_window(mill, key, cur_v, lo_b, hi_b, kind)

            col.markdown(f"<div style='font-size:12px;font-weight:600;color:{INK};margin-bottom:.2rem;'>"
                         f"{label} [{unit}]</div>", unsafe_allow_html=True)
            k_lo = f"feas_{key}_lo_{mill}"
            k_hi = f"feas_{key}_hi_{mill}"
            v_lo_seed = float(min(max(float(st.session_state.get(k_lo, def_lo)), lo_b), hi_b))
            v_hi_seed = float(min(max(float(st.session_state.get(k_hi, def_hi)), lo_b), hi_b))
            v_lo = col.number_input("Min", min_value=float(lo_b), max_value=float(hi_b),
                                    value=v_lo_seed, step=float(step), key=k_lo)
            v_hi = col.number_input("Max", min_value=float(lo_b), max_value=float(hi_b),
                                    value=v_hi_seed, step=float(step), key=k_hi)
            if v_hi < v_lo:
                swapped_notes.append(label)
                v_lo, v_hi = v_hi, v_lo
            geom_ranges_form[key] = (float(v_lo), float(v_hi))

        t_mid = 0.5 * sum(geom_ranges_form[t_key])
        tb_lo_mm = geom_ranges_form["TB_Ratio"][0] * t_mid
        tb_hi_mm = geom_ranges_form["TB_Ratio"][1] * t_mid
        tb_col_name = "TB_Thickness_mm" if mill == "Plate" else "TB_Thick_mm"
        st.caption(
            f"Each Monte Carlo run computes `{tb_col_name} = TB_Ratio × {t_key}` "
            f"(~{tb_lo_mm:.1f}–{tb_hi_mm:.1f} mm at median {t_mid:.1f} mm gauge)."
        )

        st.markdown("**3. Target Mechanical Properties (Before Normalizing)**")
        t_defaults = DEFAULT_TARGETS[mill]
        t_cols = st.columns(4)
        ys_seed = float(min(max(float(st.session_state.get(f"feas_ys_min_{mill}", t_defaults["YS_BN_min"])), 0.0), 1500.0))
        ts_min_seed = float(min(max(float(st.session_state.get(f"feas_ts_min_{mill}", t_defaults["TS_BN_min"])), 0.0), 1500.0))
        ts_max_seed = float(min(max(float(st.session_state.get(f"feas_ts_max_{mill}", t_defaults["TS_BN_max"])), 0.0), 1500.0))
        el_seed = float(min(max(float(st.session_state.get(f"feas_el_min_{mill}", t_defaults["EL_BN_min"])), 0.0), 60.0))

        ys_min_in = t_cols[0].number_input("YS Min [MPa]", min_value=0.0, max_value=1500.0,
                                           value=ys_seed, step=5.0, key=f"feas_ys_min_{mill}")
        ts_min_in = t_cols[1].number_input("TS Min [MPa]", min_value=0.0, max_value=1500.0,
                                           value=ts_min_seed, step=5.0, key=f"feas_ts_min_{mill}")
        ts_max_in = t_cols[2].number_input("TS Max [MPa] (0 = unconstrained)", min_value=0.0, max_value=1500.0,
                                           value=ts_max_seed, step=5.0, key=f"feas_ts_max_{mill}")
        el_min_in = t_cols[3].number_input("EL Min [%]", min_value=0.0, max_value=60.0,
                                           value=el_seed, step=0.5, key=f"feas_el_min_{mill}")

        c_mc, c_cf = st.columns([2.0, 2.0], vertical_alignment="bottom")
        samples_seed = int(min(max(int(st.session_state.get(f"feas_samples_{mill}", 1000)), 300), 3000))
        n_samples = c_mc.slider(
            "Monte Carlo samples",
            min_value=300,
            max_value=3000,
            value=samples_seed,
            step=100,
            key=f"feas_samples_{mill}",
        )
        conf_seed = bool(st.session_state.get(f"feas_conf_{mill}", False))
        include_conformal = c_cf.checkbox(
            "Use 95% conformal buffer as primary pass/fail verdict",
            value=conf_seed,
            key=f"feas_conf_{mill}",
        )

        submitted = st.form_submit_button("Run Feasibility Study", type="primary", use_container_width=True)

    result_key = f"feas_result_{mill}"
    if submitted:
        if swapped_notes:
            st.info("Swapped inverted min/max bounds for: " + ", ".join(swapped_notes))
        targets_in = {
            "YS_BN_min": float(ys_min_in) if ys_min_in > 0.0 else None,
            "TS_BN_min": float(ts_min_in) if ts_min_in > 0.0 else None,
            "TS_BN_max": float(ts_max_in) if ts_max_in > 0.0 else None,
            "EL_BN_min": float(el_min_in) if el_min_in > 0.0 else None,
        }
        with st.spinner(f"Scoring {int(n_samples):,} stratified Monte Carlo schedules ({engine})..."):
            res = feasibility.run_ranged_feasibility(
                mill,
                raw,
                proc_ranges_form,
                geom_ranges_form,
                targets_in,
                samples=int(n_samples),
                engine=engine,
                include_conformal=bool(include_conformal),
                couple_post=True,
                seed=42,
            )
        st.session_state[result_key] = res
    else:
        res = st.session_state.get(result_key)
        if not res:
            st.caption("Adjust the process/geometry ranges and mechanical targets above, then press "
                       "**Run Feasibility Study**.")
            return
        st.caption("Shown from your last feasibility study; update windows and press **Run Feasibility Study** "
                   "to recompute.")

    _render_feasibility_result(mill, res)
