"""Capability tab: single-target Cp/Cpk study (local or Modal) and the ranged feasibility sub-tab."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import model_loader as ml
from core import remote_compute
from core import scoring
from core.mill_config import SURFACE, TARGET_LABEL, spec_map
from views import feasibility as feasibility_view
from views.theme import ACCENT, ACCENT_RAMP, HAIR, WARN_LINE, rgba
from views.ui import section


def _render_capability_result(mill, res, source):
    """Render one capability outcome: the source caption, metrics, histogram and band fits.

    Renders from the stored result alone and never recomputes, so the button path and a
    plain rerun that replays st.session_state[f"cp_result_{mill}"] produce identical
    output. Limits and bands come from the result rather than the live widgets, because
    those are the values the numbers were computed for.
    """
    if res.get("error"):
        st.error(res["error"])
        return
    target = res["target"]
    unit = res.get("unit") or TARGET_LABEL[mill][target][1]
    lsl, usl, bands = res["lsl"], res["usl"], res["bands"]
    scored = np.asarray(res["scored"], dtype=float)
    points = res["points"]

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Cp", f"{res['cp']:.2f}")
    m2.metric("Cpk", f"{res['cpk']:.2f}")
    m3.metric("Cpk incl. model σ", f"{res['cpk_total']:.2f}")
    m4.metric("mean", f"{res['mean']:.1f} {unit}")
    m5.metric("out of spec", f"{res['oos']:.1f} %")
    st.caption(remote_compute.source_label(source))
    st.caption(f"process σ {res['sd']:.2f} {unit} · model σ {res['sigma_model']:.2f} {unit} · "
               f"{res['n_points']} scored points · band "
               + ", ".join(f"{spec_map(mill)[k][2]} ±{bands[k]:g}" for k in bands))
    st.caption("Cp and Cpk describe the sampled process band only. Cpk incl. model σ adds the "
               "model's residual spread: use that one before promising a certification limit.")

    fig = go.Figure(go.Histogram(x=scored, nbinsx=45, marker_color=ACCENT_RAMP[4],
                                 marker_line_color=ACCENT, marker_line_width=.6))
    for value, label in ((lsl, "LSL"), (usl, "USL")):
        fig.add_vline(x=value, line_color=WARN_LINE, line_width=1.4, line_dash="dash",
                      annotation_text=label, annotation_position="top", annotation_font_size=10)
    fig.add_vline(x=res["mean"], line_color="#111418", line_width=1)
    fig.update_layout(height=290, margin=dict(l=10, r=10, t=20, b=10), plot_bgcolor="white",
                      paper_bgcolor="white", bargap=.04,
                      xaxis=dict(title=f"{TARGET_LABEL[mill][target][0]} [{unit}]", showline=True,
                                 linecolor=HAIR, gridcolor="#f4f5f7"),
                      yaxis=dict(title="count", showline=False, gridcolor="#f4f5f7"))
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    section("linear band per input")
    st.caption("Property against each drifting input, with a fitted line and a ±3σ band on the "
               "scatter. A steep slope here is the band width that costs you capability.")
    for key in bands:
        if key not in points.columns:
            continue
        x = pd.to_numeric(points[key], errors="coerce").values
        ok = np.isfinite(x)
        if ok.sum() < 2:
            continue
        slope, intercept = np.polyfit(x[ok], scored[ok], 1)
        resid_sd = float(np.std(scored[ok] - (slope * x[ok] + intercept)))
        grid = np.linspace(x[ok].min(), x[ok].max(), 60)
        band_fig = go.Figure()
        band_fig.add_trace(go.Scatter(x=x[ok], y=scored[ok], mode="markers",
                                      marker=dict(size=4, color=ACCENT_RAMP[3], opacity=.45),
                                      name="sampled"))
        band_fig.add_trace(go.Scatter(x=grid, y=slope * grid + intercept, mode="lines",
                                      line=dict(color=ACCENT, width=1.6), name="fit"))
        band_fig.add_trace(go.Scatter(x=np.concatenate([grid, grid[::-1]]),
                                      y=np.concatenate([slope * grid + intercept + 3 * resid_sd,
                                                        (slope * grid + intercept - 3 * resid_sd)[::-1]]),
                                      fill="toself", fillcolor=rgba(ACCENT, .10),
                                      line=dict(width=0), name="±3σ"))
        for value, label in ((lsl, "LSL"), (usl, "USL")):
            band_fig.add_hline(y=value, line_color=WARN_LINE, line_width=1, line_dash="dash")
        band_fig.update_layout(height=250, margin=dict(l=10, r=10, t=26, b=10), plot_bgcolor="white",
                               paper_bgcolor="white", showlegend=False,
                               title=dict(text=f"{spec_map(mill)[key][2]}: {slope:+.2f} "
                                               f"{unit} per {spec_map(mill)[key][3]}",
                                          font=dict(size=11), x=0),
                               xaxis=dict(showline=True, linecolor=HAIR, gridcolor="#f4f5f7"),
                               yaxis=dict(title=unit, showline=False, gridcolor="#f4f5f7"))
        st.plotly_chart(band_fig, use_container_width=True, config={"displayModeBar": False})


def view_capability(mill, raw, engine="Champion GBDT (Recommended)"):
    """Process capability views: single-target Cp/Cpk study and ranged Monte Carlo feasibility."""
    cap_tabs = st.tabs(["Single-Target Cp/Cpk Study", "Ranged Process Feasibility (Monte Carlo)"])
    with cap_tabs[0]:
        _view_single_capability(mill, raw, engine)
    with cap_tabs[1]:
        feasibility_view.view_ranged_feasibility(mill, raw, engine)


def _view_single_capability(mill, raw, engine="Champion GBDT (Recommended)"):
    """Cp/Cpk over a band the user defines, resampled through the mill's feature module."""
    section("process capability")
    st.markdown('<div class="note">Set the specification limits, then say how far two or three '
                'inputs may drift. The app resamples that band, scores every point and reports '
                'capability: Cp and Cpk on the predicted distribution, not on a single schedule.'
                '</div>', unsafe_allow_html=True)

    keys = list(TARGET_LABEL[mill])
    c1, c2 = st.columns([1.4, 1.6], vertical_alignment="bottom")
    target = c1.selectbox("Property", keys, format_func=lambda k: TARGET_LABEL[mill][k][0],
                          key=f"cp_t_{mill}")
    unit = TARGET_LABEL[mill][target][1]
    tolerance = ml.TARGET_CONFIG[mill][target]["tol"]
    base, base_err = scoring.single_target(mill, raw, engine, target)
    if not np.isfinite(base):
        st.error(f"Could not score {TARGET_LABEL[mill][target][0]} with {engine}: {base_err}")
        return

    c3, c4, c5 = st.columns([1, 1, 1], vertical_alignment="bottom")
    lsl = c3.number_input(f"LSL [{unit}]", value=float(round(base - tolerance, 1)), step=1.0,
                          key=f"cp_l_{mill}")
    usl = c4.number_input(f"USL [{unit}]", value=float(round(base + tolerance, 1)), step=1.0,
                          key=f"cp_u_{mill}")
    samples = c5.slider("Samples", 200, 3000, 800, step=100, key=f"cp_n_{mill}")

    section("inputs allowed to drift")
    order = [k for k in SURFACE[mill] if k in spec_map(mill)]
    c6, c7 = st.columns([2, 3], vertical_alignment="bottom")
    chosen = c6.multiselect("Variables", order, default=order[:2], max_selections=3,
                            format_func=lambda k: spec_map(mill)[k][2], key=f"cp_v_{mill}")
    if not chosen:
        st.caption("Pick at least one variable.")
        return
    bands = {}
    cols = st.columns(len(chosen) or 1)
    for col, key in zip(cols, chosen):
        row = spec_map(mill)[key]
        span = (row[5] - row[4]) / 12.0
        band_unit = "°C" if row[3] == "C" else row[3]
        bands[key] = col.number_input(f"± band, {row[2]} [{band_unit}]", min_value=0.0,
                                      value=float(round(span, 3)), step=float(row[7]),
                                      key=f"cp_b_{mill}_{key}")

    result_key = f"cp_result_{mill}"
    clicked = st.button("Calculate capability", type="primary", key=f"cp_go_{mill}")
    if clicked:
        where = " on Modal" if remote_compute.remote_ready() else ""
        with st.spinner(f"Running capability study{where}..."):
            try:
                res, source = remote_compute.capability(
                    mill, raw, target, lsl, usl, samples, bands, engine=engine)
            except Exception as exc:  # noqa: BLE001 - a failed study must not kill the tab
                st.error(f"Capability study failed: {type(exc).__name__}: {exc}")
                return
        st.session_state[result_key] = {"res": res, "source": source}
    else:
        stored = st.session_state.get(result_key)
        if not stored:
            st.caption(f"Reference schedule predicts {base:.1f} {unit}; limits default to "
                       f"±{tolerance:g}. Press Calculate capability to run the study.")
            return
        st.caption("Shown from your last calculation. Press Calculate capability to run again "
                   "with the current inputs.")
        res, source = stored["res"], stored["source"]

    _render_capability_result(mill, res, source)
