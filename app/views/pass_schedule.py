"""Pass schedule tab: per-pass strain, recrystallisation regime, penetration and timeline plots.
The physics lives in ``core.pass_schedule``."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import pass_schedule


INK, HAIR, GRID, MUTED = "#0b0d10", "#e5e7eb", "#f1f2f4", "#6b7280"

ACCENT = "#1746c8"          # GRP brand blue, same token as the app stylesheet

# Regime pill classes against the app stylesheet (.pill ok/warn/bad/neutral exist there;
# DRX gets an inline "info blue" pill because the file scope here forbids editing inject_css).
PILL_CLASS = {"SRX": "ok", "PRX": "warn", "NRX": "bad", "DRX": None}

PILL_DRX_INLINE = ("style='background:#eff6ff;color:#1746c8;border:1px solid #bfdbfe;'")

REGIME_COLOR = {"DRX": ACCENT, "SRX": "#065f46", "PRX": "#92400e", "NRX": "#991b1b"}

REGIMES = ("DRX", "SRX", "PRX", "NRX")


# ----------------------------------------------------------------------------- helpers
def _section(label):
    st.markdown(f'<div class="section"><span>{label}</span><i></i></div>', unsafe_allow_html=True)


def _base_fig(title, x_title, y_title, height=380):
    fig = go.Figure()
    fig.update_layout(
        title=dict(text=title, font=dict(size=12.5), x=0, xanchor="left"),
        plot_bgcolor="#ffffff", paper_bgcolor="#ffffff",
        margin=dict(l=52, r=18, t=44, b=44),
        font=dict(family="Inter, -apple-system, 'Segoe UI', sans-serif", size=11, color=INK),
        height=height,
    )
    fig.update_xaxes(title_text=x_title, linecolor=HAIR, gridcolor=GRID, zeroline=False)
    fig.update_yaxes(title_text=y_title, linecolor=HAIR, gridcolor=GRID, zeroline=False)
    return fig


def _pill(regime):
    cls = PILL_CLASS[regime]
    if cls is None:  # DRX: inline info-blue pill, the stylesheet carries no .pill.info
        return f"<span class='pill' {PILL_DRX_INLINE}>{regime}</span>"
    return f"<span class='pill {cls}'>{regime}</span>"


def _regime_table_html(rows):
    head = ("Pass", "Gauge in (mm)", "Gauge out (mm)", "ε", "T (°C)", "Z", "εp", "εc",
            "X<sub>srx</sub>", "Regime", "Penetration", "d<sub>rx</sub> (µm)", "Note")
    body = []
    for r in rows:
        note = "Nb(C,N) pins: ×3 t₅₀" if r["pinned"] else ""
        body.append(
            f"<tr><td>{r['pass']}</td>"
            f"<td>{r['h_in']:.1f}</td><td>{r['h_out']:.1f}</td>"
            f"<td>{r['eps']:.3f}</td><td>{r['t_c']:.0f}</td>"
            f"<td>{r['Z']:.2e}</td><td>{r['eps_p']:.3f}</td><td>{r['eps_c']:.3f}</td>"
            f"<td>{r['x_srx'] * 100:.1f}%</td><td>{_pill(r['regime'])}</td>"
            f"<td>{r['P'] * 100:.0f}%</td><td>{r['d_rx']:.1f}</td>"
            f"<td class='sub'>{note}</td></tr>")
    th = "".join(f"<th>{h}</th>" for h in head)
    return ('<div class="card" style="padding:0 1rem 0.4rem; margin: .6rem 0;">'
            '<table class="ut"><thead><tr>' + th + "</tr></thead><tbody>"
            + "".join(body) + "</tbody></table></div>")


def _passes_frame(rows):
    """The per-pass table as a tidy frame for the CSV download."""
    return pd.DataFrame([{
        "Pass": r["pass"], "Gauge in (mm)": round(r["h_in"], 2),
        "Gauge out (mm)": round(r["h_out"], 2), "Draft (mm)": round(r["draft"], 2),
        "True strain": round(r["eps"], 4), "Strain rate (1/s)": round(r["epsdot"], 3),
        "T (C)": round(r["t_c"], 1), "Zener-Hollomon Z": f"{r['Z']:.3e}",
        "eps_p": round(r["eps_p"], 4), "eps_c": round(r["eps_c"], 4),
        "X_drx": round(r["x_drx"], 4),
        "t_50 (s)": round(r["t50"], 3), "Retardation factor": round(r["retardation"], 2),
        "Precipitation pinned": "yes" if r["pinned"] else "no",
        "X_srx": round(r["x_srx"], 4), "Regime": r["regime"],
        "d_rx (um)": round(r["d_rx"], 1), "D0 in (um)": round(r["d0_in"], 1),
        "Retained strain": round(r.get("retained_strain", 0.0), 4),
        "Penetration P": round(r["P"], 3), "Centre strain": round(r["centre_eps"], 4),
    } for r in rows])


def _strain_contour_fig(rows):
    """2D strain map: x = pass, y = normalised through-thickness position, z = strain.

    eps(y) = centre + (surface - centre) * y^2 with the surface strain at |y| = 1 and the
    penetration-reduced centre strain at y = 0, so the unpenetrated zone reads as the
    low-strain band in the middle.
    """
    y = np.linspace(-1.0, 1.0, 41)
    passes = [r["pass"] for r in rows]
    z = np.array([[r["centre_eps"] + (r["eps"] - r["centre_eps"]) * (yy ** 2)
                   for r in rows] for yy in y])
    fig = _base_fig("Equivalent strain through the thickness (surface to surface)",
                    "Pass", "Normalised position (-1 surface … +1 surface)", height=400)
    fig.add_trace(go.Contour(
        x=passes, y=y, z=z, colorscale="Blues", line_smoothing=0.85,
        colorbar=dict(title=dict(text="strain", font=dict(size=10)), tickfont=dict(size=9)),
        hovertemplate=("pass %{x}<br>position %{y:.2f}<br>strain %{z:.3f}<extra></extra>"),
    ))
    return fig


def _penetration_fig(rows):
    fig = _base_fig("Penetration per pass (l_c / half mean thickness, clipped to 1)",
                    "Pass", "Penetration P", height=320)
    fig.add_scatter(x=[r["pass"] for r in rows], y=[r["P"] for r in rows],
                    mode="lines+markers", name="P", line=dict(color=ACCENT, width=2),
                    marker=dict(size=8, color=ACCENT,
                                line=dict(width=1, color="#ffffff")),
                    hovertemplate="pass %{x}<br>P %{y:.2f}<extra></extra>")
    thr = pass_schedule._c("penetration_threshold")
    fig.add_hline(y=thr, line=dict(color="#991b1b", width=1.3, dash="dash"),
                  annotation_text="penetration threshold 0.5",
                  annotation_position="top right", annotation_font_size=9)
    fig.update_yaxes(range=[-0.02, 1.05])
    return fig


def _timeline_fig(rows):
    fig = _base_fig("Regime timeline: pass temperature coloured by softening regime",
                    "Pass", "Pass temperature (°C)", height=320)
    for regime in REGIMES:
        sel = [r for r in rows if r["regime"] == regime]
        if not sel:
            continue
        fig.add_scatter(x=[r["pass"] for r in sel], y=[r["t_c"] for r in sel],
                        mode="markers", name=regime,
                        marker=dict(size=11, color=REGIME_COLOR[regime],
                                    line=dict(width=1, color="#ffffff")),
                        hovertemplate=(f"{regime} · pass %{{x}} · %{{y:.0f}} °C"
                                       "<extra></extra>"))
    fig.update_layout(legend=dict(orientation="h", y=-0.3, x=0, font=dict(size=9)))
    return fig


def _render_result(mill, stored):
    """Render one stored analysis: regime table, facts, contour, penetration, timeline, CSV."""
    rows = stored["passes"]
    s = stored["summary"]
    chem = stored["params"]["chem"]

    _section("regime per pass")
    st.markdown(_regime_table_html(rows), unsafe_allow_html=True)
    st.markdown(
        '<div class="note">DRX (metadynamic recrystallization folded in) means the pass itself '
        'recrystallized (ε ≥ ε<sub>c</sub> and X<sub>drx</sub> ≥ 5%). Otherwise the interpass '
        'decides: SRX ≥ 95% softening, PRX in between, NRX below 5% — the dangerous passes that '
        'carry pancaked austenite into the next draft. "Nb(C,N) pins" marks passes rolled below '
        'the steel\'s Nb(C,N) solution temperature'
        + (f" ({s['t_sol_c']:.0f} °C)" if s["t_sol_c"] is not None else "")
        + ', where precipitation adds a further ×3 to t₅₀.</div>', unsafe_allow_html=True)

    verdict_pill = ('<span class="pill ok">all passes penetrate</span>'
                    if s["first_unpenetrated"] is None
                    else '<span class="pill bad">partial penetration</span>')
    d_alpha = s.get("d_alpha_um", stored.get("d_alpha_um"))
    ys_micro = s.get("ys_micro_mpa", stored.get("ys_micro_mpa"))
    if d_alpha is None or ys_micro is None:
        final_d_gamma = rows[-1]["d0_out"] if rows else stored["params"].get("d0_um", 100.0)
        ret_eps = rows[-1].get("retained_strain", 0.0) if rows else 0.0
        micro = pass_schedule.estimate_ferrite_microstructure(final_d_gamma, ret_eps)
        d_alpha = micro["d_alpha_um"]
        ys_micro = micro["ys_micro_mpa"]
    d_gamma_final = s.get(
        "final_d_gamma_um",
        rows[-1]["d0_out"] if rows else stored["params"].get("d0_um", 100.0),
    )
    st.markdown('<div class="facts">'
                f'<div><span>total reduction</span><b>{s["total_reduction_pct"]:.1f}</b>'
                f'<em>%</em></div>'
                f'<div><span>final gauge</span><b>{s["final_gauge"]:.1f}</b><em>mm</em></div>'
                f'<div><span>fully penetrated (P ≥ 0.99)</span>'
                f'<b>{s["n_full_pen"]}</b><em>of {s["n_passes"]} passes</em></div>'
                f'<div><span>NRX passes (unrecrystallized)</span><b>{s["n_nrx"]}</b>'
                f'<em>dangerous</em></div>'
                f'<div><span>ferrite grain d<sub>α</sub></span><b>{d_alpha:.1f}</b>'
                f'<em>µm (D<sub>γ</sub> {d_gamma_final:.0f} µm)</em></div>'
                f'<div><span>Hall-Petch YS<sub>micro</sub></span><b>{ys_micro:.0f}</b>'
                f'<em>MPa (screening)</em></div>'
                f'<div><span>verdict</span>{verdict_pill}</div>'
                '</div>', unsafe_allow_html=True)
    if s["first_unpenetrated"] is not None:
        st.markdown(
            f'<div class="note"><b>strain does not penetrate below pass '
            f'{s["first_unpenetrated"]}</b> — from that pass on the contact length is under '
            'half the mean thickness, so the centre deforms less than the surface and the '
            'through-thickness structure diverges. Smaller drafts per pass, a bigger roll '
            'radius or a thinner bar fixes it.</div>', unsafe_allow_html=True)
    if s["n_nrx"] == s["n_passes"] and s["n_passes"] > 0:
        st.markdown(
            '<div class="note"><b>every pass came out NRX.</b> With light drafts the '
            'ε⁻⁴ law stretches t₅₀ far past the interpass time — that is the model, not a '
            'display fault. Heavier early drafts (roughing wants 0.15-0.35 strain per pass), '
            'longer interpass times, a higher entry temperature or a leaner chemistry move '
            'passes toward PRX and SRX; a Nb-bearing grade rolled below its Nb(C,N) '
            'solution temperature will hold NRX by design — that is what pancaking is.'
            '</div>', unsafe_allow_html=True)
    elif s["n_nrx"] > 0:
        st.markdown(
            f'<div class="note"><b>{s["n_nrx"]} of {s["n_passes"]} passes stay '
            'unrecrystallized.</b> Passes below the Nb(C,N) solution temperature carry '
            'pancaked austenite into the next draft — the intended TMCP state for ferrite '
            'grain refinement, provided the earlier passes fully recrystallized.</div>',
            unsafe_allow_html=True)

    _section("through-thickness strain")
    st.plotly_chart(_strain_contour_fig(rows), use_container_width=True,
                    config={"displayModeBar": False})
    st.markdown('<div class="note">Parabolic strain profile per pass: surface strain ε at the '
                'two surfaces, the penetration-reduced centre strain in the middle. The pale '
                'vertical band is the unpenetrated zone — strain that never reached the '
                'centre.</div>', unsafe_allow_html=True)

    _section("penetration & timeline")
    left, right = st.columns(2)
    with left:
        st.plotly_chart(_penetration_fig(rows), use_container_width=True,
                        config={"displayModeBar": False})
    with right:
        st.plotly_chart(_timeline_fig(rows), use_container_width=True,
                        config={"displayModeBar": False})
    st.markdown('<div class="note">Left: penetration per pass against the 0.5 rule-of-thumb '
                'threshold (full penetration at l<sub>c</sub>/h<sub>m</sub> ≥ 0.5, TMCP '
                'practice). Right: each pass plotted at its deformation temperature, coloured '
                'by regime — a run of NRX at falling temperature is the classic sign the last '
                'passes are rolling unrecrystallized austenite.</div>', unsafe_allow_html=True)

    _section("per-pass data")
    frame = _passes_frame(rows)
    st.download_button("Download per-pass table (CSV)",
                       data=frame.to_csv(index=False).encode("utf-8"),
                       file_name=f"pass_schedule_{mill}.csv", mime="text/csv",
                       key=f"ps_csv_{mill}")
    params = stored["params"]
    st.caption("Chemistry of this analysis (sidebar schedule): "
               f"Nb {chem['Nb']:.3f} · Ti {chem['Ti']:.3f} · N {chem['N']:.4f} · "
               f"C {chem['C']:.3f} wt% · cooling {params.get('cooling_rate_k_s', 5.0):.1f} K/s · "
               f"σ_ss {params.get('sigma_ss_mpa', 80.0):.0f} MPa.")


# ----------------------------------------------------------------------------- view
def view_pass_schedule(mill, raw):
    """The Pass schedule tab: draft a sequence, press Analyze schedule, read the regimes.

    Every input lives inside one st.form, so touching a widget never recomputes anything;
    the submitted analysis is kept in st.session_state[f"ps_result_{mill}"] and replayed on
    later reruns, exactly like the Inverse Optimizer's result. The math itself is closed-form
    numpy (see the module docstring) — local by design, no Modal dispatch.
    """
    raw = dict(raw)
    chem = pass_schedule.chem_from_raw(raw)

    # Defaults from the sidebar schedule: transfer-bar thickness and the product gauge the
    # custom drafting mode drafts down to (assumption: the sidebar's product gauge —
    # Plate_T_mm / Coil_T_mm — is the target the last pass absorbs the remainder to).
    gauge_default = float(raw.get("Plate_T_mm", raw.get("Coil_T_mm", 10.0)))
    if mill == "Plate":
        if raw.get("TB_Thickness_mm") is not None:
            tb_default = float(raw["TB_Thickness_mm"])
        elif raw.get("TB_Ratio") is not None:
            tb_default = float(raw["TB_Ratio"]) * float(raw.get("Plate_T_mm", gauge_default))
        else:
            tb_default = 41.0
        t1_default = float(raw.get("FM_Temp_Before_Rolling",
                                   raw.get("Temp_Transfer_Bar_C", 985.0)))
    else:
        if raw.get("TB_Thick_mm") is not None:
            tb_default = float(raw["TB_Thick_mm"])
        elif raw.get("TB_Thickness_mm") is not None:
            tb_default = float(raw["TB_Thickness_mm"])
        elif raw.get("TB_Ratio") is not None:
            tb_default = float(raw["TB_Ratio"]) * float(raw.get("Coil_T_mm", gauge_default))
        else:
            tb_default = 24.8
        t1_default = float(raw.get("Temp_Transfer_Bar_C",
                                   raw.get("FM_Temp_Before_Rolling", 937.0)))
    tb_default = min(max(tb_default, 15.0), 120.0)

    state_key = f"ps_result_{mill}"
    n_pending = int(st.session_state.get(f"ps_n_{mill}", 7))
    # A shrunk pass count would leave out-of-range draft widgets behind.
    for i in range(n_pending - 1, 14):
        st.session_state.pop(f"ps_draft_{i}_{mill}", None)

    _section("pass schedule recrystallization")
    st.markdown(
        '<div class="note">Sellars-type screening of your drafting sequence: which passes '
        'dynamically recrystallize, which interpasses fully recover (SRX), only partly '
        '(PRX) or not at all (NRX), and whether each draft penetrates the full thickness. '
        'Chemistry comes from the sidebar; everything computes only when you press '
        '<b>Analyze schedule</b>, then replays from session state.</div>',
        unsafe_allow_html=True)

    with st.form(key=f"ps_form_{mill}"):
        c1, c2, c3 = st.columns(3)
        tb = c1.number_input("Transfer bar thickness (mm)", 15.0, 120.0,
                             value=tb_default, step=0.5, key=f"ps_tb_{mill}")
        n_passes = c2.number_input("Number of passes", 2, 15, 7, 1, key=f"ps_n_{mill}")
        gauge = c3.number_input("Product gauge (mm)", 1.5, 120.0, value=gauge_default,
                                step=0.5, key=f"ps_gauge_{mill}",
                                help="The finish gauge the sequence drafts down to; the "
                                     "custom mode's last pass absorbs whatever remains.")
        mode = st.radio("Reduction per pass", ["Equal drafting (mm)", "Custom per-pass (mm)"],
                        horizontal=True, key=f"ps_mode_{mill}")
        if mode == "Equal drafting (mm)":
            equal_draft = st.number_input(
                "Draft per pass (mm)", 0.0, 120.0,
                value=max((tb_default - gauge_default) / 7.0, 0.1), step=0.1,
                key=f"ps_equal_{mill}",
                help="Applied identically to every pass; the final gauge is whatever "
                     "remains, and must stay at or above 4 mm.")
        else:
            st.caption(f"{int(n_passes) - 1} drafts to enter — the last pass absorbs the "
                       f"remainder down to the {gauge_default:.1f} mm product gauge.")
            custom = []
            cols = st.columns(4)
            for i in range(int(n_passes) - 1):
                share = max((tb_default - gauge_default) / int(n_passes), 0.1)
                custom.append(cols[i % 4].number_input(
                    f"Pass {i + 1} draft (mm)", 0.0, 120.0, value=share, step=0.1,
                    key=f"ps_draft_{i}_{mill}"))
        c4, c5, c6 = st.columns(3)
        t1 = c4.number_input("Entry temperature T1 (°C)", 700.0, 1250.0,
                             value=t1_default, step=1.0, key=f"ps_t1_{mill}")
        dt = c5.number_input("Interpass temperature drop ΔT (°C/pass)", 0.0, 100.0,
                             value=20.0, step=1.0, key=f"ps_dt_{mill}")
        t_int = c6.number_input("Interpass time (s)", 1.0, 300.0, value=15.0, step=0.5,
                                key=f"ps_tint_{mill}")
        c7, c8, c9 = st.columns(3)
        dur = c7.number_input("Pass duration (s)", 0.1, 5.0, value=0.5, step=0.1,
                              key=f"ps_dur_{mill}",
                              help="Sets the mean strain rate: epsdot = ε / duration.")
        roll_r = c8.number_input("Roll radius (mm)", 200.0, 600.0, value=460.0, step=5.0,
                                 key=f"ps_roll_{mill}")
        d0 = c9.number_input("Initial austenite grain size D0 (µm)", 20.0, 300.0,
                             value=100.0, step=5.0, key=f"ps_d0_{mill}")
        st.caption(f"Sidebar chemistry (wt%): Nb {chem['Nb']:.3f} · Ti {chem['Ti']:.3f} · "
                   f"N {chem['N']:.4f} · C {chem['C']:.3f} · "
                   f"TB_Ratio {tb / max(gauge, 1e-6):.2f}× ({tb:.1f} mm / {gauge:.1f} mm).")
        submitted = st.form_submit_button("Analyze schedule", type="primary",
                                          help="Runs the recrystallization & penetration "
                                               "analysis for this sequence.")

    if submitted:
        drafts, err = pass_schedule.draft_sequence(tb, n_passes, mode, equal_draft if mode ==
                                     "Equal drafting (mm)" else 0.0,
                                     custom if mode != "Equal drafting (mm)" else [],
                                     gauge)
        if err:
            st.error(err)
        else:
            cooling_rate_k_s, sigma_ss_mpa = pass_schedule._schedule_micro_params(mill, raw)
            st.session_state[state_key] = pass_schedule.compute_schedule(
                tb, drafts, t1, dt, t_int, dur, roll_r, d0, chem,
                cooling_rate_k_s=cooling_rate_k_s, sigma_ss_mpa=sigma_ss_mpa)

    stored = st.session_state.get(state_key)
    if not stored:
        st.caption("Enter the drafting sequence above and press **Analyze schedule** to "
                   "classify its recrystallization regimes and penetration.")
        return
    if not submitted:
        st.caption("Replayed from your last analysis; change the sequence and press "
                   "Analyze schedule to recompute.")
    _render_result(mill, stored)
