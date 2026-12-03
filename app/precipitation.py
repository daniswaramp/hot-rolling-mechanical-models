"""
Precipitation & Solubility tab: microalloy precipitate thermodynamics for the current schedule.

Published austenite solubility products (log10 of the wt%-product), a 1:1-molar precipitation
balance, a sequential nitride-then-carbide engineering model for the undissolved Nb/Ti/V/Al
fraction, closed-form JMAK/Avrami precipitation KINETICS (how much has actually precipitated
after a hold time, and along a full rolling path), a C-N-Me ternary stability map and Zener
pinning / pancaked-austenite screening indicators.

Caveat carried through to the UI: these are paraequilibrium screening estimates from published
wt%-product fits (literature spread of roughly +-200 K on solution temperatures), not
Thermo-Calc calls. The kinetics are an engineering calibration on the same equilibrium model,
evaluated in microseconds in-process: NO Modal dispatch and NO cloud calls, per the app rule
that only button-gated heavy calculations leave the machine.
"""

import os
import sys

import numpy as np

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from api.core.precipitation_math import (  # noqa: E402, F401
    ATOMIC_MASS,
    GAMMA_GB,
    KINETICS_CONSTANTS,
    METAL_SYSTEMS,
    RHO_MATRIX,
    RHO_PPT,
    SOLUBILITY,
    TERNARY_MAX,
    _chem,
    _dissolution_t50,
    _num,
    _precipitated,
    _primary_system,
    _route_temps,
    _stoich_ratio,
    _system_chemistry,
    _t50_from_drive,
    jmak_fraction,
    kinetics_t50,
    precipitate_mass_fractions,
    precipitated_fraction_at,
    rolling_stages,
    sequential_precipitated,
    solution_temperature,
    stage_path,
    system_undissolved,
    undissolved_fraction,
    volume_fraction,
    zener_pinning_mpa,
)

# ----------------------------------------------------------------------------- constants
INK, HAIR, GRID = "#0b0d10", "#e5e7eb", "#f1f2f4"
ACCENT = "#1746c8"   # GRP brand blue, same token as the app stylesheet


def _shade(hex_color, factor):
    """Lighter (factor > 0, toward white) or darker (factor < 0, toward black) step of a hex."""
    hex_color = hex_color.lstrip("#")
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (0, 2, 4))
    if factor >= 0:
        r, g, b = (round(c + (255 - c) * factor) for c in (r, g, b))
    else:
        r, g, b = (round(c * (1 + factor)) for c in (r, g, b))
    return "#{:02x}{:02x}{:02x}".format(r, g, b)


ACCENT_DARK = _shade(ACCENT, -0.45)
SEMANTIC_OK = "#065f46"
SEMANTIC_WARN = "#92400e"
SEMANTIC_BAD = "#991b1b"
WARN_LINE = "#b45309"
SERIES = [ACCENT, SEMANTIC_BAD, SEMANTIC_OK, WARN_LINE, ACCENT_DARK, SEMANTIC_WARN,
          _shade(ACCENT, 0.35)]
METAL_COLOR = {"Nb": SERIES[0], "Ti": SERIES[1], "V": SERIES[2], "Al": SERIES[3]}


# ----------------------------------------------------------------------------- UI
def _section(label):
    import streamlit as st  # noqa: PLC0415

    st.markdown(f'<div class="section"><span>{label}</span><i></i></div>', unsafe_allow_html=True)


def _base_fig(title, x_title, y_title, height=420):
    import plotly.graph_objects as go  # noqa: PLC0415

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


# ----------------------------------------------------------------------------- charts
def _solubility_fig(chem, frt):
    """Chart 1: log K vs reciprocal temperature, chemistry levels and the FRT marker."""
    T = np.linspace(1100.0, 1550.0, 220)
    x = 1000.0 / T
    fig = _base_fig("Solubility products: log₁₀[M][X] vs 1000/T",
                    "1000/T (1/K)", "log₁₀ ([Me]·[X], wt%²)")
    for i, (label, sysd) in enumerate(SOLUBILITY.items()):
        fig.add_scatter(x=x, y=sysd["A"] - sysd["B"] / T, mode="lines", name=label,
                        line=dict(color=SERIES[i], width=2.0))
    x_frt = 1000.0 / (frt + 273.15)
    fig.add_vline(x=x_frt, line=dict(color=INK, width=1.3, dash="dot"))
    fig.add_annotation(x=x_frt, y=1.0, yref="paper", showarrow=False,
                       text=f"FRT {frt:.0f} °C", font=dict(size=10, color=INK),
                       xanchor="right", yanchor="top")
    for i, (label, sysd) in enumerate(SOLUBILITY.items()):
        m_el, x_el = sysd["metal"][5:], sysd["inter"][5:]
        M0, X0 = chem[m_el], chem[x_el]
        if M0 > 0.0 and X0 > 0.0:
            y0 = float(np.log10(M0 * X0))
            fig.add_scatter(x=[x[0], x[-1]], y=[y0, y0], mode="lines",
                            name=f"{label} level log₁₀({m_el}·{x_el})",
                            line=dict(color=SERIES[i], width=1.2, dash="dash"))
    fig.update_xaxes(range=[min(float(x.min()), x_frt) - 0.02,
                            max(float(x.max()), x_frt) + 0.02])
    fig.update_layout(legend=dict(orientation="h", y=-0.32, x=0, font=dict(size=9)))
    return fig


def _undissolved_fig(chem, temps):
    """Chart 2: sequential-model undissolved fraction per metal over the rolling range."""
    t_lo = max(400.0, min(800.0, temps["entry"], temps["frt"], temps["exit"]) - 15.0)
    Tc = np.linspace(t_lo, 1400.0, 301)
    fig = _base_fig("Undissolved Nb / Ti / V / Al vs temperature",
                    "Temperature (°C)", "Undissolved fraction")
    for metal in ("Nb", "Ti", "V", "Al"):
        frac = undissolved_fraction(metal, Tc, chem[metal], chem["C"], chem["N"])
        fig.add_scatter(x=Tc, y=frac, mode="lines", name=metal,
                        line=dict(color=METAL_COLOR[metal], width=2.0))
        f_frt = undissolved_fraction(metal, temps["frt"], chem[metal], chem["C"], chem["N"])
        fig.add_scatter(x=[temps["frt"]], y=[f_frt], mode="markers", showlegend=False,
                        marker=dict(color=METAL_COLOR[metal], size=8, line=dict(width=1, color="#ffffff")))
    for t_val, lbl, dash in ((temps["entry"], "entry", "dot"),
                             (temps["frt"], "FRT", "dash"),
                             (temps["exit"], temps["exit_label"], "dot")):
        if Tc[0] <= t_val <= Tc[-1]:
            fig.add_vline(x=t_val, line=dict(color="#9ca3af", width=1.1, dash=dash),
                          annotation_text=lbl, annotation_position="top",
                          annotation_font_size=9)
    fig.update_yaxes(range=[0.0, 1.02])
    return fig


def _ternary_fig(metal, T_C, chem):
    """Chart 4: C-N-Me ternary stability map, colour = undissolved Me fraction."""
    import plotly.graph_objects as go  # noqa: PLC0415

    m_max = TERNARY_MAX[metal]
    a = np.linspace(0.0, 1.0, 41)
    A, B = np.meshgrid(a, a)
    keep = A + B <= 1.0 + 1e-9
    a_n, b_n = A[keep], B[keep]
    c_n = 1.0 - a_n - b_n
    me_wt = a_n * m_max
    c_wt = b_n * TERNARY_MAX["C"]
    n_wt = c_n * TERNARY_MAX["N"]
    frac = undissolved_fraction(metal, float(T_C), me_wt, c_wt, n_wt)

    fig = go.Figure(go.Scatterternary(
        a=a_n, b=b_n, c=c_n, mode="markers",
        customdata=np.stack([me_wt, c_wt, n_wt, frac], axis=-1),
        marker=dict(color=frac, colorscale="Viridis", cmin=0.0, cmax=1.0, size=5,
                    line=dict(width=0),
                    colorbar=dict(title=dict(text="undissolved", font=dict(size=10)),
                                  tickformat=".0%", tickfont=dict(size=9))),
        hovertemplate=("Me %{customdata[0]:.4f} wt% · C %{customdata[1]:.4f} wt% · "
                       "N %{customdata[2]:.4f} wt%<br>undissolved %{customdata[3]:.1%}"
                       "<extra></extra>"),
    ))
    fig.update_layout(
        title=dict(text=f"{metal}–C–N stability map at {T_C:.0f} °C "
                        "(colour: undissolved metal fraction)",
                   font=dict(size=12.5), x=0, xanchor="left"),
        paper_bgcolor="#ffffff",
        margin=dict(l=60, r=20, t=48, b=52),
        font=dict(family="Inter, -apple-system, 'Segoe UI', sans-serif", size=11, color=INK),
        height=520,
    )
    def _axis(title, w_max, color):
        vals = [0.0, 0.25, 0.5, 0.75, 1.0]
        return dict(title=title, min=0.0, color=color, showgrid=True, gridcolor=GRID,
                    tickvals=vals, ticktext=[f"{v * w_max:.3f}" for v in vals])
    fig.update_ternaries(
        bgcolor="#ffffff",
        aaxis=_axis(f"{metal} (wt%)", m_max, SERIES[0]),
        baxis=_axis("C (wt%)", TERNARY_MAX["C"], "#6b7280"),
        caxis=_axis("N (wt%)", TERNARY_MAX["N"], "#6b7280"),
    )
    return fig


def _zener_fig(f_v, drive_mpa):
    """Chart 5b: Zener pinning pressure vs mean precipitate radius, threshold line."""
    r = np.linspace(5.0, 100.0, 200)
    pz = 3.0 * f_v * GAMMA_GB / (2.0 * r * 1e-9) / 1.0e6
    fig = _base_fig("Zener pinning pressure vs precipitate radius",
                    "Mean precipitate radius (nm)", "P_z (MPa)", height=360)
    fig.add_scatter(x=r, y=pz, mode="lines", name="P_z",
                    line=dict(color=SERIES[0], width=2.0))
    fig.add_hline(y=float(drive_mpa), line=dict(color=SERIES[1], width=1.3, dash="dash"),
                  annotation_text=f"driving pressure {drive_mpa:.1f} MPa",
                  annotation_position="top right", annotation_font_size=9)
    fig.update_yaxes(type="log")
    return fig


def _path_fig(stages, paths):
    """Rolling-path chart: kinetic precipitated fraction per metal, stage by stage.

    stages = [(label, T_C, time_s), ...]; paths = {metal: stage_path(...) output}.
    Solid line + markers: actual kinetic state. Dashed horizontal line: equilibrium
    fraction at the FINAL stage temperature (where each metal would end up given
    infinite hold time there).
    """
    labels = [lbl for lbl, _T, _t in stages]
    x = list(range(len(labels)))
    fig = _base_fig("Precipitated fraction along the rolling path (JMAK kinetics)",
                    "Stage", "Precipitated metal fraction", height=430)
    for i, metal in enumerate(("Nb", "Ti", "V", "Al")):
        frac = [s["fraction"] for s in paths[metal]]
        fig.add_scatter(x=x, y=frac, mode="lines+markers", name=metal,
                        line=dict(color=METAL_COLOR[metal], width=2.2),
                        marker=dict(size=7, line=dict(width=1, color="#ffffff")))
        eq_final = paths[metal][-1]["equilibrium"] if paths[metal] else 0.0
        fig.add_scatter(x=x, y=[eq_final] * len(x), mode="lines",
                        name="equilibrium at final stage T" if i == 0 else None,
                        showlegend=(i == 0),
                        line=dict(color=METAL_COLOR[metal], width=1.0, dash="dash"),
                        hoverinfo="skip")
    fig.update_xaxes(tickvals=x, ticktext=labels)
    fig.update_yaxes(range=[0.0, 1.02])
    fig.update_layout(legend=dict(orientation="h", y=-0.34, x=0, font=dict(size=9)))
    return fig


# ----------------------------------------------------------------------------- view
def view_precipitation(mill, raw):
    """Precipitation & Solubility tab: module-owned view, called from main()."""
    import streamlit as st  # noqa: PLC0415

    chem = _chem(raw)
    temps = _route_temps(mill, raw)

    _section("precipitation & solubility")
    st.markdown(
        '<div class="note">Paraequilibrium screening of Nb, Ti, V and Al precipitates at this '
        'schedule\'s temperatures: not Thermo-Calc. Chemistry comes from the sidebar; edit it '
        'there.</div>', unsafe_allow_html=True)

    # --- facts card: per-system solution temperature and status at FRT -------------------
    cells = []
    for label, sysd in SOLUBILITY.items():
        M0 = chem[sysd["metal"][5:]]
        X0 = chem[sysd["inter"][5:]]
        T_sol = solution_temperature(M0, X0, sysd["A"], sysd["B"])
        if T_sol is None:
            cells.append(
                f'<div><span>{label} · solution temp</span><b>—</b>'
                f'<em>no chemistry</em><br><span class="pill neutral">no chemistry</span></div>')
            continue
        und = float(system_undissolved(label, M0, X0, temps["frt"]))
        if und <= 1e-6:
            pill = '<span class="pill ok">fully dissolved at FRT</span>'
            sub = f"dissolved at {temps['frt']:.0f} °C"
        else:
            cls = "warn" if und < 0.5 else "bad"
            pill = f'<span class="pill {cls}">undissolved {und * 100:.1f}% at FRT</span>'
            sub = f"T_sol {T_sol - 273.15:.0f} °C"
        cells.append(
            f'<div><span>{label} · solution temp</span><b>{T_sol - 273.15:.0f} °C</b>'
            f'<em>{sub}</em><br>{pill}</div>')
    st.markdown('<div class="facts">' + "".join(cells) + '</div>', unsafe_allow_html=True)
    st.markdown('<div style="height:.8rem"></div>', unsafe_allow_html=True)

    # --- charts 1 & 2 --------------------------------------------------------------------
    col_a, col_b = st.columns(2)
    with col_a:
        st.plotly_chart(_solubility_fig(chem, temps["frt"]), use_container_width=True)
        st.markdown(
            '<div class="note">Each solid curve is log₁₀[M][X] = A − B/T for one precipitate '
            'system; the dashed horizontal line is this steel\'s own log₁₀(Me·X) level. Where the '
            'level crosses its curve the precipitate is just fully dissolved: that intersection '
            'is the solution temperature. Right of the dotted FRT marker (colder) the level sits '
            'above the curve, so the excess precipitates out.</div>', unsafe_allow_html=True)
    with col_b:
        st.plotly_chart(_undissolved_fig(chem, temps), use_container_width=True)
        st.markdown(
            '<div class="note">Sequential coupled model, one metal at a time: the far stabler '
            'nitride (especially TiN) precipitates first, then the remaining metal is offered to '
            'the carbide. That nitride-then-carbide order is the standard engineering '
            'approximation of the coupled equilibrium. Markers sit on each curve at the '
            'schedule\'s finish temperature.</div>', unsafe_allow_html=True)

    st.markdown('<div style="height:1rem"></div>', unsafe_allow_html=True)

    # --- ternary stability map ------------------------------------------------------------
    _section("c–n–me stability map")
    ctl_a, ctl_b = st.columns([1, 2])
    metal = ctl_a.selectbox("Metal", ["Nb", "Ti", "V"], key=f"ppt_metal_{mill}",
                            help="Axis maxima scale the simplex: Nb 0.09, Ti 0.06, V 0.12 wt%; "
                                 "C 0.35 wt%; N 0.02 wt%.")
    t_def = min(max(temps["frt"], 800.0), 1300.0)
    t_tern = ctl_b.slider("Map temperature (°C)", 800.0, 1300.0, float(t_def), 5.0,
                          key=f"ppt_ttemp_{mill}")
    st.plotly_chart(_ternary_fig(metal, t_tern, chem), use_container_width=True)
    st.markdown(
        '<div class="note">Every grid point is a chemistry normalised onto the ternary simplex '
        '(axes labelled in true wt%); the colour is the sequential-model undissolved metal '
        'fraction at the chosen temperature. Deep purple corners are compositions that would '
        'leave microalloy in solution; yellow interiors pin it out as carbonitride.</div>',
        unsafe_allow_html=True)

    st.markdown('<div style="height:1rem"></div>', unsafe_allow_html=True)

    # --- pancaking indicator + Zener pinning ----------------------------------------------
    _section("pancaking & zener pinning")
    f_entry = float(undissolved_fraction(metal, temps["entry"], chem[metal], chem["C"], chem["N"]))
    f_frt = float(undissolved_fraction(metal, temps["frt"], chem[metal], chem["C"], chem["N"]))
    f_exit = float(undissolved_fraction(metal, temps["exit"], chem[metal], chem["C"], chem["N"]))
    st.markdown(
        '<div class="facts">'
        f'<div><span>{metal} undissolved at entry ({temps["entry"]:.0f} °C)</span>'
        f'<b>{f_entry * 100:.1f}</b><em>%</em></div>'
        f'<div><span>{metal} undissolved at FRT ({temps["frt"]:.0f} °C)</span>'
        f'<b>{f_frt * 100:.1f}</b><em>%</em></div>'
        f'<div><span>{metal} undissolved at {temps["exit_label"]} ({temps["exit"]:.0f} °C)</span>'
        f'<b>{f_exit * 100:.1f}</b><em>%</em></div>'
        '</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="note">Pancaked-austenite indicator: undissolved {metal} surviving into the '
        f'finishing passes pins the recrystallisation front. A large entry-to-FRT fraction means '
        f'the strain-induced precipitates can hold the elongated, unrecrystallised grain shape '
        f'through to the transformation.</div>', unsafe_allow_html=True)

    st.markdown('<div style="height:.8rem"></div>', unsafe_allow_html=True)
    zc1, zc2 = st.columns(2)
    r_nm = zc1.slider("Mean precipitate radius (nm)", 5.0, 100.0, 20.0, 1.0,
                      key=f"ppt_rnm_{mill}")
    drive_mpa = zc2.slider("Recrystallization driving pressure (MPa)", 0.1, 5.0, 1.0, 0.1,
                           key=f"ppt_drv_{mill}",
                           help="At high reduction the stored-energy driving pressure is of "
                                "order 0.1–10 MPa; this slider sets the screening threshold.")

    f_mass_map = precipitate_mass_fractions(metal, temps["frt"], chem[metal],
                                            chem["C"], chem["N"])
    f_v = sum(volume_fraction(fm, RHO_PPT[label]) for label, fm in f_mass_map.items())
    p_z = zener_pinning_mpa(f_v, r_nm)
    if p_z >= drive_mpa:
        verdict, v_cls = "PINNING EFFECTIVE", "ok"
    elif p_z >= 0.5 * drive_mpa:
        verdict, v_cls = "MARGINAL", "warn"
    else:
        verdict, v_cls = "PINNING WEAK", "bad"

    st.markdown(
        '<div class="facts">'
        f'<div><span>precipitate mass fraction at FRT</span><b>{sum(f_mass_map.values()):.2e}</b>'
        f'<em>wt fraction</em></div>'
        f'<div><span>volume fraction f_v</span><b>{f_v:.2e}</b><em>ρ<sub>matrix</sub> 7.87</em></div>'
        f'<div><span>Zener pinning pressure</span><b>{p_z:.3f}</b><em> MPa · 3·f_v·γ / 2r</em></div>'
        f'<div><span>driving pressure</span><b>{drive_mpa:.1f}</b><em> MPa · screening threshold</em></div>'
        f'<div><span>verdict</span><span class="pill {v_cls}">{verdict}</span></div>'
        '</div>', unsafe_allow_html=True)
    st.plotly_chart(_zener_fig(f_v, drive_mpa), use_container_width=True)
    st.markdown(
        '<div class="note">Pinning pressure scales with volume fraction and inversely with '
        'radius, so finer, more abundant precipitates pin harder. The driving-pressure threshold '
        'is a screening criterion, not a calculation: the stored-energy driving pressure at high '
        'reduction is order-of-magnitude O(0.1–10) MPa.</div>', unsafe_allow_html=True)

    # --- precipitation kinetics (closed-form JMAK) -----------------------------------------
    _section("precipitation kinetics")
    st.markdown(
        '<div class="note">Equilibrium above says <i>how much</i> can precipitate; kinetics say '
        '<i>how fast</i>. A closed-form JMAK/Avrami law relaxes the actual state toward the '
        'sequential-model equilibrium at each temperature — pure numpy, microseconds '
        'in-process, no Modal dispatch and no cloud calls.</div>', unsafe_allow_html=True)

    hold_times = [1, 2, 5, 10, 15, 30, 45, 60, 120, 300, 600, 900, 1800, 2700, 3600]
    kc1, kc2 = st.columns(2)
    t_hold = kc1.select_slider("Hold time (s)", hold_times, value=600,
                               key=f"ppt_hold_t_{mill}")
    t_kin_def = min(max(temps["frt"], 700.0), 1200.0)
    t_hold_C = kc2.slider("Hold temperature (°C)", 700.0, 1200.0, float(t_kin_def), 5.0,
                          key=f"ppt_hold_T_{mill}",
                          help="Defaults to the schedule's finish temperature (clamped into "
                               "the 700-1200 °C band).")

    t50 = kinetics_t50(metal, t_hold_C, chem[metal], chem["C"], chem["N"])
    eq_hold = float(undissolved_fraction(metal, t_hold_C, chem[metal],
                                         chem["C"], chem["N"]))
    x_jmak = jmak_fraction(t_hold, t50) if t50 is not None else 0.0
    frac_hold = precipitated_fraction_at(metal, t_hold_C, t_hold, chem[metal],
                                         chem["C"], chem["N"])
    if chem[metal] <= 0.0 or chem["N"] <= 0.0:
        t50_txt, t50_sub = "—", "no chemistry"
    elif t50 is None:
        t50_txt, t50_sub = "—", "no supersaturation (dissolved)"
    elif t50 >= KINETICS_CONSTANTS["T50_CAP_S"]:
        t50_txt, t50_sub = "> 30 d", "capped"
    else:
        t50_txt = (f"{t50:.0f} s" if t50 < 120.0 else
                   (f"{t50 / 60.0:.1f} min" if t50 < 7200.0 else f"{t50 / 3600.0:.1f} h"))
        t50_sub = f"at {t_hold_C:.0f} °C"

    st.markdown(
        '<div class="facts">'
        f'<div><span>{metal} t_50 at hold temperature</span><b>{t50_txt}</b>'
        f'<em>{t50_sub}</em></div>'
        f'<div><span>JMAK transformed fraction X(t)</span><b>{x_jmak * 100:.1f}</b>'
        f'<em>% after {t_hold} s</em></div>'
        f'<div><span>actually precipitated</span><b>{frac_hold * 100:.1f}</b>'
        f'<em>% of {metal} · X(t) × equilibrium</em></div>'
        f'<div><span>equilibrium at {t_hold_C:.0f} °C</span><b>{eq_hold * 100:.1f}</b>'
        f'<em>% (t → ∞ limit)</em></div>'
        '</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="note">Kinetics only modulate <b>how fast</b> the equilibrium amount forms: '
        f'the precipitated fraction is the JMAK transformed fraction X(t) times the equilibrium '
        f'fraction at the hold temperature, so an infinite hold always lands on the equilibrium '
        f'value, never beyond it. Calibration: t_ref = 1 h at moderate supersaturation '
        f'(D = log₁₀S = 0.5), t_50 ∝ (D + 0.05)⁻³ (m_k = 3), JMAK exponent n = 1.5, t_50 capped '
        f'at 30 days — an engineering screening calibration, not a fitted TTT dataset.</div>',
        unsafe_allow_html=True)

    st.markdown('<div style="height:.8rem"></div>', unsafe_allow_html=True)
    st.markdown('<b>Rolling path</b>', unsafe_allow_html=True)
    stages_def = rolling_stages(mill, raw)
    with st.form(f"ppt_path_form_{mill}", clear_on_submit=False):
        pcols = st.columns(len(stages_def))
        times = []
        for pc, (lbl, t_stage, dt) in zip(pcols, stages_def):
            times.append(pc.number_input(f"{lbl} ({t_stage:.0f} °C)", min_value=0.0,
                                         max_value=float(KINETICS_CONSTANTS["T50_CAP_S"]),
                                         value=float(dt), step=5.0,
                                         key=f"ppt_pt_{mill}_{lbl}"))
        submitted = st.form_submit_button("Calculate path")
    path_key = f"ppt_path_{mill}"
    if submitted:
        stages = [(lbl, t_stage, float(tv)) for (lbl, t_stage, _dt), tv in zip(stages_def, times)]
        paths = {m: stage_path(m, [(t_stage, tv) for _lbl, t_stage, tv in stages],
                               chem[m], chem["C"], chem["N"])
                 for m in ("Nb", "Ti", "V", "Al")}
        st.session_state[path_key] = {"stages": stages, "paths": paths}
    stored = st.session_state.get(path_key)
    if stored:
        st.plotly_chart(_path_fig(stored["stages"], stored["paths"]), use_container_width=True)
        st.markdown(
            '<div class="note">One trace per microalloy along the schedule\'s stages (times '
            'editable above, replayed from the last "Calculate path" press). Reheating above a '
            'system\'s solution temperature dissolves the precipitate back (same JMAK law '
            'driven by the reverse supersaturation — a symmetry assumption), so dips in the '
            'lines mark dissolution and rises mark re-precipitation on cooling. Dashed lines: '
            'equilibrium at the final stage temperature. Closed-form per stage, no Modal, no '
            'cloud calls.</div>', unsafe_allow_html=True)

    # --- method note -----------------------------------------------------------------------
    with st.expander("Method, sources & caveats"):
        st.markdown(
            '<div class="note"><b>Solubility products</b> (austenite, log₁₀ of the wt%-product): '
            'NbC and NbN, VC, VN: Irvine et al., 1967; TiN: Wada &amp; Pehlke, 1977; TiC: '
            'austenite fit, cf. the Wada &amp; Pehlke family; AlN: austenite fit, cf. the '
            'Davern &amp; Edmonds family. The wt%-product fits carry a literature spread of '
            'roughly ±200 K on solution temperatures.<br><br>'
            'These are <b>paraequilibrium screening estimates</b>, not Thermo-Calc calls: '
            'substitutional diffusion is assumed frozen and the microalloy partitions 1:1-molar '
            'between matrix and precipitate at each temperature. The sequential '
            'nitride-then-carbide order per metal is the standard engineering approximation of '
            'the coupled equilibrium: nitrides (especially TiN) are far stabler and precipitate '
            'first. Zener pinning uses γ = 0.5 J/m² and matrix density 7.87 g/cm³.<br><br>'
            '<b>Precipitation kinetics</b> couple a closed-form JMAK/Avrami law '
            '(X = 1 − exp(−ln2·(t/t₅₀)^1.5)) to the same equilibrium model: the characteristic '
            'time t₅₀ follows an engineering power law in the supersaturation driving force '
            'D = log₁₀(P/K(T)), calibrated as t₅₀ = 1 h at D = 0.5 with steepness m_k = 3 and '
            'floor ε = 0.05, capped at 30 days. The Arrhenius exp(Q/R·(1/T−1/T_ref)) factor of '
            'a full model was deliberately simplified away — K(T) already carries the dominant '
            'temperature dependence, and the law is a screening calibration, not a fitted TTT '
            'dataset. Dissolution on reheating uses the same t₅₀ form driven by the reverse '
            '(mirror) supersaturation of the dissolved product — a symmetry assumption. '
            'Everything is closed-form numpy evaluated in microseconds per keystroke '
            'in-process: no Modal dispatch and no cloud calls.</div>',
            unsafe_allow_html=True)
