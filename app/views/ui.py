"""Page furniture shared by the views: build stamp, section rules, page header and the stale
widget-key guard (docs/HANDOFF.md trap 8)."""

import streamlit as st


BUILD = "2026-11-20 · Ranged feasibility · surface ± deviations · TB_Ratio · pure-physics route"


def section(label):
    st.markdown(f'<div class="section"><span>{label}</span><i></i></div>', unsafe_allow_html=True)


def hair():
    st.markdown('<hr class="hair">', unsafe_allow_html=True)


def prune_stale_widget_key(key, options):
    """A selectbox whose options shrink would otherwise raise on its persisted value."""
    if key in st.session_state and st.session_state[key] not in options:
        del st.session_state[key]


def header(mill, n_targets):
    route = ("the roughing and finishing mills with laminar accelerated cooling, plus the optional "
             "furnace-normalising route" if mill == "Plate"
             else "the reversing Steckel mill, the runout table and the downcoiler")
    lede = (
        f"The engine takes a rolling schedule and a heat chemistry off {route} and returns the "
        f"{n_targets} mechanical properties that schedule should certify. The features are the mill's "
        f"own physics: true strain accumulated through the passes, the recrystallisation stop, the "
        f"finishing margin above Ar3, and the cooling rate the steel actually sees. Plate and Steckel "
        f"coil each run a separate feature module, so plate numbers never borrow from coil data."
        "<br><br>"
        "Every property is fitted three ways. Ordinary least squares and a metallurgical non-linear "
        "fit give the whitebox reading, gradient-boosted trees give the accuracy. All of it is scored "
        "on melts held out as whole heats, so sister plates from one heat never straddle the split, and "
        "the interval beside each number comes from split-conformal calibration rather than a bare RMSE. "
        "The diagnostics tab shows where the residuals actually sit."
        "<br><br>"
        "The same page turns those predictions into Cp and Cpk against limits you set, draws a 1D slice, "
        "a 2D contour or a 3D surface across any two inputs, and gives the inverse optimizer the window "
        "it needs to propose setpoints."
    )
    st.markdown(f"""
<div class="kicker">Plate Mill & Steckel Mill Prediction Platform</div>
<div class="title">Specification Limit & Mechanical Models</div>
<div class="lede">{lede}</div>
""", unsafe_allow_html=True)
    hair()
