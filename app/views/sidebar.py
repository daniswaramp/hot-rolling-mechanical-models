"""Sidebar schedule inputs (one number input per row of the mill's specification table) and the
chemistry template picker. The schedule is published in ``st.session_state``."""

import streamlit as st

from core import engines
from core import grade_templates as gt
from core import physics
from core import scoring
from core import training_stats as ts
from core.mill_config import SPECS, spec_float
from views.theme import MUTED
from views.ui import BUILD, prune_stale_widget_key


def chemistry_template(mill):
    """Seed the chemistry inputs from an internal grade's band midpoint."""
    choices = gt.names()
    if not choices:
        return
    choice = st.sidebar.selectbox(
        "Chemistry template", [gt.MANUAL] + choices, key=f"{mill}_grade_template",
        help="Midpoint of an internal grade's permitted MIN/MAX band from the grade database. "
             "Choosing one fills the chemistry inputs; the rolling schedule is left untouched.")
    marker = f"{mill}_grade_template_applied"
    previous = st.session_state.get(marker)
    if choice == gt.MANUAL:
        st.session_state[marker] = choice
        return

    record = gt.get(choice)
    if not record:
        return
    median = record.get("median", {})
    caption = " · ".join(f"{el} {median[el]:.3f}" for el in ("C", "Mn", "Si", "Nb")
                         if el in median)
    if record.get("ce_median") is not None:
        caption += f" · CE {record['ce_median']:.3f}"
    st.sidebar.caption(caption)
    st.sidebar.caption("band midpoint, not a mill aim: edit any element below before calculating")

    ranges = {row[1]: (spec_float(row, 4), spec_float(row, 5)) for row in SPECS[mill]}
    applied, held = {}, []
    for key, value in gt.chemistry(choice).items():
        if key not in ranges:
            continue
        lo, hi = ranges[key]
        bounded = float(min(max(value, lo), hi))
        if bounded != value:
            held.append(f"{key.replace('Chem_', '')} {value:g} → {bounded:g}")
        applied[key] = bounded
    if held:
        st.sidebar.caption("Outside the app's input range, held at the limit: " + " · ".join(held))

    if choice == previous:
        return
    for key, value in applied.items():
        st.session_state[f"{mill}_{key}"] = value
    st.session_state[marker] = choice


def laminar_speed_input(plate_t):
    """Plate-only laminar line speed. It feeds the post-laminar temperature formula and nothing
    else (it is not a model feature). Auto follows the gauge's standard speed; the schedule carries
    the key only while the operator has overridden it."""
    lo, hi = physics.LAMINAR_SPEED_RANGE
    standard = float(physics.standard_laminar_speed(plate_t))
    auto = st.checkbox(
        "Laminar speed: standard for the gauge", key="Plate_laminar_speed_auto", value=True,
        help="Standard speed by thickness: 120 up to 19 mm, 90 up to 30 mm, 60 above. "
             "Untick to set it by hand; tick again to follow the gauge. It only feeds the "
             "post-laminar temperature estimate, not the strength models.")
    widget_key = "Plate_" + physics.LAMINAR_SPEED_KEY
    if auto or st.session_state.get(widget_key) is None:
        st.session_state[widget_key] = standard
    value = st.number_input("Laminar speed", min_value=float(lo), max_value=float(hi),
                            step=5.0, format="%.0f", key=widget_key, disabled=auto)
    return {} if auto else {physics.LAMINAR_SPEED_KEY: float(value)}


def schedule_inputs(mill):
    st.sidebar.markdown(f"### {mill} schedule")
    st.sidebar.caption("Every value here feeds the mill's own feature module. Edits apply as you "
                       "make them; there is no separate calculate step.")
    chemistry_template(mill)
    values = {}
    groups = []
    for row in SPECS[mill]:
        if row[0] not in groups:
            groups.append(row[0])
    for group in groups:
        with st.expander(group, expanded=group in ("Finishing mill", "Steckel mill")):
            for g, key, label, unit, lo, hi, default, step in SPECS[mill]:
                if g != group:
                    continue
                fmt = "%.4f" if step < 0.001 else ("%.3f" if step < 0.01 else
                                                   ("%.2f" if step < 1 else "%.0f"))
                shown_unit = "°C" if unit == "C" else unit
                widget_key = f"{mill}_{key}"
                seeded = st.session_state.get(widget_key)
                try:
                    value = float(default if seeded is None else seeded)
                except (TypeError, ValueError):
                    value = float(default)
                value = min(max(value, float(lo)), float(hi))
                auto_post = False
                if mill == "Plate" and key == "ACC_Temp_Post_Laminar":
                    auto_post = st.checkbox(
                        "Auto post-laminar temperature",
                        key=f"{mill}_post_laminar_auto", value=True,
                        help="Estimated from thickness, finish temperature, headers, speed and "
                             "width. Typically within \u00b127 \u00b0C. Untick to type your own.")
                    if auto_post:
                        derived = float(round(float(physics.post_laminar_temp(
                            values["FM_Finish_Temp"], values["ACC_Laminar_Header"],
                            values["Plate_T_mm"], width=values.get("Plate_W_mm"),
                            speed=values.get(physics.LAMINAR_SPEED_KEY)))))  # whole degrees
                        value = min(max(derived, float(lo)), float(hi))
                        st.session_state[widget_key] = value
                values[key] = st.number_input(f"{label} [{shown_unit}]", min_value=float(lo),
                                              max_value=float(hi), step=float(step), format=fmt,
                                              key=widget_key, value=value,
                                              disabled=auto_post)
                if mill == "Plate" and key == "ACC_Laminar_Header":
                    values.update(laminar_speed_input(values["Plate_T_mm"]))
                if key == "TB_Ratio":
                    gauge_key = "Plate_T_mm" if mill == "Plate" else "Coil_T_mm"
                    gauge = float(values.get(gauge_key, 16.0 if mill == "Plate" else 6.0))
                    tb_mm = float(values["TB_Ratio"]) * gauge
                    st.caption(f"= {tb_mm:.1f} mm transfer bar (at {gauge:.1f} mm gauge)")
                    if mill == "Plate":
                        values["TB_Thickness_mm"] = round(tb_mm, 2)
                    else:
                        values["TB_Thick_mm"] = round(tb_mm, 2)
    if mill == "Plate":
        tnr = scoring._boratto_tnr(values)
        route = scoring.infer_rolling_route(values)
        values["Rolling_Type"] = route
        headers_val = float(values.get("ACC_Laminar_Header", 0.0))
        frt_val = float(values.get("FM_Finish_Temp", 832.0))
        route_reason = {
            "TMCP": f"FRT {frt_val:.0f} °C ≤ max(Tnr {tnr:.0f} °C, 850 °C) & {headers_val:.0f} ACC headers",
            "CR": f"ACC 0 headers & controlled/sub-Tnr rolling (FRT {frt_val:.0f} °C, Tnr {tnr:.0f} °C)",
            "AR": f"Hot finish above Tnr (FRT {frt_val:.0f} °C vs Tnr {tnr:.0f} °C)",
        }[route]
        st.markdown(
            f'<div class="note">Physics-derived rolling route: <b>{route}</b> '
            f'<span style="color:{MUTED};">({route_reason})</span></div>',
            unsafe_allow_html=True,
        )
        delivery_choice = st.radio(
            "Delivery condition",
            ["As-Rolled / TMCP (BN)", "Normalised (AN)"],
            key=f"{mill}_delivery_cond",
            help="Controls BN vs AN compliance checks and surface iso-lines only; "
                 "the rolling route above stays derived from FRT vs Tnr and ACC headers.",
        )
        values["Delivery_Condition"] = "N" if delivery_choice == "Normalised (AN)" else "AR"
    st.session_state["schedule"] = dict(values)
    st.session_state["schedule_mill"] = mill

    with st.sidebar.expander("Training statistics", expanded=False):
        st.caption("How one input actually ran in the cleaned training table, narrowed to heats "
                   "near the gauge and width above.")
        picks = [row for row in SPECS[mill] if row[0] != "Geometry"]
        unit_of = lambda row: "°C" if row[3] == "C" else row[3]
        # a spec-table edit can shrink this list while the widget key persists an old index
        prune_stale_widget_key(f"stat_var_{mill}", list(range(len(picks))))
        choice = st.selectbox("Input", range(len(picks)),
                              format_func=lambda i: f"{picks[i][2]}  [{unit_of(picks[i])}]",
                              key=f"stat_var_{mill}")
        group, key, label, unit, _lo, _hi, _default, step = picks[choice]
        geometry = tuple((g, float(values.get(g, 0.0))) for g in ts.GEOMETRY[mill])
        stats = ts.cached_stats(mill, key, geometry, float(step), (float(_lo), float(_hi)))
        if stats is None:
            have_table = not ts.load_table(mill).empty
            have_bundle = bool(ts.load_bundle())
            st.warning("No training rows for this input in this build.")
            st.caption(f"cleaned CSV: {'found' if have_table else 'not shipped'} · "
                       f"bundled summary: {'found' if have_bundle else 'not shipped'}")
            if not have_table and not have_bundle:
                st.caption("Running an older build. models/training_stats.json is part of the current "
                           "commit, so reboot the app to pick it up.")
        else:
            st.dataframe(ts.summary_frame(stats), hide_index=True, use_container_width=True)
            note = f"{stats['rows']:,} training rows · {stats['band']}"
            if stats.get("dropped"):
                note += f" · {stats['dropped']} out-of-range values dropped"
            st.caption(note)
            st.caption("source: " + ("bundled summary" if stats.get("source") == "bundle"
                                     else "cleaned training table"))

    return st.session_state["schedule"]


def render_sidebar():
    """Draw the whole sidebar and return ``(mill, raw, engine)``: the route, the schedule the
    operator typed and the scoring engine they picked."""
    with st.sidebar:
        st.markdown("### Route")
        mill = st.radio("Route", ["Plate", "HRC"], horizontal=True, label_visibility="collapsed",
                        format_func=lambda m: "Heavy plate" if m == "Plate" else "Steckel coil")
        st.markdown("---")
        raw = schedule_inputs(mill)
        st.markdown("---")
        st.markdown("### Model Engine")
        engine_opts = ["Champion GBDT (Recommended)", "CatBoost", "XGBoost", "LightGBM",
                       "Ensemble (.joblib)"]
        if engines.linear_families(mill):
            engine_opts.append("OLS / Linear")
        prune_stale_widget_key(f"engine_{mill}", engine_opts)
        engine = st.selectbox(
            "Scoring engine",
            engine_opts,
            index=0,
            key=f"engine_{mill}",
            help="Champion GBDT selects, per target, the tree architecture with the best grouped-CV R². "
                 "OLS / Linear is only offered where a linear family was actually fitted."
        )
        st.markdown("---")
        st.caption("Simulator predictions run locally; recipe search, batch and capability "
                   "calculations run on Modal when configured.")
        st.caption("Data: Gunung Raja Paksi production logs. Models private; app public.")
        with st.expander("build and self-test", expanded=False):
            st.caption(f"build {BUILD}")
            for name, (good, total, err) in scoring.boot_check(mill).items():
                if total and good == total:
                    st.caption(f"{name}: {good}/{total} targets scoring")
                else:
                    st.caption(f"{name}: {good}/{total} targets scoring")
                    if err:
                        st.code(err[:300], language="text")
    return mill, raw, engine
