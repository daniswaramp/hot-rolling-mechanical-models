"""Shadow tab: measured-minus-predicted calibration from uploaded outcomes and the display-only
correction preview. The calibration maths lives in ``core.shadow`` and ``core.remote_jobs``."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import remote_jobs
from core import scoring
from core import shadow
from core.mill_config import TARGET_LABEL
from views.ui import section


DEFAULT_ENGINE = remote_jobs.DEFAULT_ENGINE


SOURCE_CAPTIONS = {"modal": "calibrated on Modal", "local": "calibrated locally"}


def _source_caption(source, result):
    text = SOURCE_CAPTIONS.get(str(source or ""), "calibrated locally")
    stamp = str(result.get("timestamp") or "").replace("T", " ").replace("+00:00", " UTC")
    if stamp:
        text += f" · measured {stamp}"
    text += f" · {int(result.get('n_rows') or 0):,} rows scored"
    if result.get("engine"):
        text += f" · {result['engine']}"
    return text


def view_shadow(mill, raw, engine=DEFAULT_ENGINE):
    """The Digital shadow tab: calibrate model bias against measured results.

    Every expensive step sits behind a button ("Update shadow", "Load last calibration") and
    its outcome is kept in ``st.session_state[f"shadow_{mill}"]``, so a rerun replays the
    stored calibration and never rescoring the sheet on its own.
    """
    section("digital shadow")
    st.markdown('<div class="note">Upload schedules whose mechanical results have already been '
                'measured. The app scores them, takes measured minus predicted for every '
                'property, and reports the median bias with its p10/p90 spread, overall and per '
                'grade. This calibrates your reading of the model against the works: no model '
                'file is retrained, replaced or altered.</div>', unsafe_allow_html=True)

    state_key = f"shadow_{mill}"
    left, mid, right = st.columns([1.4, 1, 1], vertical_alignment="bottom")
    left.download_button("Download the measured-results template (CSV)",
                         data=shadow.template_bytes(mill),
                         file_name=f"shadow_template_{mill}.csv", mime="text/csv",
                         key=f"shadow_tpl_{mill}")
    uploaded = left.file_uploader("Measured results (CSV)", type=["csv"],
                                  key=f"shadow_up_{mill}",
                                  help="Heat_ID, the schedule columns in the sidebar and one "
                                       "Measured_* column per property. A Grade column "
                                       "unlocks the per-grade table.")
    update = mid.button("Update shadow", type="primary", key=f"shadow_go_{mill}",
                        help="Scores the uploaded sheet and summarises the residuals. Uses "
                             "Modal when it is configured.")
    load = right.button("Load last calibration", key=f"shadow_load_{mill}",
                        help="Reads the calibration stored on the Modal volume for this route.")

    if update:
        if uploaded is None:
            st.warning("Attach the measured-results CSV first, then press Update shadow.")
        else:
            with st.spinner("Calibrating against measured results..."):
                result, source = remote_jobs.update_shadow(mill, uploaded.getvalue(),
                                                           engine=engine)
            if not result:
                st.error(f"Calibration failed: {remote_jobs.last_error() or 'no calibration produced'}"
                         ". Check that the sheet carries the schedule columns and at least one "
                         "Measured_* column filling a property this route scores.")
            else:
                st.session_state[state_key] = {"result": result, "source": source,
                                               "engine": engine}
    elif load:
        with st.spinner("Loading the last calibration..."):
            result, source = remote_jobs.load_shadow(mill)
        if not result:
            st.warning(f"No stored calibration for {mill} yet"
                       + (f" ({remote_jobs.last_error()})" if remote_jobs.last_error() else "")
                       + ". Press Update shadow to create one.")
        else:
            st.session_state[state_key] = {"result": result, "source": source,
                                           "engine": engine}

    stored = st.session_state.get(state_key)
    if not stored:
        st.caption("Upload a sheet of measured results and press Update shadow, or load the "
                   "last calibration, to see this route's bias.")
        return
    if not update and not load:
        st.caption("Shown from your last calibration. Press Update shadow to refit it against "
                   "a new sheet.")
    _render_calibration(mill, raw, stored, engine)


def _render_calibration(mill, raw, stored, engine):
    """Render one stored calibration: source, per-target bias, per-grade bias, optional preview."""
    result = stored.get("result") or {}
    calibration = result.get("calibration") or {}
    by_grade = result.get("by_grade") or {}
    if not calibration:
        st.error("This calibration carries no property, so there is nothing to show. The "
                 "uploaded sheet's Measured_* columns must name properties this route scores: "
                 + ", ".join(TARGET_LABEL[mill]) + ".")
        return

    st.caption(_source_caption(stored.get("source"), result))

    section("bias per property")
    table = shadow._calibration_table(mill, calibration)
    st.dataframe(table.drop(columns=["Key"]), hide_index=True, use_container_width=True)
    worst = table.iloc[0]
    st.caption(f"Bias is measured minus predicted, so a positive figure means the model reads "
               f"low and the measured population sits above it. Largest offset: {worst['Property']}"
               f" {worst['Bias (median residual)']:+.2f} {worst['Unit']} (p10 {worst['p10']:+.2f}, "
               f"p90 {worst['p90']:+.2f}, n={int(worst['n'])}).")

    fig = go.Figure(go.Bar(
        x=[f"{row['Property']}" for _, row in table.iterrows()],
        y=table["Bias (median residual)"],
        error_y=dict(type="data", symmetric=False,
                     array=(table["p90"] - table["Bias (median residual)"]).clip(lower=0),
                     arrayminus=(table["Bias (median residual)"] - table["p10"]).clip(lower=0),
                     color="#6b7280", thickness=1, width=4),
        marker_color="#1746c8",
        hovertemplate="%{x}<br>median residual %{y:+.2f}<extra></extra>",
    ))
    fig.add_hline(y=0, line_color="#0b0d10", line_width=1)
    fig.update_layout(height=260, margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="white",
                      paper_bgcolor="white", showlegend=False,
                      yaxis=dict(title="measured - predicted", showline=False,
                                 gridcolor="#f1f2f4", zeroline=False),
                      xaxis=dict(showline=True, linecolor="#e5e7eb", tickfont=dict(size=10)))
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    st.caption("Bars are the median residual; whiskers span p10 to p90, so the bar is the "
               "offset and the whisker is how consistently that offset holds.")

    if by_grade:
        section("bias per grade")
        st.dataframe(shadow._grade_table(mill, by_grade), hide_index=True, use_container_width=True)
        st.caption("One row per grade and property. Compare a grade's median against the global "
                   "figure above: a grade that sits well off it is where a separate grade "
                   "correction would earn its keep.")
    else:
        st.caption("No Grade column in the uploaded sheet, so only the global calibration is "
                   "available. Add a Grade column to the template for the per-grade table.")

    section("preview the correction")
    preview = st.checkbox("Preview corrected predictions for this session", value=False,
                          key=f"shadow_preview_{mill}",
                          help="Display-only: adds the stored median residual to the current "
                               "sidebar schedule. No model and no other tab changes.")
    if not preview:
        st.caption("Leave this off to keep reading the models as they are. The correction is a "
                   "display aid for this session only.")
        return

    selected_scope = shadow.GLOBAL_BIAS_OPTION
    if by_grade:
        scope_options = shadow._preview_scope_options(by_grade)
        scope_key = f"shadow_preview_scope_{mill}"
        try:
            if scope_key in st.session_state and st.session_state[scope_key] not in scope_options:
                del st.session_state[scope_key]
        except Exception:  # noqa: BLE001
            pass
        selected_scope = st.selectbox(
            "Bias source for preview",
            scope_options,
            index=0,
            key=scope_key,
            help="Apply the global route median residual or a specific grade's median residual.",
        )

    active_calibration, scope_label = shadow._resolve_preview_calibration(
        calibration, by_grade, selected_scope)

    try:
        scored = scoring.score_frame(mill, pd.DataFrame([dict(raw)]), engine=engine)
    except Exception as exc:  # noqa: BLE001 - a preview must not kill the tab
        st.error(f"Could not score the current schedule: {type(exc).__name__}: {exc}")
        return
    rows = shadow._build_preview_rows(TARGET_LABEL[mill], scored, active_calibration)
    if not rows:
        st.caption("This engine scored none of the route's properties, so there is nothing to "
                   "correct.")
        return
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.caption(f"Display-only correction ({scope_label}): the model column is what the app "
               "reports everywhere else; the last column adds the median residual measured on "
               "your uploaded sheet to this one schedule. No model file and no other tab is "
               "touched.")
