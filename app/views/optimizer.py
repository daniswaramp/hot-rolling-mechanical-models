"""Inverse Optimizer tab: the form, the Modal/local submit path and the recipe, Pareto, robust and
ladle-triage result cards. The search itself lives in ``core.optimizer``."""

import time

import numpy as np
import pandas as pd
import streamlit as st

from core import constraints as cons
from core import grade_templates as gt
from core import optimizer
from core import remote_compute
from core import spec_checker as sc


# User-facing process codes -> the Rolling_Type values the Plate feature module
# consumes. Plate/script/ml/features.py one-hots AR / CR / TMCP; the "N" family
# is the normalised supply condition the spec checker reads.
PROCESS_CHOICES = ["AR", "NF", "NR", "TMCP", "CR"]


PROCESS_HELP = {
    "AR": "AR → Rolling_Type 'AR'",
    "NF": "NF → Rolling_Type 'N' (normalised supply condition)",
    "NR": "NR → Rolling_Type 'N' (normalised supply condition)",
    "TMCP": "TMCP → Rolling_Type 'TMCP'",
    "CR": "CR → Rolling_Type 'CR' (controlled rolled)",
}


AUTO_CHEMISTRY = "auto (find leanest chemistry)"


# The Inverse Optimizer's three calculations. One form, one submit button, three answers:
# "best" keeps the hottest-feasible search, "pareto" returns the non-dominated trade-off
# frontier, "robust" re-ranks a shortlist on a Monte-Carlo CVaR. The stored key is what a
# session-state outcome carries so a rerun replays the renderer the result belongs to.
BEST_MODE = "Best recipe"

PARETO_MODE = "Pareto frontier"

ROBUST_MODE = "Robust (CVaR)"

CALCULATION_MODES = (BEST_MODE, PARETO_MODE, ROBUST_MODE)

CALC_MODE_KEYS = {BEST_MODE: "best", PARETO_MODE: "pareto", ROBUST_MODE: "robust"}

CVAR_ALPHA_DEFAULT = 0.10


def _render_recipe_card(mill, chosen, requirements, k, meta, elapsed_text, n_evaluated):
    """The setpoint, chemistry and per-property card for one chosen recipe row.

    Shared by the deterministic search and the robust study, which rank rows carrying the
    same scored columns (pred_<key>, margin_<key>|<direction>, ce_iiw, microalloy_total), so
    the two modes cannot drift apart in how they describe a recipe. ``meta`` carries the few
    scalars that are not part of a row (spec, grade, thickness, rolling type).
    """
    entry_col, finish_col = optimizer.ENTRY_COL[mill], optimizer.FINISH_COL[mill]
    thickness = float(meta.get("thickness", 0.0))
    rolling_type = meta.get("rolling_type", "AR")

    st.markdown(f"#### Recipe card: solved in {elapsed_text} "
                f"({int(n_evaluated):,} candidates scored)")
    if mill == "Plate":
        entry, frt = float(chosen[entry_col]), float(chosen[finish_col])
        headers = float(chosen.get("ACC_Headers_n", 0.0))
        cooling_text = (f"**{headers:.0f} headers** (0.5 start bonus per the physics)"
                        if headers > 0 else "**air cool**")
        st.markdown(
            f"- Rolling process: **{rolling_type}** (route {chosen.get('route', 'AR')}) · "
            f"thickness **{thickness:.1f} mm**\n"
            f"- FM entry: **{entry:.0f} °C** (aim ± 20 °C)\n"
            f"- Finish rolling: **{frt:.0f} °C** (aim ± 20 °C)\n"
            f"- Cooling: {cooling_text} · post-laminar aim "
            f"**{float(chosen.get('ACC_Temp_Post_Laminar', frt)):.0f} °C**")
    else:
        entry, frt = float(chosen[entry_col]), float(chosen[finish_col])
        ct = float(chosen.get("Temp_CT_Top_C", 0.0))
        st.markdown(
            f"- Thickness **{thickness:.1f} mm** coil · no process selector on this route\n"
            f"- Transfer bar: **{entry:.0f} °C** (aim ± 20 °C)\n"
            f"- Finishing: **{frt:.0f} °C** (aim ± 20 °C)\n"
            f"- Coiling: **{ct:.0f} °C** (aim ± 20 °C, top and bottom symmetric)")

    st.markdown(
        f"- Slab grade: **{chosen.get('_chemistry', '?')}** · "
        f"C {chosen.get('Chem_C', 0.0):.3f} % · Mn {chosen.get('Chem_Mn', 0.0):.3f} % · "
        f"Nb {chosen.get('Chem_Nb', 0.0):.4f} % · "
        f"CE_IIW {chosen.get('ce_iiw', 0.0):.3f} · microalloys "
        f"{chosen.get('microalloy_total', 0.0):.4f} %")
    if meta.get("chemistry_constraints"):
        note = (" — synthetic derivation, not a rolled grade"
                if str(chosen.get("_chemistry", "")).startswith("derived") else "")
        st.caption(f"chemistry constrained: {meta['chemistry_constraints']}{note}")

    pred_rows = []
    for req in requirements:
        rid = f"{req['key']}|{req['direction']}"
        req_symbol = "≥" if req["direction"] == "min" else "≤"
        if req["kind"] == "mech":
            pred = float(chosen.get(f"pred_{req['key']}", float("nan")))
            half = float(req["half"])
            margin = float(chosen.get(f"margin_{rid}", float("nan")))
            pred_rows.append({
                "Property": req["label"],
                "Required": f"{req_symbol} {req['required']:.1f} {req['unit']}",
                "Predicted": f"{pred:.1f} {req['unit']}",
                "95% interval": f"{pred - half:.1f} – {pred + half:.1f}",
                "Margin": f"{margin:+.1f} {req['unit']}",
                "Margin (×interval)": f"{margin / half:.2f}×" if half > 0 else "—",
                "Verdict": "PASS" if margin >= k * half - 1e-9 else "FAIL",
            })
        else:
            value = float(chosen.get(req["key"], float("nan")))
            margin = float(chosen.get(f"margin_{rid}", float("nan")))
            pred_rows.append({
                "Property": req["label"],
                "Required": f"{req_symbol} {req['required']:.4f}",
                "Predicted": f"{value:.4f}",
                "95% interval": "deterministic",
                "Margin": f"{margin:+.4f}",
                "Margin (×interval)": "—",
                "Verdict": "PASS" if margin >= -1e-9 else "FAIL",
            })
    st.dataframe(pd.DataFrame(pred_rows), hide_index=True, use_container_width=True)
    st.caption(f"Feasibility rule: margin ≥ k × 95% conformal interval with k = {k:.1f}. "
               f"Overpower deprioritises (never hides) any candidate whose margin on a property "
               f"exceeds {optimizer.OVERPOWER_CAP_INTERVALS:.0f} × its interval (cap = "
               f"{optimizer.OVERPOWER_CAP_INTERVALS:.0f} × conformal half-width, fixed constant).")


def _render_optimizer_result(mill: str, res: dict, requirements, k: float, elapsed,
                             source: str = "local"):
    """
    Renders one solved (or failed) best-recipe outcome: the extrapolation warning, recipe
    card, alternative-recipe ladder, rejection notes and the CSV download.

    It renders from the search result alone and never recomputes, so the submit path and a
    plain rerun that replays st.session_state[f"opt_result_{mill}"] produce identical output.
    The failure states (res["error"] and chosen is None) are handled here too, so a stored
    failure replays exactly as it was reported.

    ``elapsed`` is the short elapsed string ("812 ms"); a float number of seconds is accepted.
    The few scalars the card needs that are not part of the search result (spec name, grade,
    thickness, rolling type) travel in res["_meta"], which keeps this signature free of the
    widget state.

    ``source`` is where the search actually ran ("modal" or "local"): it is captioned under
    the recipe card so the operator can see whether those numbers came off Modal.
    """
    entry_col, finish_col = optimizer.ENTRY_COL[mill], optimizer.FINISH_COL[mill]

    if res.get("error"):
        st.error(res["error"])
        st.caption(remote_compute.source_label(source, "recipe"))
        return

    meta = res.get("_meta") or {}
    chosen_spec = meta.get("spec", "")
    chosen_grade = meta.get("grade", "")
    elapsed_text = elapsed if isinstance(elapsed, str) else f"{float(elapsed) * 1000:.0f} ms"

    chosen = res.get("chosen")
    if chosen is None:
        st.error(f"No feasible recipe in {res['n_evaluated']:,} evaluated candidates at "
                 f"k = {k:.1f}× the 95% interval. Nothing is proposed: widen a temperature "
                 "band, raise k's tolerance via a lower safety factor, pick a richer slab "
                 "grade, or relax the specification.")
        for note in res["rejected"]:
            st.markdown(f"- {note}")
        st.caption(remote_compute.source_label(source, "recipe"))
        return

    if chosen.get("_extrapolated"):
        st.warning("The selected recipe sits outside the historical P01–P99 envelope on at "
                   "least one parameter. Every in-domain candidate failed the margin rule, so "
                   "an extrapolated candidate was used: treat the predictions as extrapolation.")

    # ---- recipe card ---------------------------------------------------------------------
    _render_recipe_card(mill, chosen, requirements, k, meta, elapsed_text,
                        res.get("n_evaluated", 0))
    st.caption(remote_compute.source_label(source, "recipe"))

    # ---- rejection ladder -----------------------------------------------------------------
    st.markdown("#### Rejection ladder: next hottest feasible alternatives")
    if res["ladder"]:
        ladder_rows = []
        for rank, alt in enumerate(res["ladder"], start=2):
            ratios = [float(alt.get(f"margin_{r['key']}|{r['direction']}", float("nan"))) /
                      float(r["half"])
                      for r in requirements
                      if r.get("kind") == "mech" and float(r.get("half", 0.0)) > 0]
            ratios = [v for v in ratios if np.isfinite(v)]
            worst = min(ratios) if ratios else float("nan")
            if mill == "Plate":
                thermal = (f"entry {float(alt[entry_col]):.0f} °C · FRT {float(alt[finish_col]):.0f} °C · "
                           + ("air" if float(alt.get('ACC_Headers_n', 0)) == 0
                              else f"{float(alt['ACC_Headers_n']):.0f} headers"))
            else:
                thermal = (f"entry {float(alt[entry_col]):.0f} °C · FT {float(alt[finish_col]):.0f} °C · "
                           f"CT {float(alt.get('Temp_CT_Top_C', 0)):.0f} °C")
            ladder_rows.append({
                "Rank": rank,
                "Chemistry": alt.get("_chemistry", "?"),
                "Setpoints": thermal,
                "CE_IIW": f"{float(alt.get('ce_iiw', 0)):.3f}",
                "Worst margin": f"{worst:.2f}×interval" if np.isfinite(worst) else "—",
                "Overpower": f"{float(alt.get('overpower', 0)):.2f}",
            })
        st.dataframe(pd.DataFrame(ladder_rows), hide_index=True, use_container_width=True)
    else:
        st.caption("No hotter feasible alternative: the selected recipe is the only feasible point.")

    st.markdown("#### Why the solver stepped down: hottest rejected bands")
    if res["rejected"]:
        for note in res["rejected"]:
            st.markdown(f"- {note}")
    else:
        st.caption("Nothing was rejected: every evaluated candidate cleared the margin rule.")

    # ---- CSV download -----------------------------------------------------------------------
    csv_row = optimizer._recipe_csv_row(mill, chosen, requirements, k, meta)
    st.download_button(
        "Download recipe (CSV)",
        data=pd.DataFrame([csv_row]).to_csv(index=False).encode("utf-8"),
        file_name=f"recipe_{mill}_{chosen_spec.replace(' ', '_')}_{chosen_grade}.csv",
        mime="text/csv",
        use_container_width=True)


def _hover_label(row):
    """One hover line for a frontier point: the recipe it stands for."""
    headers = f"{row['headers']:.0f} hdr" if row.get("headers") else "air"
    return (f"{row.get('chemistry', '?')}<br>entry {row['entry']:.0f} °C · "
            f"finish {row['finish']:.0f} °C · {headers}<br>"
            f"CE_IIW {row['ce_iiw']:.3f} · min margin "
            f"{row['min_margin_interval']:.2f}× interval")


def _render_pareto_result(mill: str, res: dict, requirements, k: float, elapsed,
                          source: str = "local"):
    """Render one stored Pareto frontier: note, frontier table, scatter and CSV export.

    Renders from the stored result alone and never recomputes, so the submit path and a plain
    rerun that replays st.session_state[f"opt_result_{mill}"] produce identical output.
    """
    if res.get("error"):
        st.error(res["error"])
        st.caption(remote_compute.source_label(source, "pareto"))
        return

    meta = res.get("_meta") or {}
    elapsed_text = elapsed if isinstance(elapsed, str) else f"{float(elapsed) * 1000:.0f} ms"
    frontier = list(res.get("frontier") or [])
    n_feasible = int(res.get("n_feasible") or 0)
    n_evaluated = int(res.get("n_evaluated") or 0)

    if not frontier:
        st.error(f"No margin-feasible schedule in {n_evaluated:,} evaluated candidates at "
                 f"k = {k:.1f}× the 95% interval, so there is no frontier to draw. Widen a "
                 "temperature band, lower the margin factor, pick a richer slab grade or "
                 "relax the specification.")
        st.caption(remote_compute.source_label(source, "pareto"))
        return

    st.markdown(f"#### Pareto frontier: {len(frontier)} of {n_feasible:,} feasible schedules "
                f"({n_evaluated:,} scored in {elapsed_text})")
    st.markdown(
        "Three objectives, all read as **smaller is better**: minimum CE_IIW, minimum cooling "
        "intensity (laminar headers in play; air = 0) and maximum comfort (the deepest margin "
        "kept, in units of the 95% interval). Every row below is non-dominated: no evaluated "
        "schedule is at least as lean, at least as lightly cooled *and* at least as "
        "comfortable at once. Read it as a price list — the frontier never hides a cheaper or "
        "hotter option behind one blended score.")
    if meta.get("chemistry_constraints"):
        st.caption(f"chemistry constrained: {meta['chemistry_constraints']}")

    tail = ""
    if res.get("n_truncated"):
        tail = (f" — the full frontier holds {int(res.get('n_frontier') or 0)} rows, "
                f"the {len(frontier)} leanest are shown here and exported")
    st.markdown(f"#### Frontier, leanest first{tail}")

    table = []
    for rank, row in enumerate(frontier[:15], start=1):
        if mill == "Plate":
            setpoints = (f"entry {row['entry']:.0f} °C · FRT {row['finish']:.0f} °C · "
                         + ("air" if not row.get("headers")
                            else f"{row['headers']:.0f} headers"))
        else:
            setpoints = f"entry {row['entry']:.0f} °C · FT {row['finish']:.0f} °C"
        table.append({
            "Rank": rank,
            "Chemistry": row.get("chemistry", ""),
            "Setpoints": setpoints,
            "CE_IIW": f"{row['ce_iiw']:.3f}",
            "Microalloys %": f"{row['microalloy_total']:.4f}",
            "Min margin": f"{row['min_margin_interval']:.2f}×",
            "Envelope": "extrapolated" if row.get("ood") else "in-domain",
        })
    st.dataframe(pd.DataFrame(table), hide_index=True, use_container_width=True)
    st.caption("Min margin is the thinnest margin any interval-backed required property keeps, "
               "in units of its own 95% conformal half width. 'extrapolated' marks a schedule "
               "outside the historical P01–P99 envelope on at least one parameter.")

    try:
        import plotly.graph_objects as go

        fig = go.Figure(go.Scatter(
            x=[row["ce_iiw"] for row in frontier],
            y=[row["finish"] for row in frontier],
            mode="markers",
            marker=dict(size=10,
                        color=[row["min_margin_interval"] for row in frontier],
                        colorscale="Viridis", showscale=True,
                        colorbar=dict(title="min margin<br>(× interval)"),
                        line=dict(color="white", width=0.8)),
            text=[_hover_label(row) for row in frontier],
            hoverinfo="text"))
        fig.update_layout(height=420, margin=dict(l=10, r=10, t=24, b=10),
                          plot_bgcolor="white", paper_bgcolor="white",
                          xaxis=dict(title="CE_IIW", showline=True, linecolor="#d7dbe0",
                                     gridcolor="#f4f5f7"),
                          yaxis=dict(title=f"{optimizer.FINISH_SHORT.get(mill, 'finish')} [°C]",
                                     showline=False, gridcolor="#f4f5f7"))
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        st.caption("One point per non-dominated schedule: further left is leaner, higher is a "
                   "hotter finish, brighter keeps more margin. Hover for the recipe.")
    except Exception:  # noqa: BLE001 - a missing plotly must not cost the whole panel
        st.caption("Chart unavailable: plotly is not importable in this environment.")

    export = []
    for row in frontier:
        record = {"chemistry": row.get("chemistry", ""), "entry": row["entry"],
                  "finish": row["finish"], "headers": row.get("headers"),
                  "ce_iiw": row["ce_iiw"], "microalloy_total": row["microalloy_total"],
                  "min_margin_interval": row["min_margin_interval"],
                  "min_margin_raw": row.get("min_margin_raw"),
                  "ood": bool(row.get("ood"))}
        if row.get("ct") is not None:
            record["ct"] = row["ct"]
        for rid, value in (row.get("margins") or {}).items():
            record[f"margin_{rid}"] = value
        for rid, value in (row.get("margin_ratios") or {}).items():
            record[f"margin_ratio_{rid}"] = value
        export.append(record)
    if meta.get("chemistry_constraints"):
        for record in export:
            record["chemistry_constraints"] = meta["chemistry_constraints"]
    spec_name = str(meta.get("spec", "spec")).replace(" ", "_")
    st.download_button(
        "Download frontier (CSV)",
        data=pd.DataFrame(export).to_csv(index=False).encode("utf-8"),
        file_name=f"pareto_{mill}_{spec_name}.csv",
        mime="text/csv",
        use_container_width=True)
    st.caption(remote_compute.source_label(source, "pareto"))


def _render_robust_result(mill: str, res: dict, requirements, k: float, elapsed,
                          source: str = "local"):
    """Render one stored robust (CVaR) outcome: card, risk strip, runners and CSV export.

    Renders from the stored result alone and never recomputes, exactly like the deterministic
    renderer, so a rerun replays it without spending another Modal call.
    """
    if res.get("error"):
        st.error(res["error"])
        st.caption(remote_compute.source_label(source, "robust"))
        return

    meta = res.get("_meta") or {}
    elapsed_text = elapsed if isinstance(elapsed, str) else f"{float(elapsed) * 1000:.0f} ms"
    chosen = res.get("chosen")
    if chosen is None:
        st.error(f"No feasible candidate in {int(res.get('n_evaluated') or 0):,} evaluated "
                 f"schedules at k = {k:.1f}× the 95% interval, so there is nothing to "
                 f"stress-test. {res.get('message') or ''}".strip())
        st.caption(remote_compute.source_label(source, "robust"))
        return

    if chosen.get("_extrapolated"):
        st.warning("The selected recipe sits outside the historical P01–P99 envelope on at "
                   "least one parameter. Every in-domain candidate failed the margin rule, so "
                   "an extrapolated candidate was used: treat the predictions as extrapolation.")

    _render_recipe_card(mill, chosen, requirements, k, meta, elapsed_text,
                        res.get("n_evaluated", 0))

    alpha = float(res.get("alpha", 0.10))
    st.markdown(f"#### Downside risk: {alpha:.0%} CVaR over the noise band")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(f"CVaR {alpha:.0%}", f"{float(chosen.get('cvar_margin', float('nan'))):.2f}×")
    c2.metric("P(fail)", f"{float(chosen.get('p_fail', float('nan'))) * 100:.1f} %")
    c3.metric("Mean margin", f"{float(chosen.get('mean_margin', float('nan'))):.2f}×")
    c4.metric("Draws / candidate", f"{int(res.get('n_samples') or chosen.get('n_samples') or 0)}")
    st.caption(f"{int(res.get('n_candidates') or 0)} shortlisted candidates × "
               f"{int(res.get('n_samples') or 0)} draws = "
               f"{int(res.get('n_draws') or 0):,} scored schedules (seed {res.get('seed', '?')}).")
    st.caption(f"Noise model: {res.get('noise_description', '')}")

    det = res.get("deterministic") or {}
    if res.get("det_is_chosen"):
        st.caption("The deterministic winner and the robust winner are the same point: the "
                   "stress test did not buy anything here, and the plain recipe stands.")
    elif det:
        finish_col = optimizer.FINISH_COL[mill]
        d_cvar = float(det.get("cvar_margin", float("nan")))
        c_cvar = float(chosen.get("cvar_margin", float("nan")))
        d_pf = float(det.get("p_fail", float("nan")))
        c_pf = float(chosen.get("p_fail", float("nan")))
        st.caption(
            f"Deterministic pick ({det.get('_chemistry', '?')} · "
            f"{optimizer.FINISH_SHORT.get(mill, 'finish')} {float(det.get(finish_col, 0.0) or 0.0):.0f} °C)"
            f" keeps CVaR {d_cvar:.2f}× and P(fail) {d_pf * 100:.1f} %; the robust pick keeps "
            f"CVaR {c_cvar:.2f}× and P(fail) {c_pf * 100:.1f} % — that difference is what the "
            f"stress test traded for.")

    st.markdown("#### Runners: the same shortlist, ranked by CVaR")
    runners = list(res.get("runners") or [])
    if runners:
        finish_col, entry_col = optimizer.FINISH_COL[mill], optimizer.ENTRY_COL[mill]
        rows = []
        for rank, alt in enumerate(runners, start=2):
            setpoints = (f"entry {float(alt.get(entry_col, 0.0) or 0.0):.0f} °C · "
                         f"{optimizer.FINISH_SHORT.get(mill, 'finish')} "
                         f"{float(alt.get(finish_col, 0.0) or 0.0):.0f} °C")
            if mill == "Plate":
                headers = float(alt.get("ACC_Headers_n", 0.0) or 0.0)
                setpoints += " · " + ("air" if headers <= 0 else f"{headers:.0f} headers")
            rows.append({
                "Rank": rank,
                "Chemistry": alt.get("_chemistry", "?"),
                "Setpoints": setpoints,
                f"CVaR {alpha:.0%}": f"{float(alt.get('cvar_margin', float('nan'))):.2f}×",
                "P(fail)": f"{float(alt.get('p_fail', float('nan'))) * 100:.1f} %",
                "Mean margin": f"{float(alt.get('mean_margin', float('nan'))):.2f}×",
                "CE_IIW": f"{float(alt.get('ce_iiw', 0.0) or 0.0):.3f}",
            })
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    else:
        st.caption("The shortlist held a single feasible candidate, so there are no runners.")

    export = [optimizer._recipe_csv_row(mill, chosen, requirements, k, meta)]
    for alt in runners:
        export.append(optimizer._recipe_csv_row(mill, alt, requirements, k, meta))
    for position, record in enumerate(export):
        record["role"] = "chosen" if position == 0 else "runner"
    spec_name = str(meta.get("spec", "spec")).replace(" ", "_")
    st.download_button(
        "Download robust recipe (CSV)",
        data=pd.DataFrame(export).to_csv(index=False).encode("utf-8"),
        file_name=f"robust_{mill}_{spec_name}.csv",
        mime="text/csv",
        use_container_width=True)
    st.caption(remote_compute.source_label(source, "robust"))


def _render_stored_result(mill, stored):
    """Dispatch one stored optimizer outcome to the renderer its mode belongs to.

    Nothing here recomputes: every mode keeps what it needs in
    st.session_state[f"opt_result_{mill}"] (a "mode" marker plus the result, requirements,
    k, elapsed and source), so a rerun replays the last calculation verbatim.
    """
    mode = stored.get("mode", "best")
    res = stored.get("res") or {}
    requirements = stored.get("requirements") or []
    k = float(stored.get("k", 1.0))
    elapsed = stored.get("elapsed", "")
    source = stored.get("source", "local")
    if mode == "pareto":
        _render_pareto_result(mill, res, requirements, k, elapsed, source=source)
    elif mode == "robust":
        _render_robust_result(mill, res, requirements, k, elapsed, source=source)
    else:
        _render_optimizer_result(mill, res, requirements, k, elapsed, source=source)


def _render_ladle_triage(mill: str, raw: dict, thickness: float, k: float):
    """Outside-form expander scanning all workbook specs for the locked sidebar ladle."""
    triage_key = f"opt_triage_result_{mill}"
    with st.expander("Ladle-in-hand triage: find specifications certifiable with current sidebar chemistry",
                     expanded=False):
        st.caption(
            f"Locks the current sidebar ladle chemistry (CE_IIW {optimizer.chemistry_ce_iiw(raw):.3f}) at "
            f"{float(thickness):.1f} mm and scans the specification workbook across entry × finish × "
            f"cooling to list every standard tier certifiable at k = {float(k):.1f}×."
        )
        if st.button("Scan specifications for current heat", key=f"opt_triage_go_{mill}",
                     use_container_width=True):
            with st.spinner("Scoring process grid once and triaging matching specifications..."):
                t0 = time.time()
                rows = optimizer.triage_specs_for_heat(mill, raw, thickness=float(thickness), k=float(k))
                elapsed_ms = (time.time() - t0) * 1000.0
            st.session_state[triage_key] = {
                "rows": rows,
                "thickness": float(thickness),
                "k": float(k),
                "ce_iiw": float(optimizer.chemistry_ce_iiw(raw)),
                "elapsed_ms": elapsed_ms,
            }

        stored_triage = st.session_state.get(triage_key)
        if stored_triage is not None:
            rows = stored_triage.get("rows") or []
            s_t = float(stored_triage.get("thickness", thickness))
            s_k = float(stored_triage.get("k", k))
            s_ce = float(stored_triage.get("ce_iiw", 0.0))
            s_ms = float(stored_triage.get("elapsed_ms", 0.0))
            if not rows:
                st.info(
                    f"No matching specification tier at {s_t:.1f} mm is certifiable for this ladle "
                    f"chemistry (CE_IIW {s_ce:.3f}) at k = {s_k:.1f}× ({s_ms:.0f} ms)."
                )
            else:
                st.caption(
                    f"Found {len(rows)} top certifiable specification tiers at {s_t:.1f} mm "
                    f"(CE_IIW {s_ce:.3f}, k = {s_k:.1f}×, {s_ms:.0f} ms)."
                )
                display_df = pd.DataFrame([
                    {
                        "Specification": r["spec"],
                        "Grade": r["grade"],
                        "Supply": r["supply_condition"],
                        "Entry (°C)": r["best_entry"],
                        "Finish (°C)": r["best_finish"],
                        "Cooling": r["best_cooling"],
                        "Worst margin (×interval)": r["min_margin_interval"],
                        "CE_IIW": r["ce_iiw"],
                        "Verdict": r["verdict"],
                    }
                    for r in rows
                ])
                st.dataframe(display_df, hide_index=True, use_container_width=True)
                st.download_button(
                    "Download triage results (CSV)",
                    data=pd.DataFrame(rows).to_csv(index=False).encode("utf-8"),
                    file_name=f"ladle_triage_{mill}_{s_t:.0f}mm.csv",
                    mime="text/csv",
                    key=f"opt_triage_csv_{mill}",
                    use_container_width=True,
                )


def _submit_and_render_optimizer(mill, raw, labels, chosen_spec, chosen_grade, thickness,
                                 rolling_type, slab_choice, auto_templates, chem_constraints,
                                 calc_mode, alpha, entry_range, finish_range, ct_range,
                                 cooling, headers_range, k, result_key):
    """Execute one submitted optimizer form calculation, cache it, and render the result."""
    derived_chemistry = False
    if slab_choice == AUTO_CHEMISTRY:
        chemistries = auto_templates
        if not chemistries:
            chemistries = [("simulator chemistry",
                            {c: float(raw.get(c, 0.0)) for c in raw if str(c).startswith("Chem_")})]
        if chem_constraints:
            filtered, derived, err = optimizer.apply_chemistry_constraints(chemistries, **chem_constraints)
            if err:
                st.error(err)
                return
            chemistries = list(filtered)
            if derived is not None:
                # Appended LAST: an in-range template always beats the synthetic one.
                chemistries.append(derived)
                derived_chemistry = True
                st.caption(f"No grade template satisfies the chemistry limits: the search runs "
                           f"on \"{optimizer.DERIVED_CHEMISTRY_NAME}\" — a synthetic derivation "
                           f"(microalloys clamped, Mn walked onto the CE/Pcm windows), not a "
                           f"rolled grade.")
    else:
        chem = gt.chemistry(slab_choice) or {}
        if chem:
            chemistries = [(slab_choice, chem)]
        else:
            chemistries = [("simulator chemistry",
                            {c: float(raw.get(c, 0.0)) for c in raw if str(c).startswith("Chem_")})]

    if labels:
        requirements, info = optimizer.spec_requirements(chosen_spec, chosen_grade, thickness, mill,
                                               rolling_type, chemistries[0][1])
        if info.get("status") == "out_of_gauge":
            st.warning(info.get("message", "Thickness outside the standard range."))
        if not requirements:
            st.error("This specification tier carries no readable YS/TS/EL/CE limits: "
                     "pick another specification + grade.")
            return
    else:
        requirements = optimizer.preset_requirements(mill, chosen_spec)

    search_raw = dict(raw)
    search_raw["Rolling_Type"] = rolling_type

    # The submit above is the only gate for all three modes: each calculation runs on Modal
    # when it is configured and falls back to this process when it is not, and
    # remote_compute reports which one answered.
    where = " on Modal" if remote_compute.remote_ready() else ""
    mode_meta = {"spec": chosen_spec, "grade": chosen_grade, "thickness": float(thickness),
                 "rolling_type": rolling_type}
    if chem_constraints:
        mode_meta["chemistry_constraints"] = optimizer.chemistry_constraints_text(**chem_constraints)
    if derived_chemistry:
        mode_meta["derived_chemistry"] = True

    if calc_mode == PARETO_MODE:
        with st.spinner(f"Scoring the entry × finish × cooling × chemistry grid and building "
                        f"the Pareto frontier against the specification at the conformal "
                        f"bound{where}..."):
            t0 = time.time()
            res, source = remote_compute.pareto_search(
                mill, search_raw, thickness, requirements, chemistries,
                entry_range, finish_range, cooling=cooling, headers_range=headers_range,
                ct_range=ct_range, k=k)
            elapsed = time.time() - t0
        elapsed_text = f"{elapsed * 1000:.0f} ms"
        # The frontier rows are small dicts, so the whole frontier fits in session state:
        # the replay needs no candidate frame and no second model call.
        stored_res = {
            "error": res.get("error"),
            "frontier": list(res.get("frontier") or []),
            "n_feasible": int(res.get("n_feasible") or 0),
            "n_evaluated": int(res.get("n_evaluated") or 0),
            "n_frontier": int(res.get("n_frontier") or 0),
            "n_truncated": bool(res.get("n_truncated")),
            "meta": res.get("meta") or {},
            "_meta": mode_meta,
        }
    elif calc_mode == ROBUST_MODE:
        with st.spinner(f"Scoring the deterministic grid{where}, then stress-testing the "
                        f"shortlist over the Monte-Carlo noise band..."):
            t0 = time.time()
            res, source = remote_compute.robust_recipe(
                mill, search_raw, thickness, requirements, chemistries,
                entry_range, finish_range, cooling=cooling, headers_range=headers_range,
                ct_range=ct_range, k=k, alpha=float(alpha))
            elapsed = time.time() - t0
        elapsed_text = f"{elapsed * 1000:.0f} ms"
        stored_res = {
            "error": res.get("error"),
            "message": res.get("message"),
            "chosen": res.get("chosen"),
            "runners": list(res.get("runners") or []),
            "deterministic": res.get("deterministic"),
            "det_is_chosen": bool(res.get("det_is_chosen")),
            "noise_description": res.get("noise_description", ""),
            "n_evaluated": int(res.get("n_evaluated") or 0),
            "n_candidates": int(res.get("n_candidates") or 0),
            "n_draws": int(res.get("n_draws") or 0),
            "alpha": float(res.get("alpha", alpha)),
            "n_samples": int(res.get("n_samples") or 0),
            "seed": res.get("seed"),
            "_meta": mode_meta,
        }
    else:
        with st.spinner(f"Scoring the entry × finish × cooling × chemistry grid against the "
                        f"specification at the conformal bound{where}..."):
            t0 = time.time()
            res, source = remote_compute.recipe_search(
                mill, search_raw, thickness, requirements, chemistries,
                entry_range, finish_range, cooling=cooling, headers_range=headers_range,
                ct_range=ct_range, k=k)
            elapsed = time.time() - t0
        elapsed_text = f"{elapsed * 1000:.0f} ms"

        # Keep only what the card renders: the scored candidate frame and the chemistries are
        # dropped, so a stored outcome stays small.
        stored_res = {
            "error": res.get("error"),
            "chosen": res.get("chosen"),
            "ladder": list(res.get("ladder") or []),
            "rejected": list(res.get("rejected") or []),
            "n_evaluated": int(res.get("n_evaluated") or 0),
            "_meta": mode_meta,
        }

    st.session_state[result_key] = {"mode": CALC_MODE_KEYS[calc_mode], "res": stored_res,
                                    "requirements": requirements, "k": float(k),
                                    "elapsed": elapsed_text, "source": source}

    # the submit path and the replay path render through the same helper
    _render_stored_result(mill, st.session_state[result_key])


def view_optimizer(mill: str, raw: dict, engine: str = "Champion GBDT (Recommended)",
                   spec_rows=None):
    """
    Renders the redesigned Inverse Optimizer: one form, one submit, three calculations.

    The user picks the end specification, target thickness and rolling process, then
    constrains the slab grade, entry/finish temperature bands and cooling; the app searches
    the constraint space and answers whichever question the "Calculation" radio asks:

      * **Best recipe** — the hottest recipe that keeps every spec-required property
        non-marginal (margin >= k × 95% conformal interval), with a rejection ladder.
      * **Pareto frontier** — the non-dominated trade-off between minimum CE_IIW, minimum
        cooling intensity and maximum comfort, as a table, a scatter and a CSV.
      * **Robust (CVaR)** — the deterministic shortlist stress-tested over a Monte-Carlo
        noise band, re-ranked on lower-tail CVaR, with P(fail) and the runners.

    Every input lives inside one st.form, so touching a widget never reruns the script and
    nothing is scored until "Calculate" is submitted. The submitted outcome (with the mode it
    belongs to and the source it came from - Modal or this process) is kept in
    st.session_state[f"opt_result_{mill}"] and simply re-rendered on later reruns, so a
    rerun never spends another Modal call and never recomputes.
    """
    raw = dict(raw)
    st.markdown('<div class="section"><span>inverse setpoint search</span><i></i></div>',
                unsafe_allow_html=True)
    st.markdown('<div class="note">Recipe search against the spec at the 95% conformal bound. '
                '<b>Best recipe</b> returns the hottest entry and finish that keep every '
                'spec-required property non-marginal, with the leanest chemistry that gets '
                'there. <b>Pareto frontier</b> returns the non-dominated CE_IIW / cooling / '
                'margin trade-off instead of one blended winner. <b>Robust (CVaR)</b> re-ranks '
                'the shortlist on its worst-case margin over a Monte-Carlo noise band.</div>',
                unsafe_allow_html=True)

    result_key = f"opt_result_{mill}"

    # Every input sits inside one st.form: widget changes stay client-side (no rerun, no
    # mid-search interaction) and nothing is scored until the operator submits the form.
    with st.form(key=f"opt_form_{mill}"):
        # ---- 0. which calculation -------------------------------------------------------
        # One submit button drives all three modes, so the choice is part of the form: the
        # mode is read on submit and stored with the result, never inferred on a rerun.
        calc_mode = st.radio("Calculation", CALCULATION_MODES, index=0, horizontal=True,
                             key=f"opt_calc_{mill}",
                             help="Best recipe returns the single hottest feasible schedule. "
                                  "Pareto frontier returns the non-dominated trade-off between "
                                  "CE_IIW, cooling and margin. Robust (CVaR) stress-tests the "
                                  "shortlist over a Monte-Carlo noise band and picks the "
                                  "schedule whose worst cases hold up.")
        alpha = CVAR_ALPHA_DEFAULT
        if calc_mode == ROBUST_MODE:
            alpha = st.slider("CVaR level α (Robust only)", min_value=0.05, max_value=0.50,
                              value=CVAR_ALPHA_DEFAULT, step=0.05, key=f"opt_alpha_{mill}",
                              help="Fraction of the worst Monte-Carlo draws averaged into the "
                                   "risk number. α = 0.10 means 'the average of the worst 10 % "
                                   "of outcomes'.")

        # ---- 1. end specification -------------------------------------------------------
        labels, lookup = sc.spec_grade_options()
        if labels:
            preferred_key = ("JISG3101SS400" if mill == "HRC" else "ASTMA57250")
            preferred = next((label for label in labels
                              if sc.norm_key(label) == preferred_key),
                             next((label for label in labels
                                   if ("JIS G 3101" in label if mill == "HRC" else "A 572" in label)),
                                  labels[0]))
            chosen_label = st.selectbox("End specification + grade", labels,
                                        index=labels.index(preferred), key=f"opt_sg_{mill}")
            chosen_spec, chosen_grade = lookup[chosen_label]
        else:
            st.warning("The GRP specification workbook is unavailable: using the built-in preset "
                       "grades (YS/TS/EL minima only).")
            preset_names = list(optimizer.PRESET_GRADES[mill].keys())
            chosen_spec = st.selectbox("End specification standard (preset)", preset_names,
                                       key=f"opt_spec_{mill}")
            chosen_grade = chosen_spec

        # ---- 2. target thickness + rolling process --------------------------------------
        t_key = "Plate_T_mm" if mill == "Plate" else "Coil_T_mm"
        spec_row = {row[1]: row for row in (spec_rows or [])}.get(t_key)
        gauge_lo = cons.spec_float(spec_row, 4, 6.0 if mill == "Plate" else 1.8)
        gauge_hi = cons.spec_float(spec_row, 5, 120.0 if mill == "Plate" else 16.0)
        if not gauge_hi > gauge_lo:
            gauge_lo, gauge_hi = (6.0, 120.0) if mill == "Plate" else (1.8, 16.0)
        cur_t = float(raw.get(t_key, 16.0 if mill == "Plate" else 6.0))
        cur_t = min(max(cur_t, gauge_lo), gauge_hi)
        thickness = st.number_input("Target thickness", min_value=gauge_lo,
                                    max_value=gauge_hi, value=cur_t, step=1.0,
                                    help="Finish gauge in millimetres.")

        rolling_type = "AR"
        if mill == "Plate":
            process = st.radio("Rolling process", PROCESS_CHOICES, index=0, horizontal=True)
            rolling_type = optimizer.ROLLING_TYPE_MAP[process]
            st.caption("Process mapping: " + " · ".join(PROCESS_HELP[p] for p in PROCESS_CHOICES))
        else:
            st.caption("Rolling_Type is not a feature of the Steckel HRC model, so the coil route "
                       "offers no process selector.")

        # ---- 3. constraints -------------------------------------------------------------
        start_choices = [AUTO_CHEMISTRY] + gt.names()
        slab_choice = st.selectbox(
            "Slab grade", start_choices, key=f"opt_slab_{mill}",
            help="Pick an internal grade template to roll exactly that chemistry, or 'auto' to "
                 "search every template lean-first (lowest CE_IIW, then lowest microalloy total) "
                 "and return the leanest chemistry whose recipe stays feasible.")
        if slab_choice != AUTO_CHEMISTRY:
            band_text = optimizer._slab_band_text(slab_choice)
            if band_text:
                st.caption(band_text)

        # ---- 3a. optional ranged chemistry constraints on the auto-search ---------------
        # Only offered for the auto search: a pinned slab grade rolls exactly that
        # chemistry, so there is nothing to constrain. The six limits pre-filter the
        # grade templates before the candidate grid; run_recipe_search, pareto_frontier
        # and robust_recipe all take the resulting chemistries list unchanged, so one
        # filter here covers all three calculation modes.
        chem_constraints = None
        auto_templates = optimizer.lean_chemistries() if slab_choice == AUTO_CHEMISTRY else []
        if slab_choice == AUTO_CHEMISTRY:
            with st.expander("Constrain the auto-search (optional)"):
                apply_chem = st.checkbox(
                    "Apply CE / Pcm / Nb / V / Ti constraints", key=f"opt_chemgate_{mill}",
                    help="Pre-filter the grade templates the auto search sweeps: a CE_IIW "
                         "window, a Pcm window and Nb, V, Ti caps. When no template passes, "
                         "the leanest template is clamped onto the limits synthetically.")
                if apply_chem:
                    cc1, cc2 = st.columns(2)
                    ce_min = cc1.number_input("CE_IIW min", min_value=0.0, max_value=3.0,
                                              value=0.0, step=0.01, key=f"opt_cce_lo_{mill}")
                    ce_max = cc2.number_input("CE_IIW max", min_value=0.0, max_value=3.0,
                                              value=0.45, step=0.01, key=f"opt_cce_hi_{mill}")
                    pcm_min = cc1.number_input("Pcm min", min_value=0.0, max_value=1.0,
                                               value=0.0, step=0.01, key=f"opt_cpcm_lo_{mill}")
                    pcm_max = cc2.number_input("Pcm max", min_value=0.0, max_value=1.0,
                                               value=0.25, step=0.01, key=f"opt_cpcm_hi_{mill}")
                    nb_max = cc1.number_input("Nb max (wt%)", min_value=0.0, max_value=1.0,
                                              value=0.06, step=0.005, key=f"opt_cnb_{mill}")
                    v_max = cc2.number_input("V max (wt%)", min_value=0.0, max_value=1.0,
                                             value=0.10, step=0.005, key=f"opt_cv_{mill}")
                    ti_max = cc1.number_input("Ti max (wt%)", min_value=0.0, max_value=1.0,
                                              value=0.06, step=0.005, key=f"opt_cti_{mill}")
                    if ce_max < ce_min:
                        st.warning("CE_IIW: max below min, swapping the two bounds.")
                        ce_min, ce_max = ce_max, ce_min
                    if pcm_max < pcm_min:
                        st.warning("Pcm: max below min, swapping the two bounds.")
                        pcm_min, pcm_max = pcm_max, pcm_min
                    chem_constraints = {
                        "ce_min": float(ce_min), "ce_max": float(ce_max),
                        "pcm_min": float(pcm_min), "pcm_max": float(pcm_max),
                        "nb_max": float(nb_max), "v_max": float(v_max), "ti_max": float(ti_max)}
                    preview, _preview_derived, _preview_err = optimizer.apply_chemistry_constraints(
                        auto_templates, **chem_constraints)
                    note = ""
                    if not preview and auto_templates:
                        note = (" — no template passes: the search will derive a clamped "
                                "chemistry from the leanest one")
                    st.caption(f"{len(preview)} templates pass: {len(preview)} of "
                               f"{len(auto_templates)}{note}")

        def band_inputs(key, label):
            """lo/hi number inputs bounded by the mill spec row; default the row's full range."""
            row = {r[1]: r for r in (spec_rows or [])}.get(key)
            lo = cons.spec_float(row, 4, None)
            hi = cons.spec_float(row, 5, None)
            if lo is None or hi is None or not hi > lo:
                lo, hi = (850.0, 1150.0) if key == optimizer.ENTRY_COL[mill] else (700.0, 1050.0)
            c1, c2 = st.columns(2)
            band_lo = c1.number_input(f"{label} min (°C)", min_value=lo, max_value=hi,
                                      value=float(lo), step=10.0, key=f"opt_{key}_lo_{mill}")
            band_hi = c2.number_input(f"{label} max (°C)", min_value=lo, max_value=hi,
                                      value=float(hi), step=10.0, key=f"opt_{key}_hi_{mill}")
            if band_hi < band_lo:
                st.warning(f"{label}: max below min, using the full row band.")
                band_lo, band_hi = lo, hi
            return float(band_lo), float(band_hi)

        k = st.slider("required margin: k × 95% interval (non-marginal without overpower)",
                      min_value=0.5, max_value=2.0, value=1.0, step=0.1, key=f"opt_k_{mill}")

        if mill == "Plate":
            entry_range = band_inputs("FM_Temp_Before_Rolling", "FM entry temperature")
            finish_range = band_inputs("FM_Finish_Temp", "Finish rolling temperature")
            cooling_label = st.radio("Cooling", ["Air cool", "Laminar headers"], horizontal=True)
            cooling = "air" if cooling_label == "Air cool" else "laminar"
            headers_range = (4, 8)
            if cooling == "laminar":
                headers_range = st.slider("Laminar header count range", 0, 20, (4, 8), step=1,
                                          key=f"opt_hdr_{mill}")
            ct_range = None
        else:
            entry_range = band_inputs("Temp_Transfer_Bar_C", "Transfer bar temperature")
            finish_range = band_inputs("Temp_FT_Avg_C", "Finishing temperature")
            ct_range = band_inputs("Temp_CT_Top_C", "Coiling temperature")
            cooling = "rot"
            headers_range = (0, 0)
            st.caption("No header choice on the Steckel runout table: the coiling temperature "
                       "carries the cooling, applied symmetrically to top and bottom.")

        st.markdown('<div style="height:1rem"></div>', unsafe_allow_html=True)
        submitted = st.form_submit_button("Calculate", type="primary",
                                          use_container_width=True)

    # ---- idle path: replay the last submitted outcome, or do nothing ---------------------
    if not submitted:
        stored = st.session_state.get(result_key)
        if not stored:
            st.caption("Set the constraints, then press Calculate.")
        else:
            st.caption("Shown from your last calculation. Press Calculate to run again with "
                       "the current inputs.")
            _render_stored_result(mill, stored)
    else:
        _submit_and_render_optimizer(
            mill, raw, labels, chosen_spec, chosen_grade, thickness, rolling_type,
            slab_choice, auto_templates, chem_constraints, calc_mode, alpha,
            entry_range, finish_range, ct_range, cooling, headers_range, k, result_key,
        )

    _render_ladle_triage(mill, raw, thickness, k)
