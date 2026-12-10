"""Specification check tab: gauge, chemistry and mechanical compliance against the GRP workbook."""

import streamlit as st

from core import scoring
from core import spec_checker as sc
from core.mill_config import SPECS
from views.theme import ACCENT
from views.ui import section


def view_spec_check(mill, raw, engine="Champion GBDT (Recommended)"):
    labels, lookup = sc.spec_grade_options()
    if not labels:
        st.error("No specifications could be loaded from specification-list/SPECIFICATION LIST.xlsx. "
                 "The workbook ships with the repository and is looked up relative to the app "
                 "package, so confirm the file is still at that path in this checkout; if you are "
                 "running a copied or deployed app, make sure the specification-list/ folder was "
                 "uploaded beside app/. Then rerun this tab.")
        return

    # Smart defaults: A 572 Gr 50 for plate, JIS G 3101 SS400 for coil.
    preferred_key = ("ASTMA57250" if mill == "Plate" else "JISG3101SS400")
    if sc.norm_key(preferred_key) not in map(sc.norm_key, labels):
        preferred = next((label for label in labels
                          if ("A 572" in label if mill == "Plate" else "JIS G 3101" in label)),
                         labels[0])
    else:
        preferred = next(label for label in labels if sc.norm_key(label) == preferred_key)

    c1, c3 = st.columns([4.3, 1.7], vertical_alignment="bottom")
    chosen_label = c1.selectbox("Specification + grade", labels,
                                index=labels.index(preferred), key=f"sc_sg_{mill}")
    chosen_spec, chosen_grade = lookup[chosen_label]

    t_key = "Plate_T_mm" if mill == "Plate" else "Coil_T_mm"
    thickness = float(raw.get(t_key, 16.0 if mill == "Plate" else 6.0))
    c3.markdown(f'<div style="padding-bottom:.4rem; font-size:13px; color:#4b5563;">Active Gauge: '
                f'<b style="font-family:monospace; color:#0b0d10;">{thickness:.1f} mm</b><br>'
                f'<span style="font-size:11px; color:{ACCENT}; font-weight:600;">Engine: {engine}</span></div>',
                unsafe_allow_html=True)

    preds = scoring.predict_selected_engine(mill, raw, engine)
    ind = scoring.physical(raw, mill)
    supplied = {row[1] for row in SPECS[mill]} | {"ce_iiw", "pcm"}
    eval_res = sc.evaluate_all(chosen_spec, chosen_grade, thickness, raw, preds, ind, mill,
                               available_keys=supplied)

    if not eval_res["matched"]:
        st.warning(eval_res.get("message", "No matching tier found."))
        return

    # Executive Summary Strip
    gauge_info = eval_res["gauge"]
    chem_info = eval_res["chemistry"]
    mech_info = eval_res["mechanical"]

    # Gauge verdict pill
    g_verdict = gauge_info["verdict"]
    g_pill_cls = "ok" if g_verdict == "COMPLIANT" else ("warn" if "WARN" in g_verdict else "bad")
    g_pill_text = "IN SPEC" if g_verdict == "COMPLIANT" else g_verdict.replace("_", " ")

    # Chem verdict pill
    c_status = chem_info["status"]
    c_pill_cls = "ok" if c_status == "ALL_PASS" else ("warn" if c_status == "PARTIAL_VERIFICATION" else "bad")
    if c_status == "ALL_PASS":
        c_pill_text = "ALL PASS"
    elif c_status == "PARTIAL_VERIFICATION":
        c_pill_text = f"PARTIAL: {len(chem_info.get('unverifiable', []))} NOT VERIFIABLE"
    else:
        c_pill_text = f"{chem_info['fail_count']} OUT OF SPEC"

    # Mech verdict pill
    m_status = mech_info["status"]
    if m_status == "COMPLIANT":
        m_pill_cls, m_pill_text = "ok", "COMPLIANT"
    elif m_status in ("MARGINAL_RISK", "PARTIAL_VERIFICATION"):
        m_pill_cls, m_pill_text = "warn", "MARGINAL RISK" if m_status == "MARGINAL_RISK" else "PARTIAL: IMPACT NOT VERIFIABLE"
    elif m_status == "NON_COMPLIANT":
        m_pill_cls, m_pill_text = "bad", "NON-COMPLIANT"
    elif m_status == "NOT_VERIFIABLE":
        m_pill_cls, m_pill_text = "warn", "NOT VERIFIABLE"
    else:
        m_pill_cls, m_pill_text = "neutral", "NO REQ SPECIFIED"

    st.markdown('<div class="breath"></div>', unsafe_allow_html=True)
    st.markdown(f"""
<div class="facts facts-text">
  <div>
    <span>Specification &amp; Type</span>
    <b>{chosen_spec} · Gr {chosen_grade} · {eval_res['spec_type']}</b>
  </div>
  <div>
    <span>Standard Gauge &amp; GRP Limit</span>
    <b>{thickness:.1f} mm</b><em><span class="pill {g_pill_cls}">{g_pill_text}</span></em>
  </div>
  <div>
    <span>Chemical Composition</span>
    <b>{chem_info['pass_count']} / {len(chem_info['active_checks'])} elements in spec</b><em><span class="pill {c_pill_cls}">{c_pill_text}</span></em>
  </div>
  <div>
    <span>Mechanical compliance</span>
    <b>{mech_info['pass_count']} requirements passed</b><em><span class="pill {m_pill_cls}">{m_pill_text}</span></em>
  </div>
</div>""", unsafe_allow_html=True)

    if gauge_info.get("message"):
        st.markdown(f'<div class="note">{gauge_info["message"]}</div>', unsafe_allow_html=True)

    # 1. Mechanical compliance table
    st.markdown('<div class="break"></div>', unsafe_allow_html=True)
    section("mechanical properties: compliance check")
    st.caption(f"Correlates {mill} ML predictions and 95% split-conformal prediction intervals against "
               f"{chosen_spec} Grade {chosen_grade} requirements. "
               f"A marginal risk indicates the point prediction passes but the 95% interval bound crosses the limit under process variance.")

    mech_checks = mech_info.get("checks", [])
    if mech_checks:
        m_rows = []
        for chk in mech_checks:
            verdict = chk["verdict"]
            if verdict == "NOT_VERIFIABLE":
                m_rows.append(f"""<tr>
                  <td class="name">{chk['property']} <span class="sub" style="margin-left:.4rem;">{chk.get('note', 'cannot be verified')}</span></td>
                  <td class="sub" style="font-weight:600; color:#374151;">{chk['req_label']}</td>
                  <td class="val" style="color:#6b7280;">—</td>
                  <td class="rng">—</td>
                  <td class="sub">—</td>
                  <td class="flag"><span class="pill warn">NOT VERIFIABLE</span></td>
                </tr>""")
                continue
            v_pill = "ok" if verdict == "COMPLIANT" else ("warn" if verdict == "MARGINAL_RISK" else "bad")
            v_label = "COMPLIANT" if verdict == "COMPLIANT" else ("MARGINAL RISK" if verdict == "MARGINAL_RISK" else "NON-COMPLIANT")
            sign = "+" if chk["margin"] >= 0 else ""
            m_rows.append(f"""<tr>
              <td class="name">{chk['property']} <span class="sub" style="margin-left:.4rem;">{chk['note']}</span></td>
              <td class="sub" style="font-weight:600; color:#374151;">{chk['req_label']}</td>
              <td class="val">{chk['pred']:.1f}<span class="unit">{chk['unit']}</span></td>
              <td class="rng">{chk['ci_low']:.1f} – {chk['ci_high']:.1f}</td>
              <td class="val" style="color:{'#065f46' if chk['margin']>=0 else '#991b1b'};">{sign}{chk['margin']:.1f}<span class="unit">{chk['unit']}</span></td>
              <td class="flag"><span class="pill {v_pill}">{v_label}</span></td>
            </tr>""")
        st.markdown(
            '<div class="card"><table class="ut">'
            '<thead><tr><th>property</th><th>standard requirement</th><th>predicted</th>'
            '<th>95% prediction interval</th><th>safety margin</th><th>verdict</th></tr></thead><tbody>'
            + "".join(m_rows) +
            '</tbody></table></div>',
            unsafe_allow_html=True,
        )
    else:
        st.info(f"No specific mechanical property limits specified for {chosen_spec} Grade {chosen_grade} in standard table.")

    # 2. Chemistry Verification Table
    st.markdown('<div class="break"></div>', unsafe_allow_html=True)
    section("chemical composition verification")
    st.caption("Active element limits specified for this standard. Trace unconstrained elements are summarized below.")

    active_chem = chem_info.get("active_checks", [])
    if active_chem:
        c_rows = []
        for ac in active_chem:
            c_status = ac["status"]
            c_pill = "ok" if c_status == "PASS" else "bad"
            min_str = f"{ac['min']:.3g} %" if ac['min'] is not None else "—"
            max_str = f"{ac['max']:.3g} %" if ac['max'] is not None else "—"
            margin_str = f"{ac['margin']:+.3g} %" if ac['margin'] is not None else "—"
            c_rows.append(f"""<tr>
              <td class="name">{ac['label']} <span class="sub" style="margin-left:.3rem;">{ac['notes']}</span></td>
              <td class="val">{ac['actual']:.3f}<span class="unit">%</span></td>
              <td class="rng">{min_str}</td>
              <td class="rng">{max_str}</td>
              <td class="sub" style="font-family:monospace; color:{'#065f46' if c_status=='PASS' else '#991b1b'};">{margin_str}</td>
              <td class="flag"><span class="pill {c_pill}">{c_status}</span></td>
            </tr>""")
        st.markdown(
            '<div class="card"><table class="ut">'
            '<thead><tr><th>element</th><th>schedule input</th><th>spec min</th><th>spec max</th>'
            '<th>headroom / margin</th><th>status</th></tr></thead><tbody>'
            + "".join(c_rows) +
            '</tbody></table></div>',
            unsafe_allow_html=True,
        )
    else:
        st.info("No chemical composition constraints listed for this standard tier.")

    # Unconstrained elements compact summary
    unconstrained = chem_info.get("unconstrained", [])
    if unconstrained:
        uncon_pills = " ".join([f'<span class="tag" style="margin:.15rem .2rem; background:#f9fafb;">{u["label"].split()[0]}: {u["actual"]:.3g}%</span>'
                                for u in unconstrained])
        st.markdown(f'<div style="margin-top:.6rem; font-size:11px; color:#6b7280;">Unconstrained trace inputs (no standard limit):<br>{uncon_pills}</div>',
                    unsafe_allow_html=True)

    unverifiable_chem = chem_info.get("unverifiable", [])
    if unverifiable_chem:
        names = ", ".join(u["label"] for u in unverifiable_chem)
        st.markdown(f'<div class="note">The standard states limits for {names}, but the '
                    f'{mill} schedule form does not carry that element, so the limit cannot be '
                    f'verified here. Enter it in an uploaded sheet or judge it at the ladle.',
                    unsafe_allow_html=True)

    # 3. Standard Notes & Footnotes Callout
    if eval_res.get("notes"):
        st.markdown('<div class="break"></div>', unsafe_allow_html=True)
        section("standard footnotes & technical notes")
        st.markdown(f'<div class="note" style="border-left-color:{ACCENT}; background:#fbfcfe; padding:.75rem .9rem; border-radius:0 4px 4px 0;">'
                    f'<b>Standard Notes (GRP.ST.QA.09):</b><br>{eval_res["notes"]}</div>',
                    unsafe_allow_html=True)
