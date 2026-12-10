"""Batch tab: score an uploaded sheet (local or Modal) and download the result."""

import io

import pandas as pd
import streamlit as st

from core import explainer
from core import remote_compute
from core import scoring
from core.mill_config import SPECS, spec_map
from views.ui import section


def template_bytes(mill):
    cols = [row[1] for row in SPECS[mill]]
    blank = pd.DataFrame([{c: row[6] for c, row in zip(cols, SPECS[mill])}])
    buf = io.BytesIO()
    blank.to_excel(buf, index=False, engine="openpyxl")
    return buf.getvalue()


def _upload_key(uploaded):
    """Stable identity for one uploaded file: its name, size and (when present) file_id.

    Used to decide whether a stored batch result still belongs to the sheet in the
    uploader: the same file keeps its table, any other file clears it.
    """
    parts = [str(getattr(uploaded, "name", "") or ""), str(getattr(uploaded, "size", "") or "")]
    file_id = getattr(uploaded, "file_id", None)
    if file_id:
        parts.append(str(file_id))
    return "|".join(parts)


def _batch_frame_notes(mill, frame):
    """Input-level notices for an uploaded sheet: rows outside the envelope, rows with no chemistry.

    Returned as (level, text) pairs so a rerun can replay the same warnings from session
    state without re-reading the sheet. Neither notice depends on the scores.
    """
    notes = []
    check_frame = frame
    tb_col = "TB_Thickness_mm" if mill == "Plate" else "TB_Thick_mm"
    gauge_col = "Plate_T_mm" if mill == "Plate" else "Coil_T_mm"
    if tb_col not in check_frame.columns and "TB_Ratio" in check_frame.columns and gauge_col in check_frame.columns:
        check_frame = frame.copy()
        check_frame[tb_col] = (
            pd.to_numeric(check_frame["TB_Ratio"], errors="coerce")
            * pd.to_numeric(check_frame[gauge_col], errors="coerce")
        )
    domain = explainer.get_applicability_domain().get(mill, {})
    if domain:
        outside = pd.Series(0, index=check_frame.index)
        for param, bounds in domain.items():
            if param not in check_frame.columns:
                continue
            p01, p99 = bounds.get("p01"), bounds.get("p99")
            if p01 is None or p99 is None:
                continue
            values = pd.to_numeric(check_frame[param], errors="coerce")
            outside = outside + ((values < p01) | (values > p99)).fillna(False).astype(int)
        ood_rows = int((outside > 0).sum())
        if ood_rows:
            notes.append(("warning", f"{ood_rows:,} of {len(frame):,} rows sit outside the "
                                     f"historical P01–P99 envelope on at least one input: those "
                                     f"predictions are extrapolation and should be read as such."))

    chem_cols = [c for c in frame.columns if c.startswith("Chem_")]
    if chem_cols:
        blank_chem = int(frame[chem_cols].isna().all(axis=1).sum())
        if blank_chem:
            notes.append(("warning", f"{blank_chem:,} row(s) carry no chemistry at all: every "
                                     f"element was imputed, so those predictions describe a "
                                     f"hypothetical heat, not one you measured. Fill the "
                                     f"chemistry columns before certifying anything."))
    return notes


def _render_batch_notes(notes):
    for level, text in notes or []:
        if level == "warning":
            st.warning(text)
        else:
            st.info(text)


def _render_batch_result(mill, stored, replay):
    """Render a stored batch outcome: source caption, warnings, preview and download."""
    st.caption(f"{stored['n_rows']:,} rows · Scoring engine: {stored.get('engine', '')}")
    st.caption(remote_compute.source_label(stored.get("source", "local")))
    if replay:
        st.caption("Shown from this upload's last calculation. Press Calculate scores to "
                   "re-score it.")
    _render_batch_notes(stored.get("notes"))
    table = stored["table"]
    st.dataframe(table.head(200), use_container_width=True, height=320)
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        table.to_excel(writer, index=False, sheet_name="scored")
    st.download_button("Download scored sheet", buf.getvalue(),
                       file_name=f"{mill.lower()}_scored.xlsx", type="primary",
                       key=f"batch_dl_{mill}")


def view_batch(mill, engine="Champion GBDT (Recommended)"):
    """Score an uploaded sheet, and only when the operator asks for it.

    The upload is validated as soon as it arrives, but nothing is scored until the
    "Calculate scores" button is pressed: batch scoring is the heavy calculation on this
    tab and, with Modal configured, a paid one. The scored table and its source are kept
    in st.session_state[f"batch_result_{mill}"] keyed by the upload, so a rerun replays the
    table instead of re-scoring it, and a different upload clears it.
    """
    section("upload a schedule")
    st.markdown('<div class="note">Download the template, fill one row per plate or coil, upload it '
                'back. Every row is scored through the same feature module the simulator uses.</div>',
                unsafe_allow_html=True)
    a, b = st.columns([1, 3], vertical_alignment="bottom")
    a.download_button("Download template (.xlsx)", template_bytes(mill),
                      file_name=f"{mill.lower()}_template.xlsx", use_container_width=True)
    uploaded = b.file_uploader("Filled sheet", type=["xlsx", "csv"], key=f"up_{mill}",
                               label_visibility="collapsed")
    state_key = f"batch_result_{mill}"
    if uploaded is None:
        st.session_state.pop(state_key, None)
        return

    upload_key = _upload_key(uploaded)
    stored = st.session_state.get(state_key)
    if stored is not None and stored.get("upload_key") != upload_key:
        st.session_state.pop(state_key, None)
        stored = None

    clicked = st.button("Calculate scores", type="primary", key=f"batch_go_{mill}")
    if not clicked and stored is not None:
        _render_batch_result(mill, stored, replay=True)
        return

    frame = (pd.read_excel(uploaded) if uploaded.name.lower().endswith("xlsx")
             else pd.read_csv(uploaded))
    st.caption(f"{len(frame):,} rows read · Scoring engine: {engine}")
    missing_inputs = [row[1] for row in SPECS[mill] if row[1] not in frame.columns]
    if missing_inputs:
        st.error("These input columns are missing from the sheet: "
                 + ", ".join(missing_inputs)
                 + ". Download the template for the exact headers: scoring would otherwise "
                   "substitute defaults without telling you.")
        return
    if len(frame) > 20000:
        st.error(f"{len(frame):,} rows is above the 20,000-row limit; split the sheet and "
                 "upload twice so the browser does not run out of memory.")
        return
    notes = _batch_frame_notes(mill, frame)

    if not clicked:
        _render_batch_notes(notes)
        st.caption("Nothing is scored until you press Calculate scores.")
        return

    try:
        where = " on Modal" if remote_compute.remote_ready() else ""
        with st.spinner(f"Scoring {len(frame):,} rows{where}..."):
            scored, source = remote_compute.score_batch(mill, frame, engine=engine)
    except Exception as exc:
        st.error(f"Scoring failed: {type(exc).__name__}: {exc}")
        st.markdown('<div class="note">To recover, check in order: <b>1.</b> every column header '
                    'matches the downloaded template exactly (headers, units and spelling — '
                    'scoring substitutes defaults silently for anything it cannot find); '
                    '<b>2.</b> every numeric cell holds a plain number, with no thousand '
                    'separators, units or text such as "hot" left in; <b>3.</b> the sheet stays '
                    'under the 20,000-row limit and the gauges and temperatures sit inside the '
                    'mill\'s permitted bands. Fix the offending rows and upload again.</div>',
                    unsafe_allow_html=True)
        return
    table = pd.concat([frame[[c for c in frame.columns if c in spec_map(mill)]].reset_index(drop=True),
                       scored.add_prefix("pred_").reset_index(drop=True)], axis=1)
    for key in scored.columns:
        half = scoring.get_target_interval_half(mill, key)
        table[f"pred_{key}_lo"] = (table[f"pred_{key}"] - half).round(2)
        table[f"pred_{key}_hi"] = (table[f"pred_{key}"] + half).round(2)

    stored = {"upload_key": upload_key, "table": table, "notes": notes,
              "n_rows": int(len(frame)), "source": source, "engine": engine}
    st.session_state[state_key] = stored
    _render_batch_result(mill, stored, replay=False)
