"""Retrain tab: in-app refit on an uploaded sheet and the refit log."""

import io
import json
import os
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st

from core import model_loader as ml
from core import paths
from core import scoring
from core import training_workbook as tw
from core.mill_config import SPECS, spec_map
from views.ui import prune_stale_widget_key, section


LOG_PATH = os.path.join(paths.APP_DIR, "training_log.json")


def retrain_template_bytes(mill):
    """The older flat template: an id, the mill's raw inputs, and one measured column.

    Still accepted by the reader; the campaign-layout template is ``tw.training_template_bytes``."""
    cols = ["Heat_ID"] + [row[1] for row in SPECS[mill]] + ["Measured"]
    row = {"Heat_ID": "HEAT-0001", "Measured": ""}
    row.update({row_[1]: row_[6] for row_ in SPECS[mill]})
    buf = io.BytesIO()
    pd.DataFrame([row], columns=cols).to_excel(buf, index=False, engine="openpyxl")
    return buf.getvalue()


@st.cache_data(show_spinner="Reading the workbook (a full campaign takes a few seconds)...",
               max_entries=2)
def read_sheet(mill, name, data):
    """Cached on the uploaded bytes: a widget change reruns the page, not the 20 MB parse."""
    return tw.read_training_sheet(mill, data, name)


def read_log():
    try:
        with open(LOG_PATH, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return []


def append_log(entry):
    rows = read_log()
    rows.append(entry)
    try:
        with open(LOG_PATH, "w", encoding="utf-8") as fh:
            json.dump(rows, fh, indent=1)
    except Exception:
        pass          # a read-only container still keeps the session copy
    st.session_state["train_log"] = rows
    return rows


def log_table(rows, key):
    if not rows:
        st.caption("No refits logged yet on this instance.")
        return
    frame = pd.DataFrame(rows[-12:])[["when", "mill", "target", "model", "rows", "melts",
                                      "r2", "rmse", "split"]]
    st.dataframe(frame.iloc[::-1], use_container_width=True, hide_index=True)
    st.download_button("Download training log (CSV)", frame.to_csv(index=False).encode(),
                       file_name="training_log.csv", key=f"logdl_{key}")
    st.caption("The log file lives beside the app, which is read-only on Streamlit Cloud: "
               "there the history is session-only. Download the CSV to keep it.")


def view_retrain(mill):
    section("refit from your own sheet")
    st.markdown('<div class="note">The shipped models are baked artefacts, not incrementally trainable: '
                'a stacking ensemble cannot be fine-tuned by feeding it more rows. What this does '
                'instead is honest: it refits a fresh model for one property from your sheet, using '
                'the same feature module and a melt-grouped holdout.</div>', unsafe_allow_html=True)
    cfg = tw.LAYOUT[mill]
    st.caption(f"Upload the plant's campaign workbook as it is (sheet '{cfg['sheet']}'; "
               f"{cfg['where']}). Columns are found by their group and header, repeated rows and "
               "decimal-shift typos are repaired, and each property is fitted on the rows that were "
               "actually tested. A one-row-per-sample table (the flat template) also works.")

    tl, tf, tr = st.columns([1.1, 1, 2.6], vertical_alignment="bottom")
    tl.download_button("Download campaign template (.xlsx)", tw.training_template_bytes(mill),
                       file_name=f"{mill.lower()}_campaign_template.xlsx", use_container_width=True,
                       key=f"rttpl_{mill}")
    tf.download_button("Flat template", retrain_template_bytes(mill),
                       file_name=f"{mill.lower()}_retrain_template.xlsx", use_container_width=True,
                       key=f"rtflat_{mill}")
    up = tr.file_uploader("Campaign workbook or flat sheet", type=["xlsx", "csv"],
                          key=f"rt_{mill}", label_visibility="collapsed")
    if up is None:
        section("refit log")
        log_table(st.session_state.get("train_log") or read_log(), mill)
        return
    try:
        frame, info = read_sheet(mill, up.name, up.getvalue())
    except ValueError as exc:
        st.error(str(exc))
        return
    if len(frame) > 50000:
        st.error(f"{len(frame):,} rows is above the 50,000-row limit for an in-browser refit; "
                 "train on Modal instead.")
        return
    for line in tw.summary_lines(info):
        st.caption(line)
    if info["format"] == "campaign":
        with st.expander("What was repaired, and what each property has"):
            if info["repairs"]:
                st.dataframe(pd.DataFrame({"repair": list(info["repairs"]),
                                           "cells": list(info["repairs"].values())}),
                             hide_index=True, use_container_width=True)
            if info["sparse_inputs"]:
                st.caption("Inputs blank on more than a fifth of the usable rows (the feature module "
                           "substitutes its default there): "
                           + ", ".join(f"{k} {v:.0%}" for k, v in info["sparse_inputs"].items()))
    options = [m["column"] for m in info["measured"]]
    meta = {m["column"]: m for m in info["measured"]}

    def measured_name(col):
        m = meta[col]
        unit = f" ({m['unit']})" if m["unit"] else ""
        return f"{m['label']}{unit} · {m['tested']:,} tested"

    if not options:
        st.error("The sheet has no column besides the mill's inputs to use as the measured property.")
        return
    prune_stale_widget_key(f"rt_col_{mill}", options)
    c1, c2, c3 = st.columns(3, vertical_alignment="bottom")
    target = c1.selectbox("Measured column", options, key=f"rt_col_{mill}", format_func=measured_name)
    family = c2.selectbox("Model", ["Ridge", "Random forest", "XGBoost"], key=f"rt_fam_{mill}")
    test_share = c3.slider("Holdout share", .1, .4, .2, step=.05, key=f"rt_ts_{mill}")

    if not st.button("Refit", type="primary", key=f"rt_go_{mill}"):
        st.caption(f"{len(frame):,} rows · target `{target}` · {len(spec_map(mill))} input columns")
        return

    y = pd.to_numeric(frame[target], errors="coerce")
    # production logs carry decimal shifts; a single 41,000 MPa entry would wreck the R2
    lowered = target.lower()
    if "pct" in lowered or lowered.startswith("el"):
        lo, hi = 0.0, 70.0
    elif "impact" in lowered or "charpy" in lowered:
        lo, hi = 0.0, 500.0
    else:
        lo, hi = 100.0, 1500.0
    plausible = y.between(lo, hi)
    dropped = int((y.notna() & ~plausible).sum())
    ok = y.notna() & plausible
    if dropped:
        st.caption(f"{dropped} measured values fell outside {lo:g}–{hi:g} and were dropped.")
    if ok.sum() < 120:
        st.error(f"Only {int(ok.sum())} usable measured rows: too few to hold anything out.")
        return
    X = scoring.feature_matrix(mill, scoring.prepare_frame(mill, frame.loc[ok])).fillna(0.0)
    y = y[ok]
    groups = frame.loc[ok, "Heat_ID"] if "Heat_ID" in frame else pd.Series(np.arange(ok.sum()))

    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import GroupShuffleSplit, train_test_split
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from xgboost import XGBRegressor

    if groups.nunique() > 50:
        tr, te = next(GroupShuffleSplit(n_splits=1, test_size=test_share, random_state=42)
                      .split(X, y, groups))
        split_note = f"grouped by Heat_ID · {groups.nunique():,} melts"
    else:
        tr, te = train_test_split(np.arange(len(y)), test_size=test_share, random_state=42)
        split_note = "random row split (no usable melt id)"

    model = {"Ridge": make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 20))),
             "Random forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=2,
                                                    n_jobs=-1, random_state=42),
             "XGBoost": XGBRegressor(n_estimators=500, max_depth=5, learning_rate=.04,
                                     subsample=.85, colsample_bytree=.85, tree_method="hist",
                                     n_jobs=-1, random_state=42)}[family]
    with st.spinner("Fitting model..."):
        model.fit(X.iloc[tr], y.iloc[tr])
        pred = model.predict(X.iloc[te])
        r2 = 1 - ((y.iloc[te] - pred) ** 2).sum() / ((y.iloc[te] - y.iloc[te].mean()) ** 2).sum()
        rmse = float(np.sqrt(((y.iloc[te] - pred) ** 2).mean()))

    m1, m2, m3 = st.columns(3)
    m1.metric("holdout R²", f"{r2:.3f}")
    m2.metric("holdout RMSE", f"{rmse:.2f}")
    m3.metric("rows", f"{len(y):,}", delta=split_note, delta_color="off")
    lb = ml.get_leaderboard_data(mill)
    key = tw.target_key(mill, target)          # the shipped model for the SAME property, if any
    ref_r2 = None
    if key and not lb.empty and "Target" in lb.columns:
        ref_row = lb[lb["Target"] == key]
        if not ref_row.empty and "Final_Val_R2" in ref_row.columns and pd.notna(ref_row["Final_Val_R2"].values[0]):
            ref_r2 = float(ref_row["Final_Val_R2"].values[0])
    if ref_r2 is not None:
        st.markdown(f'<div class="note">Compared against the shipped model for this route: '
                    f'R² {ref_r2:.3f} '
                    f'on the campaign holdout. Different data, so read the pair as a sanity check, '
                    f'not a contest.</div>', unsafe_allow_html=True)

    import joblib
    buf = io.BytesIO()
    joblib.dump({"model": model, "feature_names": list(X.columns), "target": target,
                 "mill": mill, "holdout_r2": float(r2)}, buf)
    append_log({"when": datetime.now().strftime("%Y-%m-%d %H:%M"), "mill": mill,
                "target": target, "model": family, "rows": int(len(y)),
                "melts": int(groups.nunique()), "r2": round(float(r2), 3),
                "rmse": round(float(rmse), 2), "split": split_note})

    st.download_button("Download fitted model (.joblib)", buf.getvalue(),
                       file_name=f"{mill.lower()}_{target}_refit.joblib", type="primary")

    section("refit log")
    log_table(read_log(), mill)
