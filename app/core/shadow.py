"""Digital shadow: how far the model's prediction sits from measured results, per property.

This tab does not train anything and it does not touch a model file. It scores a sheet of
schedules whose mechanical results have already been measured, takes the residual
``measured - predicted`` per property, and reports the median residual (the model's bias on
that route) plus its p10/p90 spread. When the sheet carries a ``Grade`` column the same
summary is produced per grade, which is where a systematic offset usually hides: one grade
family is read 15 MPa low, the rest are fine.

The calibration is computed by ``remote_jobs.update_shadow`` (Modal app ``hrcm-jobs`` when it
is configured, this process otherwise) and only when "Update shadow" is pressed. The result
is kept in ``st.session_state[f"shadow_{mill}"]`` so a rerun replays it instead of rescoring
the sheet, and "Load last calibration" reads the stored JSON back from the Modal volume.

Applying the bias is deliberately a session-only display: the "Preview corrected predictions"
checkbox adds the stored median residual to a table computed locally for the current sidebar
schedule and labels it display-only. No model, no other tab and no stored artifact changes,
because a bias measured on one grade family must not silently refit the whole route.

The tab itself is ``views/shadow.py``; this module is the calibration maths only.
"""

import importlib

import numpy as np
import pandas as pd


from core import remote_jobs  # noqa: E402
from core.mill_config import SPECS, TARGET_LABEL  # noqa: E402
try:
    importlib.reload(remote_jobs)
except Exception:  # noqa: BLE001
    pass


TEMPLATE_ID = "H-000001"
TEMPLATE_GRADE = "SAMPLE-GRADE"

GLOBAL_BIAS_OPTION = "Global route bias"


def template_frame(mill):
    """One blank row in the shape the calibrator reads.

    ``Heat_ID`` identifies the plate or coil, ``Grade`` is optional but unlocks the per-grade
    table, the SPECS columns are the sidebar inputs the scorer needs, and one ``Measured_<key>``
    column per property the route models is where the lab result goes. The measured cells are
    left empty on purpose: a pre-filled number would calibrate the model against itself.
    """
    row = {"Heat_ID": TEMPLATE_ID, "Grade": TEMPLATE_GRADE}
    for spec_row in SPECS[mill]:
        row[spec_row[1]] = float(spec_row[6])
    for target in TARGET_LABEL[mill]:
        row[f"Measured_{target}"] = np.nan
    return pd.DataFrame([row])


def template_bytes(mill):
    return template_frame(mill).to_csv(index=False).encode("utf-8")


def _summary_row(label, unit, summary, extra=None):
    """Format one residual summary dict into a display row with EWMA and drift status."""
    ewma_val = summary.get("ewma")
    drift_status = summary.get("drift_status")
    if drift_status is None and "drift_alert" in summary:
        drift_status = "DRIFT_ALERT" if summary["drift_alert"] else "STABLE"
    row = dict(extra) if extra else {}
    row.update({
        "Property": label,
        "Unit": unit,
        "Bias (median residual)": round(float(summary["bias"]), 2),
        "EWMA": round(float(ewma_val), 2) if ewma_val is not None else None,
        "p10": round(float(summary["p10"]), 2),
        "p90": round(float(summary["p90"]), 2),
        "n": int(summary["n"]),
        "Drift status": str(drift_status) if drift_status is not None else "—",
    })
    return row


def _calibration_table(mill, calibration):
    """One tidy row per property: median residual, EWMA, spread, and drift status."""
    labels = TARGET_LABEL[mill]
    rows = []
    for target, summary in (calibration or {}).items():
        label, unit = labels.get(target, (str(target), ""))
        rows.append(_summary_row(label, unit, summary, extra={"Key": str(target)}))
    if not rows:
        return pd.DataFrame()
    table = pd.DataFrame(rows)
    return table.reindex(table["Bias (median residual)"].abs().sort_values(ascending=False).index)


def _grade_table(mill, by_grade):
    """The same summary split by grade, when the uploaded sheet carried a Grade column."""
    labels = TARGET_LABEL[mill]
    rows = []
    for grade, block in (by_grade or {}).items():
        for target, summary in block.items():
            label, unit = labels.get(target, (str(target), ""))
            rows.append(_summary_row(label, unit, summary, extra={"Grade": str(grade)}))
    return pd.DataFrame(rows)


def _preview_scope_options(by_grade):
    """Preview bias scope choices: global route bias first, then sorted grades."""
    options = [GLOBAL_BIAS_OPTION]
    if by_grade:
        options.extend(sorted(str(grade) for grade in by_grade.keys()))
    return options


def _resolve_preview_calibration(calibration, by_grade, scope):
    """Return the calibration mapping and human-readable label for a preview scope."""
    if by_grade and scope and scope != GLOBAL_BIAS_OPTION:
        grade_map = {str(k): v for k, v in by_grade.items()}
        if scope in grade_map:
            return grade_map[scope], f"grade {scope}"
    return calibration, "global route"


def _build_preview_rows(labels, scored, active_calibration):
    """Build display-only corrected prediction rows from a scored single-row DataFrame."""
    rows = []
    for target, (label, unit) in labels.items():
        if target not in scored.columns:
            continue
        predicted = float(pd.to_numeric(scored[target], errors="coerce").iloc[0])
        summary = (active_calibration or {}).get(target)
        bias = float(summary["bias"]) if summary else 0.0
        rows.append({
            "Property": label,
            "Unit": unit,
            "Model": round(predicted, 2) if np.isfinite(predicted) else None,
            "Bias": round(bias, 2) if summary else None,
            "Corrected (display only)": (round(predicted + bias, 2)
                                         if np.isfinite(predicted) else None),
            "n": int(summary["n"]) if summary else 0,
        })
    return rows


