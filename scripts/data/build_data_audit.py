"""Build models/data_audit.json: the governance numbers the Diagnostics tab shows.

Two sections, kept apart on purpose:

* "as trained" — the split and scores the shipped artifacts were actually fitted
  with, during the 2026-12 campaign. Recorded from that campaign's reports and
  training log; re-deriving them from today's cleaned tables would misstate the
  models, because the tables have since been sanitised.
* "current" — what the cleaned tables contain right now: usable rows, unique
  melts, and the sanitising pass counts read from reports/sanitise_log.csv.

    python scripts/data/build_data_audit.py
"""

import json
import os
import sys
from datetime import date

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
APP_DIR = os.path.join(ROOT, "app")
sys.path.insert(0, APP_DIR)

from core import training_stats as ts  # noqa: E402

OUT = os.path.join(ROOT, "models", "data_audit.json")

CSV = {
    "Plate": os.path.join(ROOT, "Plate", "csv", "plate_rolling_2026_cleaned.csv"),
    "HRC": os.path.join(ROOT, "HRC", "csv", "steckel_mill_cleaned.csv"),
}
LOG = {
    "Plate": os.path.join(ROOT, "Plate", "reports", "sanitise_log.csv"),
    "HRC": os.path.join(ROOT, "HRC", "reports", "sanitise_log.csv"),
}
INGEST_LOG = {
    "Plate": os.path.join(ROOT, "Data Training", "ingest_logs", "plate_sanitise_log.csv"),
    "HRC": os.path.join(ROOT, "Data Training", "ingest_logs", "hrc_sanitise_log.csv"),
}
LEADERBOARD = {
    "Plate": os.path.join(ROOT, "Plate", "reports", "tuning_and_ensemble_leaderboard.csv"),
    "HRC": os.path.join(ROOT, "HRC", "reports", "hrc_tuning_leaderboard.csv"),
}

TARGET_COLUMNS = {
    "Plate": {
        "YS_BN": "YS_Before_N_MPa", "TS_BN": "TS_Before_N_MPa", "EL_BN": "EL_Before_N_pct",
        "YS_AN": "YS_After_N_MPa", "TS_AN": "TS_After_N_MPa", "EL_AN": "EL_After_N_pct",
        "Impact_0C": "Impact_0C_E_Avg_J", "Impact_m20C": "Impact_m20C_E_Avg_J",
        "Impact_m40C": "Impact_m40C_E_Avg_J", "Z_Test": "Z_Test_Avg_pct",
    },
    "HRC": {"YS_BN": "YS_BN_MPa", "TS_BN": "TS_BN_MPa", "EL_BN": "EL_BN_pct"},
}

# Recorded at training time (2026-12 campaign). The reports only carry the Samples
# column — total usable rows on Plate, holdout rows on HRC — so the split breakdown
# below is carried verbatim from that campaign's training log rather than re-derived.
RECORDED_AT_TRAINING = {
    "Plate": {
        "heats_total": 1897, "heats_train": 1517, "heats_holdout": 380,
        "targets": {
            "YS_BN": {"train_rows": 7365, "holdout_rows": 1769, "usable_rows": 9134, "holdout_heats": 380},
            "TS_BN": {"train_rows": 7363, "holdout_rows": 1771, "usable_rows": 9134, "holdout_heats": 380},
            "EL_BN": {"train_rows": 7367, "holdout_rows": 1741, "usable_rows": 9108, "holdout_heats": 380},
            "YS_AN": {"train_rows": 593, "holdout_rows": 167, "usable_rows": 760, "holdout_heats": 30},
            "TS_AN": {"train_rows": 592, "holdout_rows": 167, "usable_rows": 759, "holdout_heats": 30},
            "EL_AN": {"train_rows": 592, "holdout_rows": 167, "usable_rows": 759, "holdout_heats": 30},
            "Impact_0C": {"train_rows": 1012, "holdout_rows": 284, "usable_rows": 1296, "holdout_heats": 91},
            "Impact_m20C": {"train_rows": 386, "holdout_rows": 114, "usable_rows": 500, "holdout_heats": 35},
            "Impact_m40C": {"train_rows": 170, "holdout_rows": 39, "usable_rows": 209, "holdout_heats": 15},
            "Z_Test": {"train_rows": 342, "holdout_rows": 95, "usable_rows": 437, "holdout_heats": 31},
        },
    },
    "HRC": {
        "heats_total": 3942, "heats_train": 3153, "heats_holdout": 789,
        "targets": {
            "YS_BN": {"train_rows": 8156, "holdout_rows": 2072, "usable_rows": 10228, "holdout_heats": 789},
            "TS_BN": {"train_rows": 8155, "holdout_rows": 2071, "usable_rows": 10226, "holdout_heats": 789},
            "EL_BN": {"train_rows": 8155, "holdout_rows": 2070, "usable_rows": 10225, "holdout_heats": 789},
        },
    },
}

SPLIT_METHOD = "GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42) on the normalised Heat_ID"
SAMPLES_SEMANTICS = {
    "Plate": "leaderboard Samples = usable rows for that target",
    "HRC": "leaderboard Samples = holdout rows for that target",
}


def sanitise_counts(mill):
    """Cells repaired vs blanked, from the sanitising audit trail."""
    counts = {"cells_rescaled": 0, "cells_blanked": 0, "log_found": False}
    path = LOG[mill] if os.path.exists(LOG[mill]) else INGEST_LOG[mill]
    if not os.path.exists(path):
        return counts
    try:
        log = pd.read_csv(path)
    except (OSError, ValueError):
        return counts
    counts["log_found"] = True
    reasons = log.get("reason", pd.Series(dtype=str)).astype(str)
    counts["cells_rescaled"] = int(reasons.str.startswith("decimal shift").sum())
    counts["cells_blanked"] = int((reasons == "out of bounds").sum())
    return counts


def current_targets(table, mill):
    out = {}
    for key, column in TARGET_COLUMNS[mill].items():
        if column not in table.columns:
            continue
        values = ts._numeric(table[column])
        rows = int(values.notna().sum())
        heats = int(table.loc[values.notna(), "Heat_ID"].nunique()) if "Heat_ID" in table.columns else None
        if rows:
            out[key] = {"usable_rows": rows, "unique_heats": heats}
    return out


def leaderboard_scores(mill):
    scores = {}
    try:
        lb = pd.read_csv(LEADERBOARD[mill])
    except (OSError, ValueError):
        return scores
    for _, row in lb.iterrows():
        entry = {}
        for source, target in (("Samples", "report_samples"),
                               ("Final_Val_R2", "val_r2"),
                               ("Final_Val_RMSE", "val_rmse"),
                               ("Val_HitRate_20MPa", "hit_rate"),
                               ("Val_HitRate_Tol", "hit_rate")):
            if source in lb.columns and pd.notna(row.get(source)):
                entry[target] = float(row[source])
        if entry:
            scores[row["Target"]] = entry
    return scores


def build(mill):
    table = ts.load_table(mill)
    if table.empty:
        print(f"  {mill}: no cleaned table, skipped")
        return None

    recorded = RECORDED_AT_TRAINING[mill]
    scores = leaderboard_scores(mill)
    as_trained_targets = {}
    for key, split in recorded["targets"].items():
        entry = dict(split)
        entry.update({k: v for k, v in scores.get(key, {}).items()})
        as_trained_targets[key] = entry

    counts = sanitise_counts(mill)
    heats = int(table["Heat_ID"].nunique()) if "Heat_ID" in table.columns else None

    return {
        "split_method": SPLIT_METHOD,
        "as_trained": {
            "note": "recorded at training time (2026-12 campaign); do not refresh from the "
                    "cleaned tables, which have since been sanitised",
            "heats_total": recorded["heats_total"],
            "heats_train": recorded["heats_train"],
            "heats_holdout": recorded["heats_holdout"],
            "targets": as_trained_targets,
        },
        "current": {
            "ingested_rows": int(len(table)) + counts_ingested_note(mill)[0] + NO_CHEMISTRY_REMOVED[mill],
            "duplicate_rows_removed": counts_ingested_note(mill)[0],
            "no_chemistry_rows_removed": NO_CHEMISTRY_REMOVED[mill],
            "usable_rows": int(len(table)),
            "unique_heats": heats,
            "cells_rescaled": counts["cells_rescaled"],
            "cells_blanked": counts["cells_blanked"],
            "sanitise_log_found": counts["log_found"],
            "targets": current_targets(table, mill),
        },
        "samples_semantics": SAMPLES_SEMANTICS[mill],
    }


# Rows the 2026-12 ingest removed before the cleaned CSV was written, recorded here because the
# CSV no longer contains them: exact duplicate records, and tested rows with no chemistry at all.
DUPLICATES_REMOVED = {"Plate": 4, "HRC": 1182}
NO_CHEMISTRY_REMOVED = {"Plate": 41, "HRC": 323}


def counts_ingested_note(mill):
    """(duplicates_removed, ) — kept as its own helper so the manifest stays explicit."""
    return DUPLICATES_REMOVED[mill],


def main():
    bundle = {"generated": date.today().isoformat(),
              "ingested_rows_recorded": {"Plate": 27613, "HRC": 20611}}
    for mill in ("Plate", "HRC"):
        payload = build(mill)
        if payload:
            bundle[mill] = payload
            cur = payload["current"]
            print(f"  {mill}: usable {cur['usable_rows']:,} rows / {cur['unique_heats']:,} melts, "
                  f"{cur['cells_rescaled']} cells rescaled, {cur['cells_blanked']} blanked, "
                  f"{cur['duplicate_rows_removed']} duplicates removed")

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(bundle, fh, separators=(",", ":"))
    print(f"written: {OUT} ({os.path.getsize(OUT) / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
