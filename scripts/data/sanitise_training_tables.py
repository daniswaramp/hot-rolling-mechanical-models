"""Sanitise the cleaned training tables.

The ETL exports what the mill logged, including decimal-shift typos: finishing
temperatures of 7778 or 893897 C, a tensile of 32 MPa, heats typed once as "123456" and once as
"123456.0", chemistry rows that are all zeros. Training already repairs the decimal shifts via
PHYSICAL_BOUNDS, but the CSV itself - which the sidebar statistics and any refit read - still
carries them. This module is the one place where cells are repaired. The rules, in order:

 1. Heat_ID is normalised (strip, upper-case, drop a trailing ".0"). Without this the same melt is
    two groups and a grouped split leaks it across train and validation.
 2. Exact duplicate rows are dropped.
 3. Every numeric column in the route's PHYSICAL_BOUNDS is rescaled by 100 / 10 / 1000 when that
    lands inside the band, otherwise blanked. Two columns are exempt: Plate_T_mm is blanked rather
    than rescaled (a 170 mm plate is a typo or a slab, not 17 mm) and TB_Ratio is recomputed in
    rule 6 instead. Coiling temperatures of 0 fall out here (0 is below the band) and become blank.
 4. A row whose chemistry is missing (C or Mn blank/zero) takes the chemistry of another row of the
    SAME heat when one exists (median of that heat's valid rows). The feature modules would
    otherwise fill 0.0 (coil) or a default grade (plate) without saying so.
 5. Strength consistency: YS >= TS blanks YS (plate: also YS/TS < 0.45; coil: blanks YS and TS,
    as HRC/script/ml/data_prep does).
 6. Plate only: TB_Ratio is recomputed as TB_Thickness_mm / Plate_T_mm when it is missing or
    outside (1.0, 8.0).
 7. Rows that carry a test result but still have no chemistry are dropped (nothing to learn from).

Every change goes to an audit log. The log carries batch identifiers, so it is written to a
git-ignored place by the ingest script (Data Training/ingest_logs); when this file is run on its own
the log goes to `<route>/reports/sanitise_log.csv`, which is NOT ignored - keep it out of commits.
Running it twice gives the same table.

    python scripts/data/sanitise_training_tables.py --mill Plate [--dry-run]
    python scripts/data/sanitise_training_tables.py --mill Both
"""

import argparse
import importlib.util
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ROUTES = {
    "Plate": {
        "csv": os.path.join(ROOT, "Plate", "csv", "plate_rolling_2026_cleaned.csv"),
        "config": os.path.join(ROOT, "Plate", "script", "ml", "config.py"),
        "log": os.path.join(ROOT, "Plate", "reports", "sanitise_log.csv"),
        "id_cols": ("Batch_ID", "Slab_ID", "Heat_ID"),
        "tested": ("YS_Before_N_MPa", "TS_Before_N_MPa", "EL_Before_N_pct", "YS_After_N_MPa",
                   "TS_After_N_MPa", "EL_After_N_pct", "Impact_0C_E_Avg_J",
                   "Impact_m20C_E_Avg_J", "Impact_m40C_E_Avg_J", "Z_Test_Avg_pct"),
        "no_rescale": ("Plate_T_mm",),
        "skip_bounds": ("TB_Ratio",),
        "ys_ts_pairs": (("YS_Before_N_MPa", "TS_Before_N_MPa"), ("YS_After_N_MPa", "TS_After_N_MPa")),
        "ys_ts_blank_both": False,
        "min_ys_ts": 0.45,
    },
    "HRC": {
        "csv": os.path.join(ROOT, "HRC", "csv", "steckel_mill_cleaned.csv"),
        "config": os.path.join(ROOT, "HRC", "script", "ml", "config.py"),
        "log": os.path.join(ROOT, "HRC", "reports", "sanitise_log.csv"),
        "id_cols": ("Coil_No", "Heat_ID"),
        "tested": ("YS_BN_MPa", "TS_BN_MPa", "EL_BN_pct"),
        "no_rescale": (),
        "skip_bounds": (),
        "ys_ts_pairs": (("YS_BN_MPa", "TS_BN_MPa"),),
        "ys_ts_blank_both": True,
        "min_ys_ts": None,
    },
}

TARGET_TOKENS = ("YS_", "TS_", "EL_", "Impact_", "Z_Test")
TB_RATIO_RANGE = (1.0, 8.0)


def load_bounds(config_path):
    spec = importlib.util.spec_from_file_location("route_ml_config", config_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return dict(module.PHYSICAL_BOUNDS)


def rescale(value, lo, hi, allow_rescale=True):
    """The rule training uses: try /100, /10, /1000; blank if none lands in band."""
    if lo <= value <= hi:
        return value, ""
    if allow_rescale:
        for divisor, reason in ((100.0, "decimal shift /100"), (10.0, "decimal shift /10"),
                                (1000.0, "decimal shift /1000")):
            if lo <= value / divisor <= hi:
                return value / divisor, reason
    return np.nan, "out of bounds"


def normalise_heat_id(series):
    """Strip, upper-case and drop a trailing '.0' so '123456' and '123456.0' are one melt."""
    text = series.astype("string").str.strip().str.upper()
    text = text.str.replace(r"\.0+$", "", regex=True)
    return text.where(text.notna() & (text != "") & (text != "NAN"))


def _chem_columns(df):
    return [c for c in df.columns if c.startswith("Chem_")]


def _missing_chem(df):
    c = pd.to_numeric(df.get("Chem_C"), errors="coerce")
    mn = pd.to_numeric(df.get("Chem_Mn"), errors="coerce")
    return ~((c > 0) & (mn > 0))


def sanitise_frame(mill, df, bounds=None):
    """Apply the repair rules to a frame. Returns (frame, audit rows, aggregate stats)."""
    spec = ROUTES[mill]
    bounds = dict(bounds) if bounds is not None else load_bounds(spec["config"])
    df = df.copy()
    ids = next((c for c in spec["id_cols"] if c in df.columns), None)
    stats = {"rows_in": int(len(df))}
    log = []

    def record(idx, column, old, new, reason):
        log.append({"row_index": int(idx), "record_id": df.at[idx, ids] if ids else None,
                    "column": column, "old_value": old, "new_value": new, "reason": reason})

    # 1. Heat_ID
    if "Heat_ID" in df.columns:
        raw = df["Heat_ID"]
        stats["heat_raw_distinct"] = int(raw.nunique(dropna=True))
        df["Heat_ID"] = normalise_heat_id(raw).astype(object)
        stats["heat_distinct"] = int(df["Heat_ID"].nunique(dropna=True))
        stats["heat_missing_rows"] = int(df["Heat_ID"].isna().sum())

    # 2. exact duplicates
    stats["duplicates_dropped"] = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)

    # 3. physical bounds
    per_column = {}
    target_loss = {}
    for column, (lo, hi) in bounds.items():
        if column not in df.columns or column in spec["skip_bounds"]:
            continue
        numeric = pd.to_numeric(df[column], errors="coerce")
        present = df[column].notna()
        if present.sum() == 0 or numeric[present].notna().mean() < 0.90:
            per_column[column] = {"checked": 0, "rescaled": 0, "blanked": 0, "note": "non-numeric"}
            continue
        checked = int(numeric.notna().sum())
        bad = numeric.notna() & ((numeric < lo) | (numeric > hi))
        rescaled = blanked = 0
        allow = column not in spec["no_rescale"]
        for idx in numeric.index[bad]:
            value = float(numeric.at[idx])
            fixed, reason = rescale(value, lo, hi, allow)
            if reason == "out of bounds":
                blanked += 1
            else:
                rescaled += 1
            record(idx, column, value, fixed, reason)
            df.at[idx, column] = fixed
        per_column[column] = {"checked": checked, "rescaled": rescaled, "blanked": blanked}
        if any(column.startswith(t) for t in TARGET_TOKENS):
            target_loss[column] = blanked / checked if checked else 0.0
    stats["columns"] = per_column
    stats["target_blank_fraction"] = target_loss

    # 4. chemistry from the same heat
    chem = _chem_columns(df)
    miss = _missing_chem(df)
    stats["chem_missing_rows"] = int(miss.sum())
    stats["chem_filled_from_heat"] = 0
    if chem and "Heat_ID" in df.columns:
        good = ~miss & df["Heat_ID"].notna()
        donor = df.loc[good].groupby("Heat_ID")[chem].median()
        fill_rows = miss & df["Heat_ID"].notna() & df["Heat_ID"].isin(donor.index)
        for idx in df.index[fill_rows]:
            values = donor.loc[df.at[idx, "Heat_ID"]]
            for column in chem:
                old = df.at[idx, column]
                new = values[column]
                if not (pd.isna(old) and pd.isna(new)) and old != new:
                    record(idx, column, old, new, "chemistry taken from the same heat")
                df.at[idx, column] = new
        stats["chem_filled_from_heat"] = int(fill_rows.sum())
        miss = _missing_chem(df)

    # 5. strength consistency
    n_inconsistent = 0
    for ys, ts in spec["ys_ts_pairs"]:
        if ys not in df.columns or ts not in df.columns:
            continue
        y = pd.to_numeric(df[ys], errors="coerce")
        t = pd.to_numeric(df[ts], errors="coerce")
        bad = y.notna() & t.notna() & (y >= t)
        if spec["min_ys_ts"]:
            bad = bad | (y.notna() & t.notna() & (y / t < spec["min_ys_ts"]))
        for idx in df.index[bad]:
            record(idx, ys, df.at[idx, ys], np.nan, "YS inconsistent with TS")
            df.at[idx, ys] = np.nan
            if spec["ys_ts_blank_both"]:
                record(idx, ts, df.at[idx, ts], np.nan, "YS inconsistent with TS")
                df.at[idx, ts] = np.nan
        n_inconsistent += int(bad.sum())
    stats["strength_inconsistent"] = n_inconsistent

    # 6. Plate TB_Ratio
    stats["tb_ratio_recomputed"] = 0
    stats["tb_ratio_left_blank"] = 0
    if mill == "Plate" and {"TB_Ratio", "TB_Thickness_mm", "Plate_T_mm"} <= set(df.columns):
        ratio = pd.to_numeric(df["TB_Ratio"], errors="coerce")
        thick = pd.to_numeric(df["TB_Thickness_mm"], errors="coerce")
        plate = pd.to_numeric(df["Plate_T_mm"], errors="coerce")
        lo, hi = TB_RATIO_RANGE
        redo = ratio.isna() | (ratio < lo) | (ratio > hi)
        rebuilt = thick / plate
        rebuilt = rebuilt.where((rebuilt >= lo) & (rebuilt <= hi))
        for idx in df.index[redo]:
            old, new = df.at[idx, "TB_Ratio"], rebuilt.at[idx]
            if pd.isna(new):
                if pd.notna(old):
                    record(idx, "TB_Ratio", old, np.nan, "TB_Ratio out of range, no valid recompute")
                    df.at[idx, "TB_Ratio"] = np.nan
                    stats["tb_ratio_left_blank"] += 1
                continue
            record(idx, "TB_Ratio", old, new, "TB_Ratio recomputed from TB thickness / plate thickness")
            df.at[idx, "TB_Ratio"] = new
            stats["tb_ratio_recomputed"] += 1

    # 7. tested rows without chemistry carry nothing to learn from
    tested_cols = [c for c in spec["tested"] if c in df.columns]
    tested = df[tested_cols].notna().any(axis=1) if tested_cols else pd.Series(False, index=df.index)
    stats["tested_rows"] = int(tested.sum())
    drop = tested & _missing_chem(df)
    stats["tested_dropped_no_chemistry"] = int(drop.sum())
    df = df.loc[~drop].reset_index(drop=True)
    stats["rows_out"] = int(len(df))
    stats["cells_touched"] = int(len(log))
    return df, log, stats


def print_stats(mill, stats):
    print(f"\n[{mill}] {stats['rows_in']:,} rows in -> {stats['rows_out']:,} rows out; "
          f"duplicates dropped {stats['duplicates_dropped']:,}; cells touched {stats['cells_touched']:,}")
    if "heat_raw_distinct" in stats:
        print(f"[{mill}] Heat_ID: {stats['heat_raw_distinct']:,} distinct raw -> "
              f"{stats['heat_distinct']:,} after normalising ({stats['heat_missing_rows']} rows without a heat)")
    print(f"[{mill}] chemistry missing on {stats['chem_missing_rows']:,} rows; "
          f"{stats['chem_filled_from_heat']:,} filled from the same heat; "
          f"{stats['tested_dropped_no_chemistry']:,} of {stats['tested_rows']:,} tested rows dropped "
          f"(no chemistry anywhere in the heat)")
    print(f"[{mill}] strength inconsistent (YS>=TS or ratio): {stats['strength_inconsistent']:,}"
          + (f"; TB_Ratio recomputed {stats['tb_ratio_recomputed']:,}, blanked "
             f"{stats['tb_ratio_left_blank']:,}" if mill == "Plate" else ""))
    print(f"{'column':26} {'checked':>8} {'rescaled':>9} {'blanked':>8}")
    for column, info in stats["columns"].items():
        if info.get("note"):
            print(f"{column:26} {'':>8} {'':>9} {'':>8} {info['note']:>12}")
        elif info["rescaled"] or info["blanked"]:
            print(f"{column:26} {info['checked']:8d} {info['rescaled']:9d} {info['blanked']:8d}")


def write_log(path, log):
    if not log:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    audit = pd.DataFrame(log)
    audit.insert(0, "timestamp", datetime.now().isoformat(timespec="seconds"))
    audit.to_csv(path, index=False, encoding="utf-8")


def sanitise(mill, dry_run=False, log_path=None):
    spec = ROUTES[mill]
    if not os.path.exists(spec["csv"]):
        print(f"[{mill}] no cleaned CSV at {spec['csv']}")
        return 1
    df = pd.read_csv(spec["csv"], low_memory=False, dtype={"Heat_ID": str})
    df, log, stats = sanitise_frame(mill, df)
    print_stats(mill, stats)
    if dry_run:
        print(f"[{mill}] dry run - nothing written")
        return 0
    df.to_csv(spec["csv"], index=False, encoding="utf-8")
    print(f"[{mill}] wrote {spec['csv']}")
    if log:
        target = log_path or spec["log"]
        write_log(target, log)
        print(f"[{mill}] audit: {target} ({len(log):,} rows; contains batch ids, do not commit)")
    bad = {k: v for k, v in stats["target_blank_fraction"].items() if v > 0.01}
    if bad:
        print(f"[{mill}] ERROR target columns lost > 1 %: {bad}")
        return 2
    return 0


def main():
    parser = argparse.ArgumentParser(description="Sanitise cleaned training tables")
    parser.add_argument("--mill", default="Both", choices=["Plate", "HRC", "Both"])
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    mills = ["Plate", "HRC"] if args.mill == "Both" else [args.mill]
    status = 0
    for mill in mills:
        status = max(status, sanitise(mill, args.dry_run))
    sys.exit(status)


if __name__ == "__main__":
    main()
