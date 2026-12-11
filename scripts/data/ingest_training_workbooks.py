"""One command from the two campaign workbooks to the two cleaned training tables.

    python scripts/data/ingest_training_workbooks.py
    python scripts/data/ingest_training_workbooks.py --plate-xlsx "D:/x/01 PLATE.xlsx" --coil-xlsx ...

This is the standard retrain entry point. It

 1. reads the workbooks in `Data Training/` (paths overridable),
 2. checks that every column of the route's schema is found in the sheet and STOPS, listing the
    missing ones, if the layout has drifted (the ETLs on their own only warn and drop the column),
 3. runs the existing ETLs (`Plate/script/extract_rolling_data.py::process_rolling_data`,
    `HRC/script/extract_steckel_data.py::process_steckel_data`),
 4. applies the sanitising rules of `scripts/data/sanitise_training_tables.py` (see its docstring:
    heat ids, duplicates, decimal shifts, zero chemistry, same-heat chemistry fill, YS/TS
    consistency, TB_Ratio, Plate_T), and
 5. writes `Plate/csv/plate_rolling_2026_cleaned.csv` and `HRC/csv/steckel_mill_cleaned.csv`
    (both git-ignored) and prints an aggregate-only quality summary.

Nothing row-level is printed. The audit logs (they carry batch ids) go to
`Data Training/ingest_logs/`, which is git-ignored too. Running it twice gives byte-identical
tables. Afterwards re-run `build_stats_bundle.py`, `build_trend_bundle.py`, `build_applicability_domain.py`
and `build_data_audit.py`, then retrain with `scripts/training/retrain_modal.py`.
"""

import argparse
import contextlib
import hashlib
import importlib.util
import io
import os
import re
import sys
import tempfile

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import sanitise_training_tables as san  # noqa: E402

DATA_DIR = os.path.join(ROOT, "Data Training")
DEFAULTS = {
    "Plate": {
        "xlsx": os.path.join(DATA_DIR, "01. PLATE DATA ROLLING.xlsx"),
        "sheet": "2026",
        "etl": os.path.join(ROOT, "Plate", "script", "extract_rolling_data.py"),
        "entry": "process_rolling_data",
        "header_row": 2,        # row 0 groups, row 1 helper, row 2 headers, data from row 3
        "out": os.path.join(ROOT, "Plate", "csv", "plate_rolling_2026_cleaned.csv"),
    },
    "HRC": {
        "xlsx": os.path.join(DATA_DIR, "02. COIL DATA ROLLING.xlsx"),
        "sheet": "Process Report",
        "etl": os.path.join(ROOT, "HRC", "script", "extract_steckel_data.py"),
        "entry": "process_steckel_data",
        "header_row": 1,        # row 0 groups, row 1 headers, row 2 blank, data from row 3
        "out": os.path.join(ROOT, "HRC", "csv", "steckel_mill_cleaned.csv"),
    },
}


def load_etl(mill):
    """Import a route's ETL module in isolation (both ship a module named `column_schema`)."""
    path = DEFAULTS[mill]["etl"]
    script_dir = os.path.dirname(path)
    sys.modules.pop("column_schema", None)
    sys.path.insert(0, script_dir)
    try:
        spec = importlib.util.spec_from_file_location(f"etl_{mill.lower()}", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(script_dir)
        sys.modules.pop("column_schema", None)
    return module


def check_layout(mill, etl, xlsx, sheet):
    """Match the schema against the sheet; raise listing every column that is not found."""
    cfg = DEFAULTS[mill]
    with contextlib.redirect_stdout(io.StringIO()):
        rows = etl.load_data_from_excel(xlsx, sheet_name=sheet)
    if len(rows) < 4:
        raise SystemExit(f"[{mill}] {os.path.basename(xlsx)} / {sheet}: only {len(rows)} rows, "
                         "expected group row, header row and data")
    header = rows[cfg["header_row"]]
    mapping, unmatched = etl.find_matching_columns(rows[0], header, etl.SCHEMA)
    n_data = sum(1 for r in rows[3:] if r and any(c is not None and str(c).strip() for c in r))
    optional = {f["name"] for f in etl.SCHEMA if f.get("optional")}
    skipped = [u for u in unmatched if u in optional]
    unmatched = [u for u in unmatched if u not in optional]
    if skipped:
        print(f"[{mill}] optional columns not in this sheet (fine): {skipped}")
    if unmatched:
        raise SystemExit(
            f"[{mill}] LAYOUT DRIFT in {os.path.basename(xlsx)} / sheet '{sheet}': "
            f"{len(unmatched)} of {len(etl.SCHEMA)} schema columns not found: {unmatched}. "
            "Fix the header patterns in the route's column_schema.py or the workbook; nothing was written.")
    # two schema fields resolving to one sheet column would silently duplicate data
    seen = {}
    for m in mapping:
        seen.setdefault(m["raw_col_idx"], []).append(m["field_name"])
    clashes = {k: v for k, v in seen.items() if len(v) > 1}
    if clashes:
        raise SystemExit(f"[{mill}] LAYOUT DRIFT: several schema fields map to one sheet column: "
                         f"{list(clashes.values())}")
    print(f"[{mill}] layout OK: {len(mapping)}/{len(etl.SCHEMA)} schema columns matched, "
          f"{n_data:,} non-empty data rows in sheet '{sheet}'")
    return n_data


def run_etl(mill, etl, xlsx, sheet):
    """Run the existing ETL into a temp CSV (its console report is suppressed) and read it back."""
    with tempfile.TemporaryDirectory() as tmp:
        raw_csv = os.path.join(tmp, "raw.csv")
        with contextlib.redirect_stdout(io.StringIO()):
            getattr(etl, DEFAULTS[mill]["entry"])(xlsx, sheet_name=sheet, output_file=raw_csv)
        return pd.read_csv(raw_csv, low_memory=False, dtype={"Heat_ID": str})


def header_summary(frame):
    """Aggregate view of the ACC_Laminar_Header text (parsed the way training parses it)."""
    plate_ml = os.path.join(ROOT, "Plate")
    sys.path.insert(0, plate_ml)
    try:
        from script.ml.data_prep import parse_laminar_header
    finally:
        sys.path.remove(plate_ml)
    counts = {"blank": 0, "headers": 0, "temperature typed": 0, "unparsed": 0}
    for raw in frame["ACC_Laminar_Header"]:
        if pd.isna(raw) or str(raw).strip() in ("", "-"):
            counts["blank"] += 1
            continue
        active, n, _ = parse_laminar_header(raw, np.nan)
        if active:
            counts["headers"] += 1
            continue
        try:
            value = float(str(raw).strip())
        except ValueError:
            counts["unparsed"] += 1
            continue
        counts["temperature typed" if 500.0 <= value <= 1050.0 else "unparsed"] += 1
    return counts


def quality_summary(mill, frame):
    spec = san.ROUTES[mill]
    heat = frame["Heat_ID"]
    print(f"\n=== {mill} cleaned table: {len(frame):,} rows, {heat.nunique():,} heats "
          f"({int(heat.isna().sum())} rows without a heat) ===")
    print("  tested rows per target (non-blank / inside the training bounds):")
    bounds = san.load_bounds(spec["config"])
    for col in spec["tested"]:
        values = pd.to_numeric(frame[col], errors="coerce")
        lo, hi = bounds.get(col, (-np.inf, np.inf))
        ok = values.between(lo, hi)
        heats = frame.loc[ok, "Heat_ID"].nunique()
        print(f"    {col:24} {int(values.notna().sum()):6,d} rows  {int(ok.sum()):6,d} usable  {heats:5,d} heats")
    chem_ok = ~san._missing_chem(frame)
    print(f"  rows with usable chemistry (C>0 and Mn>0): {int(chem_ok.sum()):,} of {len(frame):,}")
    key = ("Plate_T_mm", "TB_Ratio", "FM_Finish_Temp", "FM_Temp_Before_Rolling", "ACC_Temp_Post_Laminar",
           "Slab_T_mm") if mill == "Plate" else ("Coil_T_mm", "TB_Thick_mm", "Temp_FT_Avg_C", "Temp_CT_Top_C",
                                                 "Temp_CT_Bot_C", "Temp_Transfer_Bar_C")
    tested = frame[list(spec["tested"])].notna().any(axis=1)
    print("  blank inputs among tested rows (the feature module would silently fill a default):")
    for col in key:
        if col in frame.columns:
            print(f"    {col:24} {int(frame.loc[tested, col].isna().sum()):6,d} of {int(tested.sum()):,}")
    if mill == "Plate":
        print("  ACC_Laminar_Header text:", header_summary(frame))
        for col in ("Rolling_Type", "Normalizing_Status"):
            print(f"  {col}:", frame[col].fillna("<blank>").value_counts().to_dict())


def file_digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


def ingest(mill, xlsx, sheet, out, log_dir):
    etl = load_etl(mill)
    raw = run_etl(mill, etl, xlsx, sheet)
    print(f"[{mill}] ETL extracted {len(raw):,} rows x {len(raw.columns)} columns")
    clean, log, stats = san.sanitise_frame(mill, raw)
    san.print_stats(mill, stats)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    clean.to_csv(out, index=False, encoding="utf-8")
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, f"{mill.lower()}_sanitise_log.csv")
    if log:
        san.write_log(log_path, log)
    elif os.path.exists(log_path):
        os.remove(log_path)
    print(f"[{mill}] wrote {out}  (sha256 {file_digest(out)}...)")
    quality_summary(mill, clean)
    bad = {k: round(v, 4) for k, v in stats["target_blank_fraction"].items() if v > 0.01}
    if bad:
        print(f"[{mill}] WARNING target columns blanked on > 1 % of their values: {bad}")
        return 2
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--plate-xlsx", default=DEFAULTS["Plate"]["xlsx"])
    parser.add_argument("--coil-xlsx", default=DEFAULTS["HRC"]["xlsx"])
    parser.add_argument("--plate-sheet", default=DEFAULTS["Plate"]["sheet"])
    parser.add_argument("--coil-sheet", default=DEFAULTS["HRC"]["sheet"])
    parser.add_argument("--plate-out", default=DEFAULTS["Plate"]["out"])
    parser.add_argument("--coil-out", default=DEFAULTS["HRC"]["out"])
    parser.add_argument("--log-dir", default=os.path.join(DATA_DIR, "ingest_logs"))
    parser.add_argument("--mill", default="Both", choices=["Plate", "HRC", "Both"])
    args = parser.parse_args()

    jobs = []
    if args.mill in ("Plate", "Both"):
        jobs.append(("Plate", args.plate_xlsx, args.plate_sheet, args.plate_out))
    if args.mill in ("HRC", "Both"):
        jobs.append(("HRC", args.coil_xlsx, args.coil_sheet, args.coil_out))
    for mill, xlsx, _, _ in jobs:
        if not os.path.exists(xlsx):
            raise SystemExit(f"[{mill}] workbook not found: {xlsx}")
    # validate every layout before anything is written
    for mill, xlsx, sheet, _ in jobs:
        check_layout(mill, load_etl(mill), xlsx, sheet)
    status = 0
    for mill, xlsx, sheet, out in jobs:
        status = max(status, ingest(mill, xlsx, sheet, out, args.log_dir))
    sys.exit(status)


if __name__ == "__main__":
    main()
