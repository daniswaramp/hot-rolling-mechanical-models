"""The plant's own campaign workbooks, read as a retraining sheet.

Two layouts are accepted by the Retrain tab:

* the **campaign workbook** the plant keeps (Plate: ``01. PLATE DATA ROLLING.xlsx`` sheet ``2026``;
  coil: ``02. COIL DATA ROLLING.xlsx`` sheet ``Process Report``). Group labels sit in row 1, the
  column headers in row 3 (Plate, row 2 is a helper row) or row 2 (coil), data from row 4. The
  columns are found by the same group + header matching the ETL uses (``column_schema.py``), so a
  moved column does not matter; a missing one is named in the error.
* the older **flat table** (one header row, the mill's input columns plus one measured column),
  from the old template or a CSV. It keeps working exactly as before.

``read_training_sheet`` returns ``(frame, info)``; ``info`` is plain JSON-able data (counts,
repairs, what was dropped) so a page can show what happened to the sheet before it was fitted.

Nothing here imports ``views`` or the entry script. The two ETL modules are not imported (they
reconfigure stdout and set up logging at import): only each mill's ``column_schema`` and ``ml/config``
are loaded, by file path under unique names, because both mills ship a module called
``column_schema``.
"""

import importlib.util
import io
import os
import re
from datetime import date, datetime, time as dtime

import numpy as np
import pandas as pd

from core.mill_config import SPECS

CORE_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(CORE_DIR))

# --------------------------------------------------------------------------- layout per mill
LAYOUT = {
    "Plate": {
        "label": "Plate rolling workbook",
        "sheet": "2026", "sheet_alt": re.compile(r"^\s*\d{4}\s*$"),
        "group_row": 0, "header_row": 2, "first_data": 3,
        "regex_cat": False,
        "id_cols": ("Batch_ID", "Slab_ID", "Heat_ID"),
        "essential": ("Heat_ID", "Plate_T_mm", "FM_Finish_Temp", "Chem_C", "Chem_Mn"),
        "gauge": "Plate_T_mm", "dir": "Plate",
        "where": "group labels in row 1, column headers in row 3, data from row 4",
    },
    "HRC": {
        "label": "coil (Steckel) workbook",
        "sheet": "Process Report", "sheet_alt": re.compile(r"process|report", re.I),
        "group_row": 0, "header_row": 1, "first_data": 3,
        "regex_cat": True,
        "id_cols": ("Coil_No", "Heat_ID"),
        "essential": ("Heat_ID", "Coil_T_mm", "Temp_FT_Avg_C", "Chem_C", "Chem_Mn"),
        "gauge": "Coil_T_mm", "dir": "HRC",
        "where": "group labels in row 1, column headers in row 2, data from row 4",
    },
}
ID_TEXT_COLS = ("Heat_ID", "Batch_ID", "Slab_ID", "Slab_No", "Coil_No")
BLANK_TOKENS = {"", "-", "--", "None", "null", "NULL", "#N/A", "#VALUE!", "#REF!", "#DIV/0!"}
MIN_BLANK_REPORT = 0.2          # an input blank on more than this share of rows is reported

# friendly names for the measured properties, by target key
TARGET_TEXT = {
    "Plate": {
        "YS_BN": "Yield strength, before normalising", "TS_BN": "Tensile strength, before normalising",
        "EL_BN": "Elongation, before normalising", "YS_AN": "Yield strength, after normalising",
        "TS_AN": "Tensile strength, after normalising", "EL_AN": "Elongation, after normalising",
        "Impact_0C": "Charpy impact at 0 °C, average", "Impact_m20C": "Charpy impact at -20 °C, average",
        "Impact_m40C": "Charpy impact at -40 °C, average", "Z_Test": "Z-test (through thickness), average",
    },
    "HRC": {"YS_BN": "Yield strength", "TS_BN": "Tensile strength", "EL_BN": "Elongation"},
}

_MODULES = {}


def _load(name, path):
    """Import one file by path under a unique name (never through sys.path)."""
    if name not in _MODULES:
        if not os.path.exists(path):
            raise RuntimeError(f"{os.path.relpath(path, REPO_ROOT)} is missing from this deployment")
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _MODULES[name] = module
    return _MODULES[name]


def _schema(mill):
    return _load(f"hrcm_{mill.lower()}_column_schema",
                 os.path.join(REPO_ROOT, LAYOUT[mill]["dir"], "script", "column_schema.py"))


def _config(mill):
    return _load(f"hrcm_{mill.lower()}_ml_config",
                 os.path.join(REPO_ROOT, LAYOUT[mill]["dir"], "script", "ml", "config.py"))


def target_columns(mill):
    """{target key: campaign column} straight from the mill's training config."""
    return {key: cfg["col"] for key, cfg in _config(mill).TARGETS.items()}


def target_key(mill, column):
    """The target key a campaign column trains (``TS_Before_N_MPa`` -> ``TS_BN``), else None."""
    for key, col in target_columns(mill).items():
        if col == column:
            return key
    return None


def target_label(mill, key):
    return TARGET_TEXT[mill].get(key, key)


def target_unit(mill, key):
    col = target_columns(mill).get(key, "")
    return "%" if col.endswith("_pct") else ("J" if col.endswith("_J") else "MPa")


# --------------------------------------------------------------------------- workbook access
def _to_bytes(source):
    if isinstance(source, (bytes, bytearray)):
        return bytes(source)
    if hasattr(source, "getvalue"):
        return source.getvalue()
    if hasattr(source, "seek"):
        source.seek(0)
    return source.read()


class _Book:
    """Sheet names and a row stream, from python-calamine with an openpyxl fallback."""

    def __init__(self, data):
        self._wb = None
        self._ox = None
        try:
            from python_calamine import CalamineWorkbook
            self._wb = CalamineWorkbook.from_filelike(io.BytesIO(data))
            self.names = list(self._wb.sheet_names)
        except Exception:
            import openpyxl
            self._ox = openpyxl.load_workbook(io.BytesIO(data), read_only=True, data_only=True)
            self.names = list(self._ox.sheetnames)

    def rows(self, name):
        if self._wb is not None:
            sheet = self._wb.get_sheet_by_name(name)
            r0, c0 = getattr(sheet, "start", None) or (0, 0)
            stream = sheet.iter_rows() if hasattr(sheet, "iter_rows") else iter(sheet.to_python())
            for _ in range(r0):                      # the parser trims leading empty rows/columns
                yield []
            for row in stream:
                yield ([None] * c0 + list(row)) if c0 else row
        else:
            for row in self._ox[name].iter_rows(values_only=True):
                yield list(row)


def _find_sheet(mill, names):
    cfg = LAYOUT[mill]
    for n in names:
        if n.strip().lower() == cfg["sheet"].lower():
            return n
    for n in names:
        if cfg["sheet_alt"].search(n):
            return n
    return None


# --------------------------------------------------------------------------- column matching
def _normalize(mill, text):
    return _schema(mill).normalize_text(text)


def find_matching_columns(mill, group_row, header_row):
    """Schema field -> column index, by group label (forward filled) + header text.

    The same two-step rule as the ETL: a column whose group and header both match first, else a
    header that is unique in the whole sheet. Plate groups match by substring, coil groups by regex.
    """
    schema = _schema(mill).SCHEMA
    regex_cat = LAYOUT[mill]["regex_cat"]
    cats, last = [], ""
    for val in group_row:
        if val is not None and str(val).strip():
            last = _normalize(mill, val)
        cats.append(last)
    heads = [_normalize(mill, h) for h in header_row]
    n = len(heads)
    found, missing = {}, []
    for field in schema:
        cat_pats = field.get("cat_patterns", [])
        hdr_pats = [re.compile(p) for p in field.get("header_patterns", [])]
        hit = None
        for idx in range(n):
            if regex_cat:
                cat_ok = any(re.search(cp, cats[idx]) for cp in cat_pats) if cat_pats else True
            else:
                cat_ok = any(cp in cats[idx] for cp in cat_pats) if cat_pats else True
            if cat_ok and any(p.search(heads[idx]) for p in hdr_pats):
                hit = idx
                break
        if hit is None:
            cand = [i for i in range(n) if any(p.search(heads[i]) for p in hdr_pats)]
            if len(cand) == 1:
                hit = cand[0]
        if hit is None:
            missing.append(field["name"])
        else:
            found[field["name"]] = hit
    return found, missing


# --------------------------------------------------------------------------- cell cleaning
def _clean_str(val):
    if val is None:
        return None
    if isinstance(val, (datetime, date)):
        return val.strftime("%Y-%m-%d")
    if isinstance(val, dtime):
        return val.strftime("%H:%M:%S")
    text = str(val).strip()
    return None if text in BLANK_TOKENS else text


def _clean_float_slow(val):
    """What ``clean_value`` does for a float cell that is not already a number."""
    text = str(val).strip()
    if text in BLANK_TOKENS:
        return np.nan
    try:
        return float(text.replace(",", ""))
    except ValueError:
        m = re.search(r"[-+]?\d*\.?\d+", text)
        if m:
            try:
                return float(m.group(0))
            except ValueError:
                return np.nan
        return np.nan


def _clean_numeric(series):
    num = pd.to_numeric(series, errors="coerce")
    left = series.notna() & num.isna()
    if left.any():
        num = num.copy()
        num[left] = [_clean_float_slow(v) for v in series[left]]
    return num.astype(float)


_INT_TEXT = re.compile(r"^(-?\d+)\.0+$")


def _id_text(series):
    """Ids as text: a number read from a cell arrives as ``12345.0``."""
    text = series.map(_clean_str)
    return text.map(lambda v: _INT_TEXT.sub(r"\1", v) if isinstance(v, str) else v)


def _rescale(values, lo, hi, rescale=True):
    """Decimal-shift repair as training does it: /100, /10, /1000 when that lands in the band.

    Returns (new values, n rescaled, n blanked). With ``rescale=False`` an out-of-band cell is blanked.
    """
    v = values.to_numpy(dtype=float, copy=True)
    out = v.copy()
    bad = np.isfinite(v) & ((v < lo) | (v > hi))
    fixed = np.full(len(v), np.nan)
    if rescale:
        for div in (100.0, 10.0, 1000.0):
            cand = v / div
            take = bad & np.isnan(fixed) & (cand >= lo) & (cand <= hi)
            fixed[take] = cand[take]
    out[bad] = fixed[bad]
    n_fixed = int((bad & ~np.isnan(fixed)).sum())
    return pd.Series(out, index=values.index), n_fixed, int(bad.sum()) - n_fixed


def _parse_laminar_text(val):
    """(active, header count, temperature typed into the header cell or None, readable)."""
    text = str(val).strip().upper()
    if text in ("", "NONE", "NAN", "-"):
        return 0, 0.0, None, True
    try:
        num = float(text)
        if 500.0 <= num <= 1050.0:
            return 0, 0.0, num, True
        if 1.0 <= num <= 20.0:
            return 1, num, None, True
        return 0, 0.0, None, True
    except ValueError:
        pass
    m = re.search(r"(\d+)\s*H|H\s*(\d+)", text)
    if m:
        return 1, float(m.group(1) or m.group(2)), None, True
    return 0, 0.0, None, False


def parse_laminar_column(header, temp_post, finish_temp):
    """Plate ACC columns from the laminar-header text, as ``data_prep.parse_laminar_header`` does.

    '2H', 'H4', '3h' -> a header count; a number from 500 to 1050 is a temperature typed in the
    wrong column; blank -> 0 headers. A blank post-laminar temperature with no headers is the
    finishing temperature (the plate was air cooled). Returns the new columns and repair counts.
    """
    table = {u: _parse_laminar_text(u) for u in header.dropna().unique()}
    active = np.zeros(len(header))
    count = np.zeros(len(header))
    shifted = np.full(len(header), np.nan)
    unreadable = 0
    text_parsed = 0
    for pos, val in enumerate(header.to_numpy(dtype=object)):
        if val is None or (isinstance(val, float) and np.isnan(val)):
            continue
        act, cnt, shift, ok = table[val]
        active[pos], count[pos] = act, cnt
        if shift is not None:
            shifted[pos] = shift
        if not ok:
            unreadable += 1
        elif act and not re.fullmatch(r"\d+(\.\d+)?", str(val).strip()):
            text_parsed += 1
    temp = temp_post.to_numpy(dtype=float, copy=True)
    in_header = ~np.isnan(shifted)
    fill_from_header = in_header & np.isnan(temp)
    temp[fill_from_header] = shifted[fill_from_header]
    air = np.isnan(temp) & (active == 0)
    temp[air] = finish_temp.to_numpy(dtype=float)[air]
    repairs = {
        "laminar_text_to_count": text_parsed,
        "laminar_temperature_in_header_cell": int(in_header.sum()),
        "laminar_unreadable_as_zero": unreadable,
        "post_laminar_temp_set_to_finish_temp": int((air & ~np.isnan(temp)).sum()),
    }
    return (pd.Series(active, index=header.index), pd.Series(count, index=header.index),
            pd.Series(temp, index=header.index), repairs)


# --------------------------------------------------------------------------- reading the campaign sheet
def _read_campaign(mill, book, sheet):
    cfg = LAYOUT[mill]
    stream = book.rows(sheet)
    head = []
    for _ in range(cfg["first_data"]):
        try:
            head.append(next(stream))
        except StopIteration:
            break
    if len(head) < cfg["first_data"]:
        raise ValueError(f"Sheet '{sheet}' is too short to be the {cfg['label']}: "
                         f"expected {cfg['where']}.")
    found, missing = find_matching_columns(mill, head[cfg["group_row"]], head[cfg["header_row"]])
    schema = {f["name"]: f for f in _schema(mill).SCHEMA}
    targets = target_columns(mill)
    lacking = [c for c in cfg["essential"] if c not in found]
    if not any(col in found for col in targets.values()):
        lacking.append("a measured property (" + ", ".join(sorted(targets.values())[:3]) + ", ...)")
    if lacking:
        raise ValueError(
            f"Sheet '{sheet}' does not match the {cfg['label']} layout. Columns not found: "
            + ", ".join(lacking) + f". Expected {cfg['where']}; "
            f"{len(missing)} of {len(schema)} known columns could not be matched. "
            "Download the template from this tab for the exact headers.")
    names = list(found)
    idx = [found[n] for n in names]
    top = max(idx) + 1
    rows = []
    for row in stream:
        if row is None:
            continue
        if len(row) < top:
            row = list(row) + [None] * (top - len(row))
        vals = [row[i] for i in idx]
        if any(v is not None and v != "" for v in vals):
            rows.append(vals)
    raw = pd.DataFrame(rows, columns=names, dtype=object)
    cols = {}
    for name in names:
        dtype = schema[name].get("dtype", "str")
        if name in ID_TEXT_COLS:
            cols[name] = _id_text(raw[name])
        elif dtype in ("float", "int"):
            cols[name] = _clean_numeric(raw[name])
        else:
            cols[name] = raw[name].map(_clean_str)
    return pd.DataFrame(cols), missing


def _clean_campaign(mill, df, info):
    """Repairs, chemistry fill, derived columns. Mutates ``info``; returns the usable frame."""
    cfg = LAYOUT[mill]
    repairs, dropped = info["repairs"], info["dropped"]
    bounds = dict(_config(mill).PHYSICAL_BOUNDS)

    keep = df[[c for c in cfg["id_cols"] if c in df.columns]].notna().any(axis=1)
    df = df[keep].reset_index(drop=True)
    info["rows_read"] = int(len(df))
    if df.empty:
        raise ValueError("The sheet has the right headers but no data rows (data starts in row 4).")

    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    dropped["duplicate_rows"] = before - len(df)
    info["tested_read"] = {key: int((df[col] > 0).sum()) for key, col in target_columns(mill).items()
                           if col in df.columns}

    # a heat id that arrived as a number was already turned into text; count and name blank ones
    if "Heat_ID" in df.columns:
        blank = df["Heat_ID"].isna()
        if blank.any():
            df.loc[blank, "Heat_ID"] = [f"NOHEAT-{i}" for i in df.index[blank]]
            repairs["heat_id_missing_made_unique"] = int(blank.sum())

    if mill == "Plate" and "ACC_Laminar_Header" in df.columns:
        post = df["ACC_Temp_Post_Laminar"] if "ACC_Temp_Post_Laminar" in df.columns \
            else pd.Series(np.nan, index=df.index)
        finish = df["FM_Finish_Temp"] if "FM_Finish_Temp" in df.columns \
            else pd.Series(np.nan, index=df.index)
        active, count, temp, lam = parse_laminar_column(df["ACC_Laminar_Header"], post, finish)
        df["ACC_Active"], df["ACC_Headers_n"], df["ACC_Temp_Post_Laminar"] = active, count, temp
        df["ACC_Laminar_Header"] = count
        repairs.update({k: v for k, v in lam.items() if v})

    # decimal-shift repair against the mill's physical bounds
    exempt_scale = {"Plate_T_mm", "Temp_CT_Top_C", "Temp_CT_Bot_C"}
    skip = {"TB_Ratio"}
    for col, (lo, hi) in bounds.items():
        if col not in df.columns or col in skip:
            continue
        new, n_fixed, n_blank = _rescale(df[col], lo, hi, rescale=col not in exempt_scale)
        df[col] = new
        if n_fixed:
            repairs[f"decimal_shift:{col}"] = n_fixed
        if n_blank:
            repairs[f"out_of_range_blanked:{col}"] = n_blank

    # transfer-bar ratio
    t_col = cfg["gauge"]
    tb_col = "TB_Thickness_mm" if mill == "Plate" else "TB_Thick_mm"
    if tb_col in df.columns and t_col in df.columns:
        derived = df[tb_col] / df[t_col].where(df[t_col] > 0)
    else:
        derived = pd.Series(np.nan, index=df.index)
    if mill == "Plate":
        have = df["TB_Ratio"] if "TB_Ratio" in df.columns else pd.Series(np.nan, index=df.index)
        bad = have.isna() | (have < 1.0) | (have > 8.0)
        df["TB_Ratio"] = have.where(~bad, derived.where((derived >= 1.0) & (derived <= 8.0)))
        n = int((bad & df["TB_Ratio"].notna()).sum())
        if n:
            repairs["tb_ratio_from_thicknesses"] = n
        left = int(df["TB_Ratio"].isna().sum())
        if left:
            repairs["tb_ratio_unavailable_default_used"] = left
    else:
        df["TB_Ratio"] = derived
        info["derived"].append("TB_Ratio (transfer bar thickness / coil thickness)")

    # a row with no gauge would be trained on a substituted thickness
    no_gauge = df[t_col].isna() if t_col in df.columns else pd.Series(True, index=df.index)
    dropped["no_gauge"] = int(no_gauge.sum())
    df = df[~no_gauge].reset_index(drop=True)

    # chemistry: C and Mn must be present and positive; else copy them from another row of the heat
    chem = [c for c in df.columns if c.startswith("Chem_")]
    good = (df["Chem_C"] > 0) & (df["Chem_Mn"] > 0)
    need = ~good
    if need.any() and chem:
        donors = df[good].drop_duplicates("Heat_ID").set_index("Heat_ID")[chem]
        fill = need & df["Heat_ID"].isin(donors.index)
        if fill.any():
            df.loc[fill, chem] = donors.reindex(df.loc[fill, "Heat_ID"]).to_numpy()
            repairs["chemistry_copied_from_same_heat"] = int(fill.sum())
        need = need & ~fill
    dropped["no_chemistry"] = int(need.sum())
    df = df[~need].reset_index(drop=True)

    # input columns the workbook does not carry at all
    spec_keys = [row[1] for row in SPECS[mill]]
    absent = [k for k in spec_keys if k not in df.columns]
    if "FM_Last_Pass_Drafting" in absent and mill == "Plate":
        last = df["FM_Last_Pass_Thick"] if "FM_Last_Pass_Thick" in df.columns else df[t_col] * 1.15
        df["FM_Last_Pass_Drafting"] = (last.fillna(df[t_col] * 1.15) - df[t_col]).clip(lower=0.1)
        info["derived"].append("FM_Last_Pass_Drafting (last pass thickness - plate thickness)")
        absent.remove("FM_Last_Pass_Drafting")
    for row in SPECS[mill]:
        if row[1] in absent:
            df[row[1]] = float(row[6])
            info["filled_defaults"][row[1]] = float(row[6])
    return df


def _finish(mill, df, info):
    """Counts the page shows: tested rows per measured property, sparse inputs."""
    targets = target_columns(mill)
    measured = []
    for key, col in targets.items():
        if col in df.columns:
            n = int((df[col] > 0).sum())
            info["tested"][key] = n
            if n:
                measured.append({"key": key, "column": col, "label": target_label(mill, key),
                                 "unit": target_unit(mill, key), "tested": n})
    info["measured"] = measured
    info["rows_usable"] = int(len(df))
    info["heats"] = int(df["Heat_ID"].nunique()) if "Heat_ID" in df.columns else 0
    sparse = {}
    for row in SPECS[mill]:
        key = row[1]
        if key in df.columns and key not in info["filled_defaults"]:
            share = float(pd.to_numeric(df[key], errors="coerce").isna().mean())
            if share > MIN_BLANK_REPORT:
                sparse[key] = round(share, 3)
    info["sparse_inputs"] = sparse
    if not measured:
        raise ValueError("The sheet carries no measured property values (YS, TS, EL, impact, Z).")
    return df, info


def _new_info(mill, filename, fmt, sheet=None):
    return {"format": fmt, "mill": mill, "filename": filename, "sheet": sheet,
            "format_label": None, "rows_read": 0, "rows_usable": 0, "heats": 0, "tested": {}, "tested_read": {},
            "measured": [], "repairs": {}, "dropped": {}, "derived": [], "filled_defaults": {},
            "sparse_inputs": {}, "unmatched": []}


# --------------------------------------------------------------------------- flat table (old format)
def _read_flat(mill, data, filename):
    if filename.lower().endswith(".csv"):
        frame = pd.read_csv(io.BytesIO(data))
    else:
        try:
            frame = pd.read_excel(io.BytesIO(data), engine="calamine")
        except Exception:
            frame = pd.read_excel(io.BytesIO(data))
    info = _new_info(mill, filename, "flat")
    info["format_label"] = "flat table (one header row)"
    spec_cols = [row[1] for row in SPECS[mill]]
    missing = [c for c in spec_cols if c not in frame.columns]
    if missing:
        raise ValueError(
            "These input columns are missing from the sheet: " + ", ".join(missing)
            + ". Download the template for the exact headers, or the refit would train on "
              "substituted defaults.")
    info["rows_read"] = int(len(frame))
    if "Heat_ID" in frame.columns:
        frame["Heat_ID"] = _id_text(frame["Heat_ID"].astype(object))
    if "ACC_Laminar_Header" in frame.columns and not pd.api.types.is_numeric_dtype(frame["ACC_Laminar_Header"]):
        txt = frame["ACC_Laminar_Header"]
        if pd.to_numeric(txt, errors="coerce").isna().any() and txt.notna().any():
            post = frame["ACC_Temp_Post_Laminar"] if "ACC_Temp_Post_Laminar" in frame.columns \
                else pd.Series(np.nan, index=frame.index)
            fin = frame["FM_Finish_Temp"] if "FM_Finish_Temp" in frame.columns \
                else pd.Series(np.nan, index=frame.index)
            act, cnt, tmp, lam = parse_laminar_column(txt.map(
                lambda v: None if pd.isna(v) else str(v)), pd.to_numeric(post, errors="coerce"),
                pd.to_numeric(fin, errors="coerce"))
            frame["ACC_Active"], frame["ACC_Headers_n"] = act, cnt
            frame["ACC_Temp_Post_Laminar"], frame["ACC_Laminar_Header"] = tmp, cnt
            info["repairs"].update({k: v for k, v in lam.items() if v})
    targets = target_columns(mill)
    measured = []
    for key, col in targets.items():
        if col in frame.columns:
            n = int((pd.to_numeric(frame[col], errors="coerce") > 0).sum())
            info["tested"][key] = n
            measured.append({"key": key, "column": col, "label": target_label(mill, key),
                             "unit": target_unit(mill, key), "tested": n})
    known = set(spec_cols) | set(targets.values()) | {"Heat_ID"}
    for col in frame.columns:
        if col not in known:
            n = int((pd.to_numeric(frame[col], errors="coerce") > 0).sum())
            measured.append({"key": None, "column": col, "label": str(col), "unit": "", "tested": n})
    info["measured"] = measured
    info["rows_usable"] = int(len(frame))
    info["heats"] = int(frame["Heat_ID"].nunique()) if "Heat_ID" in frame.columns else 0
    return frame, info


# --------------------------------------------------------------------------- public reader
def read_training_sheet(mill, source, filename="upload.xlsx"):
    """Read an uploaded workbook or CSV into ``(frame, info)`` ready for the Retrain fit.

    ``source`` is bytes or a file-like object. Raises ``ValueError`` with a message fit for the
    screen when the file is for the other mill, the layout has drifted, or columns are missing.
    """
    if mill not in LAYOUT:
        raise ValueError(f"Unknown mill {mill!r}")
    data = _to_bytes(source)
    name = (filename or "upload.xlsx").lower()
    if name.endswith(".csv") or not name.endswith((".xlsx", ".xlsm", ".xls")):
        if not name.endswith(".csv"):
            raise ValueError("Upload an .xlsx workbook or a .csv file.")
        return _read_flat(mill, data, filename)

    try:
        book = _Book(data)
    except Exception as exc:
        raise ValueError(f"The workbook could not be opened ({type(exc).__name__}).") from None
    sheet = _find_sheet(mill, book.names)
    if sheet is None:
        other = "HRC" if mill == "Plate" else "Plate"
        if _find_sheet(other, book.names) is not None:
            raise ValueError(
                f"This looks like the {LAYOUT[other]['label']} (sheet "
                f"'{LAYOUT[other]['sheet']}'), but the {mill} route is selected. "
                f"Switch route, or upload the {LAYOUT[mill]['label']} (sheet '{LAYOUT[mill]['sheet']}').")
        return _read_flat(mill, data, filename)

    info = _new_info(mill, filename, "campaign", sheet)
    info["format_label"] = f"{LAYOUT[mill]['label']} (sheet {sheet})"
    df, missing = _read_campaign(mill, book, sheet)
    info["unmatched"] = missing
    df = _clean_campaign(mill, df, info)
    return _finish(mill, df, info)


def resolve_target(mill, target, frame, info=None):
    """The column a requested target means.

    ``target`` is a column name already (Streamlit) or a target key such as ``TS_BN`` (the web
    page). A campaign sheet maps the key to its campaign column; a flat sheet falls back to its
    ``Measured`` column. Raises ValueError listing the choices when nothing fits.
    """
    if target in frame.columns:
        return target
    col = target_columns(mill).get(target)
    if col and col in frame.columns:
        return col
    if "Measured" in frame.columns:
        return "Measured"
    options = [m["column"] for m in (info or {}).get("measured", [])] or [
        c for c in frame.columns if c not in {r[1] for r in SPECS[mill]}]
    raise ValueError(f"Target {target!r} is not in the sheet. Measured columns found: "
                     + (", ".join(map(str, options)) or "none") + ".")


def summary_lines(info):
    """Short plain sentences describing what the reader did, for a caption or callout."""
    lines = [f"Read {info['rows_read']:,} rows from the {info['format_label']}; "
             f"{info['rows_usable']:,} usable across {info['heats']:,} heats."]
    if info.get("dropped"):
        parts = {"duplicate_rows": "duplicate rows", "no_gauge": "rows without a thickness",
                 "no_chemistry": "rows without C or Mn (none of the heat's other rows had them)"}
        lines.append("Dropped: " + "; ".join(f"{v:,} {parts.get(k, k)}"
                                              for k, v in info["dropped"].items() if v) + ".")
    reps = info.get("repairs") or {}
    if reps:
        lines.append(f"Repaired {sum(reps.values()):,} cells (decimal shifts, laminar text, "
                     "chemistry copied within a heat, transfer-bar ratio).")
    if info.get("filled_defaults"):
        lines.append("Not in the workbook, filled with the sidebar default: "
                     + ", ".join(info["filled_defaults"]) + ".")
    if info.get("derived"):
        lines.append("Derived: " + "; ".join(info["derived"]) + ".")
    return lines


# --------------------------------------------------------------------------- template
_ACRONYMS = {"id", "ys", "ts", "el", "ce", "rm", "fm", "tb", "wt", "pm", "ct", "ft", "sm", "no"}


def _literal(pattern):
    """The plain text a header/group regex stands for (``^t\\.bar\\s*temp`` -> ``t.bar temp``)."""
    text = pattern.strip("^$")
    text = text.replace(r"\s*", " ").replace(".*", " ").replace(r"\s+", " ")
    text = text.replace("\\", "")
    return re.sub(r"\s+", " ", text).strip()


def _title(text):
    words = []
    for w in text.split(" "):
        if w.lower() in _ACRONYMS or (len(w) == 1 and w.isalpha()):
            words.append(w.upper())
        else:
            words.append(w[:1].upper() + w[1:])
    return " ".join(words)


def template_labels(mill):
    """[(field, group label, header text)] in schema order, each pair matched back by the reader."""
    regex_cat = LAYOUT[mill]["regex_cat"]
    out = []
    for field in _schema(mill).SCHEMA:
        cat_pats = field.get("cat_patterns", [])
        group_ok = field.get("group", "")

        def fits(label, cat_pats=cat_pats):
            norm = _normalize(mill, label)
            if regex_cat:
                return any(re.search(cp, norm) for cp in cat_pats)
            return any(cp in norm for cp in cat_pats)
        candidates = [group_ok, _title(_literal(cat_pats[0])) if cat_pats else group_ok]
        label = next((c for c in candidates if c and fits(c)), candidates[-1])
        out.append((field["name"], label, _title(_literal(field["header_patterns"][0]))))
    return out


def training_template_bytes(mill):
    """An empty campaign sheet: same sheet name, group row, header row and data start as the plant's
    workbook, generated from the mill's ``column_schema``. Fill from row 4 and upload it."""
    import openpyxl
    from openpyxl.styles import Font
    cfg = LAYOUT[mill]
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = cfg["sheet"]
    last = None
    for col, (_, group, header) in enumerate(template_labels(mill), start=1):
        if group != last:
            ws.cell(row=cfg["group_row"] + 1, column=col, value=group).font = Font(bold=True)
            last = group
        ws.cell(row=cfg["header_row"] + 1, column=col, value=header).font = Font(bold=True)
        ws.column_dimensions[openpyxl.utils.get_column_letter(col)].width = max(12, len(header) + 2)
    ws.freeze_panes = f"A{cfg['first_data'] + 1}"
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()
