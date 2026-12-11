"""Post-laminar temperature: how well do the process parameters predict it, and a small physical formula.

Question answered here: given plate gauge T, width W, number of laminar headers H, laminar speed v and the
finish-mill finish temperature FRT, what temperature does the plate have after the laminar section?  The
app's former rule (drop = 176 * H / T) was far off on real data, so this script fits, cross-validates and
bootstraps a replacement.  It does not touch the apps; the chosen form (S2_full_vq) and its coefficients are
copied by hand into app/core/physics.py::post_laminar_temp.

    python -m modal run scripts/training/fit_laminar_modal.py                      # full run
    python -m modal run scripts/training/fit_laminar_modal.py --quick              # pipeline smoke test (1 repeat, 8 bootstrap draws, 6 forms)
    python -m modal run scripts/training/fit_laminar_modal.py --rows-pickle <sheet.pkl>    # a pickled DataFrame of the sheet rows (header rows included) skips the workbook read
    python -m modal run scripts/training/fit_laminar_modal.py --force-form A3_kHpr_W   # override the pick

What runs where
 * Locally (parsing only, no fitting): the workbook sheet `2026` is read through
   `Plate/script/extract_rolling_data.py::load_data_from_excel` (python-calamine, no Excel COM), the
   laminar header text is parsed exactly as `Plate/script/ml/data_prep.py::parse_laminar_header`, decimal
   typos are repaired with `fix_decimal_typo` and the bounds of `Plate/script/ml/config.py`, and a SLIM
   table of numeric columns plus an anonymous integer group id (one per melt) is built.  Heat ids, batch
   ids, customers, orders and dates never leave the machine; the slim table is the only thing sent.
 * On Modal (app `hrcm-laminar-fit`, `modal run` only, never `modal deploy`): every fit, every grouped
   cross-validation (5-fold by melt, repeated 5x), the time holdout (last 20 % of dates, melts that
   straddle the cut removed from training), the LightGBM ceilings and the 200x bootstrap by melt.
 * Back on the local machine: only aggregates (metrics, coefficients, quantiles, medians by month or
   header count) are written, to `--out-dir`: `laminar_model.json`, `fit_results.json`, `report.txt`.
   Nothing row-level is written anywhere.

Model family (error convention everywhere: error = observed - predicted, so a negative bias means the
model predicts too hot):

    y     = k0 * (20/T)^r0  +  k1 * H^p * (20/T)^r * (1800/W)^s * (90/v)^q          [y >= 0]
    Tpost = Tw + (FRT - Tw) * exp(-y)                                                  [Tw = 30 C]

    ln((FRT - Tw) / (Tpost - Tw)) = y: the first term is air / roll-water cooling over the plate's own
    surface-to-volume ratio, the second is the laminar sprays.  Every coefficient and exponent is bounded
    >= 0 (q in [0, 1.5]) so the signs are right by construction: more headers -> cooler, faster ->
    hotter, thicker -> hotter, hotter FRT -> hotter, wider -> not cooler; Tpost is finite, >= Tw and never
    above FRT.  The loss is soft-L1 (scale 10 C) on the TEMPERATURE residual.  Plants' own cooling
    severity factor CSF = H*1000/(v*T) * (1800/W)^0.35 is tested as a driver too.

The shipped form (decision of the project owner, run with --force-form S2_full_vq) uses exactly five inputs: gauge T,
FRT, headers H, laminar speed v and width W; passes, entry temperature, drafting, TB ratio and length are only
reported as checks.

Speed (logged for only ~3 % of the rows, almost a function of gauge) is handled like this: rows without a
logged speed use the standard speed for their gauge, a 3-level step (120 / 90 / 60) whose two cut
points are learned from the speed rows.  The identifiability block of the report quantifies how much
independent variation in speed there is (same gauge band, same headers, different speed).
"""

import argparse
import io
import json
import math
import os
import re
import sys
import tempfile
import time

import modal

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_XLSX = os.path.join(REPO_ROOT, "Data Training", "01. PLATE DATA ROLLING.xlsx")
DEFAULT_OUT = os.path.join(tempfile.gettempdir(), "laminar_fit")

# 0-based sheet columns of sheet "2026" (row index 2 of the sheet holds the header texts, data from index 3)
COLUMNS = {
    "date": (3, "roll date"), "heat": (11, "heat id"), "T": (19, "t plate"), "W": (20, "w plate"),
    "L": (21, "l plate"), "rt": (28, "rolling type"), "rmft": (35, "rm finish temp"), "tb": (36, "tb"),
    "tbr": (37, "tb ratio"), "entry": (45, "temp before rolling fm"), "frt": (46, "finish temp fm"),
    "npass": (47, "number of passes fm"), "hdr": (48, "laminar header"),
    "post": (49, "temperature post laminar"), "speed": (50, "laminar rot speed"),
    "last": (53, "last pass drafting"),
}
# physical bounds (Plate/script/ml/config.py::PHYSICAL_BOUNDS) used by the decimal-typo repair
BOUNDS = {"T": (4.0, 160.0), "W": (800.0, 4500.0), "frt": (680.0, 1050.0), "post": (400.0, 950.0),
          "entry": (750.0, 1150.0), "tbr": (1.05, 6.0), "last": (0.1, 15.0), "rmft": (750.0, 1150.0),
          "npass": (1.0, 30.0)}
FRT_KEEP = (650.0, 1050.0)          # FRT is kept as logged inside this range, repaired outside it
VALID_SPEEDS = (60.0, 70.0, 90.0, 120.0)
RT_CODE = {"AR": 0, "CR": 1, "TMCP": 2}
RT_NAME = {0: "AR", 1: "CR", 2: "TMCP"}
GAUGE_BANDS = [0, 8, 10, 12, 16, 20, 25, 30, 40, 60, 1000]
TW = 30.0

app = modal.App("hrcm-laminar-fit")
image = (modal.Image.debian_slim(python_version="3.12")
         .pip_install("numpy", "pandas<3", "scipy", "scikit-learn==1.9.1", "lightgbm==4.7.0"))
FN = dict(image=image, cpu=8.0, memory=16384, timeout=7200)


# ============================================================================================
# local: workbook -> slim table (parsing only)
# ============================================================================================
def parse_header(val):
    """Active laminar headers from the sheet text; mirrors data_prep.parse_laminar_header (0 = none)."""
    import pandas as pd
    if val is None or (not isinstance(val, str) and pd.isna(val)):
        return 0.0
    s = str(val).strip().upper()
    if s in ("", "NONE", "NAN", "-"):
        return 0.0
    try:
        x = float(s)
        if 500.0 <= x <= 1050.0:          # a temperature typed into the header column
            return 0.0
        if 1.0 <= x <= 20.0:
            return x
    except ValueError:
        pass
    m = re.search(r"(\d+)\s*H|H\s*(\d+)", s)
    return float(m.group(1) or m.group(2)) if m else 0.0


def repair(val, lo, hi, keep=None):
    """fix_decimal_typo from data_prep.py: as logged, else /100, /10, /1000, else NaN."""
    if val is None or val != val:
        return float("nan")
    if keep is not None and keep[0] <= val <= keep[1]:
        return float(val)
    if lo <= val <= hi:
        return float(val)
    for div in (100.0, 10.0, 1000.0):
        if lo <= val / div <= hi:
            return val / div
    return float("nan")


def read_rows(xlsx, sheet="2026"):
    """Raw rows of the sheet as a DataFrame with 0-based integer columns (header rows included)."""
    import pandas as pd
    sys.path.insert(0, os.path.join(REPO_ROOT, "Plate", "script"))
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "extract_rolling_data", os.path.join(REPO_ROOT, "Plate", "script", "extract_rolling_data.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(os.path.join(REPO_ROOT, "Plate", "script"))
    rows = mod.load_data_from_excel(xlsx, sheet_name=sheet)
    width = max(len(r) for r in rows)
    return pd.DataFrame([list(r) + [None] * (width - len(r)) for r in rows])


def build_table(raw, seed=20261210):
    """Slim numeric table of the usable laminar rows + a dictionary of data-quality counts.

    `raw` has the sheet rows with 0-based columns; header texts are checked at row index 2.
    """
    import numpy as np
    import pandas as pd
    for key, (idx, name) in COLUMNS.items():
        got = str(raw.iloc[2, idx]).strip().lower()
        if got != name:
            raise SystemExit(f"LAYOUT DRIFT: column {idx} ('{key}') header is '{got}', expected '{name}'. "
                             "Nothing was fitted; update COLUMNS.")
    d = raw.iloc[3:].reset_index(drop=True)
    num = lambda c: pd.to_numeric(d[COLUMNS[c][0]], errors="coerce")
    q = {"sheet_rows": int(len(d))}
    out = pd.DataFrame(index=d.index)
    for c in ("T", "W", "frt", "post", "entry", "tbr", "last", "rmft", "npass", "L"):
        out[c] = num(c)
    raw_vals = {c: out[c].copy() for c in ("frt", "post", "entry", "T", "W")}
    for c, (lo, hi) in BOUNDS.items():
        keep = FRT_KEEP if c == "frt" else None
        out[c] = [repair(v, lo, hi, keep) for v in out[c].to_numpy(dtype=float)]
    out["L"] = out["L"].where(out["L"].between(1.0, 80.0))
    for c, v in raw_vals.items():
        lo, hi = BOUNDS[c]
        keep = FRT_KEEP if c == "frt" else (lo, hi)
        bad = ~v.between(*keep) & v.notna()
        q[f"typo_{c}_seen"] = int(bad.sum())
        q[f"typo_{c}_repaired"] = int((bad & out[c].notna()).sum())
    out["hdr"] = [parse_header(v) for v in d[COLUMNS["hdr"][0]]]
    sp = num("speed")
    out["vlog"] = sp.where(sp.isin(VALID_SPEEDS))
    out["rt"] = d[COLUMNS["rt"][0]].astype(str).str.strip().str.upper().map(RT_CODE)
    date = pd.to_datetime(d[COLUMNS["date"][0]], errors="coerce")
    heat = d[COLUMNS["heat"][0]].astype("string").str.strip().str.upper().str.replace(r"\.0+$", "", regex=True)
    q["rows_with_header_text"] = int((out["hdr"] > 0).sum())
    ok = (out["hdr"] >= 1) & out["post"].notna() & out["frt"].notna() & out["T"].notna() & out["W"].notna() \
        & out["rt"].notna() & date.notna()
    q["rows_active_headers_complete"] = int(ok.sum())
    drop = out["frt"] - out["post"]
    q["rows_drop_not_positive"] = int((ok & (drop <= 0)).sum())
    ok &= drop > 0
    ok &= out["frt"].between(*FRT_KEEP) & out["post"].between(*BOUNDS["post"])
    q["rows_usable"] = int(ok.sum())
    out = out.loc[ok].copy()
    date = date.loc[ok]
    heat = heat.loc[ok]
    out["day"] = (date - date.min()).dt.days.astype(int)
    out["month"] = date.dt.month.astype(int)
    out["rt"] = out["rt"].astype(int)
    # anonymous integer group id per melt, in random order; a missing id becomes its own group
    rng = np.random.RandomState(seed)
    codes, uniq = pd.factorize(heat.fillna("__missing__"))
    perm = rng.permutation(len(uniq))
    gid = perm[codes]
    miss = heat.isna().to_numpy()
    gid = np.where(miss, len(uniq) + np.arange(len(gid)), gid)
    out["gid"] = gid.astype(int)
    q["melts"] = int(out["gid"].nunique())
    q["rows_with_speed"] = int(out["vlog"].notna().sum())
    out = out.sample(frac=1.0, random_state=seed).reset_index(drop=True)      # row order carries no sequence
    cols = ["gid", "day", "month", "rt", "T", "W", "L", "hdr", "vlog", "frt", "post", "npass", "entry",
            "last", "tbr", "rmft"]
    return out[cols], q


# ============================================================================================
# model code (runs inside the container; numpy / scipy / lightgbm are imported lazily)
# ============================================================================================
PN = ["k0", "r0", "k1", "p", "r", "s", "q"]
LO = dict(k0=0.0, r0=0.0, k1=0.0, p=0.0, r=0.0, s=0.0, q=0.0)
HI = dict(k0=5.0, r0=3.0, k1=5.0, p=2.5, r=3.0, s=3.0, q=1.5)
INIT = dict(k0=0.03, r0=1.0, k1=0.08, p=0.7, r=0.8, s=0.3, q=0.7)
BASE_FIXED = dict(k0=0.0, r0=1.0, k1=0.08, p=1.0, r=1.0, s=0.0, q=0.0)


def F(name, label, free, fixed=None, driver="hdr", tw=TW, usable=True, speed=False):
    fx = dict(BASE_FIXED)
    fx.update(fixed or {})
    return dict(name=name, label=label, free=list(free), fixed=fx, driver=driver, tw=tw, usable=usable,
                speed=speed or "q" in free or fx.get("q", 0.0) != 0.0 or driver == "csf")


FORMS = [
    F("A1_kHr", "y = k1 H (20/T)^r", ["k1", "r"]),
    F("A2_kHpr", "y = k1 H^p (20/T)^r", ["k1", "p", "r"]),
    F("A3_kHprs", "y = k1 H^p (20/T)^r (1800/W)^s", ["k1", "p", "r", "s"]),
    F("A5_k0c_kHprs", "y = k0 + k1 H^p (20/T)^r (1800/W)^s", ["k0", "k1", "p", "r", "s"], dict(r0=0.0)),
    F("F1_full", "y = k0 (20/T)^r0 + k1 H^p (20/T)^r (1800/W)^s", ["k0", "r0", "k1", "p", "r", "s"]),
    F("S3_kHpr_vq", "A2 * (90/v)^q", ["k1", "p", "r", "q"]),
    F("S3_kHpr_v1", "A2 * (90/v)", ["k1", "p", "r"], dict(q=1.0)),
    F("S1_kHprs_vq", "A3 * (90/v)^q", ["k1", "p", "r", "s", "q"]),
    F("S1_kHprs_v1", "A3 * (90/v)", ["k1", "p", "r", "s"], dict(q=1.0)),
    F("S2_full_vq", "F1 * (90/v)^q", ["k0", "r0", "k1", "p", "r", "s", "q"]),
    F("S2_full_v1", "F1 * (90/v)", ["k0", "r0", "k1", "p", "r", "s"], dict(q=1.0)),
    F("C0_csf", "y = k1 CSF", ["k1"], dict(p=1.0, k0=0.0), driver="csf"),
    F("C1_csf_p", "y = k1 CSF^p", ["k1", "p"], dict(k0=0.0), driver="csf"),
    F("C2_air_csf", "y = k0 (20/T)^r0 + k1 CSF^p", ["k0", "r0", "k1", "p"], driver="csf"),
    F("F1_Tw20", "F1 with Tw = 20", ["k0", "r0", "k1", "p", "r", "s"], tw=20.0, usable=False),
    F("F1_Tw50", "F1 with Tw = 50", ["k0", "r0", "k1", "p", "r", "s"], tw=50.0, usable=False),
    F("F1_Tw100", "F1 with Tw = 100", ["k0", "r0", "k1", "p", "r", "s"], tw=100.0, usable=False),
]
FORM_BY = {f["name"]: f for f in FORMS}
EXTRAS = {"npass": "FM passes", "entry": "temp before FM", "last": "last-pass drafting", "tbr": "TB ratio",
          "L": "plate length"}


def np_():
    import numpy as np
    return np


def y_value(th, T, W, H, v, driver, mult=1.0):
    np = np_()
    air = th["k0"] * (20.0 / T) ** th["r0"] if th["k0"] > 0 else 0.0
    if driver == "csf":
        csf = H * 1000.0 / (v * T) * (1800.0 / W) ** 0.35
        wat = th["k1"] * csf ** th["p"]
    else:
        wat = th["k1"] * H ** th["p"] * (20.0 / T) ** th["r"] * (1800.0 / W) ** th["s"] * (90.0 / v) ** th["q"]
    return air + wat * mult


def phys_predict(th, tw, driver, frt, T, W, H, v, mult=1.0):
    np = np_()
    return tw + (frt - tw) * np.exp(-y_value(th, T, W, H, v, driver, mult))


def metrics(obs, pred):
    np = np_()
    obs = np.asarray(obs, float)
    pred = np.asarray(pred, float)
    m = np.isfinite(pred) & np.isfinite(obs)
    if m.sum() == 0:
        return dict(n=0, mae=float("nan"), rmse=float("nan"), bias=float("nan"), r2=float("nan"))
    e = obs[m] - pred[m]
    ss = float(((obs[m] - obs[m].mean()) ** 2).sum())
    return dict(n=int(m.sum()), mae=float(np.abs(e).mean()), rmse=float(np.sqrt((e ** 2).mean())),
                bias=float(e.mean()), r2=float(1.0 - (e ** 2).sum() / ss) if ss > 0 else float("nan"))


class AppFormula:
    """The rule that shipped before this fit (drop = 176 H / T), kept as the benchmark to beat."""
    name = "0_app_formula"
    n_params = 1
    has_speed = False

    def fit(self, d):
        return None

    def predict(self, st, d):
        np = np_()
        return np.maximum(200.0, d["frt"].to_numpy() - 176.0 * np.maximum(0.0, d["hdr"].to_numpy())
                          / np.maximum(1.0, d["T"].to_numpy()))


class TableLookup:
    """Median drop by gauge band x headers (backoff: headers only, then global median)."""
    name = "0b_table_lookup"
    n_params = 0
    has_speed = False

    def fit(self, d):
        np = np_()
        import pandas as pd
        band = pd.cut(d["T"], GAUGE_BANDS, labels=False).to_numpy()
        df = pd.DataFrame(dict(b=band, h=d["hdr"].to_numpy(), dr=(d["frt"] - d["post"]).to_numpy()))
        cell = df.groupby(["b", "h"])["dr"].agg(["median", "size"])
        cell = cell[cell["size"] >= 5]["median"].to_dict()
        hd = df.groupby("h")["dr"].median().to_dict()
        return dict(cell=cell, hd=hd, glob=float(df["dr"].median()))

    def predict(self, st, d):
        np = np_()
        import pandas as pd
        band = pd.cut(d["T"], GAUGE_BANDS, labels=False).to_numpy()
        drops = [st["cell"].get((b, h), st["hd"].get(h, st["glob"])) for b, h in zip(band, d["hdr"].to_numpy())]
        return d["frt"].to_numpy() - np.asarray(drops, float)


class PhysModel:
    has_speed = True

    def __init__(self, form, extras=(), tmcp_flag=False, name=None, std_speed=False):
        self.form = form
        self.extras = tuple(extras)
        self.tmcp_flag = tmcp_flag
        self.std_speed = std_speed
        self.name = name or form["name"]
        self.has_speed = form["speed"]
        self.n_params = len(form["free"]) + len(self.extras) + (1 if tmcp_flag else 0)

    # -- arrays -------------------------------------------------------------------------
    def _arr(self, d):
        np = np_()
        v = d["v"].to_numpy() if not self.std_speed else d["vstd"].to_numpy()
        z = np.column_stack([d["z_" + e].to_numpy() for e in self.extras]) if self.extras else None
        mult_flag = (d["rt"].to_numpy() == 2).astype(float)
        return (d["frt"].to_numpy(), d["T"].to_numpy(), d["W"].to_numpy(), d["hdr"].to_numpy(), v, z, mult_flag)

    def _theta(self, x):
        th = dict(self.form["fixed"])
        for k, val in zip(self.form["free"], x[:len(self.form["free"])]):
            th[k] = float(val)
        return th

    def _pred(self, x, arr):
        np = np_()
        frt, T, W, H, v, z, flag = arr
        nf = len(self.form["free"])
        th = self._theta(x)
        pos = nf
        c = 0.0
        if self.tmcp_flag:
            c = x[pos]
            pos += 1
        mult = np.exp(c * flag) if self.tmcp_flag else 1.0
        base = phys_predict(th, self.form["tw"], self.form["driver"], frt, T, W, H, v, mult)
        if z is not None:
            base = base + z @ np.asarray(x[pos:pos + z.shape[1]])
        return base

    def starts(self):
        fr = self.form["free"]
        base = [INIT.get(k, 0.0) for k in fr]
        if self.form["driver"] == "csf":
            base = [0.06 if k == "k1" else INIT[k] for k in fr]
            base = [1.0 if k == "p" else b for k, b in zip(fr, base)]
        out = [list(base)]
        out.append([min(HI[k] * 0.9, b * (2.0 if k == "k1" else 1.4)) for k, b in zip(fr, base)])
        out.append([b * (0.6 if k != "k1" else 0.7) for k, b in zip(fr, base)])
        out.append([1.0 if k in ("p", "r") else b for k, b in zip(fr, base)])
        tail = ([0.0] if self.tmcp_flag else []) + [0.0] * len(self.extras)
        return [s + tail for s in out]

    def fit(self, d, x_init=None):
        np = np_()
        from scipy.optimize import least_squares
        arr = self._arr(d)
        post = d["post"].to_numpy()
        fr = self.form["free"]
        lo = [LO[k] for k in fr] + ([-2.0] if self.tmcp_flag else []) + [-100.0] * len(self.extras)
        hi = [HI[k] for k in fr] + ([2.0] if self.tmcp_flag else []) + [100.0] * len(self.extras)
        best = None
        starts = [x_init] if x_init is not None else self.starts()
        for x0 in starts:
            x0 = np.clip(np.asarray(x0, float), np.asarray(lo) + 1e-6, np.asarray(hi) - 1e-6)
            try:
                res = least_squares(lambda x: self._pred(x, arr) - post, x0, bounds=(lo, hi), loss="soft_l1",
                                    f_scale=10.0, x_scale="jac", max_nfev=300)
            except Exception:
                continue
            if best is None or res.cost < best.cost:
                best = res
        return None if best is None else best.x

    def predict(self, st, d):
        np = np_()
        if st is None:
            return np.full(len(d), np.nan)
        return self._pred(st, self._arr(d))


class SplitPhys:
    """Separate physics fits for TMCP and for AR+CR ('routine'), the two-population alternative."""
    has_speed = True

    def __init__(self, form, extras=(), name=None):
        self.form = form
        self.extras = tuple(extras)
        self.name = name or form["name"] + "|split"
        self.n_params = 2 * (len(form["free"]) + len(self.extras))
        self.has_speed = form["speed"]

    def fit(self, d):
        t = d["rt"].to_numpy() == 2
        a, b = PhysModel(self.form, self.extras), PhysModel(self.form, self.extras)
        return (a, a.fit(d[t]), b, b.fit(d[~t]))

    def predict(self, st, d):
        np = np_()
        a, xa, b, xb = st
        t = d["rt"].to_numpy() == 2
        out = np.full(len(d), np.nan)
        if t.any():
            out[t] = a.predict(xa, d[t])
        if (~t).any():
            out[~t] = b.predict(xb, d[~t])
        return out


class MedianPost:
    """Baseline that ignores FRT and headers: median post-laminar temperature by route (x gauge band)."""
    has_speed = False

    def __init__(self, name, by_band):
        self.name, self.by_band, self.n_params = name, by_band, 0

    def _key(self, d):
        import pandas as pd
        if self.by_band:
            return list(zip(d["rt"].to_numpy(), pd.cut(d["T"], GAUGE_BANDS, labels=False).to_numpy()))
        return list(d["rt"].to_numpy())

    def fit(self, d):
        import pandas as pd
        k = pd.Series(self._key(d), index=d.index).astype(str)
        med = d["post"].groupby(k).median().to_dict()
        rt = d["post"].groupby(d["rt"]).median().to_dict()
        return med, rt, float(d["post"].median())

    def predict(self, st, d):
        import pandas as pd
        np = np_()
        med, rt, g = st
        k = pd.Series(self._key(d), index=d.index).astype(str)
        return np.array([med.get(a, rt.get(r, g)) for a, r in zip(k, d["rt"].to_numpy())], float)


LGB_BASE = dict(n_estimators=400, learning_rate=0.05, num_leaves=15, min_child_samples=100, subsample=0.8,
                subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0, objective="huber", alpha=15.0,
                n_jobs=1, verbose=-1, random_state=7)
MONO = {"hdr": -1, "v": 1, "frt": 1}


class LGBModel:
    has_speed = True

    def __init__(self, name, feats, mono, n_estimators=500):
        self.name, self.feats, self.mono, self.n_est = name, list(feats), mono, n_estimators
        self.n_params = -1
        self.has_speed = "v" in feats

    def fit(self, d):
        import lightgbm as lgb
        kw = dict(LGB_BASE)
        kw["n_estimators"] = self.n_est
        if self.mono:
            kw["monotone_constraints"] = [MONO.get(f, 0) for f in self.feats]
        m = lgb.LGBMRegressor(**kw)
        m.fit(d[self.feats].to_numpy(float), d["post"].to_numpy(float))
        return m

    def predict(self, st, d):
        return st.predict(d[self.feats].to_numpy(float))


# -- parallel helper (fork pool; data lives in module globals so only indices are pickled) ------------
_G = {}


def _task(args):
    mi, tr, te = args
    model = _G["models"][mi]
    d = _G["df"]
    st = model.fit(d.iloc[tr])
    p = model.predict(st, d.iloc[te])
    if getattr(model, "has_speed", False) and "dstd" in _G:
        p2 = model.predict(st, _G["dstd"].iloc[te]) if _G.get("std_ok", {}).get(mi, False) else None
    else:
        p2 = None
    return mi, te, p, p2


def make_folds(gid, k, seed):
    np = np_()
    ug = np.unique(gid)
    perm = np.random.RandomState(seed).permutation(len(ug))
    fold_of = np.empty(len(ug), int)
    fold_of[perm] = np.arange(len(ug)) % k
    return fold_of[np.searchsorted(ug, gid)]


# ============================================================================================
# the analysis
# ============================================================================================
def std_speed_table(d):
    """Three-level step 120/90/60 by gauge, cut points learned from the speed rows."""
    np = np_()
    s = d[d["vlog"].notna()]
    levels = (120.0, 90.0, 60.0)
    best = None
    for c1 in range(8, 40):
        for c2 in range(c1 + 1, 80):
            pred = np.where(s["T"] <= c1, 120.0, np.where(s["T"] <= c2, 90.0, 60.0))
            hit = float((pred == s["vlog"].to_numpy()).sum())
            if best is None or hit > best[0] + 1e-9:
                best = (hit, c1, c2)
    hit, c1, c2 = best
    return dict(cut1=c1, cut2=c2, table=[dict(T_max=c1, speed=120.0), dict(T_max=c2, speed=90.0),
                                         dict(T_max=None, speed=60.0)],
                agreement=hit / len(s), n_rows=int(len(s)))


def std_speed(T, tab):
    np = np_()
    return np.where(np.asarray(T) <= tab["cut1"], 120.0, np.where(np.asarray(T) <= tab["cut2"], 90.0, 60.0))


def identifiability(d, tab):
    """How much of the logged speed varies independently of gauge and headers?"""
    np = np_()
    import pandas as pd
    s = d[d["vlog"].notna()].copy()
    out = dict(rows=int(len(s)), heats=int(s["gid"].nunique()),
               speed_counts={str(int(k)): int(v) for k, v in s["vlog"].value_counts().items()},
               route_counts={RT_NAME[int(k)]: int(v) for k, v in s["rt"].value_counts().items()},
               months=[int(s["month"].min()), int(s["month"].max())])
    out["std_table_agreement"] = tab["agreement"]
    s["lnv"] = np.log(s["vlog"])
    s["drop"] = s["frt"] - s["post"]
    s["tb"] = pd.cut(s["T"], GAUGE_BANDS, labels=False)
    from scipy.stats import spearmanr
    out["spearman_speed_vs_T"] = float(spearmanr(s["vlog"], s["T"])[0])

    def r2_of(keys):
        grp = s.groupby(keys)["lnv"]
        resid = s["lnv"] - grp.transform("mean")
        return float(1.0 - (resid ** 2).sum() / ((s["lnv"] - s["lnv"].mean()) ** 2).sum())
    s["tfine"] = pd.cut(s["T"], [0, 10, 12, 14, 16, 18, 20, 22, 25, 28, 30, 35, 40, 60, 1000], labels=False)
    out["R2_lnv_by_gauge_band"] = r2_of("tb")
    out["R2_lnv_by_fine_gauge_band"] = r2_of("tfine")
    out["R2_lnv_by_fine_gauge_band_x_headers"] = r2_of(["tfine", "hdr"])
    for key, name in (("tb", "band"), (["tfine", "hdr"], "fine_band_x_hdr")):
        g = s.groupby(key)
        mixed = g["vlog"].transform("nunique") > 1
        n_cells = int(g["vlog"].nunique().gt(1).sum())
        minority = s[mixed].groupby(key if isinstance(key, list) else [key])["vlog"] \
            .transform(lambda x: (x != x.mode().iloc[0]).astype(int)) if mixed.any() else None
        out[f"cells_{name}"] = dict(
            mixed_cells=n_cells, rows_in_mixed_cells=int(mixed.sum()), heats_in_mixed_cells=int(s[mixed]["gid"].nunique()),
            minority_speed_rows=int(minority.sum()) if minority is not None else 0,
            minority_speed_heats=int(s[mixed][minority.astype(bool)]["gid"].nunique()) if minority is not None else 0)
    # within-cell (fine gauge band x headers) slope of drop on ln v, cluster-robust by melt
    g = s.groupby(["tfine", "hdr"])
    mixed = g["vlog"].transform("nunique") > 1
    m = s[mixed]
    if len(m) > 10:
        x = m["lnv"] - m.groupby(["tfine", "hdr"])["lnv"].transform("mean")
        y = m["drop"] - m.groupby(["tfine", "hdr"])["drop"].transform("mean")
        sxx = float((x * x).sum())
        b = float((x * y).sum() / sxx)
        e = y - b * x
        sc = (x * e).groupby(m["gid"]).sum()
        se = float(np.sqrt((sc ** 2).sum()) / sxx)
        out["within_cell_drop_per_lnv_C"] = dict(slope=b, se_cluster=se, rows=int(len(m)),
                                                heats=int(m["gid"].nunique()),
                                                note="negative = faster line speed gives a smaller drop")
    return out


def run_cv(models, df, dstd, reps, k, n_jobs, seed0=100):
    """Grouped repeated CV for several models at once.

    Returns ({name: oof array (reps, n)}, {name: oof array with the standard speed substituted for the
    logged one}); every repeat re-draws the assignment of melts to folds.
    """
    np = np_()
    n = len(df)
    gid = df["gid"].to_numpy()
    _G["df"] = df
    _G["dstd"] = dstd
    _G["models"] = models
    _G["std_ok"] = {i: bool(getattr(m, "has_speed", False) and getattr(m, "form", None) is not None
                            and not getattr(m, "std_speed", False)) for i, m in enumerate(models)}
    oof = {m.name: np.full((reps, n), np.nan) for m in models}
    oof_std = {m.name: np.full((reps, n), np.nan) for m in models}
    flat = []
    for rep in range(reps):
        folds = make_folds(gid, k, seed0 + rep)
        for f in range(k):
            te = np.where(folds == f)[0]
            tr = np.where(folds != f)[0]
            for mi in range(len(models)):
                flat.append((mi, tr, te, rep))
    import multiprocessing as mp
    with mp.get_context("fork").Pool(n_jobs) as pool:
        for j, (mi, te, p, p2) in enumerate(pool.imap(_task, [(a, b, c) for a, b, c, _ in flat], chunksize=1)):
            rep = flat[j][3]
            oof[models[mi].name][rep, te] = p
            if p2 is not None:
                oof_std[models[mi].name][rep, te] = p2
    return oof, oof_std


def pop_masks(df):
    np = np_()
    return {"all": np.ones(len(df), bool), "speed": df["vlog"].notna().to_numpy(),
            "TMCP": (df["rt"] == 2).to_numpy(), "ARCR": (df["rt"] != 2).to_numpy(),
            "CR": (df["rt"] == 1).to_numpy(), "AR": (df["rt"] == 0).to_numpy()}


def cv_summary(oof, df, masks):
    """Mean over repeats of the pooled-OOF metrics, per population, plus sd over repeats of the all-row MAE."""
    np = np_()
    obs = df["post"].to_numpy()
    out = {}
    for pop, m in masks.items():
        rows = [metrics(obs[m], oof[r][m]) for r in range(oof.shape[0])]
        if rows[0]["n"] == 0:
            continue
        agg = {k: float(np.nanmean([r[k] for r in rows])) for k in ("mae", "rmse", "bias", "r2")}
        agg["n"] = rows[0]["n"]
        agg["mae_sd_over_reps"] = float(np.nanstd([r["mae"] for r in rows]))
        agg["nonfinite"] = int(np.sum(~np.isfinite(oof[:, m])))
        out[pop] = agg
    return out


def holdout_split(df, frac=0.2):
    np = np_()
    cut = np.quantile(df["day"].to_numpy(), 1.0 - frac)
    te = df["day"].to_numpy() > cut
    bad = set(df.loc[te, "gid"].unique())
    tr = (~te) & ~df["gid"].isin(bad).to_numpy()
    return np.where(tr)[0], np.where(te)[0], float(cut)


def sign_check(th, tw, driver, mult_none=True):
    """Grid check of the five required signs, finiteness and Tpost <= FRT for a parameter dict."""
    np = np_()
    g = np.random.RandomState(1)
    n = 4000
    T = g.uniform(6, 120, n)
    W = g.uniform(1200, 3200, n)
    H = g.randint(1, 11, n).astype(float)
    v = g.choice([60.0, 90.0, 120.0], n)
    frt = g.uniform(700, 950, n)
    f = lambda **kw: phys_predict(th, tw, driver, kw.get("frt", frt), kw.get("T", T), kw.get("W", W),
                                  kw.get("H", H), kw.get("v", v))
    base = f()
    res = dict(finite=bool(np.isfinite(base).all()), never_above_frt=bool((base <= frt + 1e-9).all()),
               not_below_tw=bool((base >= tw - 1e-9).all()))
    res["more_headers_cooler"] = bool((f(H=H + 1) <= base + 1e-9).all())
    res["faster_hotter"] = bool((f(v=v * 1.2) >= base - 1e-9).all())
    res["thicker_hotter"] = bool((f(T=T * 1.2) >= base - 1e-9).all())
    res["hotter_frt_hotter"] = bool((f(frt=frt + 20) >= base - 1e-9).all())
    res["wider_not_cooler"] = bool((f(W=W * 1.2) >= base - 1e-9).all())
    res["all_ok"] = all(res.values())
    return res


def form_formula(form, th):
    r = lambda x: f"{x:.4g}"
    if form["driver"] == "csf":
        wat = f"{r(th['k1'])} * CSF^{r(th['p'])}" if form["name"] != "C0_csf" else f"{r(th['k1'])} * CSF"
        air = f"{r(th['k0'])} * (20/T)^{r(th['r0'])} + " if th["k0"] > 0 else ""
        return f"y = {air}{wat},  CSF = H*1000/(v*T) * (1800/W)^0.35"
    terms = [f"{r(th['k1'])}", f"H^{r(th['p'])}" if abs(th["p"] - 1) > 1e-9 else "H",
             f"(20/T)^{r(th['r'])}"]
    if th["s"] > 0 or "s" in form["free"]:
        terms.append(f"(1800/W)^{r(th['s'])}")
    if th["q"] > 0 or "q" in form["free"]:
        terms.append(f"(90/v)^{r(th['q'])}" if abs(th["q"] - 1) > 1e-9 else "(90/v)")
    air = f"{r(th['k0'])} * (20/T)^{r(th['r0'])} + " if th["k0"] > 0 and th["r0"] != 0 else \
        (f"{r(th['k0'])} + " if th["k0"] > 0 else "")
    return f"y = {air}{' * '.join(terms)}"




def repeat_floor(df):
    """Spread of the post-laminar temperature among plates with the same T, W, headers and FRT (10 C bin)."""
    np = np_()
    g = df.assign(fb=(df["frt"] // 10).astype(int)).groupby(["T", "W", "hdr", "fb"])
    st = g["post"].agg(["std", "size"])
    st["melts"] = g["gid"].nunique()
    big = st[st["size"] >= 8]
    out = dict(groups=int(len(big)), median_sd=float(big["std"].median()),
               single_melt_share=float((big["melts"] == 1).mean()))
    multi = big[big["melts"] >= 3]
    out["groups_3plus_melts"] = int(len(multi))
    out["median_sd_3plus_melts"] = float(multi["std"].median()) if len(multi) else float("nan")
    return out


def icc_block(resid, gid, day):
    """Share of the out-of-fold residual variance that is a melt-level / day-level offset, and the spread inside."""
    np = np_()
    import pandas as pd
    s = pd.Series(np.asarray(resid, float))
    out = {}
    for nme, key in (("melt", gid), ("day", day)):
        key = pd.Series(np.asarray(key))
        g = s.groupby(key)
        n, m = g.transform("size"), g.transform("mean")
        tot = float(((s - s.mean()) ** 2).sum())
        big = n >= 5
        ng = int(key[big].nunique())
        within = float(np.sqrt(((s - m)[big] ** 2).sum() / max(1, int(big.sum()) - ng))) if big.any() else float("nan")
        out[nme] = dict(between_share=float(((m - s.mean()) ** 2).sum() / tot), within_sd_groups_ge5=within,
                        groups=int(g.ngroups))
    return out


def _boot_one(i):
    np = np_()
    rng = np.random.RandomState(1000 + i)
    keys, groups = _G["keys"], _G["groups"]
    pick = rng.choice(keys, size=len(keys), replace=True)
    idx = np.concatenate([groups[g] for g in pick])
    try:
        return _G["bm"].fit(_G["bdf"].iloc[idx], x_init=_G["x0"])
    except Exception:
        return None


def bootstrap_by_melt(pm, sub, x0, nb, n_jobs):
    """Refit pm on nb resamples of the melts of `sub`, starting from the full-sample solution."""
    np = np_()
    import multiprocessing as mp
    gid = sub["gid"].to_numpy()
    order = np.argsort(gid, kind="stable")
    ug, first = np.unique(gid[order], return_index=True)
    groups = {int(g): order[a:b] for g, a, b in zip(ug, first, list(first[1:]) + [len(order)])}
    _G["bdf"], _G["bm"], _G["x0"], _G["groups"], _G["keys"] = sub, pm, x0, groups, np.array(list(groups.keys()))
    with mp.get_context("fork").Pool(n_jobs) as pool:
        out = pool.map(_boot_one, range(nb))
    return np.array([o for o in out if o is not None])


def analysis(df, cfg, log):
    np = np_()
    import pandas as pd
    t00 = time.time()
    reps, k, n_jobs, tol, quick = cfg["reps"], 5, cfg["n_jobs"], cfg["tol"], cfg["quick"]
    res = dict(config=dict(reps=reps, folds=k, boot=cfg["boot"], tol=tol, tw=TW, quick=quick))
    df = df.reset_index(drop=True)
    tab = std_speed_table(df)
    df["vstd"] = std_speed(df["T"].to_numpy(), tab)
    df["v"] = df["vlog"].fillna(pd.Series(df["vstd"]))
    dstd = df.copy()
    dstd["v"] = dstd["vstd"]
    for e in EXTRAS:
        med, sd = df[e].median(), df[e].std()
        df["z_" + e] = ((df[e].fillna(med) - med) / sd).clip(-5, 5)
        dstd["z_" + e] = df["z_" + e]
    masks = pop_masks(df)
    cnt = lambda ser: {str(int(a)): int(b) for a, b in ser.value_counts().sort_index().items()}
    res["data"] = dict(
        rows=int(len(df)), melts=int(df["gid"].nunique()), speed_rows=int(masks["speed"].sum()),
        speed_melts=int(df.loc[masks["speed"], "gid"].nunique()),
        routes={RT_NAME[int(r)]: int(c) for r, c in df["rt"].value_counts().items()},
        headers=cnt(df["hdr"]),
        headers_by_route={RT_NAME[r]: cnt(df.loc[df["rt"] == r, "hdr"]) for r in (0, 1, 2)},
        post_sd=float(df["post"].std()), post_sd_by_route={RT_NAME[r]: float(df.loc[df["rt"] == r, "post"].std()) for r in (0, 1, 2)},
        drop_median=float((df["frt"] - df["post"]).median()),
        speed_rows_by_month=cnt(df.loc[masks["speed"], "month"]), tmcp_rows_by_month=cnt(df.loc[masks["TMCP"], "month"]),
        repeat_floor=repeat_floor(df),
        missing={c: int(df[c].isna().sum()) for c in ("npass", "entry", "last", "tbr", "rmft", "L")})
    res["std_speed"] = tab
    res["identifiability"] = identifiability(df, tab)
    log(f"[{time.time()-t00:.0f}s] data {res['data']['rows']} rows, {res['data']['melts']} melts, {res['data']['speed_rows']} speed rows; "
        f"std speed cuts {tab['cut1']}/{tab['cut2']} mm agree on {tab['agreement']:.1%} of logged rows")

    # ---- model list ------------------------------------------------------------------------------------
    forms = FORMS if not quick else [FORM_BY[n] for n in ("A2_kHpr", "A3_kHprs", "F1_full", "S1_kHprs_vq", "S1_kHprs_v1", "C2_air_csf")]
    plain = [f for f in forms if f["usable"]]
    f1, s1 = FORM_BY["F1_full"], FORM_BY["S1_kHprs_vq"]
    models = [AppFormula(), TableLookup(), MedianPost("0c_median_post_by_route", False),
              MedianPost("0d_median_post_by_route_x_gauge", True)]
    models += [PhysModel(f) for f in forms]
    models += [SplitPhys(f) for f in plain]
    for e in EXTRAS:
        models.append(PhysModel(f1, extras=[e], name=f"F1+{e}"))
    models.append(PhysModel(f1, extras=list(EXTRAS), name="F1+all_extras"))
    for e in ("npass", "entry", "last", "tbr", "L"):
        models.append(PhysModel(s1, extras=[e], name=f"S1+{e}"))
    models.append(PhysModel(s1, extras=list(EXTRAS), name="S1+all_extras"))
    models.append(SplitPhys(f1, extras=["npass"], name="F1+npass|split"))
    models.append(SplitPhys(f1, extras=list(EXTRAS), name="F1+all_extras|split"))
    models.append(PhysModel(f1, tmcp_flag=True, name="F1+tmcp_k1_scale"))
    ne = 80 if quick else 400
    allf = ["T", "W", "L", "hdr", "v", "frt", "npass", "entry", "last", "tbr", "rmft", "rt"]
    base5 = ["T", "W", "hdr", "v", "frt"]
    models += [
        LGBModel("LGB_all_free", allf, False, ne),
        LGBModel("LGB_all_mono", allf, True, ne),
        LGBModel("LGB_all_mono_nospeed", [f for f in allf if f != "v"], True, ne),
        LGBModel("LGB_base5_free", base5, False, ne),
        LGBModel("LGB_base5_mono", base5, True, ne),
        LGBModel("LGB_base4_mono_nospeed", ["T", "W", "hdr", "frt"], True, ne),
    ]
    for e in ("npass", "entry", "last", "tbr", "L", "rt"):
        models.append(LGBModel(f"LGB_base5+{e}_mono", base5 + [e], True, ne))
    models.append(LGBModel("LGB_base5+passes+entry+last+tbr+L_mono", base5 + ["npass", "entry", "last", "tbr", "L"], True, ne))
    log(f"[{time.time()-t00:.0f}s] {len(models)} models x {reps} reps x {k} folds")

    # ---- repeated grouped CV ------------------------------------------------------------------------------
    oof, oof_std = run_cv(models, df, dstd, reps, k, n_jobs)
    cv = {}
    for m in models:
        row = cv_summary(oof[m.name], df, masks)
        row["n_params"] = m.n_params
        if np.isfinite(oof_std[m.name]).any():
            row["speed_rows_std_speed_substituted"] = cv_summary(oof_std[m.name], df, {"speed": masks["speed"]})["speed"]
        cv[m.name] = row
    res["cv"] = cv
    log(f"[{time.time()-t00:.0f}s] CV done")

    # ---- time holdout ---------------------------------------------------------------------------------------
    tr, te, cut = holdout_split(df)
    obs_te = df["post"].to_numpy()[te]
    te_masks = {p: m[te] for p, m in masks.items()}
    res["holdout"] = dict(cut_day=cut, train_rows=int(len(tr)), test_rows=int(len(te)),
                          test_speed_rows=int(te_masks["speed"].sum()), results={})
    for m in models:
        st = m.fit(df.iloc[tr])
        p = m.predict(st, df.iloc[te])
        row = {pop: (metrics(obs_te[mk], p[mk]) if mk.any() else None) for pop, mk in te_masks.items()}
        if getattr(m, "form", None) is not None and m.has_speed:
            p2 = m.predict(st, dstd.iloc[te])
            sm = te_masks["speed"]
            row["speed_std_speed_substituted"] = metrics(obs_te[sm], p2[sm]) if sm.any() else None
        res["holdout"]["results"][m.name] = row
    log(f"[{time.time()-t00:.0f}s] holdout done")

    # ---- sign checks and per-population full fits for every usable form ----------------------------------------
    pops = {"ALL": masks["all"], "TMCP": masks["TMCP"], "ARCR": masks["ARCR"]}
    pop_x, sign = {}, {}
    for f in plain:
        for pop, mk in pops.items():
            pm = PhysModel(f)
            x = pm.fit(df[mk].reset_index(drop=True))
            pop_x[(f["name"], pop)] = x
            sign[(f["name"], pop)] = sign_check(pm._theta(x), f["tw"], f["driver"]) if x is not None else dict(all_ok=False)
    res["sign_checks"] = {f"{a}@{b}": v for (a, b), v in sign.items()}

    def pick(pop, speed_only=False, no_speed=False):
        cand = []
        for f in plain:
            if not sign[(f["name"], pop)]["all_ok"]:
                continue
            if (speed_only and not f["speed"]) or (no_speed and f["speed"]):
                continue
            mname = f["name"] if pop == "ALL" else f["name"] + "|split"
            cand.append((f, cv[mname]["all" if pop == "ALL" else pop]["mae"]))
        if not cand:
            return None, None
        best = min(m_ for _, m_ in cand)
        ok = sorted([c for c in cand if c[1] <= best + tol], key=lambda c: (len(c[0]["free"]), bool(c[0]["speed"]), c[1]))
        return ok[0][0]["name"], best

    sel = {}
    for pop in ("ALL", "TMCP", "ARCR"):
        nm, best = pick(pop)
        sel[pop] = dict(chosen=nm, best_mae=best, chosen_no_speed=pick(pop, no_speed=True)[0],
                        chosen_speed_aware=pick(pop, speed_only=True)[0])
    if cfg.get("force_form"):
        sel["ALL"]["chosen"] = cfg["force_form"]
    res["selection"] = dict(tol=tol, **sel)
    log(f"[{time.time()-t00:.0f}s] selection {json.dumps(sel)}")

    # ---- describe a (form, population): coefficients, bootstrap CI, error bands, diagnostics ---------------------
    def describe(fname, pop):
        f = FORM_BY[fname]
        mk = pops[pop]
        sub = df[mk].reset_index(drop=True)
        pm = PhysModel(f)
        x = pop_x[(fname, pop)]
        boot = bootstrap_by_melt(pm, sub, x, cfg["boot"], n_jobs)
        th = pm._theta(x)
        ci = {}
        for i, nme in enumerate(f["free"]):
            ci[nme] = dict(value=float(x[i]), lo95=float(np.percentile(boot[:, i], 2.5)), hi95=float(np.percentile(boot[:, i], 97.5)),
                           boot_median=float(np.median(boot[:, i])),
                           share_of_boot_at_bound=float(np.mean((boot[:, i] <= LO[nme] + 1e-3) | (boot[:, i] >= HI[nme] - 1e-3))),
                           at_bound=bool(x[i] <= LO[nme] + 1e-3 or x[i] >= HI[nme] - 1e-3))
        mname = fname if pop == "ALL" else fname + "|split"
        o = oof[mname][:, mk]
        obs = sub["post"].to_numpy()
        pooled = (obs[None, :] - o).ravel()
        band = {nm_: float(np.percentile(pooled, q_)) for nm_, q_ in (("p2.5", 2.5), ("p10", 10), ("p50", 50), ("p90", 90), ("p97.5", 97.5))}
        band["abs80"] = float(np.percentile(np.abs(pooled), 80))
        band["abs95"] = float(np.percentile(np.abs(pooled), 95))
        sub_masks = pop_masks(sub)
        bypop = {}
        for q_ in ("TMCP", "ARCR", "CR", "AR", "speed"):
            smk = sub_masks[q_]
            if smk.sum() < 5:
                continue
            r_ = (obs[None, :] - o)[:, smk].ravel()
            bypop[q_] = dict(n=int(smk.sum()), abs80=float(np.percentile(np.abs(r_), 80)), abs95=float(np.percentile(np.abs(r_), 95)),
                             p10=float(np.percentile(r_, 10)), p90=float(np.percentile(r_, 90)), sd=float(r_.std()), bias=float(r_.mean()))
        resid = obs - o.mean(axis=0)
        diag = pd.DataFrame(dict(res=resid, mon=sub["month"], hdr=sub["hdr"].astype(int), band=pd.cut(sub["T"], GAUGE_BANDS),
                                 rt=sub["rt"].map(RT_NAME)))
        tabs = {}
        for key in ("mon", "hdr", "band", "rt"):
            g = diag.groupby(key, observed=True)["res"]
            sz, med, mae = g.size(), g.median(), g.apply(lambda z: z.abs().mean())
            tabs[key] = {str(i): dict(n=int(sz[i]), median=float(med[i]), mae=float(mae[i])) for i in sz.index if sz[i] > 0}
        sp_tab = {}
        if sub_masks["speed"].any():
            s2 = diag[sub_masks["speed"]].assign(v=sub["vlog"][sub_masks["speed"]].astype(int))
            g = s2.groupby("v")["res"]
            sp_tab = {str(i): dict(n=int(n_), median=float(m_)) for i, n_, m_ in zip(g.size().index, g.size(), g.median())}
        q4 = lambda c: [float(sub[c].min()), float(sub[c].quantile(.01)), float(sub[c].quantile(.99)), float(sub[c].max())]
        vr = dict(T=q4("T"), W=q4("W"), H=[int(sub["hdr"].min()), int(sub["hdr"].max())], FRT=q4("frt"), Tpost=q4("post"),
                  speed_logged=[float(sub["vlog"].min()), float(sub["vlog"].max())] if sub["vlog"].notna().any() else None,
                  note="[min, p1, p99, max]; outside p1-p99 the formula is an extrapolation")
        out = dict(name=fname, population=pop, label=f["label"], n_params=len(f["free"]), tw=f["tw"], driver=f["driver"],
                   formula=form_formula(f, th), coefficients=th, free=f["free"], ci=ci, bootstrap_n=int(len(boot)),
                   error_band=band, error_band_by_population=bypop, sign_check=sign[(fname, pop)], valid_ranges=vr,
                   residual_tables=tabs, residual_by_logged_speed=sp_tab,
                   residual_icc=icc_block(resid, sub["gid"].to_numpy(), sub["day"].to_numpy()),
                   cv=cv[mname], holdout=res["holdout"]["results"][mname], uses_speed=bool(f["speed"]), rows=int(len(sub)),
                   melts=int(sub["gid"].nunique()))
        log(f"[{time.time()-t00:.0f}s] described {fname}@{pop}")
        return out

    joint = dict(chosen=describe(sel["ALL"]["chosen"], "ALL"))
    for key, nm in (("no_speed", sel["ALL"]["chosen_no_speed"]), ("speed_aware", sel["ALL"]["chosen_speed_aware"])):
        if nm not in (None, sel["ALL"]["chosen"]):
            joint[key] = describe(nm, "ALL")
    res["joint"] = joint
    res["split"] = {}
    for pop in ("TMCP", "ARCR"):
        d_ = dict(chosen=describe(sel[pop]["chosen"], pop))
        if sel[pop]["chosen_speed_aware"] not in (None, sel[pop]["chosen"]):
            d_["speed_aware"] = describe(sel[pop]["chosen_speed_aware"], pop)
        res["split"][pop] = d_
    # q-free speed form, so the confidence interval of the speed exponent is always reported
    res["speed_exponent"] = {}
    nm = "S1_kHprs_vq"
    if nm in FORM_BY:
        for pop in ("ALL", "TMCP"):
            have = [e_["name"] for e_ in ([joint["chosen"], joint.get("speed_aware")] if pop == "ALL" else
                                         [res["split"]["TMCP"]["chosen"], res["split"]["TMCP"].get("speed_aware")]) if e_]
            if nm not in have and sign[(nm, pop)]["all_ok"]:
                res["speed_exponent"][pop] = describe(nm, pop)

    # ---- combined (split) model: stitched out-of-fold predictions and holdout -------------------------------------------
    tm, ar = sel["TMCP"]["chosen"], sel["ARCR"]["chosen"]
    comb = np.where(masks["TMCP"][None, :], oof[tm + "|split"], oof[ar + "|split"])
    pt = np.full(len(te), np.nan)
    rt_te = df.iloc[te]["rt"].to_numpy()
    for nm_, in_tr, in_te in ((tm, df.iloc[tr]["rt"].to_numpy() == 2, rt_te == 2), (ar, df.iloc[tr]["rt"].to_numpy() != 2, rt_te != 2)):
        pm = PhysModel(FORM_BY[nm_])
        x = pm.fit(df.iloc[tr][in_tr])
        pt[in_te] = pm.predict(x, df.iloc[te])[in_te]
    res["split"]["combined"] = dict(
        tmcp_form=tm, routine_form=ar, cv=cv_summary(comb, df, masks),
        holdout={pop: (metrics(obs_te[mk], pt[mk]) if mk.any() else None) for pop, mk in te_masks.items()})

    # ---- q profile: speed exponent fixed on a grid (A3 form), joint and TMCP-only ---------------------------------------------
    def q_profile(sub, subs):
        out = []
        for q_ in (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5):
            form = F(f"prof_q{q_}", "profile", ["k1", "p", "r", "s"], dict(q=q_), speed=True)
            pm = PhysModel(form)
            o2, _ = run_cv([pm], sub, subs, max(1, min(reps, 2)), k, n_jobs, seed0=300)
            sm = cv_summary(o2[pm.name], sub, {"all": np.ones(len(sub), bool), "speed": sub["vlog"].notna().to_numpy()})
            out.append(dict(q=q_, mae_all=sm["all"]["mae"], mae_speed=sm["speed"]["mae"], rmse_speed=sm["speed"]["rmse"],
                            bias_speed=sm["speed"]["bias"]))
        return out
    mk = masks["TMCP"]
    res["q_profile_A3_form"] = dict(joint=q_profile(df, dstd),
                                    TMCP_only=q_profile(df[mk].reset_index(drop=True), dstd[mk].reset_index(drop=True)))
    res["elapsed_s"] = time.time() - t00
    return res


@app.function(**FN)
def fit_remote(csv_bytes: bytes, cfg: dict):
    import pandas as pd
    df = pd.read_csv(io.BytesIO(csv_bytes))
    logs = []

    def log(s):
        print(s, flush=True)
        logs.append(s)
    res = analysis(df, cfg, log)
    res["log"] = logs
    return res


# ============================================================================================
# local: report + model json (aggregates only)
# ============================================================================================
def fmt_m(m):
    return "        n/a            " if not m else f"{m['mae']:5.1f} {m['rmse']:5.1f} {m['bias']:+6.1f} {m['r2']:6.3f}"


EXAMPLES = [  # T, W, H, v (None = standard speed for the gauge), FRT, route
    (12, 2000, 2, None, 850, "CR"), (20, 2000, 3, None, 820, "CR"), (30, 2400, 1, None, 860, "AR"),
    (16, 1800, 4, None, 800, "CR"), (25, 2400, 5, 90, 800, "TMCP"), (25, 2400, 5, 120, 800, "TMCP"),
    (32, 2600, 7, 60, 790, "TMCP"), (40, 2400, 8, 60, 780, "TMCP"), (10, 1800, 3, 120, 800, "TMCP"),
    (60, 2800, 6, 60, 800, "TMCP"),
]


def examples(entry, tab):
    np = np_()
    out = []
    for T, W, H, v, frt, rt in EXAMPLES:
        vv = float(std_speed(np.array([T]), tab)[0]) if v is None else float(v)
        t = float(phys_predict(entry["coefficients"], entry["tw"], entry["driver"], np.array([float(frt)]), np.array([float(T)]),
                               np.array([float(W)]), np.array([float(H)]), np.array([vv]))[0])
        out.append(dict(T=T, W=W, headers=H, speed=vv, speed_logged=v is not None, FRT=frt, route=rt, Tpost=round(t, 1)))
    return out


def iter_entries(res):
    yield "joint.chosen", res["joint"]["chosen"]
    for k_ in ("no_speed", "speed_aware"):
        if k_ in res["joint"]:
            yield f"joint.{k_}", res["joint"][k_]
    for pop in ("TMCP", "ARCR"):
        for k_, v in res["split"][pop].items():
            yield f"split.{pop}.{k_}", v
    for pop, v in res.get("speed_exponent", {}).items():
        yield f"speed_exponent.{pop}", v


def render_report(res, qdata):
    L = []
    P = L.append
    d = res["data"]
    P("POST-LAMINAR TEMPERATURE FIT   (aggregates only; error = observed - predicted: negative bias = predicted too hot)")
    P("=" * 130)
    P(f"rows {d['rows']}  melts {d['melts']}  routes {d['routes']}  rows with logged speed {d['speed_rows']} ({d['speed_melts']} melts)")
    P(f"data quality (local parsing): {qdata}")
    P(f"post-laminar SD overall {d['post_sd']:.1f} C, by route {d['post_sd_by_route']}; median drop {d['drop_median']:.0f} C")
    P(f"headers by route: {d['headers_by_route']}")
    P(f"speed rows by month {d['speed_rows_by_month']}  |  TMCP rows by month {d['tmcp_rows_by_month']}")
    P(f"repeatability floor (same T, W, headers, FRT within 10 C; groups >= 8 plates): {d['repeat_floor']}")
    c = res["config"]
    P("")
    P(f"CV: {c['folds']}-fold GroupKFold by melt x {c['reps']} repeats; per-repeat pooled out-of-fold metrics, averaged over repeats. "
      f"HOLDOUT: last 20 % of dates (cut at day {res['holdout']['cut_day']:.0f}); melts crossing the cut removed from training; "
      f"{res['holdout']['train_rows']} train / {res['holdout']['test_rows']} test rows ({res['holdout']['test_speed_rows']} with logged speed).")
    P("columns: MAE RMSE bias R2")
    P("")
    hdr = f"{'model':46s} {'p':>3} | {'ALL rows (CV)':23s} | {'SPEED rows (CV)':23s} | {'ALL (time holdout)':23s} | {'SPEED (time holdout)':23s}"
    P(hdr)
    P("-" * len(hdr))
    for nme, cc in res["cv"].items():
        h = res["holdout"]["results"][nme]
        P(f"{nme:46s} {cc['n_params']:>3} | {fmt_m(cc['all'])} | {fmt_m(cc.get('speed'))} | {fmt_m(h['all'])} | {fmt_m(h['speed'])}")
    P("")
    P("PER-ROUTE CV (MAE/bias)")
    for nme, cc in res["cv"].items():
        P(f"{nme:46s} " + " | ".join(f"{p}: {cc[p]['mae']:5.1f}/{cc[p]['bias']:+6.1f}" if p in cc else f"{p}: n/a" for p in ("TMCP", "CR", "AR", "ARCR")))
    P("")
    P("SPEED ROWS, CV: actual logged speed vs the standard-speed step substituted for it  (MAE RMSE bias R2)")
    for nme, cc in res["cv"].items():
        if "speed_rows_std_speed_substituted" in cc:
            P(f"{nme:46s} actual {fmt_m(cc['speed'])} | std-substituted {fmt_m(cc['speed_rows_std_speed_substituted'])}")
    P("")
    cb = res["split"]["combined"]
    P(f"COMBINED SPLIT MODEL (TMCP form {cb['tmcp_form']}, routine form {cb['routine_form']}); stitched out-of-fold predictions")
    for pop in ("all", "speed", "TMCP", "ARCR", "CR", "AR"):
        if pop in cb["cv"]:
            P(f"   {pop:6s} CV {fmt_m(cb['cv'][pop])}   | holdout {fmt_m(cb['holdout'].get(pop))}")
    P("")
    P("SIGN CHECKS (4000 random schedules; finite, <= FRT, >= Tw, headers, speed, gauge, FRT, width): "
      + "; ".join(f"{k}={'ok' if v['all_ok'] else 'FAIL'}" for k, v in res["sign_checks"].items()))
    P("")
    P("IDENTIFIABILITY OF SPEED")
    P(json.dumps(res["identifiability"], indent=1))
    for key, prof in res["q_profile_A3_form"].items():
        P(f"q profile ({key}; A3 form with q fixed, CV 2 repeats): q | MAE all | MAE speed rows | RMSE speed rows | bias speed rows")
        for r in prof:
            P(f"   q={r['q']:<5} {r['mae_all']:.2f}  {r['mae_speed']:.2f}  {r['rmse_speed']:.2f}  {r['bias_speed']:+.2f}")
    P(f"STANDARD SPEED STEP (learned): T <= {res['std_speed']['cut1']} mm: 120 ; <= {res['std_speed']['cut2']} mm: 90 ; above: 60 mm/s "
      f"(agrees with {res['std_speed']['agreement']:.1%} of {res['std_speed']['n_rows']} logged rows)")
    P("")
    P("SELECTION: " + json.dumps(res["selection"]))
    for key, c in iter_entries(res):
        P("")
        P(f"--- {key}: {c['name']} @ {c['population']}  rows {c['rows']} melts {c['melts']}   {c['formula']}   Tw={c['tw']}   Tpost = Tw + (FRT-Tw) exp(-y)")
        for nme, v in c["ci"].items():
            P(f"    {nme:3s} = {v['value']:.4g}   95% CI [{v['lo95']:.4g}, {v['hi95']:.4g}]   boot median {v['boot_median']:.4g}   "
              f"boot share at a bound {v['share_of_boot_at_bound']:.0%}{'   <-- at bound' if v['at_bound'] else ''}")
        b = c["error_band"]
        P(f"    OOF error band: 80% |err| <= {b['abs80']:.1f} C, 95% |err| <= {b['abs95']:.1f} C; signed p10/p90 {b['p10']:+.1f}/{b['p90']:+.1f}, p2.5/p97.5 {b['p2.5']:+.1f}/{b['p97.5']:+.1f}")
        for pop, bb in c["error_band_by_population"].items():
            P(f"       {pop:6s} n={bb['n']:5d} 80% <= {bb['abs80']:.1f}, 95% <= {bb['abs95']:.1f}, sd {bb['sd']:.1f}, bias {bb['bias']:+.1f}")
        P(f"    residual variance shares (OOF): {c['residual_icc']}")
        rt_ = c["residual_tables"]
        P("    residual median by month: " + ", ".join(f"{k_}:{v['median']:+.1f}(n={v['n']})" for k_, v in rt_["mon"].items()))
        P("    by headers: " + ", ".join(f"{k_}:{v['median']:+.1f}/mae{v['mae']:.0f}(n={v['n']})" for k_, v in rt_["hdr"].items()))
        P("    by gauge band: " + ", ".join(f"{k_}:{v['median']:+.1f}/mae{v['mae']:.0f}(n={v['n']})" for k_, v in rt_["band"].items()))
        P("    by route: " + ", ".join(f"{k_}:{v['median']:+.1f}/mae{v['mae']:.0f}(n={v['n']})" for k_, v in rt_["rt"].items()))
        if c["residual_by_logged_speed"]:
            P("    speed rows by logged speed: " + ", ".join(f"{k_}:{v['median']:+.1f}(n={v['n']})" for k_, v in c["residual_by_logged_speed"].items()))
        P(f"    valid ranges {c['valid_ranges']}")
        if "examples" in c:
            P("    worked examples:")
            for e in c["examples"]:
                P(f"       T={e['T']} W={e['W']} H={e['headers']} v={e['speed']:.0f}{'' if e['speed_logged'] else '(std)'} FRT={e['FRT']} ({e['route']}) -> Tpost {e['Tpost']}")
    return "\n".join(L)


def main_local(args):
    import pandas as pd
    t0 = time.time()
    if args.rows_pickle:
        raw = pd.read_pickle(args.rows_pickle)
        print(f"rows from pickle: {raw.shape}")
    else:
        raw = read_rows(args.workbook, args.sheet)
        print(f"workbook rows: {raw.shape} in {time.time() - t0:.0f}s")
    table, q = build_table(raw)
    print("slim table:", table.shape, q)
    return table.to_csv(index=False).encode(), q


def slim_entry(c):
    keys = ("name", "population", "formula", "coefficients", "ci", "tw", "driver", "uses_speed", "error_band",
            "error_band_by_population", "sign_check", "valid_ranges", "cv", "holdout", "bootstrap_n", "examples", "rows", "melts")
    return {k_: c[k_] for k_ in keys if k_ in c}


@app.local_entrypoint()
def main(workbook: str = DEFAULT_XLSX, sheet: str = "2026", rows_pickle: str = "", out_dir: str = DEFAULT_OUT,
         reps: int = 5, boot: int = 200, tol: float = 1.5, quick: bool = False, force_form: str = ""):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    os.makedirs(out_dir, exist_ok=True)
    csv, q = main_local(argparse.Namespace(workbook=workbook, sheet=sheet, rows_pickle=rows_pickle))
    cfg = dict(reps=1 if quick else reps, boot=8 if quick else boot, tol=tol, quick=quick, n_jobs=8, force_form=force_form)
    t0 = time.time()
    res = fit_remote.remote(csv, cfg)
    print(f"remote fit done in {(time.time() - t0) / 60:.1f} min")
    res["data_quality"] = q
    for _, c in iter_entries(res):
        c["examples"] = examples(c, res["std_speed"])
    suffix = "_quick" if quick else ""
    with open(os.path.join(out_dir, f"fit_results{suffix}.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    sp = res["split"]
    model = dict(
        description="Post-laminar temperature: Tpost = Tw + (FRT - Tw) * exp(-y); error convention observed - predicted",
        Tw=TW, standard_speed_by_gauge=res["std_speed"]["table"],
        joint={k_: slim_entry(v) for k_, v in res["joint"].items()},
        split=dict(TMCP={k_: slim_entry(v) for k_, v in sp["TMCP"].items()},
                   routine_AR_CR={k_: slim_entry(v) for k_, v in sp["ARCR"].items()}, combined=sp["combined"]),
        speed_exponent={k_: slim_entry(v) for k_, v in res.get("speed_exponent", {}).items()},
        selection=res["selection"], identifiability=res["identifiability"], data=res["data"], data_quality=q,
        fitted_by="scripts/training/fit_laminar_modal.py")
    with open(os.path.join(out_dir, f"laminar_model{suffix}.json"), "w", encoding="utf-8") as fh:
        json.dump(model, fh, indent=1)
    text = render_report(res, q)
    with open(os.path.join(out_dir, f"report{suffix}.txt"), "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    print(text[:3000])
    print("written to", out_dir)
