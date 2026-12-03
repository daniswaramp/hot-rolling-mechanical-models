"""Pure-Python schedule preparation, Boratto Tnr, and mill feature-module dispatch."""

import math
import os
import sys

import numpy as np
import pandas as pd

APP_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "app")
REPO_ROOT = os.path.dirname(APP_DIR)
for _p in (APP_DIR, REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import model_loader as ml  # noqa: E402


def _boratto_tnr(raw):
    """Boratto austenite non-recrystallisation temperature Tnr (°C) from chemistry."""
    raw = raw or {}

    def _c(key):
        try:
            v = float(raw.get(key, 0.0))
        except (TypeError, ValueError):
            return 0.0
        return max(0.0, v) if np.isfinite(v) else 0.0

    c = _c("Chem_C")
    nb = _c("Chem_Nb")
    v = _c("Chem_V")
    ti = _c("Chem_Ti")
    al = _c("Chem_Al")
    si = _c("Chem_Si")
    return float(
        887.0
        + 464.0 * c
        + (6445.0 * nb - 644.0 * math.sqrt(nb))
        + (732.0 * v - 230.0 * math.sqrt(v))
        + 890.0 * ti
        + 363.0 * al
        - 357.0 * si
    )


def infer_rolling_route(raw):
    """Derive physical Plate rolling route ('AR', 'CR', or 'TMCP') from Tnr, FRT, and ACC."""
    raw = raw or {}

    def _num(key, default):
        try:
            v = float(raw.get(key, default))
        except (TypeError, ValueError):
            return float(default)
        return v if np.isfinite(v) else float(default)

    tnr = _boratto_tnr(raw)
    hdr = _num("ACC_Laminar_Header", _num("ACC_Headers_n", 0.0))
    frt = _num("FM_Finish_Temp", 832.0)
    entry = _num("FM_Temp_Before_Rolling", 985.0)
    if hdr > 0.0 and frt <= max(tnr, 850.0):
        return "TMCP"
    if hdr <= 0.0 and (frt <= max(tnr - 20.0, 860.0) or entry <= 960.0):
        return "CR"
    return "AR"


def _finite_float(val):
    try:
        v = float(val)
        return v if np.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def prepared(raw, mill):
    """The cleaned sheet already carries TB_Ratio, drafting and ACC header count; derive them here."""
    out = dict(raw)
    if mill == "Plate":
        plate_t = max(float(out.get("Plate_T_mm", 16.0)), 1.0)
        tb_ratio = _finite_float(out.get("TB_Ratio"))
        tb_mm = _finite_float(out.get("TB_Thickness_mm"))
        if tb_ratio is not None:
            out["TB_Ratio"] = tb_ratio
            if tb_mm is None:
                out["TB_Thickness_mm"] = tb_ratio * plate_t
        else:
            tb = tb_mm if tb_mm is not None else plate_t * 2.0
            out["TB_Ratio"] = tb / plate_t
        if "FM_Last_Pass_Drafting" in out:
            out["FM_Last_Pass_Drafting"] = float(out["FM_Last_Pass_Drafting"])
        else:
            out["FM_Last_Pass_Drafting"] = float(out.get("FM_Last_Pass_Thick", plate_t + 4.0)) - plate_t
        headers = float(out.get("ACC_Laminar_Header", 0.0))
        out["ACC_Headers_n"] = headers
        out["ACC_Active"] = 1.0 if headers > 0 else 0.0
        out["Rolling_Type"] = str(out.get("Rolling_Type") or infer_rolling_route(out))
    else:
        coil_t = max(float(out.get("Coil_T_mm", 6.0)), 1.0)
        tb_ratio = _finite_float(out.get("TB_Ratio"))
        tb_mm = _finite_float(out.get("TB_Thick_mm"))
        if tb_ratio is not None and tb_mm is None:
            out["TB_Thick_mm"] = tb_ratio * coil_t
    return out


def prepare_frame(mill, frame):
    frame = frame.copy()
    if mill == "Plate":
        if "Plate_T_mm" not in frame.columns:
            frame["Plate_T_mm"] = 16.0
        plate_t = pd.to_numeric(frame["Plate_T_mm"], errors="coerce").fillna(16.0).clip(lower=1.0)
        if "TB_Ratio" in frame.columns:
            ratio_s = pd.to_numeric(frame["TB_Ratio"], errors="coerce")
            tb_s = (
                pd.to_numeric(frame["TB_Thickness_mm"], errors="coerce")
                if "TB_Thickness_mm" in frame.columns
                else pd.Series(np.nan, index=frame.index)
            )
            frame["TB_Thickness_mm"] = tb_s.where(tb_s.notna(), ratio_s * plate_t)
            fallback_tb = frame["TB_Thickness_mm"].fillna(plate_t * 2.0)
            frame["TB_Ratio"] = ratio_s.where(ratio_s.notna(), fallback_tb / plate_t)
        else:
            if "TB_Thickness_mm" in frame.columns:
                tb = pd.to_numeric(frame["TB_Thickness_mm"], errors="coerce").fillna(plate_t * 2)
            else:
                tb = plate_t * 2
            frame["TB_Ratio"] = tb / plate_t
        if "FM_Last_Pass_Drafting" not in frame:
            if "FM_Last_Pass_Thick" in frame.columns:
                last = pd.to_numeric(frame["FM_Last_Pass_Thick"], errors="coerce").fillna(plate_t * 1.15)
            else:
                last = plate_t * 1.15
            frame["FM_Last_Pass_Drafting"] = last - plate_t
        if "ACC_Headers_n" not in frame:
            if "ACC_Laminar_Header" in frame.columns:
                frame["ACC_Headers_n"] = pd.to_numeric(
                    frame["ACC_Laminar_Header"], errors="coerce"
                ).fillna(0.0)
            else:
                frame["ACC_Headers_n"] = 0.0
        if "ACC_Active" not in frame:
            frame["ACC_Active"] = (frame["ACC_Headers_n"] > 0).astype(float)
        if "Rolling_Type" not in frame:
            frame["Rolling_Type"] = "AR"
    else:
        if "Coil_T_mm" not in frame.columns:
            frame["Coil_T_mm"] = 6.0
        coil_t = pd.to_numeric(frame["Coil_T_mm"], errors="coerce").fillna(6.0).clip(lower=1.0)
        if "TB_Ratio" in frame.columns:
            ratio_s = pd.to_numeric(frame["TB_Ratio"], errors="coerce")
            if "TB_Thick_mm" not in frame.columns:
                frame["TB_Thick_mm"] = ratio_s * coil_t
            else:
                tb_s = pd.to_numeric(frame["TB_Thick_mm"], errors="coerce")
                frame["TB_Thick_mm"] = tb_s.where(tb_s.notna(), ratio_s * coil_t)
        for el in ("C", "Si", "Mn", "P", "S", "Nb", "Cu", "Cr", "Ni", "Mo", "V", "Al", "Ti",
                   "N", "B", "CE"):
            col = f"Chem_{el}"
            if col not in frame:
                frame[col] = 0.0
        if float(pd.to_numeric(frame["Chem_CE"], errors="coerce").fillna(0).abs().sum()) == 0.0:
            frame["Chem_CE"] = (
                frame["Chem_C"] + frame["Chem_Mn"] / 6.0
                + (frame["Chem_Cr"] + frame["Chem_Mo"] + frame["Chem_V"]) / 5.0
                + (frame["Chem_Ni"] + frame["Chem_Cu"]) / 15.0
            )
    return frame


def feature_matrix(mill, frame):
    """One pass through the mill's own feature module; the models expect exactly this."""
    if mill == "Plate":
        return ml.engineer_plate_features(frame)
    X, _ = ml.engineer_hrc_features(frame, is_train=False)
    return X


def candidate_columns(bundle, X):
    """Ordered guesses at the feature list a shipped estimator expects."""
    seen, out = set(), []
    for cols in (
        getattr(bundle["model"], "feature_names_in_", None),
        bundle.get("feature_names"),
        bundle.get("features"),
        list(X.columns),
    ):
        if cols is None:
            continue
        key = tuple(cols)
        if key not in seen:
            seen.add(key)
            out.append(list(cols))
    return out


def align(X, cols):
    return pd.DataFrame({c: (X[c] if c in X.columns else 0.0) for c in cols}, index=X.index)


def _sync_tb_thickness_frame(mill, frame, swept_keys, raw_has_ratio=False):
    """Update derived transfer-bar thickness when sweeping TB_Ratio or gauge."""
    gauge_col = "Plate_T_mm" if mill == "Plate" else "Coil_T_mm"
    tb_col = "TB_Thickness_mm" if mill == "Plate" else "TB_Thick_mm"
    swept = set(swept_keys or ())
    if "TB_Ratio" in frame.columns and gauge_col in frame.columns and (
        "TB_Ratio" in swept or (gauge_col in swept and raw_has_ratio)
    ):
        frame[tb_col] = (
            pd.to_numeric(frame["TB_Ratio"], errors="coerce")
            * pd.to_numeric(frame[gauge_col], errors="coerce")
        )
    return frame
