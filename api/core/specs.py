"""Input schemas, surface sweep keys, target metadata, and helpers (pure Python)."""

import os
import sys

APP_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "app")
REPO_ROOT = os.path.dirname(APP_DIR)
for _p in (APP_DIR, REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import constraints as cons  # noqa: E402

BUILD = "2026-11-20 · Ranged feasibility · surface ± deviations · TB_Ratio · pure-physics route"
LOG_PATH = os.path.join(APP_DIR, "training_log.json")
LOGO_PATH = os.path.join(REPO_ROOT, "assets", "grp.png")

PLATE_SPEC = [
    ("Geometry", "Slab_T_mm", "Slab thickness", "mm", 120.0, 320.0, 218.0, 1.0),
    ("Geometry", "Plate_T_mm", "Plate thickness", "mm", 6.0, 120.0, 16.0, 0.5),
    ("Geometry", "Plate_W_mm", "Plate width", "mm", 1000.0, 4000.0, 1889.0, 10.0),
    ("Geometry", "TB_Ratio", "Transfer bar ratio", "×", 1.1, 8.0, 2.56, 0.05),
    ("Finishing mill", "FM_Temp_Before_Rolling", "Entry temperature", "C", 850.0, 1150.0, 985.0, 1.0),
    ("Finishing mill", "FM_Finish_Temp", "Finishing temperature", "C", 700.0, 1050.0, 832.0, 1.0),
    ("Finishing mill", "FM_Last_Pass_Drafting", "Last pass drafting", "mm", 0.5, 25.0, 4.0, 0.5),
    ("Cooling", "ACC_Laminar_Header", "Laminar headers", "count", 0.0, 8.0, 8.0, 1.0),
    ("Cooling", "ACC_Temp_Post_Laminar", "Post-laminar temperature", "C", 200.0, 850.0, 744.0, 1.0),
    ("Chemistry", "Chem_C", "C", "wt%", 0.02, 0.35, 0.177, 0.005),
    ("Chemistry", "Chem_Mn", "Mn", "wt%", 0.2, 2.0, 0.613, 0.01),
    ("Chemistry", "Chem_Si", "Si", "wt%", 0.02, 0.9, 0.151, 0.005),
    ("Chemistry", "Chem_P", "P", "wt%", 0.001, 0.04, 0.0121, 0.001),
    ("Chemistry", "Chem_S", "S", "wt%", 0.001, 0.03, 0.005, 0.001),
    ("Chemistry", "Chem_Al", "Al", "wt%", 0.005, 0.12, 0.03, 0.001),
    ("Chemistry", "Chem_Nb", "Nb", "wt%", 0.0, 0.09, 0.002, 0.001),
    ("Chemistry", "Chem_V", "V", "wt%", 0.0, 0.12, 0.0039, 0.001),
    ("Chemistry", "Chem_Ti", "Ti", "wt%", 0.0, 0.06, 0.002, 0.001),
    ("Chemistry", "Chem_Cu", "Cu", "wt%", 0.0, 0.6, 0.0175, 0.005),
    ("Chemistry", "Chem_Ni", "Ni", "wt%", 0.0, 1.2, 0.02, 0.005),
    ("Chemistry", "Chem_Cr", "Cr", "wt%", 0.0, 1.2, 0.043, 0.005),
    ("Chemistry", "Chem_Mo", "Mo", "wt%", 0.0, 0.5, 0.01, 0.001),
    ("Chemistry", "Chem_N", "N", "wt%", 0.001, 0.02, 0.0042, 0.0005),
]

HRC_SPEC = [
    ("Geometry", "Coil_T_mm", "Coil thickness", "mm", 1.8, 16.0, 6.0, 0.1),
    ("Geometry", "Coil_W_mm", "Coil width", "mm", 700.0, 1600.0, 1200.0, 10.0),
    ("Geometry", "TB_Ratio", "Transfer bar ratio", "×", 1.2, 15.0, 4.13, 0.1),
    ("Steckel mill", "Temp_Transfer_Bar_C", "Transfer bar temperature", "C", 850.0, 1150.0, 937.0, 1.0),
    ("Steckel mill", "Temp_FT_Avg_C", "Finishing temperature", "C", 750.0, 1000.0, 835.0, 1.0),
    ("Cooling", "Temp_CT_Top_C", "Coiling temperature, top", "C", 400.0, 750.0, 595.0, 1.0),
    ("Cooling", "Temp_CT_Bot_C", "Coiling temperature, bottom", "C", 400.0, 750.0, 558.0, 1.0),
    ("Chemistry", "Chem_C", "C", "wt%", 0.02, 0.35, 0.176, 0.005),
    ("Chemistry", "Chem_Mn", "Mn", "wt%", 0.2, 2.0, 0.581, 0.01),
    ("Chemistry", "Chem_Si", "Si", "wt%", 0.02, 0.9, 0.127, 0.005),
    ("Chemistry", "Chem_P", "P", "wt%", 0.001, 0.04, 0.015, 0.001),
    ("Chemistry", "Chem_S", "S", "wt%", 0.001, 0.03, 0.005, 0.001),
    ("Chemistry", "Chem_Al", "Al", "wt%", 0.005, 0.12, 0.036, 0.001),
    ("Chemistry", "Chem_Nb", "Nb", "wt%", 0.0, 0.09, 0.001, 0.001),
    ("Chemistry", "Chem_V", "V", "wt%", 0.0, 0.12, 0.004, 0.001),
    ("Chemistry", "Chem_Ti", "Ti", "wt%", 0.0, 0.06, 0.002, 0.001),
    ("Chemistry", "Chem_Cu", "Cu", "wt%", 0.0, 0.6, 0.02, 0.005),
    ("Chemistry", "Chem_Ni", "Ni", "wt%", 0.0, 1.2, 0.02, 0.005),
    ("Chemistry", "Chem_Cr", "Cr", "wt%", 0.0, 1.2, 0.03, 0.005),
    ("Chemistry", "Chem_Mo", "Mo", "wt%", 0.0, 0.5, 0.005, 0.001),
    ("Chemistry", "Chem_N", "N", "wt%", 0.001, 0.02, 0.004, 0.0005),
    ("Chemistry", "Chem_B", "B", "wt%", 0.0, 0.005, 0.0, 0.0002),
]


def _validated_specs(rows, mill):
    """Coerce every spec row once at import: 8 fields, numeric bounds, sane defaults."""
    out, repaired = [], []
    for row in rows:
        key = row[1] if len(row) > 1 else repr(row)
        if len(row) != 8:
            repaired.append(f"{key}: {len(row)} fields")
            row = tuple(row[:8]) + (0.0,) * max(0, 8 - len(row))
        group, key, label, unit, lo, hi, default, step = row
        try:
            lo, hi, default, step = float(lo), float(hi), float(default), float(step)
        except (TypeError, ValueError):
            repaired.append(f"{key}: non-numeric bounds")
            lo, hi, default, step = 0.0, 1.0, 0.0, 0.1
        if hi <= lo:
            repaired.append(f"{key}: max <= min")
            hi = lo + 1.0
        if not lo <= default <= hi:
            repaired.append(f"{key}: default outside range")
            default = min(max(default, lo), hi)
        if step <= 0:
            repaired.append(f"{key}: step <= 0")
            step = (hi - lo) / 100.0
        out.append((str(group), str(key), str(label), str(unit), lo, hi, default, step))
    if repaired:
        print(f"[{mill}] repaired specification rows: " + "; ".join(repaired), file=sys.stderr)
    return out


SPECS = {"Plate": _validated_specs(PLATE_SPEC, "Plate"), "HRC": _validated_specs(HRC_SPEC, "HRC")}

SURFACE = {
    "Plate": ["FM_Finish_Temp", "ACC_Laminar_Header", "ACC_Temp_Post_Laminar", "Plate_T_mm",
              "TB_Ratio", "Chem_C", "Chem_Mn", "Chem_Nb", "FM_Temp_Before_Rolling"],
    "HRC": ["Temp_FT_Avg_C", "Temp_CT_Top_C", "Coil_T_mm", "TB_Ratio", "Temp_Transfer_Bar_C",
            "Chem_C", "Chem_Mn", "Chem_Nb"],
}

TARGET_GROUPS = {
    "Plate": [("as rolled", ["YS_BN", "TS_BN", "EL_BN"]),
              ("after normalising", ["YS_AN", "TS_AN", "EL_AN"]),
              ("toughness, Charpy V-notch", ["Impact_0C", "Impact_m20C", "Impact_m40C"]),
              ("through thickness", ["Z_Test"])],
    "HRC": [("as rolled", ["YS_BN", "TS_BN", "EL_BN"])],
}

TARGET_LABEL = {
    "Plate": {"YS_BN": ("yield, as rolled", "MPa"), "TS_BN": ("tensile, as rolled", "MPa"),
              "EL_BN": ("elongation, as rolled", "%"), "YS_AN": ("yield, normalised", "MPa"),
              "TS_AN": ("tensile, normalised", "MPa"), "EL_AN": ("elongation, normalised", "%"),
              "Impact_0C": ("Charpy 0 C", "J"), "Impact_m20C": ("Charpy -20 C", "J"),
              "Impact_m40C": ("Charpy -40 C", "J"), "Z_Test": ("Z-test", "%")},
    "HRC": {"YS_BN": ("yield", "MPa"), "TS_BN": ("tensile", "MPa"), "EL_BN": ("elongation", "%")},
}

FEATURE_LABELS = {
    "sigma_ss": "Pickering solid solution (sigma_ss)",
    "inv_sqrt_t": "Hall-Petch gauge proxy (t^-0.5)",
    "CE_IIW": "Carbon equivalent (CE_IIW)",
    "Chem_CE": "Carbon equivalent (Chem_CE)",
    "P_cm": "Cracking parameter (P_cm)",
    "Microalloy_Total": "Microalloy total (Nb+V+Ti)",
    "Nb_eff": "Effective niobium (Nb_eff)",
    "Ti_to_N_ratio": "Ti/N ratio",
    "W_over_T": "Width over gauge (W/t)",
    "eps_total": "True strain, total",
    "eps_STM": "True strain, Steckel mill",
    "FM_Temp_Drop": "Entry-to-finish temperature drop",
    "ACC_Temp_Drop": "ACC temperature drop (cooling severity)",
    "Cooling_Rate_Proxy": "Cooling rate proxy (ACC laminar)",
    "Ar3": "Ar3 transformation temperature",
    "Tnr": "Recrystallisation stop temperature",
    "FRT_minus_Ar3": "Finishing margin above Ar3",
    "FRT_minus_Tnr": "FRT below recrystallisation stop",
    "Tpost_minus_Ar3": "Post-laminar temperature above Ar3",
    "FM_Temp_Before_Rolling": "Entry temperature",
    "Temp_Transfer_Bar_C": "Transfer bar (entry) temperature",
    "FM_Finish_Temp": "Finishing temperature",
    "Temp_FT_Avg_C": "Finishing temperature",
    "Temp_CT_Top_C": "Coiling temperature, top",
    "Temp_CT_Bot_C": "Coiling temperature, bottom",
    "ACC_Laminar_Header": "Laminar header count",
    "ACC_Headers_n": "Laminar header count",
    "ACC_Temp_Post_Laminar": "Post-laminar temperature",
    "ACC_Active": "ACC active flag",
    "Slab_T_mm": "Slab thickness",
    "TB_Thickness_mm": "Transfer bar thickness",
    "TB_Thick_mm": "Transfer bar thickness",
    "TB_Ratio": "Transfer bar / gauge ratio",
    "FM_Last_Pass_Drafting": "Last pass drafting",
    "Plate_T_mm": "Plate gauge",
    "Coil_T_mm": "Coil gauge",
    "Plate_W_mm": "Plate width",
    "Coil_W_mm": "Coil width",
    "Chem_C": "Carbon", "Chem_Mn": "Manganese", "Chem_Si": "Silicon", "Chem_P": "Phosphorus",
    "Chem_S": "Sulphur", "Chem_Al": "Aluminium", "Chem_Nb": "Niobium", "Chem_V": "Vanadium",
    "Chem_Ti": "Titanium", "Chem_Cu": "Copper", "Chem_Ni": "Nickel", "Chem_Cr": "Chromium",
    "Chem_Mo": "Molybdenum", "Chem_N": "Nitrogen", "Chem_B": "Boron",
}

HEADER_SWEEP_SIGN = {
    "TS_BN": 1, "YS_BN": 1, "EL_BN": -1,
    "TS_AN": -1, "YS_AN": -1, "EL_AN": 1,
    "Impact_0C": 1, "Impact_m20C": 1, "Impact_m40C": 1,
}

ENGINES = [
    "Champion GBDT (Recommended)",
    "CatBoost",
    "XGBoost",
    "LightGBM",
    "Ensemble (.joblib)",
    "OLS / Linear",
]


def spec_float(row, index, fallback=0.0):
    return cons.spec_float(row, index, fallback)


def spec_map(mill):
    return {row[1]: row for row in SPECS[mill]}


def surface_keys(mill):
    """Every numeric input is sweepable; the historical thermal keys stay first."""
    numeric = [row[1] for row in SPECS[mill]]
    preferred = [k for k in SURFACE[mill] if k in numeric]
    return preferred + [k for k in numeric if k not in preferred]


def axis_range(mill, key, limits):
    """Sweep range for an axis: mill envelope intersected with the house limits."""
    row = spec_map(mill)[key]
    lo, hi = spec_float(row, 4), spec_float(row, 5)
    if limits and key in limits:
        lo = max(lo, float(limits[key][0]))
        hi = min(hi, float(limits[key][1]))
    if hi <= lo:
        lo, hi = spec_float(row, 4), spec_float(row, 5)
    return lo, hi


def defaults(mill):
    return {row[1]: spec_float(row, 6) for row in SPECS[mill]}
