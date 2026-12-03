"""Pure-numpy microalloy precipitate thermodynamics & closed-form JMAK kinetics (Streamlit-free)."""

import numpy as np

ATOMIC_MASS = {"Nb": 92.906, "Ti": 47.867, "V": 50.942, "Al": 26.982,
               "C": 12.011, "N": 14.007}

SOLUBILITY = {
    "NbC": {"A": 3.42, "B": 7900.0, "metal": "Chem_Nb", "inter": "Chem_C",
            "label": "NbC", "source": "Irvine et al., 1967"},
    "NbN": {"A": 3.70, "B": 10800.0, "metal": "Chem_Nb", "inter": "Chem_N",
            "label": "NbN", "source": "Irvine et al., 1967"},
    "TiC": {"A": 4.40, "B": 10475.0, "metal": "Chem_Ti", "inter": "Chem_C",
            "label": "TiC", "source": "austenite fit, cf. Wada & Pehlke family"},
    "TiN": {"A": 0.32, "B": 7780.0, "metal": "Chem_Ti", "inter": "Chem_N",
            "label": "TiN", "source": "Wada & Pehlke, 1977"},
    "VC": {"A": 6.72, "B": 9500.0, "metal": "Chem_V", "inter": "Chem_C",
           "label": "VC", "source": "Irvine et al., 1967"},
    "VN": {"A": 3.63, "B": 8250.0, "metal": "Chem_V", "inter": "Chem_N",
           "label": "VN", "source": "Irvine et al., 1967"},
    "AlN": {"A": 1.03, "B": 6770.0, "metal": "Chem_Al", "inter": "Chem_N",
            "label": "AlN", "source": "austenite fit, cf. Davern & Edmonds family"},
}

METAL_SYSTEMS = {
    "Nb": ("NbN", "NbC"),
    "Ti": ("TiN", "TiC"),
    "V": ("VN", "VC"),
    "Al": ("AlN",),
}

KINETICS_CONSTANTS = {
    "D_REF": 0.5,
    "T50_REF_S": 3600.0,
    "M_K": 3.0,
    "EPS_FLOOR": 0.05,
    "N_K": 1.5,
    "T50_CAP_S": 2.6e6,
    "DISS_FLOOR_REL": 1e-3,
    "DISS_FALLBACK_D": 0.5,
}

RHO_MATRIX = 7.87
RHO_PPT = {"NbC": 7.83, "NbN": 8.40, "TiN": 5.40, "TiC": 4.90,
           "VC": 5.70, "VN": 6.10, "AlN": 3.26}
GAMMA_GB = 0.5
TERNARY_MAX = {"C": 0.35, "N": 0.02, "Nb": 0.09, "Ti": 0.06, "V": 0.12}


def _stoich_ratio(sysd):
    return ATOMIC_MASS[sysd["inter"][len("Chem_"):]] / ATOMIC_MASS[sysd["metal"][len("Chem_"):]]


def solution_temperature(M0, X0, A, B):
    try:
        P = float(M0) * float(X0)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(P) or P <= 0.0:
        return None
    denom = float(A) - np.log10(P)
    if not np.isfinite(denom) or denom <= 0.0:
        return None
    return float(B) / denom


def _precipitated(M0, X0, K, r):
    M0 = np.asarray(M0, dtype=float)
    X0 = np.asarray(X0, dtype=float)
    K = np.asarray(K, dtype=float)
    r = float(r)
    s_max = np.minimum(M0, X0 / r)
    a = r * M0 + X0
    c = M0 * X0 - K
    disc = a * a - 4.0 * r * np.maximum(c, 0.0)
    denom = a + np.sqrt(np.maximum(disc, 0.0))
    s = np.where(c > 0.0, 2.0 * np.maximum(c, 0.0) / np.maximum(denom, 1e-300), 0.0)
    s = np.clip(s, 0.0, s_max)
    if np.ndim(s) == 0:
        return float(s)
    return s


def system_undissolved(label, M0, X0, T_C):
    sysd = SOLUBILITY[label]
    T = np.asarray(T_C, dtype=float) + 273.15
    K = 10.0 ** (sysd["A"] - sysd["B"] / T)
    s = _precipitated(M0, X0, K, _stoich_ratio(sysd))
    M0a = np.asarray(M0, dtype=float)
    frac = np.where(M0a > 0.0, s / np.where(M0a > 0.0, M0a, 1.0), 0.0)
    frac = np.clip(frac, 0.0, 1.0)
    if np.ndim(frac) == 0:
        return float(frac)
    return frac


def sequential_precipitated(metal, T_C, M0, C0, N0):
    M0 = np.asarray(M0, dtype=float)
    C0 = np.asarray(C0, dtype=float)
    N0 = np.asarray(N0, dtype=float)
    T = np.asarray(T_C, dtype=float) + 273.15
    out = {}
    remaining = M0
    for label in METAL_SYSTEMS.get(metal, ()):
        sysd = SOLUBILITY[label]
        X0 = N0 if sysd["inter"].endswith("_N") else C0
        K = 10.0 ** (sysd["A"] - sysd["B"] / T)
        s = _precipitated(remaining, X0, K, _stoich_ratio(sysd))
        out[label] = s
        remaining = remaining - s
    return out


def undissolved_fraction(metal, T_C, M0, C0, N0):
    s_map = sequential_precipitated(metal, T_C, M0, C0, N0)
    total = sum(s_map.values()) if s_map else 0.0
    M0a = np.asarray(M0, dtype=float)
    frac = np.where(M0a > 0.0, np.asarray(total, dtype=float) / np.where(M0a > 0.0, M0a, 1.0), 0.0)
    frac = np.clip(frac, 0.0, 1.0)
    if np.ndim(frac) == 0:
        return float(frac)
    return frac


def precipitate_mass_fractions(metal, T_C, M0, C0, N0):
    s_map = sequential_precipitated(metal, T_C, M0, C0, N0)
    out = {}
    for label, s in s_map.items():
        sysd = SOLUBILITY[label]
        out[label] = float(np.asarray(s, dtype=float)) * (1.0 + _stoich_ratio(sysd)) / 100.0
    return out


def volume_fraction(f_mass, rho_ppt):
    return float(f_mass) * RHO_MATRIX / float(rho_ppt)


def zener_pinning_mpa(f_v, r_nm, gamma=GAMMA_GB):
    f_v = min(max(float(f_v), 0.0), 1.0)
    r_m = max(float(r_nm), 1.0) * 1e-9
    return 3.0 * f_v * float(gamma) / (2.0 * r_m) / 1.0e6


def _primary_system(metal_or_system):
    if metal_or_system in SOLUBILITY:
        return metal_or_system
    systems = METAL_SYSTEMS.get(metal_or_system)
    return systems[0] if systems else None


def _system_chemistry(label, M0, C0, N0):
    sysd = SOLUBILITY[label]
    return float(sysd["A"]), float(sysd["B"]), (float(N0) if sysd["inter"].endswith("_N") else float(C0))


def _t50_from_drive(D):
    if D is None or not np.isfinite(D) or D <= 0.0:
        return None
    cfg = KINETICS_CONSTANTS
    t50 = cfg["T50_REF_S"] * ((cfg["D_REF"] + cfg["EPS_FLOOR"]) / (D + cfg["EPS_FLOOR"])) ** cfg["M_K"]
    return float(min(t50, cfg["T50_CAP_S"]))


def kinetics_t50(metal_or_system, T_C, M0, C0, N0):
    label = _primary_system(metal_or_system)
    if label is None:
        return None
    try:
        M0v = float(M0)
    except (TypeError, ValueError):
        return None
    _A, _B, X0 = _system_chemistry(label, M0v, C0, N0)
    P = M0v * X0
    if not np.isfinite(P) or not np.isfinite(X0) or P <= 0.0:
        return None
    T = np.asarray(T_C, dtype=float) + 273.15
    K = 10.0 ** (SOLUBILITY[label]["A"] - SOLUBILITY[label]["B"] / T)
    D = float(np.log10(P / K))
    return _t50_from_drive(D)


def jmak_fraction(time_s, t50_s):
    if t50_s is None or not np.isfinite(t50_s) or t50_s <= 0.0:
        return 0.0
    t = np.maximum(np.asarray(time_s, dtype=float), 0.0)
    x = 1.0 - np.exp(-np.log(2.0) * (t / float(t50_s)) ** KINETICS_CONSTANTS["N_K"])
    if np.ndim(x) == 0:
        return float(x)
    return x


def precipitated_fraction_at(metal, T_C, time_s, M0, C0, N0):
    eq = float(undissolved_fraction(metal, T_C, M0, C0, N0))
    t50 = kinetics_t50(metal, T_C, M0, C0, N0)
    if t50 is None:
        if np.ndim(time_s) == 0:
            return 0.0
        return np.zeros_like(np.asarray(time_s, dtype=float))
    x = np.clip(np.asarray(jmak_fraction(time_s, t50), dtype=float) * eq, 0.0, eq)
    if np.ndim(x) == 0:
        return float(x)
    return x


def _dissolution_t50(metal_or_system, T_C, M0, C0, N0, f_state):
    label = _primary_system(metal_or_system)
    if label is None:
        return None
    try:
        M0v = float(M0)
    except (TypeError, ValueError):
        return None
    _A, _B, X0 = _system_chemistry(label, M0v, C0, N0)
    P_actual = M0v * X0
    if not np.isfinite(P_actual) or P_actual <= 0.0:
        return None
    T = np.asarray(T_C, dtype=float) + 273.15
    K = 10.0 ** (SOLUBILITY[label]["A"] - SOLUBILITY[label]["B"] / T)
    cfg = KINETICS_CONSTANTS
    P_diss = max(M0v * (1.0 - float(f_state)) * X0, cfg["DISS_FLOOR_REL"] * P_actual, 1e-12)
    D_rev = float(np.log10(K / P_diss))
    if D_rev <= 0.0:
        D_rev = cfg["DISS_FALLBACK_D"]
    return _t50_from_drive(D_rev)


def stage_path(metal, stages, M0, C0, N0):
    label = _primary_system(metal)
    out = []
    f = 0.0
    for stage in stages:
        try:
            T_C, dt = float(stage[0]), max(float(stage[1]), 0.0)
        except (TypeError, ValueError, IndexError):
            T_C, dt = float("nan"), 0.0
        if label is None:
            out.append({"T_C": T_C, "time_s": dt, "fraction": 0.0, "equilibrium": 0.0,
                        "t50_s": None, "mode": "hold"})
            continue
        eq = float(undissolved_fraction(metal, T_C, M0, C0, N0))
        if eq > f:
            t50 = kinetics_t50(metal, T_C, M0, C0, N0)
            mode = "precipitate" if dt > 0.0 else "hold"
        elif eq < f:
            t50 = _dissolution_t50(metal, T_C, M0, C0, N0, f)
            mode = "dissolve" if dt > 0.0 else "hold"
        else:
            t50, mode = None, "hold"
        x = jmak_fraction(dt, t50) if (dt > 0.0 and t50 is not None) else 0.0
        f = float(np.clip(f + (eq - f) * x, 0.0, 1.0))
        out.append({"T_C": T_C, "time_s": dt, "fraction": f, "equilibrium": eq,
                    "t50_s": t50, "mode": mode})
    return out


def _num(raw, key, default):
    try:
        v = float(raw.get(key, default))
    except (TypeError, ValueError):
        return float(default)
    return v if np.isfinite(v) else float(default)


def _chem(raw):
    return {el: _num(raw, f"Chem_{el}", 0.0) for el in ("C", "N", "Nb", "Ti", "V", "Al")}


def _route_temps(mill, raw):
    if mill == "Plate":
        entry = _num(raw, "FM_Temp_Before_Rolling", 985.0)
        frt = _num(raw, "FM_Finish_Temp", 832.0)
        exit_t = _num(raw, "ACC_Temp_Post_Laminar", 744.0)
        exit_lbl = "ACC exit"
    else:
        entry = _num(raw, "Temp_Transfer_Bar_C", 937.0)
        frt = _num(raw, "Temp_FT_Avg_C", 835.0)
        exit_t = (_num(raw, "Temp_CT_Top_C", 595.0) + _num(raw, "Temp_CT_Bot_C", 558.0)) / 2.0
        exit_lbl = "coiling"
    return {"entry": entry, "frt": frt, "exit": exit_t, "exit_label": exit_lbl}


def rolling_stages(mill, raw):
    if mill == "Plate":
        acc = _num(raw, "ACC_Temp_Post_Laminar", 744.0)
        return [
            ("Roughing exit", _num(raw, "FM_Temp_Before_Rolling", 985.0), 30.0),
            ("Finishing", _num(raw, "FM_Finish_Temp", 832.0), 10.0),
            ("ACC", acc, 5.0),
            ("Coil/stack hold", max(400.0, acc - 100.0), 600.0),
        ]
    ct = (_num(raw, "Temp_CT_Top_C", 595.0) + _num(raw, "Temp_CT_Bot_C", 558.0)) / 2.0
    return [
        ("Entry", _num(raw, "Temp_Transfer_Bar_C", 937.0), 20.0),
        ("Finishing", _num(raw, "Temp_FT_Avg_C", 835.0), 8.0),
        ("Runout", ct, 10.0),
        ("Coil hold", ct, 900.0),
    ]
