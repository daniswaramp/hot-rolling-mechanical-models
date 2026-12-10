"""
Precipitation & Solubility tab: microalloy precipitate thermodynamics for the current schedule.

Published austenite solubility products (log10 of the wt%-product), a 1:1-molar precipitation
balance, a sequential nitride-then-carbide engineering model for the undissolved Nb/Ti/V/Al
fraction, closed-form JMAK/Avrami precipitation KINETICS (how much has actually precipitated
after a hold time, and along a full rolling path), a C-N-Me ternary stability map and Zener
pinning / pancaked-austenite screening indicators.

Caveat carried through to the UI: these are paraequilibrium screening estimates from published
wt%-product fits (literature spread of roughly +-200 K on solution temperatures), not
Thermo-Calc calls. The kinetics are an engineering calibration on the same equilibrium model,
evaluated in microseconds in-process: NO Modal dispatch and NO cloud calls, per the app rule
that only button-gated heavy calculations leave the machine.
"""

import numpy as np

# ----------------------------------------------------------------------------- constants
ATOMIC_MASS = {"Nb": 92.906, "Ti": 47.867, "V": 50.942, "Al": 26.982,
               "C": 12.011, "N": 14.007}

# Austenite solubility products, log10([Me][X]) = A - B/T with T in Kelvin and both
# concentrations in wt%. Sources as cited per entry.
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

# Per metal, its precipitate systems in precipitation order: nitrides (esp. TiN) are far
# stabler and precipitate first, so the sequential nitride-then-carbide order is the standard
# engineering approximation for the coupled equilibrium.
METAL_SYSTEMS = {
    "Nb": ("NbN", "NbC"),
    "Ti": ("TiN", "TiC"),
    "V": ("VN", "VC"),
    "Al": ("AlN",),  # aluminium carbide is not stable in austenite; AlN only
}

# Closed-form JMAK kinetics calibration (engineering constants, NOT a fitted TTT dataset).
#
# Why no Arrhenius term and no ODE solver: the characteristic time is expressed as a pure
# power law in the supersaturation driving force D = max(0, log10(P_actual / K(T))). The
# temperature dependence of K(T) already carries the dominant Arrhenius behaviour through the
# solubility product, so a separate exp(Q/R * (1/T - 1/T_ref)) factor was deliberately
# SIMPLIFIED away -- it would add two more unfitted constants without changing the screening
# answer. The whole calculation is a handful of closed-form numpy expressions (microseconds,
# megabyte-free), so it runs on every rerun in-process: NO Modal call and NO cloud compute.
#
# Coupling to equilibrium: kinetics only modulate HOW FAST the equilibrium-precipitated
# fraction (sequential nitride-then-carbide model) forms. At infinite hold time the kinetic
# fraction converges to the equilibrium fraction, never beyond it.
KINETICS_CONSTANTS = {
    # Reference driving force D_REF = log10(S) at which t_50 equals T50_REF_S:
    # moderate supersaturation (S = 10^0.5 ~ 3.2) precipitates half the equilibrium
    # deficit in one hour.
    "D_REF": 0.5,
    "T50_REF_S": 3600.0,   # 1.0 h characteristic time at D = D_REF
    # Power-law steepness: t_50 = T50_REF_S * ((D_REF + EPS) / (D + EPS))**M_K.
    # M_K = 3 sits in the classic "interface-reaction-controlled" range (2-4) of
    # transformation-time literature and gives t_50 ~ 500 s at D = 1.0 and
    # t_50 ~ 10 h at D = 0.2 -- the calibrated screening behaviour below.
    "M_K": 3.0,
    # Floor keeps the power law finite as D -> 0 (t_50 saturates near the 30-day cap
    # instead of diverging to infinity).
    "EPS_FLOOR": 0.05,
    # JMAK/Avrami exponent: 1.5 approximates site-saturated nucleation on austenite
    # grain boundaries plus one-dimensional growth (n = 1.5 in the standard tables).
    "N_K": 1.5,
    # Cap: past 30 days the fraction is frozen on any rolling / coiling timescale.
    "T50_CAP_S": 2.6e6,
    # Dissolution floor: the dissolved product used in the reverse (dissolution) driving
    # force is floored at this fraction of P_actual so a fully precipitated state (f = 1,
    # dissolved product ~ 0) still yields a finite, fast-dissolving driving force.
    "DISS_FLOOR_REL": 1e-3,
    # When the matrix is thermodynamically undersaturated (equilibrium below the current
    # fraction) but the simple dissolved-product proxy cannot resolve a positive driving
    # force, assume the reference moderate driving force D_REF instead of stalling.
    "DISS_FALLBACK_D": 0.5,
}

RHO_MATRIX = 7.87   # g/cm3, austenite
RHO_PPT = {"NbC": 7.83, "NbN": 8.40, "TiN": 5.40, "TiC": 4.90,
           "VC": 5.70, "VN": 6.10, "AlN": 3.26}  # g/cm3
GAMMA_GB = 0.5      # J/m2, austenite grain-boundary energy


# ----------------------------------------------------------------------------- pure model
def _stoich_ratio(sysd):
    """Interstitial-to-metal mass ratio r = X_atmass / M_atmass for a precipitate system."""
    return ATOMIC_MASS[sysd["inter"][len("Chem_"):]] / ATOMIC_MASS[sysd["metal"][len("Chem_"):]]


def solution_temperature(M0, X0, A, B):
    """Temperature (K) at which the system just fully dissolves; None when unsolvable.

    T_sol = B / (A - log10(M0*X0)). Empty chemistry (P <= 0) or a product so large that
    log10(P) >= A (no finite positive solution) returns None.
    """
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
    """Precipitated metal s (wt%) of the 1:1-molar balance; broadcasts over arrays.

    With totals (M0, X0), stoichiometric ratio r and solubility product K, the dissolved
    product must satisfy (M0 - s)(X0 - r*s) = K, i.e.
        r*s^2 - (r*M0 + X0)*s + (M0*X0 - K) = 0.
    The physical root lies in [0, min(M0, X0/r)] (the dissolved product decreases
    monotonically from M0*X0 to 0 over that interval, so the root is unique). It is taken in
    the numerically stable rationalised form s = 2c / (a + sqrt(a^2 - 4rc)) to avoid the
    catastrophic cancellation of (a - sqrt(D)) near T_sol where K -> M0*X0.
    """
    M0 = np.asarray(M0, dtype=float)
    X0 = np.asarray(X0, dtype=float)
    K = np.asarray(K, dtype=float)
    r = float(r)
    s_max = np.minimum(M0, X0 / r)
    a = r * M0 + X0
    c = M0 * X0 - K  # <= 0 means the steel can hold everything dissolved
    # (rM - X)^2 >= 0 guarantees a non-negative discriminant whenever c > 0
    disc = a * a - 4.0 * r * np.maximum(c, 0.0)
    denom = a + np.sqrt(np.maximum(disc, 0.0))
    s = np.where(c > 0.0, 2.0 * np.maximum(c, 0.0) / np.maximum(denom, 1e-300), 0.0)
    s = np.clip(s, 0.0, s_max)
    if np.ndim(s) == 0:
        return float(s)
    return s


def system_undissolved(label, M0, X0, T_C):
    """Undissolved metal fraction [0, 1] for one precipitate system's 1:1 balance."""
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
    """wt% of metal precipitated per system, sequential nitride -> carbide (broadcasts).

    Engineering approximation: the far stabler nitride takes its share of the metal first,
    then the remainder is offered to the carbide. K <= 0 / empty chemistry degrade to zero
    precipitation through _precipitated's guards.
    """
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
    """Undissolved metal fraction [0, 1] under the sequential coupled model."""
    s_map = sequential_precipitated(metal, T_C, M0, C0, N0)
    total = sum(s_map.values()) if s_map else 0.0
    M0a = np.asarray(M0, dtype=float)
    frac = np.where(M0a > 0.0, np.asarray(total, dtype=float) / np.where(M0a > 0.0, M0a, 1.0), 0.0)
    frac = np.clip(frac, 0.0, 1.0)
    if np.ndim(frac) == 0:
        return float(frac)
    return frac


def precipitate_mass_fractions(metal, T_C, M0, C0, N0):
    """Steel mass fraction tied up in undissolved precipitate, per system (scalar input)."""
    s_map = sequential_precipitated(metal, T_C, M0, C0, N0)
    out = {}
    for label, s in s_map.items():
        sysd = SOLUBILITY[label]
        out[label] = float(np.asarray(s, dtype=float)) * (1.0 + _stoich_ratio(sysd)) / 100.0
    return out


def volume_fraction(f_mass, rho_ppt):
    """Precipitate volume fraction from its mass fraction and density."""
    return float(f_mass) * RHO_MATRIX / float(rho_ppt)


def zener_pinning_mpa(f_v, r_nm, gamma=GAMMA_GB):
    """Zener pinning pressure P_z = 3 f_v gamma / (2 r) in MPa.

    Clamps f_v into [0, 1] and the radius to at least 1 nm so degenerate slider input can
    never divide by zero or go negative.
    """
    f_v = min(max(float(f_v), 0.0), 1.0)
    r_m = max(float(r_nm), 1.0) * 1e-9
    return 3.0 * f_v * float(gamma) / (2.0 * r_m) / 1.0e6


# ----------------------------------------------------------------------------- kinetics
def _primary_system(metal_or_system):
    """Resolve a metal name ("Nb") or a system label ("NbN") to one SOLUBILITY label.

    A metal resolves to its FIRST system in the sequential order -- the far stabler nitride,
    which nucleates first and therefore sets the kinetic clock for the whole metal.
    """
    if metal_or_system in SOLUBILITY:
        return metal_or_system
    systems = METAL_SYSTEMS.get(metal_or_system)
    return systems[0] if systems else None


def _system_chemistry(label, M0, C0, N0):
    """(M0, X0) wt% pair for a system label: nitrides consume N, carbides consume C."""
    sysd = SOLUBILITY[label]
    return float(sysd["A"]), float(sysd["B"]), \
        (float(N0) if sysd["inter"].endswith("_N") else float(C0))


def _t50_from_drive(D):
    """Characteristic time t_50 (s) from the driving force D = log10(S), or None.

    Engineering power law t_50 = T50_REF_S * ((D_REF + eps) / (D + eps))^M_K, capped at
    T50_CAP_S (30 days). Normalised so t_50 = T50_REF_S exactly at D = D_REF. Returns None
    when D <= 0: no supersaturation means no kinetic clock at all.
    """
    if D is None or not np.isfinite(D) or D <= 0.0:
        return None
    cfg = KINETICS_CONSTANTS
    t50 = cfg["T50_REF_S"] * ((cfg["D_REF"] + cfg["EPS_FLOOR"])
                              / (D + cfg["EPS_FLOOR"])) ** cfg["M_K"]
    return float(min(t50, cfg["T50_CAP_S"]))


def kinetics_t50(metal_or_system, T_C, M0, C0, N0):
    """Characteristic JMAK time t_50 (s) for one precipitate system at temperature T.

    `metal_or_system` is either a metal name ("Nb", "Ti", "V", "Al") -- resolved nitride-first
    through the sequential model order -- or a direct system label ("NbC", "TiN", ...).
    Driving force D = max(0, log10(S)) with supersaturation ratio S = P_actual / K(T),
    P_actual = M0*X0 in wt%-product and K(T) = 10^(A - B/T) from the published fit.
    Returns None when there is no chemistry, or no driving force (S <= 1: the system is
    (under)saturated and nothing can precipitate on any timescale).
    """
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
    """Closed-form JMAK/Avrami transformed fraction X = 1 - exp(-ln2 * (t/t_50)^n_k).

    X(0) = 0, X(t_50) = 0.5 exactly, X -> 1 as t -> infinity. Monotone in t. No ODE solve:
    two floating-point operations, evaluated per keystroke in-process (no Modal, no cloud).
    """
    if t50_s is None or not np.isfinite(t50_s) or t50_s <= 0.0:
        return 0.0
    t = np.maximum(np.asarray(time_s, dtype=float), 0.0)
    x = 1.0 - np.exp(-np.log(2.0) * (t / float(t50_s)) ** KINETICS_CONSTANTS["N_K"])
    if np.ndim(x) == 0:
        return float(x)
    return x


def precipitated_fraction_at(metal, T_C, time_s, M0, C0, N0):
    """Actually-precipitated metal fraction [0, 1] after holding time_s at T_C.

    Kinetics-eq coupling: the JMAK transformed fraction (how far the transformation has run)
    scales the EQUILIBRIUM-precipitated fraction at T — which is exactly the sequential
    model's "undissolved" (i.e. tied-up-in-precipitate) fraction — so kinetics only modulate
    how fast the equilibrium amount forms:
        fraction(t) = X_jmak(t; t_50(T)) * undissolved_fraction(T).
    Bounded in [0, equilibrium fraction]; monotone non-decreasing in time. `T_C` is a scalar
    temperature; `time_s` may be scalar or a numpy array (broadcast). Returns 0.0 when there
    is no driving force (t_50 is None).
    """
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
    """Characteristic dissolution time (s) on reheating above the solution temperature.

    Symmetry assumption (documented engineering simplification): dissolution follows the SAME
    JMAK law and the SAME t_50 power law as precipitation, driven by the mirror
    (reverse) supersaturation of the DISSOLVED product: D_rev = max(0, log10(K(T)/P_diss))
    with P_diss = M0*(1 - f_state)*X0 of the primary system, floored at
    DISS_FLOOR_REL * P_actual so a fully precipitated state still dissolves fast. When the
    proxy cannot resolve a positive driving force but equilibrium demands dissolution
    (eq < f_state), the reference driving force D_REF is assumed rather than stalling.
    """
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
    P_diss = max(M0v * (1.0 - float(f_state)) * X0,
                 cfg["DISS_FLOOR_REL"] * P_actual, 1e-12)
    D_rev = float(np.log10(K / P_diss))
    if D_rev <= 0.0:
        D_rev = cfg["DISS_FALLBACK_D"]
    return _t50_from_drive(D_rev)


def stage_path(metal, stages, M0, C0, N0):
    """Kinetic evolution through a rolling path: stages = [(T_C, time_s), ...] (pure).

    State evolution, one closed-form relaxation per stage (no time-discretised loops):
      - state starts fully dissolved (fraction 0.0);
      - at each stage the EQUILIBRIUM precipitated fraction eq(T) comes from the sequential
        model, and the actual fraction relaxes toward it with the JMAK fraction of that
        stage's time: f_new = f_old + (eq - f_old) * X_jmak(dt; t_50(T));
      - precipitation (eq > f): t_50 from the forward supersaturation (kinetics_t50);
      - dissolution on reheating (eq < f): the same t_50 form driven by the reverse
        supersaturation of the dissolved product (_dissolution_t50, symmetry assumption
        documented there);
      - eq == f: hold, state unchanged.
    Returns a list of per-stage dicts with keys T_C, time_s, fraction (state AFTER the
    stage), equilibrium, t50_s and mode ("precipitate" / "dissolve" / "hold").
    """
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


def rolling_stages(mill, raw):
    """Fixed rolling-path stages derived from the CURRENT sidebar schedule.

    Returns [(stage_label, T_C, default_time_s), ...] -- the UI lets the operator edit the
    times and replay through a form gate.
    """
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


# ----------------------------------------------------------------------------- helpers
def _num(raw, key, default):
    """Defensive float read: missing, non-numeric or NaN input falls back, never raises."""
    try:
        v = float(raw.get(key, default))
    except (TypeError, ValueError):
        return float(default)
    return v if np.isfinite(v) else float(default)


def _chem(raw):
    return {el: _num(raw, f"Chem_{el}", 0.0) for el in ("C", "N", "Nb", "Ti", "V", "Al")}


def _route_temps(mill, raw):
    """Entry / FRT / exit temperatures of the current schedule, per route."""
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


