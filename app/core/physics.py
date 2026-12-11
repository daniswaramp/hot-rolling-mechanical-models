"""Single source for the physics the app displays beside a prediction.

The shipped models were fitted on the exact columns Plate/script/ml/features.py and
HRC/script/ml/features.py produce, so those two modules are frozen: their sigma_ss and Ar3
intentionally differ from the published Pickering/Ouchi forms below (the fitted Plate model uses
354 P and 33 Ni and adds a thickness term to Ar3), and editing them would silently shift every
prediction. This module holds the forms the derived-metrics card documents, applied to the same
clipped inputs the models see, so card and model agree at the extremes.

The NLR constitutive fits are a separate exception: their coefficients were fitted on their own
narrower term definitions (scripts/data/parse_nlr.py::term_values), which core/engines.py keeps inside
the NLR term builder and labels as NLR terms rather than model physics.
"""

import numpy as np

# Clip bounds, copied from the mill feature modules, so an indicator computed here matches what
# a model actually sees for the same schedule.
PLATE_BOUNDS = {
    "Slab_T_mm": (100.0, 350.0),
    "Plate_T_mm": (4.0, 160.0),
    "Plate_W_mm": (800.0, 4500.0),
    "TB_Ratio": (1.05, 6.0),
    "FM_Temp_Before_Rolling": (750.0, 1150.0),
    "FM_Finish_Temp": (680.0, 1050.0),
    "ACC_Temp_Post_Laminar_low": (400.0, None),
    "Chem_C": (0.01, 0.45),
    "Chem_Mn": (0.10, 2.20),
    "Chem_Si": (0.01, 1.00),
    "Chem_Al": (0.001, 0.10),
    "Chem_S": (0.0001, 0.05),
    "Chem_P": (0.001, 0.05),
    "Chem_Nb": (0.0, 0.10),
    "Chem_V": (0.0, 0.15),
    "Chem_Mo": (0.0, 0.50),
    "Chem_Ti": (0.0, 0.08),
    "Chem_Cu": (0.0, 0.60),
    "Chem_Ni": (0.0, 0.80),
    "Chem_Cr": (0.0, 0.60),
    "Chem_N": (0.0005, 0.02),
}

HRC_BOUNDS = {
    "Coil_T_mm": (1.5, 25.0),
    "Coil_W_mm": (700.0, 2200.0),
    "TB_Thick_mm": (15.0, 105.0),
    "Temp_Transfer_Bar_C": (750.0, 1100.0),
    "Temp_FT_Avg_C": (700.0, 980.0),
    "Temp_CT_Top_C": (400.0, 750.0),
    "Temp_CT_Bot_C": (400.0, 750.0),
}


def clip(value, mill, key):
    lo, hi = PLATE_BOUNDS.get(key, HRC_BOUNDS.get(key, (-np.inf, np.inf))) \
        if mill == "Plate" else HRC_BOUNDS.get(key, (-np.inf, np.inf))
    if value is None:
        return None
    value = float(value)
    if lo is not None:
        value = max(value, lo)
    if hi is not None:
        value = min(value, hi)
    return value


def sigma_ss(mn, si, ni, cr, cu, ti, mo, n):
    """Pickering solid solution strengthening, MPa (MODEL_CARD section 3)."""
    return (32.0 * mn + 84.0 * si + 43.0 * ni - 30.0 * cr
            + 38.0 * cu + 80.0 * ti + 11.0 * mo + 354.0 * n)


def ce_iiw(c, mn, cr, mo, v, ni, cu):
    return c + mn / 6.0 + (cr + mo + v) / 5.0 + (ni + cu) / 15.0


def pcm(c, si, mn, cu, cr, ni, mo, v, b=0.0):
    return (c + si / 30.0 + (mn + cu + cr) / 20.0 + ni / 60.0
            + mo / 15.0 + v / 10.0 + 5.0 * b)


def ar3(c, mn, cu, cr, ni, mo):
    """Ouchi Ar3, degrees C."""
    return 910.0 - 310.0 * c - 80.0 * mn - 20.0 * cu - 15.0 * cr - 55.0 * ni - 80.0 * mo


def ar1(mn, ni, si, cr):
    """Andrews Ar1, degrees C."""
    return 723.0 - 10.7 * mn - 16.9 * ni + 29.1 * si + 16.9 * cr


def plate_cooling_rate(frt, t_post, plate_t, headers):
    """Laminar accelerated-cooling rate proxy, MPa-equivalent driving force."""
    drop = max(0.0, frt - t_post)
    return (drop * (headers + 0.5)) / max(plate_t, 1.0)


# Post-laminar temperature, fitted on 17,182 plates of the 2026-12 campaign (grouped CV by melt;
# MAE 17.5 C, 80 % within 27 C, 95 % within 50 C). Fit script: scripts/training/fit_laminar_modal.py
# (Streamlit repo). The fitted exponent on the (20/T) factor of the header term is 6e-28, i.e. none,
# so it is dropped. Valid range: T 10-80 mm, W 1300-3050 mm, H 1-10, FRT 765-948 C, v 60-120.
#   y     = K0*(20/T)**R0 + K1*H**P*(1800/W)**S*(90/v)**Q
#   Tpost = 30 + (FRT - 30)*exp(-y)
# Speed was logged on only ~500 plates and tracks thickness almost perfectly, so its exponent Q is
# small and poorly identified (treat it as a conservative lower bound).
LAMINAR_AMBIENT_C = 30.0
LAMINAR_K0 = 0.09285353656556143     # air-cooling / radiation term, scales (20/T)**R0
LAMINAR_R0 = 0.5292589465312922
LAMINAR_K1 = 0.018103470627810366    # laminar-header term, scales H**P
LAMINAR_P = 0.9697049279846032
LAMINAR_S = 0.6128674632551385       # width exponent, (1800/W)**S
LAMINAR_Q = 0.2828016944028669       # speed exponent, (90/v)**Q
LAMINAR_REF_T_MM = 20.0
LAMINAR_REF_W_MM = 1800.0
LAMINAR_REF_V = 90.0
LAMINAR_DEFAULT_WIDTH_MM = 1800.0
# Laminar speed is an input to this formula only: it is not a model feature, so it lives in the
# schedule dict under its own key and prepared()/prepare_frame() drop it before the feature modules.
LAMINAR_SPEED_KEY = "ACC_Laminar_Speed"
LAMINAR_SPEED_RANGE = (60.0, 120.0)


def standard_laminar_speed(plate_t):
    """Standard laminar speed (workbook units) for a gauge: T<=19 -> 120, 19<T<=30 -> 90, T>30 -> 60."""
    t = np.asarray(plate_t, dtype=float)
    out = np.where(t <= 19.0, 120.0, np.where(t <= 30.0, 90.0, 60.0))
    return np.where(np.isnan(t), np.nan, out)[()]


def _finite_or(value, fallback):
    """``value`` where it is finite and positive, else ``fallback`` (elementwise)."""
    v = np.asarray(value, dtype=float)
    return np.where(np.isfinite(v) & (v > 0.0), v, fallback)


def post_laminar_temp(frt, headers, plate_t, width=None, speed=None):
    """Post-laminar plate temperature (C) after the laminar headers.

    Tpost = 30 + (FRT - 30) * exp(-y), y = K0*(20/T)^R0 + K1*H^P*(1800/W)^S*(90/v)^Q, clipped to
    [30, FRT]. More headers, thinner plate or slower line -> cooler. ``width`` (mm) defaults to
    1800 and ``speed`` to ``standard_laminar_speed(plate_t)`` when missing, zero or NaN;
    no headers (air cooling) gives FRT, as the training sheet stores it. Accepts scalars or Series/arrays elementwise and returns NaN
    where FRT, headers or thickness are NaN.
    """
    frt = np.asarray(frt, dtype=float)
    hdr = np.maximum(0.0, np.asarray(headers, dtype=float))
    thick = np.maximum(1.0, np.asarray(plate_t, dtype=float))
    w = _finite_or(LAMINAR_DEFAULT_WIDTH_MM if width is None else width, LAMINAR_DEFAULT_WIDTH_MM)
    v = _finite_or(standard_laminar_speed(thick) if speed is None else speed,
                   standard_laminar_speed(thick))
    y = (LAMINAR_K0 * (LAMINAR_REF_T_MM / thick) ** LAMINAR_R0
         + LAMINAR_K1 * hdr ** LAMINAR_P
         * (LAMINAR_REF_W_MM / w) ** LAMINAR_S * (LAMINAR_REF_V / v) ** LAMINAR_Q)
    t = LAMINAR_AMBIENT_C + (frt - LAMINAR_AMBIENT_C) * np.exp(-y)
    return np.where(hdr <= 0.0, frt, np.minimum(frt, np.maximum(LAMINAR_AMBIENT_C, t)))[()]


def hrc_cooling_rate(ft, ct_top, ct_bot, coil_t):
    """Runout-table cooling rate proxy."""
    ct = (ct_top + ct_bot) / 2.0
    return max(0.0, ft - ct) / max(coil_t, 1.0)


def true_strain(thick_in, thick_out):
    return float(np.log(max(thick_in, thick_out * 1.05) / max(thick_out, 1e-9)))
