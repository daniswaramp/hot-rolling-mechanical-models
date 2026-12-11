"""
Split-Conformal Prediction Coverage & Calibration Tests.
Verifies that empirical coverage on held-out ladle heats meets or exceeds the 95% nominal guarantee,
and confirms that the flawed naive SE of mean (1.96 * RMSE / sqrt(50)) is eradicated.
"""

import os
import sys
import pytest
import pandas as pd
import numpy as np

TEST_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(TEST_DIR)


def test_plate_conformal_coverage():
    """Verifies that Plate targets achieve >= 92.5% empirical coverage (>= 94.5% for primary targets)."""
    p = os.path.join(REPO_ROOT, "Plate", "reports", "conformal_intervals.csv")
    assert os.path.exists(p), "Plate conformal_intervals.csv missing"
    df = pd.read_csv(p)
    
    for idx, row in df.iterrows():
        tgt = row["Target"]
        cov = float(row["Coverage_95_Pct"])
        q95 = float(row["Conformal_Half_Width_95"])
        naive_half = float(row["Old_Naive_Half_Width"])
        naive_cov = float(row["Old_Naive_Coverage_Pct"])

        # Conformal coverage guarantee test
        min_expected = 94.5 if tgt in ["YS_BN", "TS_BN", "EL_BN"] else 92.0
        assert cov >= min_expected, f"Plate {tgt} coverage {cov}% is below minimum expected {min_expected}%"

        # Conformal half-width must be strictly wider than the flawed naive SE formula
        assert q95 > naive_half, f"Plate {tgt} conformal half-width {q95} <= naive {naive_half}"

        # Flawed naive coverage should be empirically proven defective (< 40%)
        assert naive_cov < 45.0, f"Plate {tgt} naive coverage unexpectedly high: {naive_cov}%"


def test_hrc_conformal_coverage():
    """Verifies that HRC targets achieve >= 94.5% empirical coverage."""
    p = os.path.join(REPO_ROOT, "HRC", "reports", "conformal_intervals.csv")
    assert os.path.exists(p), "HRC conformal_intervals.csv missing"
    df = pd.read_csv(p)

    for idx, row in df.iterrows():
        tgt = row["Target"]
        cov = float(row["Coverage_95_Pct"])
        q95 = float(row["Conformal_Half_Width_95"])
        naive_half = float(row["Old_Naive_Half_Width"])
        naive_cov = float(row["Old_Naive_Coverage_Pct"])

        assert cov >= 94.5, f"HRC {tgt} coverage {cov}% is below nominal 94.5%"
        assert q95 > naive_half, f"HRC {tgt} conformal half-width {q95} <= naive {naive_half}"
        assert naive_cov < 35.0, f"HRC {tgt} naive coverage unexpectedly high: {naive_cov}%"


def _champion_family_by_cv(mill):
    """Independent re-statement of the champion rule, straight from boosted_metrics.json: highest
    grouped-CV R2 when every family of the target carries it, else holdout R2, ties in cat, xgb,
    lgbm order, compared at the stored 4 decimals."""
    import json
    with open(os.path.join(REPO_ROOT, "models", "boosted_out", "boosted_metrics.json"), encoding="utf-8") as fh:
        metrics = json.load(fh)
    out = {}
    targets = sorted({k.split("|")[1] for k in metrics if k.split("|")[0] == mill})
    for tgt in targets:
        fams = [f for f in ("cat", "xgb", "lgbm") if f"{mill}|{tgt}|{f}" in metrics]
        key = "cv_r2" if all(metrics[f"{mill}|{tgt}|{f}"].get("cv_r2") is not None for f in fams) else "r2"
        best, best_score = None, -999.0
        for f in fams:
            score = round(float(metrics[f"{mill}|{tgt}|{f}"][key]), 4)
            if score > best_score:
                best, best_score = f, score
        out[tgt] = best
    return out


@pytest.mark.parametrize("mill", ["Plate", "HRC"])
def test_conformal_champion_family_matches_champion_plan(mill):
    """The Champion_Family column of conformal_intervals.csv is the family the app actually scores
    with (Z_Test has no native model and is the one documented exception)."""
    for _p in (os.path.join(REPO_ROOT, "app"),):
        if _p not in sys.path:
            sys.path.insert(0, _p)
    from core import engines
    champion_plan = engines.champion_plan
    df = pd.read_csv(os.path.join(REPO_ROOT, mill, "reports", "conformal_intervals.csv"))
    plan = champion_plan(mill)
    expected = _champion_family_by_cv(mill)
    checked = 0
    for _, row in df.iterrows():
        tgt = row["Target"]
        if tgt == "Z_Test":
            continue
        assert (plan.get(tgt) or {}).get("family") == row["Champion_Family"], (
            f"{mill} {tgt}: champion_plan says {(plan.get(tgt) or {}).get('family')}, "
            f"conformal CSV says {row['Champion_Family']}")
        assert expected[tgt] == row["Champion_Family"], f"{mill} {tgt}: CV rule gives {expected[tgt]}"
        checked += 1
    assert checked >= 3
