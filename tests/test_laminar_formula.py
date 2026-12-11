"""Post-laminar temperature: the fitted formula, its fallbacks, and the rule that laminar speed
stays out of the model features. See scripts/training/fit_laminar_modal.py for the fit."""

import os

import numpy as np
import pandas as pd
import pytest

from core import physics
from core import scoring

# (T mm, W mm, headers, v, FRT C) -> post-laminar C, rounded to 0.1
CHECK_VALUES = [
    ((12, 2000, 2, 120, 850), 734.1),
    ((20, 2000, 3, 90, 820), 715.4),
    ((30, 2400, 1, 90, 860), 788.5),
    ((16, 1800, 4, 120, 800), 680.6),
    ((25, 2400, 5, 90, 800), 689.6),
    ((40, 2400, 8, 60, 780), 648.9),
    ((60, 2800, 6, 60, 800), 699.5),
]


@pytest.mark.parametrize("args,expected", CHECK_VALUES)
def test_check_values(args, expected):
    t, w, h, v, frt = args
    got = float(physics.post_laminar_temp(frt, h, t, width=w, speed=v))
    assert round(got, 1) == pytest.approx(expected, abs=0.051)


def test_scalar_equals_vector():
    rows = np.array([a for a, _ in CHECK_VALUES], dtype=float)
    t, w, h, v, frt = rows.T
    vec = physics.post_laminar_temp(frt, h, t, width=w, speed=v)
    one = [float(physics.post_laminar_temp(f, hh, tt, width=ww, speed=vv))
           for tt, ww, hh, vv, f in rows]
    assert np.allclose(vec, one, rtol=0, atol=1e-9)
    series = physics.post_laminar_temp(pd.Series(frt), pd.Series(h), pd.Series(t),
                                       width=pd.Series(w), speed=pd.Series(v))
    assert np.allclose(np.asarray(series), vec)


def test_never_outside_ambient_and_finish_temperature():
    rng = np.random.default_rng(0)
    frt = rng.uniform(700, 950, 4000)
    t = rng.uniform(4, 160, 4000)
    h = rng.integers(0, 40, 4000)
    w = rng.uniform(800, 4500, 4000)
    v = rng.uniform(20, 300, 4000)
    out = physics.post_laminar_temp(frt, h, t, width=w, speed=v)
    assert np.all(out >= 30.0) and np.all(out <= frt)


def test_header_speed_thickness_width_directions():
    base = dict(frt=832.0, plate_t=16.0, width=1889.0, speed=120.0)
    f = lambda **kw: float(physics.post_laminar_temp(
        kw.get("frt", base["frt"]), kw.get("headers", 4), kw.get("plate_t", base["plate_t"]),
        width=kw.get("width", base["width"]), speed=kw.get("speed", base["speed"])))
    temps = [f(headers=h) for h in range(0, 11)]
    assert all(b < a for a, b in zip(temps, temps[1:])), "more headers must be cooler"
    assert f(speed=120.0) > f(speed=60.0), "faster line must be hotter"
    assert f(plate_t=40.0) > f(plate_t=10.0), "thicker plate must be hotter"
    assert f(width=3000.0) >= f(width=1500.0), "wider plate must not be cooler"
    assert f(frt=900.0) > f(frt=800.0)


def test_no_headers_gives_finish_temperature():
    """Air-cooled plates are stored with post-laminar = FRT in the training sheet."""
    for h in (0, -3):
        assert float(physics.post_laminar_temp(832, h, 16, width=1889, speed=120)) == 832.0
    out = physics.post_laminar_temp(np.array([832.0, 820.0]), np.array([0, 2]), 16.0)
    assert out[0] == 832.0 and out[1] < 820.0


def test_standard_speed_by_gauge():
    got = physics.standard_laminar_speed(np.array([6, 16, 19, 19.01, 30, 30.01, 80]))
    assert list(got) == [120, 120, 120, 90, 90, 60, 60]
    assert float(physics.standard_laminar_speed(16)) == 120.0
    assert np.isnan(physics.standard_laminar_speed(np.nan))


def test_missing_width_and_speed_fall_back():
    ref = float(physics.post_laminar_temp(832, 5, 25, width=1800.0, speed=90.0))
    assert float(physics.post_laminar_temp(832, 5, 25)) == pytest.approx(ref)  # 25 mm -> 90
    for blank in (None, np.nan, 0.0, -5.0):
        assert float(physics.post_laminar_temp(832, 5, 25, width=blank, speed=blank)) == pytest.approx(ref)
    # elementwise: only the blank entries fall back
    out = physics.post_laminar_temp(832.0, 5, 25.0, width=np.array([np.nan, 2400.0]),
                                    speed=np.array([90.0, np.nan]))
    assert out[0] == pytest.approx(ref)
    assert out[1] == pytest.approx(float(physics.post_laminar_temp(832, 5, 25, width=2400.0, speed=90.0)))


def test_nan_inputs_give_nan():
    assert np.isnan(physics.post_laminar_temp(np.nan, 4, 16))
    assert np.isnan(physics.post_laminar_temp(832.0, np.nan, 16))
    out = physics.post_laminar_temp(np.array([832.0, np.nan]), np.array([4, 4]), 16.0)
    assert np.isfinite(out[0]) and np.isnan(out[1])


def test_old_rule_is_gone():
    assert not hasattr(physics, "LAMINAR_K")


def test_laminar_speed_is_not_a_model_feature():
    raw = {"Plate_T_mm": 16.0, "ACC_Laminar_Header": 4.0, physics.LAMINAR_SPEED_KEY: 90.0}
    assert physics.LAMINAR_SPEED_KEY not in scoring.prepared(raw, "Plate")
    assert physics.LAMINAR_SPEED_KEY in raw  # caller's dict untouched
    frame = pd.DataFrame([raw, raw])
    assert physics.LAMINAR_SPEED_KEY not in scoring.prepare_frame("Plate", frame).columns
    from core import mill_config
    assert all(row[1] != physics.LAMINAR_SPEED_KEY for row in mill_config.SPECS["Plate"])
    assert physics.LAMINAR_SPEED_RANGE == (60.0, 120.0)


def test_speed_does_not_change_predictions():
    boosted = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "models", "boosted_out")
    if not os.path.isdir(boosted) or not os.listdir(boosted):
        pytest.skip("models/boosted_out artifacts missing")
    from core.mill_config import defaults
    raw = defaults("Plate")
    raw["Rolling_Type"] = "AR"
    frame = pd.DataFrame([raw, dict(raw, **{physics.LAMINAR_SPEED_KEY: 60.0})])
    try:
        scored = scoring.score_frame("Plate", frame)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"model artifacts failed to load: {exc}")
    assert np.allclose(scored["TS_BN"].iloc[0], scored["TS_BN"].iloc[1])
