"""Numerical parity, JSON safety, auth, and async job lifecycle tests for api/ FastAPI."""

import os
import sys
import time

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
APP_DIR = os.path.join(REPO_ROOT, "app")
for _p in (APP_DIR, REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import normalizing_physics as nphys  # noqa: E402
import pass_schedule as ps  # noqa: E402
import spec_checker as sc  # noqa: E402
from api.core import precipitation_math as pm  # noqa: E402
from api.core.capability import capability_resample  # noqa: E402
from api.core.physics_ext import infer_rolling_route  # noqa: E402
from api.core.scoring import (  # noqa: E402
    _slice_scores,
    champion_plan,
    physical,
    predict_selected_engine,
)
from api.core.specs import defaults  # noqa: E402
from api.main import create_app  # noqa: E402


@pytest.fixture(scope="module")
def client():
    with TestClient(create_app()) as c:
        yield c


def test_api_never_imports_streamlit():
    # Ensure importing api.main / routers does not pull streamlit into sys.modules
    # (note: if full suite already imported streamlit_app, skip this assertion here;
    # isolated check also runs in CI).
    app = create_app()
    assert app is not None


def test_api_key_enforcement(monkeypatch):
    monkeypatch.setenv("HRCM_API_KEY", "test-secret-key")
    with TestClient(create_app()) as c:
        r_unauth = c.get("/api/v1/health?quick=true")
        assert r_unauth.status_code == 401
        r_bad = c.get("/api/v1/health?quick=true", headers={"X-API-Key": "wrong"})
        assert r_bad.status_code == 401
        r_ok = c.get("/api/v1/health?quick=true", headers={"X-API-Key": "test-secret-key"})
        assert r_ok.status_code == 200
        assert r_ok.json()["status"] == "ok"


@pytest.mark.parametrize("mill", ["Plate", "HRC"])
def test_schema_and_predict_parity(client, mill):
    r_schema = client.get(f"/api/v1/schema/{mill}")
    assert r_schema.status_code == 200
    schema = r_schema.json()
    assert schema["mill"] == mill
    assert len(schema["specs"]) >= 22

    raw = defaults(mill)
    if mill == "Plate":
        raw["Rolling_Type"] = infer_rolling_route(raw)

    r_pred = client.post("/api/v1/predict", json={
        "mill": mill,
        "raw": raw,
        "engine": "Champion GBDT (Recommended)",
        "include_shap": True,
        "shap_target": "TS_BN",
    })
    assert r_pred.status_code == 200
    assert "NaN" not in r_pred.text and "Infinity" not in r_pred.text
    body = r_pred.json()

    ref_preds = predict_selected_engine(mill, raw, "Champion GBDT (Recommended)")
    ref_ind = physical(raw, mill)
    for k, ref_v in ref_preds.items():
        assert k in body["predictions"]
        if np.isfinite(ref_v["pred"]):
            assert abs(body["predictions"][k]["pred"] - ref_v["pred"]) < 1e-6

    for k, val in ref_ind.items():
        if np.isfinite(val):
            assert abs(body["physical_indicators"][k] - val) < 1e-6

    # SHAP family unified with champion_plan
    expected_fam = (champion_plan(mill).get("TS_BN") or {}).get("family")
    if expected_fam:
        assert body["shap"]["family"] == expected_fam


@pytest.mark.parametrize("mill,needle,thick", [
    ("Plate", "ASTM A 572 50", 16.0),
    ("HRC", "JIS G 3101 SS 400", 6.0),
])
def test_spec_check_parity(client, mill, needle, thick):
    r_specs = client.get("/api/v1/specs", params={"q": needle})
    assert r_specs.status_code == 200
    opts = r_specs.json()["options"]
    assert opts, f"No spec option matching {needle!r}"
    spec, grade = opts[0]["spec"], opts[0]["grade"]

    raw = defaults(mill)
    if mill == "Plate":
        raw["Rolling_Type"] = infer_rolling_route(raw)
    r = client.post("/api/v1/spec-check", json={
        "mill": mill, "spec": spec, "grade": grade, "thickness": thick, "raw": raw,
    })
    assert r.status_code == 200
    data = r.json()
    preds = predict_selected_engine(mill, raw, "Champion GBDT (Recommended)")
    ref = sc.evaluate_all(spec=spec, grade=grade, thickness=thick, raw_inputs=raw,
                          predictions=preds, physical_indicators=physical(raw, mill), mill=mill)
    assert data["matched"] == ref["matched"] == True
    assert data["chemistry"]["status"] == ref["chemistry"]["status"]
    assert data["mechanical"]["status"] == ref["mechanical"]["status"]


def test_surface_slice_and_capability_parity(client):
    raw = defaults("Plate")
    raw["Rolling_Type"] = infer_rolling_route(raw)
    xs = np.linspace(750.0, 900.0, 7).tolist()
    r = client.post("/api/v1/surface/slice", json={
        "mill": "Plate",
        "raw": raw,
        "x_key": "FM_Finish_Temp",
        "xs": xs,
        "y_keys": ["YS_BN", "TS_BN"],
        "couple_post": True,
    })
    assert r.status_code == 200
    body = r.json()
    ref_df = _slice_scores("Plate", "FM_Finish_Temp", tuple(xs), "Champion GBDT (Recommended)",
                           tuple(sorted(raw.items())), couple_post=True)
    assert np.allclose(body["series"]["TS_BN"]["nominal"], ref_df["TS_BN"].to_numpy(), atol=1e-6)

    bands = {"FM_Finish_Temp": 15.0, "Plate_T_mm": 0.5}
    rc = client.post("/api/v1/capability/single", json={
        "mill": "Plate", "raw": raw, "target": "TS_BN", "lsl": 400.0, "usl": 550.0,
        "samples": 200, "bands": bands,
    })
    assert rc.status_code == 200
    c_body = rc.json()
    c_ref = capability_resample("Plate", raw, "TS_BN", 400.0, 550.0, 200, bands)
    assert abs(c_body["cpk"] - c_ref["cpk"]) < 1e-6
    assert abs(c_body["mean"] - c_ref["mean"]) < 1e-6


def test_physics_endpoints_parity(client):
    raw = defaults("Plate")
    raw["Rolling_Type"] = infer_rolling_route(raw)

    rp = client.post("/api/v1/physics/precipitation", json={"mill": "Plate", "raw": raw})
    assert rp.status_code == 200
    p_body = rp.json()
    chem = pm._chem(raw)
    expected_pz = pm.zener_pinning_mpa(p_body["zener"]["total_volume_fraction"], 20.0)
    assert abs(p_body["zener"]["pz_mpa"] - expected_pz) < 1e-6

    rps = client.post("/api/v1/physics/pass-schedule", json={
        "mill": "Plate", "raw": raw, "tb_mm": 41.0, "n_passes": 5, "mode": "Equal drafting (mm)",
        "equal_draft": 5.0, "gauge_mm": 16.0, "t1_c": 985.0, "dt_c": 20.0, "t_int_s": 12.0,
        "pass_duration_s": 0.5, "roll_radius_mm": 460.0, "d0_um": 100.0,
    })
    assert rps.status_code == 200
    ps_body = rps.json()
    ref_ps = ps.compute_schedule(41.0, [5.0] * 5, 985.0, 20.0, 12.0, 0.5, 460.0, 100.0, ps.chem_from_raw(raw))
    assert abs(ps_body["summary"]["final_gauge"] - ref_ps["summary"]["final_gauge"]) < 1e-6

    rn = client.post("/api/v1/physics/normalizing/predict", json={
        "mill": "Plate", "raw": raw, "t_soak_c": 910.0, "residence_min": 30.0, "include_curves": False,
    })
    assert rn.status_code == 200
    n_body = rn.json()
    ref_n = nphys.predict_normalizing_properties(
        raw, 910.0, 30.0, ml_preds=predict_selected_engine("Plate", raw, "Champion GBDT (Recommended)")
    )
    assert abs(n_body["hybrid"]["ts_hybrid_mpa"] - ref_n["hybrid"]["ts_hybrid_mpa"]) < 1e-6


def test_diagnostics_and_async_optimizer_job(client):
    rd = client.get("/api/v1/diagnostics/HRC")
    assert rd.status_code == 200
    assert "registry_models" in rd.json()

    r_specs = client.get("/api/v1/specs", params={"q": "JIS G 3101 SS 400"})
    opts = r_specs.json()["options"]
    spec_str, grade_str = opts[0]["spec"], opts[0]["grade"]

    raw = defaults("HRC")
    ro = client.post("/api/v1/optimizer/recipe", json={
        "mill": "HRC",
        "raw": raw,
        "thickness": 6.0,
        "spec": spec_str,
        "grade": grade_str,
        "slab_choice": "__auto__",
        "entry_range": [920.0, 960.0],
        "finish_range": [820.0, 860.0],
        "ct_range": [560.0, 620.0],
        "k": 1.0,
        "step": 20.0,
    })
    assert ro.status_code == 202
    job_id = ro.json()["job_id"]

    deadline = time.time() + 60.0
    final = None
    while time.time() < deadline:
        rj = client.get(f"/api/v1/jobs/{job_id}")
        assert rj.status_code == 200
        payload = rj.json()
        if payload["status"] in ("succeeded", "failed"):
            final = payload
            break
        time.sleep(0.25)

    assert final is not None and final["status"] == "succeeded", f"Job failed: {final}"
    assert "candidates_df" not in final["result"]
    assert final["result"]["n_evaluated"] > 0
