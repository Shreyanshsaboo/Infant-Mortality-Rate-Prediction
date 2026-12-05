"""End-to-end tests for FastAPI REST endpoints, CLI subcommands, bundle roundtrip, and Streamlit 5-tab UI (v7.0)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from imr_predictor.config import MODEL_VERSION, PROJECT_ROOT
from imr_predictor.models.unified import UnifiedIMRModel, load_unified_model

# Ensure app/ is importable
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.api import app as fastapi_app  # noqa: E402


def test_fastapi_all_endpoints_and_error_handling() -> None:
    client = TestClient(fastapi_app)

    r_h = client.get("/health")
    assert r_h.status_code == 200
    assert r_h.json()["status"] == "ok"
    assert r_h.json()["model_version"] == MODEL_VERSION
    assert r_h.json()["districts_covered"] == 714

    r_st = client.get("/predict/state", params={"state": "Uttar Pradesh", "year": 2030, "area": "Total"})
    assert r_st.status_code == 200
    body_st = r_st.json()
    assert 0 < body_st["pred_nmr"] < body_st["pred_imr"] < body_st["pred_u5mr"]

    r_bad_st = client.get("/predict/state", params={"state": "Atlantis", "year": 2024})
    assert r_bad_st.status_code == 400

    r_dist = client.get("/predict/district", params={"state": "Uttar Pradesh", "district": "Lucknow", "year": 2024})
    assert r_dist.status_code == 200
    body_d = r_dist.json()
    assert body_d["district"] == "Lucknow"
    assert 0 < body_d["pred_nmr"] < body_d["pred_imr"] < body_d["pred_u5mr"]

    r_sc = client.get("/scenarios", params={"state": "India", "start_year": 2024, "end_year": 2035})
    assert r_sc.status_code == 200
    assert len(r_sc.json()["scenarios"]) == 12
    assert "year_nmr_le_12_baseline" in r_sc.json()["sdg32_milestones"]

    r_sim = client.post(
        "/policy/simulate",
        json={"state": "Uttar Pradesh", "year": 2024, "preset": "NHM Maternal Care Boost"},
    )
    assert r_sim.status_code == 200
    sim_j = r_sim.json()
    assert sim_j["delta_imr"] < 0
    assert sim_j["delta_imr_lower90"] <= sim_j["delta_imr"] <= sim_j["delta_imr_upper90"]

    r_rec = client.get("/policy/recommend", params={"state": "Bihar", "top_k": 3})
    assert r_rec.status_code == 200
    assert len(r_rec.json()["recommendations"]) == 3

    r_opt = client.post("/policy/optimize", json={"state": "Uttar Pradesh", "budget_inr_crore": 250.0, "year": 2024})
    assert r_opt.status_code == 200
    assert r_opt.json()["est_annual_lives_saved"] > 0

    r_md = client.get("/brief/Kerala", params={"format": "markdown"})
    assert r_md.status_code == 200
    assert "Executive Child Survival" in r_md.text

    r_pdf = client.get("/brief/Kerala", params={"format": "pdf"})
    assert r_pdf.status_code == 200
    assert r_pdf.content.startswith(b"%PDF")


def test_decoupled_bundle_save_load_roundtrip_and_correlated_national_pi(tmp_path: Path) -> None:
    model = load_unified_model()
    out_dir = tmp_path / "bundle_copy"
    model.save(out_dir)
    reloaded = UnifiedIMRModel.load(out_dir)

    r1 = model.predict_region("India", year=2035)
    r2 = reloaded.predict_region("India", year=2035)
    assert np.isclose(r1["pred_imr"], r2["pred_imr"], atol=1e-6)
    assert np.isclose(r1["pred_nmr"], r2["pred_nmr"], atol=1e-6)
    assert np.isclose(r1["pred_u5mr"], r2["pred_u5mr"], atol=1e-6)
    assert r2["lower_90"] < r2["pred_imr"] < r2["upper_90"]


def test_cli_subcommands_sdg_budget_pdf_and_research(tmp_path: Path) -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(PROJECT_ROOT / "src")

    p_res = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "scripts" / "predict_dataset.py"), "--research-summary"],
        capture_output=True, text=True, env=env, check=True,
    )
    parsed = json.loads(p_res.stdout)
    assert parsed["mechanisms_summary"]["n_unique_state_wave_obs"] == 66
    assert len(parsed["district_inequality_sensitivity_2050"]) == 3

    p_opt = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "scripts" / "predict_dataset.py"), "--state", "Bihar", "--optimize-budget", "200"],
        capture_output=True, text=True, env=env, check=True,
    )
    opt_j = json.loads(p_opt.stdout)
    assert opt_j["est_annual_lives_saved"] > 0

    pdf_out = tmp_path / "up_brief.pdf"
    subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "scripts" / "predict_dataset.py"), "--state", "Uttar Pradesh", "--brief-pdf", "--output", str(pdf_out)],
        capture_output=True, text=True, env=env, check=True,
    )
    assert pdf_out.exists() and pdf_out.read_bytes().startswith(b"%PDF")


def test_streamlit_5tab_dashboard_renders_without_exception() -> None:
    from streamlit.testing.v1 import AppTest

    app_path = PROJECT_ROOT / "app" / "streamlit_app.py"
    at = AppTest.from_file(str(app_path), default_timeout=90)
    at.run()
    assert not at.exception, f"Streamlit dashboard raised exception: {at.exception}"
    assert len(at.tabs) == 5

    # Verify Tab 3 District-Level Policy Simulator scope toggle renders cleanly!
    at.radio(key="sim_scope").set_value("Individual District (714 Districts)").run()
    assert not at.exception, f"Streamlit district simulator raised exception: {at.exception}"
