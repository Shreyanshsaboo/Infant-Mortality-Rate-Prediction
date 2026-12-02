"""Tests for the Single Unified Indian IMR Model (2015-2026), leakage hygiene, reconciliation, CLI, and simulator."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr

from imr_predictor.config import (
    ALL_INDIA_STATES_36,
    FIGURES_DIR,
    METRICS_DIR,
    MODELS_DIR,
    PREDICTIONS_DIR,
    RAW_STATE_CSV,
    TARGET_IMR,
    TARGET_U5MR,
    UNIFIED_MODEL_PATH,
)
from imr_predictor.unified_model import load_unified_model


def test_single_unified_model_artifact_and_zero_leakage() -> None:
    assert UNIFIED_MODEL_PATH.exists(), "Missing unified_imr_model.joblib"
    joblib_files = sorted(p.name for p in MODELS_DIR.glob("*.joblib"))
    assert joblib_files == ["unified_imr_model.joblib"], f"Expected ONE single unified model, found: {joblib_files}"

    model = load_unified_model()
    for feat_list in (model.state_feature_names, model.district_feature_names, model.dynamic_feature_names):
        assert TARGET_IMR not in feat_list
        assert TARGET_U5MR not in feat_list
        assert not any("mortality" in f.lower() for f in feat_list)


def test_unified_model_covers_all_36_states_and_years_before_2027() -> None:
    model = load_unified_model()

    # Year guard: >= 2027 and < 2015 must be cleanly rejected
    with pytest.raises(ValueError, match="2027"):
        model.predict_region("Uttar Pradesh", year=2027)
    with pytest.raises(ValueError, match="2027"):
        model.predict_region("Kerala", year=2037)
    with pytest.raises(ValueError):
        model.predict_region("India", year=2010)

    # Every single Indian State/UT + India works for 2015, 2020, 2024, 2025, 2026 across Total/Rural/Urban
    for st in ["India"] + list(ALL_INDIA_STATES_36):
        for yr in (2015, 2020, 2024, 2025, 2026):
            r = model.predict_region(st, year=yr, area="Total")
            assert np.isfinite(r["pred_imr"]) and 0.5 <= r["pred_imr"] <= 90.0
            assert r["lower_90"] <= r["pred_imr"] <= r["upper_90"]

    # Rural / Total / Urban consistency check for major states
    for st in ("Uttar Pradesh", "Bihar", "Madhya Pradesh", "Tamil Nadu", "Maharashtra"):
        r_rur = model.predict_region(st, year=2024, area="Rural")
        r_tot = model.predict_region(st, year=2024, area="Total")
        r_urb = model.predict_region(st, year=2024, area="Urban")
        assert r_rur["pred_imr"] >= r_urb["pred_imr"]
        assert r_tot["pred_imr"] > 0


def test_headline_accuracy_and_zero_scale_contradiction() -> None:
    model = load_unified_model()

    # Uttar Pradesh 2024 -> 2025 -> 2026: within +-1.5 of official 35.0 and smooth monotonic decline
    up24 = model.predict_region("Uttar Pradesh", year=2024)
    up25 = model.predict_region("Uttar Pradesh", year=2025)
    up26 = model.predict_region("Uttar Pradesh", year=2026)
    assert abs(up24["pred_imr"] - 35.0) <= 1.5, f"UP 2024 off: {up24['pred_imr']}"
    assert up24["pred_imr"] >= up25["pred_imr"] >= up26["pred_imr"]

    # Kerala 2024 -> 2025 -> 2026: realistic low IMR, zero upward extrapolation drift
    kl25 = model.predict_region("Kerala", year=2025)
    kl26 = model.predict_region("Kerala", year=2026)
    assert 3.0 <= kl25["pred_imr"] <= 8.5
    assert 3.0 <= kl26["pred_imr"] <= 8.5
    assert kl26["pred_imr"] <= kl25["pred_imr"] + 0.25

    # All-India bottom-up matches official SRS 2024 (24.0) within +-1.0 and declines smoothly
    in24 = model.predict_region("India", year=2024)
    in25 = model.predict_region("India", year=2025)
    in26 = model.predict_region("India", year=2026)
    assert abs(in24["pred_imr"] - 24.0) <= 1.0
    assert in24["pred_imr"] > in25["pred_imr"] > in26["pred_imr"]

    # Zero scale contradiction between state prediction and Policy Simulator baseline
    sim0 = model.simulate_policy("Uttar Pradesh", overrides={}, year=2024, area="Total", compute_shapley=False)
    assert sim0["baseline_imr"] == up24["pred_imr"]
    assert sim0["simulated_imr"] == up24["pred_imr"]
    assert sim0["delta_imr"] == 0.0


def test_verified_out_of_time_metrics_and_beats_baselines() -> None:
    report = json.loads((METRICS_DIR / "evaluation_report.json").read_text(encoding="utf-8"))

    # 1. h=1 Unseen 2024 Major-22 (validates 2025)
    h1 = report["validation_h1_unseen_2024_major22"]
    w1 = h1["winner_metrics"]
    naive = h1["baselines"]["Naive_Persistence"]
    ar2 = h1["baselines"]["LagOnly_AR2"]
    assert w1["unwt_r2_pct"] >= 98.0
    assert w1["popwt_r2_pct"] >= 98.8
    assert w1["unwt_wape_acc_pct"] >= 96.0
    assert w1["popwt_wape_acc_pct"] >= 96.8
    assert w1["within_3_pct"] >= 95.0
    assert w1["within_5_pct"] == 100.0
    assert w1["unwt_mae"] < naive["unwt_mae"]
    assert w1["unwt_mae"] < ar2["unwt_mae"]
    assert w1["causal_cv_score"] > naive["causal_cv_score"]
    assert w1["causal_cv_score"] > ar2["causal_cv_score"]

    # 2. All-34 Combined Unseen 2024
    a34 = report["validation_unified_unseen_2024_all34"]["metrics"]
    assert a34["unwt_r2_pct"] >= 92.0
    assert a34["unwt_wape_acc_pct"] >= 90.0
    assert a34["popwt_r2_pct"] >= 98.5

    # 3. h=2 Unseen 2024 Major-22 (directly validates 2026!)
    h2 = report["validation_h2_unseen_2024"]
    w2 = h2["winner_metrics"]
    n2 = h2["baseline_naive_2yr"]
    assert w2["unwt_r2_pct"] >= 94.5
    assert w2["unwt_wape_acc_pct"] >= 92.0
    assert w2["popwt_r2_pct"] >= 96.0
    assert w2["unwt_mae"] < n2["unwt_mae"]
    assert w2["all34_unwt_r2_pct"] >= 90.0

    # 4. Zero-lag Structural Core Unseen 2024 (validates unseen regions / CSVs / policy simulator)
    st0 = report["validation_h0_structural_zero_lag"]["state_core_metrics"]
    assert st0["oot2024_maj22_r2_pct"] >= 80.0
    assert st0["oot2024_maj22_wape_pct"] >= 85.0
    assert st0["oot2024_maj22_popwt_r2_pct"] >= 88.0


def test_state_and_714_district_outputs_and_exact_reconciliation() -> None:
    traj = pd.read_csv(PREDICTIONS_DIR / "unified_state_imr_2015_2026.csv")
    state_sum = pd.read_csv(PREDICTIONS_DIR / "nfhs6_state_imr_predictions.csv")
    ddf = pd.read_csv(PREDICTIONS_DIR / "nfhs6_district_imr_estimates.csv")

    assert len(state_sum) == 111  # (India + 36 states/UTs) * 3 areas
    assert set(state_sum["area"].unique()) == {"Total", "Rural", "Urban"}
    assert set(traj[traj["area"] == "Total"]["year"].unique()) == set(range(2015, 2027))

    tot_s = state_sum[(state_sum["area"] == "Total") & (state_sum["state"] != "India")]
    srs_m = tot_s[tot_s["official_srs_2024"].notna()]
    rho, _ = spearmanr(srs_m["official_srs_2024"], srs_m["pred_2024_imr"])
    assert rho >= 0.90

    # 714 districts valid & reconciled cleanly to parent state's unified 2024 IMR
    assert len(ddf) == 714
    assert (ddf["est_imr_2024"] > 0).all()
    assert (ddf["lower90_2024"] <= ddf["est_imr_2024"]).all()
    assert (ddf["est_imr_2024"] <= ddf["upper90_2024"]).all()
    assert set(ddf["risk_tier"].unique()).issubset({"Low (<15)", "Moderate (15-25)", "High (25-35)", "Critical (>=35)"})
    assert set(ddf["data_reliability"].unique()).issubset({"High", "Medium", "Low"})

    parent_map = tot_s.set_index("state")["pred_2024_imr"].to_dict()
    for st, grp in ddf.groupby("state"):
        mean_d = float(grp["est_imr_2024"].mean())
        assert abs(mean_d - float(parent_map[st])) <= 0.05, f"Reconciliation mismatch in {st}: {mean_d} vs {parent_map[st]}"


def test_policy_simulator_and_exact_shapley_waterfall() -> None:
    model = load_unified_model()
    sim = model.simulate_policy(
        state="Uttar Pradesh",
        overrides={
            "ANC: 4+ visits (%)": 92.0,
            "Women (15-49) with 10+ years schooling (%)": 78.0,
            "Children under 5 stunted (%)": 18.0,
            "Total fertility rate (children per woman)": 1.8,
            "Child received measles/MCV 1st dose (%)": 98.0,
        },
        year=2024,
        area="Total",
        compute_shapley=True,
        n_samples=35,
    )
    assert sim["simulated_imr"] < sim["baseline_imr"], "Major health improvement package must reduce IMR"
    assert sim["simulated_lower90"] <= sim["simulated_imr"] <= sim["simulated_upper90"]
    assert sim["lives_saved_per_100k"] > 0
    assert np.isclose(sum(sim["attributions"].values()), sim["delta_imr"], atol=0.06)


def test_universal_cli_direct_queries_and_custom_csv(tmp_path) -> None:
    scripts_dir = Path(__file__).resolve().parents[1] / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    from predict_dataset import run_prediction

    model = load_unified_model()
    dist_q = model.predict_region(state="Uttar Pradesh", district="Lucknow", year=2024)
    assert dist_q["state"] == "Uttar Pradesh"
    assert dist_q["district"] == "Lucknow"
    assert 5.0 <= dist_q["pred_imr"] <= 55.0

    # 1. External NFHS-6 CSV via unified structural core (0-lag)
    out6, _ = run_prediction(input_path=RAW_STATE_CSV, round_filter="NFHS-6", area_filter="Total", year=2024, use_state_history=False)
    assert len(out6) == 35
    assert (out6["pred_imr"] > 0).all()

    # 2. Same CSV with --use-history fuses cleanly with state SRS history
    out6_h, _ = run_prediction(input_path=RAW_STATE_CSV, round_filter="NFHS-6", area_filter="Total", year=2024, use_state_history=True)
    up_h = float(out6_h.loc[out6_h["state"] == "Uttar Pradesh", "pred_imr"].iloc[0])
    assert abs(up_h - 35.0) <= 1.5

    # 3. Synthetic completely unseen partial-column CSV (proves universal schema resilience)
    syn_csv = tmp_path / "unseen_regions.csv"
    pd.DataFrame(
        [
            {
                "region": "HealthyRegionA",
                "ANC: 4+ visits (%)": 92.0,
                "Women (15-49) with 10+ years schooling (%)": 78.0,
                "Children under 5 stunted (%)": 18.0,
            },
            {
                "region": "HighRiskRegionB",
                "ANC: 4+ visits (%)": 35.0,
                "Women (15-49) with 10+ years schooling (%)": 22.0,
                "Children under 5 stunted (%)": 46.0,
            },
        ]
    ).to_csv(syn_csv, index=False)
    out_syn, _ = run_prediction(input_path=syn_csv, output_path=tmp_path / "out_syn.csv")
    assert len(out_syn) == 2
    assert out_syn.loc[1, "pred_imr"] > out_syn.loc[0, "pred_imr"]


def test_unified_figures_exist() -> None:
    expected_figs = [
        "01_unified_model_accuracy_overview.png",
        "02_unseen_2024_backtest_all34.png",
        "03_unseen_2024_h2_validation.png",
        "04_india_state_trajectories_2015_2026.png",
        "05_feature_importance_drivers.png",
        "06_district_risk_distribution.png",
    ]
    for fig_name in expected_figs:
        p = FIGURES_DIR / fig_name
        assert p.exists() and p.stat().st_size > 10_000, f"Missing or tiny figure: {fig_name}"
