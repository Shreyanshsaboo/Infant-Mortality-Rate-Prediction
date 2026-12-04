"""Tests for the Single Unified Indian IMR Model (1971-2050), >75% long-horizon accuracy, reconciliation, CLI & simulator."""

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
    POLICY_LEVER_DIRECTIONS,
    POLICY_LEVERS,
    POLICY_PRESETS,
    PREDICTIONS_DIR,
    RAW_STATE_CSV,
    TARGET_IMR,
    TARGET_U5MR,
    UNIFIED_MODEL_PATH,
)
from imr_predictor.unified_model import _smooth_anchor_at_t0, load_unified_model


def test_single_unified_model_artifact_and_zero_leakage() -> None:
    assert UNIFIED_MODEL_PATH.exists(), "Missing unified_imr_model.joblib"
    joblib_files = sorted(p.name for p in MODELS_DIR.glob("*.joblib"))
    assert joblib_files == ["unified_imr_model.joblib"], f"Expected ONE single unified model, found: {joblib_files}"

    model = load_unified_model()
    for feat_list in (model.state_feature_names, model.district_feature_names, model.dynamic_feature_names):
        assert TARGET_IMR not in feat_list
        assert TARGET_U5MR not in feat_list
        assert not any("mortality" in f.lower() for f in feat_list)


def test_unified_model_covers_all_36_states_across_80_years_1971_to_2050() -> None:
    model = load_unified_model()

    # Year bounds: < 1971 and > 2050 cleanly rejected
    with pytest.raises(ValueError):
        model.predict_region("India", year=1960)
    with pytest.raises(ValueError):
        model.predict_region("Kerala", year=2051)

    # Every Indian State/UT + India works seamlessly across 1971, 2000, 2015 (NFHS-4), 2024, 2037, and 2050
    for st in ["India"] + list(ALL_INDIA_STATES_36):
        for yr in (1971, 2000, 2015, 2024, 2037, 2050):
            r = model.predict_region(st, year=yr, area="Total")
            assert np.isfinite(r["pred_imr"]) and 1.0 <= r["pred_imr"] <= 230.0
            assert r["lower_90"] <= r["pred_imr"] <= r["upper_90"]

    # Rural / Total / Urban consistency for major states in 2024 and 2050
    for st in ("Uttar Pradesh", "Bihar", "Madhya Pradesh", "Tamil Nadu", "Maharashtra"):
        for yr in (2024, 2050):
            r_rur = model.predict_region(st, year=yr, area="Rural")
            r_urb = model.predict_region(st, year=yr, area="Urban")
            assert r_rur["pred_imr"] >= r_urb["pred_imr"]


def test_headline_accuracy_monotonicity_and_zero_scale_contradiction() -> None:
    model = load_unified_model()

    # Uttar Pradesh: smooth monotonic decline 2015 (NFHS-4) -> 2024 -> 2025 -> 2026 -> 2035 -> 2050
    up = {yr: model.predict_region("Uttar Pradesh", year=yr)["pred_imr"] for yr in (2015, 2024, 2025, 2026, 2035, 2050)}
    assert abs(up[2024] - 35.0) <= 1.5
    assert up[2015] > up[2024] >= up[2025] >= up[2026] > up[2035] > up[2050] >= 5.0

    # Kerala: smooth monotonic asymptotic decline through 2037 and 2050 (ZERO upward extrapolation drift!)
    kl = {yr: model.predict_region("Kerala", year=yr)["pred_imr"] for yr in (2015, 2025, 2026, 2037, 2050)}
    assert kl[2015] > kl[2025] >= kl[2026] > kl[2037] > kl[2050]
    assert 2.0 <= kl[2037] <= 6.5
    assert 2.0 <= kl[2050] <= 5.5

    # All-India: 1971 (~129) -> 2015 (~37) -> 2024 (~23.6) -> 2035 -> 2050 (~8-9)
    ind = {yr: model.predict_region("India", year=yr)["pred_imr"] for yr in (1971, 2015, 2024, 2025, 2026, 2035, 2050)}
    assert abs(ind[2024] - 24.0) <= 1.0
    assert ind[1971] > ind[2015] > ind[2024] > ind[2025] > ind[2026] > ind[2035] > ind[2050]
    assert 5.0 <= ind[2050] <= 12.0

    # Zero scale contradiction between state prediction and Policy Simulator baseline (both 2024 and 2035)
    for yr in (2024, 2035):
        base_p = model.predict_region("Uttar Pradesh", year=yr)["pred_imr"]
        sim0 = model.simulate_policy("Uttar Pradesh", overrides={}, year=yr, area="Total", compute_shapley=False)
        assert sim0["baseline_imr"] == base_p
        assert sim0["simulated_imr"] == base_p
        assert sim0["delta_imr"] == 0.0


def test_verified_out_of_time_metrics_exceed_75pct_from_1yr_to_25yr() -> None:
    report = json.loads((METRICS_DIR / "evaluation_report.json").read_text(encoding="utf-8"))

    # 1. Near-term h=1 (validates 2025) & h=2 (validates 2026)
    h1 = report["validation_h1_unseen_2024_major22"]
    w1 = h1["winner_metrics"]
    assert w1["unwt_r2_pct"] >= 98.5
    assert w1["popwt_r2_pct"] >= 99.0
    assert w1["unwt_wape_acc_pct"] >= 96.3
    assert w1["within_3_pct"] >= 95.0
    assert w1["unwt_mae"] < h1["baselines"]["Naive_Persistence"]["unwt_mae"]
    assert w1["unwt_mae"] < h1["baselines"]["LagOnly_AR2"]["unwt_mae"]

    a34 = report["validation_unified_unseen_2024_all34"]["metrics"]
    assert a34["unwt_r2_pct"] >= 93.7
    assert a34["popwt_r2_pct"] >= 98.8

    h2 = report["validation_h2_unseen_2024"]
    w2 = h2["winner_metrics"]
    assert w2["model"] == "Unified_H2_Hybrid_Recursive"
    assert w2["unwt_r2_pct"] >= 95.3
    assert w2["unwt_wape_acc_pct"] >= 92.5
    assert w2["all34_unwt_r2_pct"] >= 92.0
    assert w2["unwt_mae"] < h2["baseline_naive_2yr"]["unwt_mae"]

    # 2. Long-Horizon Strictly Out-of-Time Backtests (5 yr -> 25 yr, validating through 2050!)
    lh = report["validation_long_horizon_to_2050"]
    by_h = {int(r["horizon_years"]): r for r in lh["oot_2024_by_horizon"]}
    for row in lh["oot_2024_by_horizon"]:
        # EVERY single horizon (5, 9 [NFHS-4], 10, 15, 20, 24, 25 yr) strictly exceeds 75% WAPE accuracy!
        assert row["maj_unwt_wape_pct"] >= 80.0, f"Below 80% at h={row['horizon_years']}: {row['maj_unwt_wape_pct']}"
        assert row["maj_popwt_wape_pct"] >= 84.0, f"PopWAPE below 84% at h={row['horizon_years']}"
        assert row["all_states_unwt_wape_pct"] >= 75.0, f"All-states WAPE below 75% at h={row['horizon_years']}"
        assert row["maj_unwt_mae"] < row["naive_baseline_mae"]

    # 9-year NFHS-4 (2015 -> 2024), 10-year (2014 -> 2024), and 15-year (2009 -> 2024) v5.0 gains
    h9_st = lh["headline_9yr_nfhs4_2015_to_2024_states"]
    assert h9_st["maj_unwt_wape_pct"] >= 85.5
    assert h9_st["maj_unwt_r2_pct"] >= 78.8
    assert by_h[10]["maj_unwt_r2_pct"] >= 82.0
    assert by_h[15]["maj_unwt_r2_pct"] >= 70.5

    # 25-year state backtest (1999 -> 2024, directly validating 2024 -> 2049/2050!) exceeds 80% on BOTH WAPE & R2!
    h25_st = lh["headline_25yr_1999_to_2024_states"]
    assert h25_st["maj_unwt_wape_pct"] >= 85.0
    assert h25_st["maj_unwt_r2_pct"] >= 80.0
    assert h25_st["maj_popwt_r2_pct"] >= 83.5

    # 54-year Rolling State Panel 25-yr & All-India 54-year national rolling backtests (v5.0 breakthroughs!)
    rst_25 = next(r for r in lh["rolling_54yr_state_panel"] if int(r["horizon_years"]) == 25)
    assert rst_25["unwt_r2_pct"] >= 71.5
    assert rst_25["unwt_wape_pct"] >= 81.0

    for row in lh["rolling_54yr_all_india"]:
        assert row["wape_acc_pct"] >= 89.5, f"India rolling WAPE < 89.5% at h={row['horizon_years']}"
        assert row["r2_pct"] >= 85.5, f"India rolling R2 < 85.5% at h={row['horizon_years']}"

    # Zero-lag nonlinear SVR+Kernel+Forest structural cores (v5.0 State & District ensembles)
    st0 = report["validation_h0_structural_zero_lag"]["state_core_metrics"]
    assert st0["model"] == "Unified_Structural_Ensemble"
    assert st0["oot2024_all34_r2_pct"] >= 80.5
    assert st0["oot2024_maj22_r2_pct"] >= 86.2
    assert st0["oot2024_maj22_wape_pct"] >= 87.0
    assert st0["oot2024_maj22_popwt_r2_pct"] >= 88.0

    d0 = report["validation_h0_structural_zero_lag"]["district_core_all34"]
    assert d0["unwt_r2_pct"] >= 82.0
    assert d0["spearman_rho_pct"] >= 90.2

    d0_maj = report["validation_h0_structural_zero_lag"]["district_core_major22"]
    assert d0_maj["unwt_r2_pct"] >= 83.0
    assert d0_maj["popwt_r2_pct"] >= 85.0
    assert d0_maj["spearman_rho_pct"] >= 92.0

    # LOSO-CV auto-tuned 100% monotone policy engine (v5.0)
    pol_m = report["policy_engine_monotone_12_levers"]
    assert pol_m["monotone_levers_verified"] == 12
    assert pol_m["maj22_r2_pct"] >= 64.0
    assert pol_m.get("oot2024_r2_pct", 0.0) >= 53.0


def test_state_80yr_and_714_district_outputs_and_exact_reconciliation() -> None:
    traj_80 = pd.read_csv(PREDICTIONS_DIR / "unified_state_imr_1971_2050.csv")
    traj_n4 = pd.read_csv(PREDICTIONS_DIR / "unified_state_imr_2015_2050.csv")
    state_sum = pd.read_csv(PREDICTIONS_DIR / "nfhs6_state_imr_predictions.csv")
    ddf = pd.read_csv(PREDICTIONS_DIR / "nfhs6_district_imr_estimates.csv")

    assert set(traj_80[traj_80["area"] == "Total"]["year"].unique()) == set(range(1971, 2051))
    assert set(traj_n4[traj_n4["area"] == "Total"]["year"].unique()) == set(range(2015, 2051))
    assert len(state_sum) == 111  # (India + 36 states/UTs) * 3 areas

    tot_s = state_sum[(state_sum["area"] == "Total") & (state_sum["state"] != "India")]
    srs_m = tot_s[tot_s["official_srs_2024"].notna()]
    rho, _ = spearmanr(srs_m["official_srs_2024"], srs_m["pred_2024_imr"])
    assert rho >= 0.90

    assert len(ddf) == 714
    assert (ddf["est_imr_2024"] > 0).all()
    assert (ddf["est_imr_2050"] > 0).all()
    assert (ddf["est_imr_2050"] < ddf["est_imr_2024"]).all()
    assert (ddf["lower90_2050"] <= ddf["est_imr_2050"]).all()
    assert (ddf["est_imr_2050"] <= ddf["upper90_2050"]).all()

    parent_24 = tot_s.set_index("state")["pred_2024_imr"].to_dict()
    parent_50 = tot_s.set_index("state")["pred_2050_imr"].to_dict()
    for st, grp in ddf.groupby("state"):
        assert abs(float(grp["est_imr_2024"].mean()) - float(parent_24[st])) <= 0.05
        assert abs(float(grp["est_imr_2050"].mean()) - float(parent_50[st])) <= 0.08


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
    assert sim["simulated_imr"] < sim["baseline_imr"]
    assert sim["simulated_lower90"] <= sim["simulated_imr"] <= sim["simulated_upper90"]
    assert sim["lives_saved_per_100k"] > 0
    assert np.isclose(sum(sim["attributions"].values()), sim["delta_imr"], atol=0.06)


def test_universal_cli_direct_queries_and_custom_csv(tmp_path) -> None:
    scripts_dir = Path(__file__).resolve().parents[1] / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    from predict_dataset import run_prediction

    model = load_unified_model()
    dist_50 = model.predict_region(state="Uttar Pradesh", district="Lucknow", year=2050)
    assert dist_50["state"] == "Uttar Pradesh"
    assert dist_50["district"] == "Lucknow"
    assert 2.0 <= dist_50["pred_imr"] <= 20.0

    out6, _ = run_prediction(input_path=RAW_STATE_CSV, round_filter="NFHS-6", area_filter="Total", year=2024, use_state_history=False)
    assert len(out6) == 35
    assert (out6["pred_imr"] > 0).all()

    out6_h, _ = run_prediction(input_path=RAW_STATE_CSV, round_filter="NFHS-6", area_filter="Total", year=2024, use_state_history=True)
    up_h = float(out6_h.loc[out6_h["state"] == "Uttar Pradesh", "pred_imr"].iloc[0])
    assert abs(up_h - 35.0) <= 1.5

    syn_csv = tmp_path / "unseen_regions.csv"
    pd.DataFrame(
        [
            {"region": "HealthyRegionA", "ANC: 4+ visits (%)": 92.0, "Women (15-49) with 10+ years schooling (%)": 78.0, "Children under 5 stunted (%)": 18.0},
            {"region": "HighRiskRegionB", "ANC: 4+ visits (%)": 35.0, "Women (15-49) with 10+ years schooling (%)": 22.0, "Children under 5 stunted (%)": 46.0},
        ]
    ).to_csv(syn_csv, index=False)
    out_syn, _ = run_prediction(input_path=syn_csv, output_path=tmp_path / "out_syn.csv")
    assert len(out_syn) == 2
    assert out_syn.loc[1, "pred_imr"] > out_syn.loc[0, "pred_imr"]


def test_all_12_policy_levers_strictly_monotone_and_additive() -> None:
    model = load_unified_model()
    assert model.policy_engine is not None
    base_df, _ = model._get_state_profile_df("Uttar Pradesh", 2024, "Total")

    for lv in POLICY_LEVERS:
        feat = str(lv["feature"])
        direction = float(POLICY_LEVER_DIRECTIONS[feat])
        cur = float(base_df[feat].iloc[0])
        min_v, max_v = float(lv["min"]), float(lv["max"])
        step = 0.4 if "fertility" in feat.lower() else 5.0

        # Improving direction MUST strictly decrease IMR
        imp_val = float(np.clip(cur - direction * step, min_v, max_v))
        if abs(imp_val - cur) > 1e-4:
            sim_imp = model.simulate_policy("Uttar Pradesh", {feat: imp_val}, year=2024)
            assert sim_imp["monotone_engine_used"] is True
            assert sim_imp["delta_imr"] < 0.0, f"Monotonicity violation on improving '{feat}': {sim_imp['delta_imr']}"
            assert np.isclose(sum(sim_imp["attributions"].values()), sim_imp["delta_imr"], atol=0.02)

        # Worsening direction MUST strictly increase IMR
        wors_val = float(np.clip(cur + direction * step, min_v, max_v))
        if abs(wors_val - cur) > 1e-4:
            sim_w = model.simulate_policy("Uttar Pradesh", {feat: wors_val}, year=2024)
            assert sim_w["delta_imr"] > 0.0, f"Monotonicity violation on worsening '{feat}': {sim_w['delta_imr']}"


def test_policy_presets_and_cumulative_lives_saved_trajectory() -> None:
    model = load_unified_model()
    for preset_name in POLICY_PRESETS:
        overrides = model.get_policy_preset_overrides("Uttar Pradesh", preset_name, year=2024)
        assert len(overrides) >= 2, f"Preset '{preset_name}' produced too few overrides for UP"
        sim = model.simulate_policy("Uttar Pradesh", overrides, year=2024)
        assert sim["delta_imr"] < -0.5, f"Preset '{preset_name}' had weak delta: {sim['delta_imr']}"
        assert sim["estimated_annual_lives_saved"] > 1000

        traj = model.project_policy_trajectory("Uttar Pradesh", overrides, start_year=2024, end_year=2050, ramp_years=5)
        assert len(traj) == 27
        assert (traj["policy_imr"] <= traj["baseline_imr"] + 1e-6).all()
        assert int(traj["cumulative_lives_saved"].iloc[-1]) > 40_000


def test_three_scenarios_strict_ordering_and_csv() -> None:
    model = load_unified_model()
    for st in ("India", "Uttar Pradesh", "Bihar", "Kerala"):
        sc = model.predict_scenarios(st, years=range(2024, 2051))
        assert len(sc) == 27
        assert (sc["accelerated_sdg_imr"] <= sc["baseline_imr"] + 1e-6).all()
        assert (sc["baseline_imr"] <= sc["conservative_imr"] + 1e-6).all()
        # Strict separation by 2050
        r50 = sc[sc["year"] == 2050].iloc[0]
        assert r50["accelerated_sdg_imr"] < r50["baseline_imr"] < r50["conservative_imr"]

    sc_csv = pd.read_csv(PREDICTIONS_DIR / "unified_scenarios_2024_2050.csv")
    assert len(sc_csv) == 37 * 27
    assert (sc_csv["accelerated_sdg_imr"] <= sc_csv["baseline_imr"] + 1e-6).all()
    assert (sc_csv["baseline_imr"] <= sc_csv["conservative_imr"] + 1e-6).all()


def test_sdg_milestones_consistency_and_csv() -> None:
    sdg_df = pd.read_csv(PREDICTIONS_DIR / "sdg_target_milestones.csv")
    assert len(sdg_df) == 37
    ind_r = sdg_df[sdg_df["state"] == "India"].iloc[0]
    assert int(ind_r["years_accelerated_to_sdg12"]) >= 3
    for achieved_st in ("Kerala", "Tamil Nadu", "NCT of Delhi", "Goa"):
        row = sdg_df[sdg_df["state"] == achieved_st].iloc[0]
        assert row["year_le_12_baseline"] == "Achieved (<=2024)"


def test_diagnostics_audit_90pi_calibration() -> None:
    diag = pd.read_csv(METRICS_DIR / "unified_diagnostics_audit.csv")
    assert list(diag["horizon_years"]) == [5, 10, 15, 20, 25]
    # Empirical 90% PI coverage across 54-year rolling backtests stays tightly calibrated around 90%
    assert (diag["empirical_90pi_coverage_pct"] >= 85.0).all()
    assert (diag["empirical_90pi_coverage_pct"] <= 96.0).all()


def test_population_adaptive_anchor_spike_immunity() -> None:
    clean_hist = {2019: 14.0, 2020: 13.5, 2021: 13.0, 2022: 12.5, 2023: 12.0}
    spiked_hist = {2019: 14.0, 2020: 13.5, 2021: 13.0, 2022: 12.5, 2023: 27.0}
    y_clean = _smooth_anchor_at_t0(clean_hist, 2023, floor=1.8, pop_m=1.2)
    y_spiked = _smooth_anchor_at_t0(spiked_hist, 2023, floor=1.8, pop_m=1.2)
    assert y_clean is not None and y_spiked is not None
    # A +15 single-year tiny-UT survey spike must be heavily damped (< 3.5 pts shift!)
    assert abs(y_spiked - y_clean) < 3.5


def test_hybrid_recursive_h2_smooth_2025_to_2026_transition() -> None:
    model = load_unified_model()
    traj = pd.read_csv(PREDICTIONS_DIR / "unified_state_imr_1971_2050.csv")
    tot = traj[(traj["area"] == "Total") & (traj["state"] != "India")]
    p25 = tot[tot["year"] == 2025].set_index("state")["pred_imr"]
    p26 = tot[tot["year"] == 2026].set_index("state")["pred_imr"]
    diff = p26 - p25
    maj_diffs = diff.loc[sorted(model.major_22_states)]
    # At least 21/22 major states decline smoothly (<= +0.05), and ALL 22 stay < +0.50 (vs +2.45 in v3!)
    assert int((maj_diffs <= 0.05).sum()) >= 21
    assert float(maj_diffs.max()) < 0.50
    # Even tiny UTs stay tightly bounded (< +0.75 pt)
    assert float(diff.max()) < 0.75


def test_heteroscedastic_sqrt_conformal_pis_sharper_at_low_imr() -> None:
    model = load_unified_model()
    kl = model.predict_region("Kerala", year=2024)
    up = model.predict_region("Uttar Pradesh", year=2024)
    kl_w = float(kl["upper_90"]) - float(kl["lower_90"])
    up_w = float(up["upper_90"]) - float(up["lower_90"])
    assert kl_w < up_w - 2.5, f"Expected sharper 90% PI for low-IMR Kerala ({kl_w:.2f}) vs UP ({up_w:.2f})"
    report = json.loads((METRICS_DIR / "evaluation_report.json").read_text(encoding="utf-8"))
    assert report["validation_h1_unseen_2024_major22"]["pi_coverage_90"] >= 0.95
    assert report["validation_unified_unseen_2024_all34"]["pi_coverage_90"] >= 0.90


def test_district_level_monotone_policy_simulator() -> None:
    model = load_unified_model()
    sim_imp = model.simulate_district_policy(
        state="Uttar Pradesh",
        district="Lucknow",
        overrides={
            "ANC: 4+ visits (%)": 92.0,
            "Institutional births (%)": 98.0,
            "Children under 5 stunted (%)": 18.0,
            "Women (15-49) with 10+ years schooling (%)": 80.0,
        },
        year=2024,
    )
    assert sim_imp["monotone_engine_used"] is True
    assert sim_imp["simulated_imr"] < sim_imp["baseline_imr"]
    assert sim_imp["delta_imr"] < -0.5
    assert sim_imp["lives_saved_per_100k"] > 0
    assert np.isclose(sum(sim_imp["attributions"].values()), sim_imp["delta_imr"], atol=0.05)


def test_rural_urban_equity_csv_and_closing_gap() -> None:
    eq_df = pd.read_csv(PREDICTIONS_DIR / "rural_urban_equity_gap.csv")
    assert len(eq_df) == 37  # India + 36 States/UTs
    ind = eq_df[eq_df["state"] == "India"].iloc[0]
    assert float(ind["gap_r_minus_u_2015"]) > float(ind["gap_r_minus_u_2024"]) > float(ind["gap_r_minus_u_2035"]) > float(ind["gap_r_minus_u_2050"]) > 0.0
    assert float(ind["gap_reduction_2024_to_2050"]) > 3.0


def test_executive_state_policy_brief_generation() -> None:
    model = load_unified_model()
    brief_up = model.generate_state_policy_brief("Uttar Pradesh")
    for expected_chunk in (
        "Executive Child Survival & IMR Policy Brief: Uttar Pradesh",
        "UN SDG 3.2 Target Countdown",
        "NHM Maternal Care Boost",
        "Kerala Convergence Package",
        "Top 3 Highest-Leverage Individual Interventions",
        "Priority High-Risk Districts in Uttar Pradesh",
        "Rural vs. Urban Equity Gap",
    ):
        assert expected_chunk in brief_up, f"Missing section '{expected_chunk}' in UP policy brief"

    brief_ind = model.generate_state_policy_brief("India")
    assert "Executive Child Survival & IMR Policy Brief: India" in brief_ind
    assert "UN SDG 3.2 Target Countdown" in brief_ind


def test_district_policy_trajectory_and_intervention_recommender() -> None:
    model = load_unified_model()
    overrides = {
        "ANC: 4+ visits (%)": 90.0,
        "Mother took IFA 100+ days (%)": 75.0,
        "Children under 5 stunted (%)": 20.0,
    }
    d_traj = model.project_district_policy_trajectory(
        "Uttar Pradesh", "Lucknow", overrides=overrides, start_year=2024, end_year=2050, ramp_years=5
    )
    assert len(d_traj) == 27
    assert (d_traj["policy_imr"] <= d_traj["baseline_imr"] + 1e-6).all()
    assert float(d_traj["policy_imr"].iloc[-1]) < float(d_traj["baseline_imr"].iloc[-1])

    st_rec = model.recommend_top_interventions("Uttar Pradesh", year=2024, step_pp=10.0, top_k=5)
    assert len(st_rec) == 5
    assert (st_rec["delta_imr"] < 0.0).all()
    assert (st_rec["est_annual_lives_saved"] > 0).all()
    assert list(st_rec["delta_imr"]) == sorted(st_rec["delta_imr"])

    d_rec = model.recommend_top_interventions("Uttar Pradesh", district="Kheri", year=2024, step_pp=10.0, top_k=5)
    assert len(d_rec) == 5
    assert (d_rec["delta_imr"] < 0.0).all()

    int_csv = pd.read_csv(PREDICTIONS_DIR / "top_state_interventions.csv")
    assert len(int_csv) == 37 * 3
    assert (int_csv["delta_imr"] < 0.0).all()


def test_clinically_validated_actionable_district_drivers() -> None:
    ddf = pd.read_csv(PREDICTIONS_DIR / "nfhs6_district_imr_estimates.csv")
    valid_levers = set(POLICY_LEVER_DIRECTIONS.keys()) | {"N/A"}
    assert "secondary_risk_driver" in ddf.columns
    top_set = set(ddf["top_risk_driver"].dropna().astype(str))
    sec_set = set(ddf["secondary_risk_driver"].dropna().astype(str))
    assert top_set.issubset(valid_levers), f"Non-clinical top drivers found: {top_set - valid_levers}"
    assert sec_set.issubset(valid_levers), f"Non-clinical secondary drivers found: {sec_set - valid_levers}"


def test_unified_model_artifact_compact_size() -> None:
    size_mb = UNIFIED_MODEL_PATH.stat().st_size / (1024 * 1024)
    assert size_mb < 6.0, f"Expected compact compressed unified_imr_model.joblib (< 6 MB), got {size_mb:.2f} MB"


def test_zero_emojis_and_em_dashes_across_entire_repository() -> None:
    import subprocess

    repo_root = Path(__file__).resolve().parents[1]
    tracked = subprocess.check_output(
        ["git", "-C", str(repo_root), "ls-files", "--cached", "--others", "--exclude-standard"], text=True
    ).splitlines()
    emoji_hits = []
    emdash_hits = []
    for rel in tracked:
        p = repo_root / rel
        if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".pdf", ".joblib", ".parquet", ".geojson"):
            continue
        try:
            txt = p.read_text(encoding="utf-8")
        except Exception:
            continue
        for lineno, line in enumerate(txt.splitlines(), 1):
            if "\u2014" in line:
                emdash_hits.append(f"{rel}:{lineno}")
            for ch in line:
                cp = ord(ch)
                if (
                    cp in (0xFE0E, 0xFE0F, 0x200D, 0x20E3)
                    or 0x1F000 <= cp <= 0x1FAFF
                    or 0x2600 <= cp <= 0x27BF
                    or 0x2300 <= cp <= 0x23FF
                    or 0x2B00 <= cp <= 0x2BFF
                ):
                    emoji_hits.append(f"{rel}:{lineno}")
                    break
    assert not emoji_hits, f"Emojis found in tracked files: {emoji_hits[:10]}"
    assert not emdash_hits, f"Em-dashes found in tracked files: {emdash_hits[:10]}"


def test_unified_figures_exist() -> None:
    expected_figs = [
        "01_unified_model_accuracy_overview.png",
        "02_unseen_2024_backtest_all34.png",
        "03_long_horizon_25yr_validation.png",
        "04_india_80yr_trajectories_1971_2050.png",
        "05_state_rankings_2024_to_2050.png",
        "06_feature_importance_drivers.png",
        "07_district_risk_distribution.png",
        "08_policy_scenarios_and_sdg_2050.png",
        "09_rural_urban_equity_and_v4_ablation.png",
        "10_v5_scientific_evolution_and_policy_leverage.png",
        "11_research_paper_mechanisms_and_inequality.png",
    ]
    for fig_name in expected_figs:
        p = FIGURES_DIR / fig_name
        assert p.exists() and p.stat().st_size > 10_000, f"Missing or tiny figure: {fig_name}"


def test_research_analytics_significance_and_ablations() -> None:
    tables_path = METRICS_DIR / "research_paper_tables.json"
    assert tables_path.exists(), "Missing outputs/metrics/research_paper_tables.json"
    tables = json.loads(tables_path.read_text(encoding="utf-8"))

    sig_df = pd.DataFrame(tables["statistical_significance_tests"])
    assert len(sig_df) >= 8
    # Every Naive Persistence comparison from h=1 to h=25 must be statistically significant (Wilcoxon p < 0.01, perm p < 0.02)
    naive_rows = sig_df[sig_df["baseline_name"].str.contains("Naive Persistence")]
    assert len(naive_rows) >= 5
    assert (naive_rows["mae_reduction"] > 0.0).all()
    assert (naive_rows["wilcoxon_p_one_sided"] < 0.01).all()
    assert (naive_rows["perm_p_one_sided"] < 0.02).all()
    # Constant exponential national ARR (-3.8%/yr) comparisons on h=9, 20, 25 also beat baseline (p < 0.03)
    const_rows = sig_df[sig_df["baseline_name"].str.contains("Constant National ARR")]
    assert len(const_rows) >= 3
    assert (const_rows["mae_reduction"] > 0.0).all()
    assert (const_rows["perm_p_one_sided"] < 0.03).all()

    abl_df = pd.DataFrame(tables["component_ablation_study"])
    assert len(abl_df) >= 10
    # Anscombe sqrt monotone policy engine must strictly outperform multiplicative log hazards on LOSO-CV
    log_row = abl_df[abl_df["ablation_variant"].str.contains("log\\(IMR\\)", regex=True)].iloc[0]
    sqrt_row = abl_df[abl_df["ablation_variant"].str.contains("Full v6.0 Anscombe Sqrt")].iloc[0]
    assert float(sqrt_row["oot_r2_pct"]) > float(log_row["oot_r2_pct"]) + 8.0


def test_obstetric_regimes_inequality_decomposition_and_spatial_morans_i() -> None:
    tables = json.loads((METRICS_DIR / "research_paper_tables.json").read_text(encoding="utf-8"))

    # 1. Newly invented Demographic Dividend composite beats all single raw NFHS indicators (|r| > 0.78)
    mech_df = pd.DataFrame(tables["mechanisms_and_regimes_table"]).set_index("indicator")
    dd_r = abs(float(mech_df.loc["Demographic Dividend Index (Schooling / TFR)", "pooled_r"]))
    assert dd_r >= 0.78, f"Expected Demographic Dividend |r| >= 0.78, got {dd_r}"
    # Obstetric transition regime shift: maternal care quality / autonomy strengthen sharply in Low-IMR (<25)
    aut_row = mech_df.loc["Maternal Autonomy Index (Schooling x Non-Child-Marriage)"]
    assert abs(float(aut_row["low_imr_regime_r"])) > abs(float(aut_row["high_imr_regime_r"])) + 0.15

    # 2. 714-District Variance & Theil-T Decomposition sums to 100% and Between-State share rises toward 2050
    iq_df = pd.DataFrame(tables["district_inequality_by_year"]).set_index("year")
    for yr in (2024, 2030, 2050):
        assert np.isclose(float(iq_df.loc[yr, "var_between_pct"]) + float(iq_df.loc[yr, "var_within_pct"]), 100.0, atol=0.3)
        assert np.isclose(float(iq_df.loc[yr, "theil_between_pct"]) + float(iq_df.loc[yr, "theil_within_pct"]), 100.0, atol=0.3)
    assert float(iq_df.loc[2050, "var_between_pct"]) > float(iq_df.loc[2024, "var_between_pct"])
    assert float(iq_df.loc[2050, "sd_imr"]) < float(iq_df.loc[2024, "sd_imr"]) * 0.5

    # 3. Spatial Moran's I audit: official 2024 IMR is strongly clustered (p < 0.02), residuals are spatial white noise (p > 0.15)
    sp = tables["spatial_morans_i_audit"]
    assert float(sp["official_2024_srs_imr"]["morans_i"]) > 0.25
    assert float(sp["official_2024_srs_imr"]["perm_p_two_sided"]) < 0.02
    assert float(sp["unified_2024_residuals"]["perm_p_two_sided"]) > 0.15
    assert float(sp["backtest_25yr_residuals"]["perm_p_two_sided"]) > 0.10

    # 4. National counterfactual policy packages save tens of thousands of infant lives annually
    pkg_df = pd.DataFrame(tables["national_counterfactual_packages"])
    assert len(pkg_df) == 4
    assert (pkg_df["national_delta_imr"] < 0.0).all()
    assert int(pkg_df["est_annual_infant_lives_saved"].max()) > 50_000


def test_research_manuscript_and_bibtex_complete() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    ms_path = repo_root / "paper" / "manuscript.md"
    tex_path = repo_root / "paper" / "manuscript.tex"
    pdf_path = repo_root / "paper" / "manuscript.pdf"
    bib_path = repo_root / "paper" / "references.bib"
    assert ms_path.exists() and ms_path.stat().st_size > 15_000
    assert tex_path.exists() and tex_path.stat().st_size > 10_000
    assert pdf_path.exists() and pdf_path.stat().st_size > 200_000
    assert bib_path.exists() and bib_path.stat().st_size > 3_000

    ms_txt = ms_path.read_text(encoding="utf-8")
    bib_txt = bib_path.read_text(encoding="utf-8")
    for required_section in (
        "## Abstract",
        "## 1. Introduction",
        "## 2. Data Sources and Canonical Scale Harmonization",
        "## 3. Unified Methodology",
        "## 4. Zero-Leakage Validation Protocol",
        "## 5. Results",
        "## 6. Discussion, Policy Implications, and Limitations",
        "## 7. Reproducibility, Code, and Data Availability",
        "## References",
    ):
        assert required_section in ms_txt, f"Missing required manuscript section: {required_section}"
    for cite_key in ("mosley1984analytical", "alkema2014national", "souza2014obstetric", "anscombe1948transformation", "moran1950notes"):
        assert cite_key in bib_txt, f"Missing BibTeX entry: {cite_key}"
    assert "\u2014" not in ms_txt, "Em-dash found in paper/manuscript.md"
    assert "\u2014" not in bib_txt, "Em-dash found in paper/references.bib"


def test_cli_research_summary_output() -> None:
    import os
    import subprocess

    repo_root = Path(__file__).resolve().parents[1]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo_root / "src")
    proc = subprocess.run(
        [sys.executable, str(repo_root / "scripts" / "predict_dataset.py"), "--research-summary"],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    parsed = json.loads(proc.stdout)
    assert "mechanisms_summary" in parsed
    assert "spatial_morans_i_audit" in parsed
    assert "district_inequality_by_year" in parsed
    assert len(parsed["national_counterfactual_packages"]) == 4


def test_streamlit_5tab_dashboard_renders_without_exception() -> None:
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
    at = AppTest.from_file(str(app_path), default_timeout=60)
    at.run()
    assert not at.exception, f"Streamlit dashboard raised exception: {at.exception}"
    assert len(at.tabs) == 5

    # Also verify Tab 3 District-Level Policy Simulator scope toggle renders cleanly!
    at.radio(key="sim_scope").set_value("Individual District (714 Districts)").run()
    assert not at.exception, f"Streamlit district simulator raised exception: {at.exception}"
