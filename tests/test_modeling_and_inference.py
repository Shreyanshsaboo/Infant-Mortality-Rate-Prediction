"""Comprehensive v7.0 model, coherent NMR/IMR/U5MR, OOS conformal, AHS, policy CI, parity & hygiene tests."""

from __future__ import annotations

import json
import subprocess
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
    MODEL_VERSION,
    MODELS_DIR,
    POLICY_LEVER_DIRECTIONS,
    POLICY_LEVERS,
    PREDICTIONS_DIR,
    PROJECT_ROOT,
    RAW_STATE_CSV,
    TARGET_IMR,
    TARGET_NMR,
    TARGET_U5MR,
    UNIFIED_BUNDLE_DIR,
)
from imr_predictor.models.demographic import smooth_anchor_at_t0, smooth_srs_state_space
from imr_predictor.models.unified import load_unified_model


def test_decoupled_v7_bundle_and_zero_target_leakage() -> None:
    assert (UNIFIED_BUNDLE_DIR / "manifest.json").exists(), "Missing decoupled unified_v7 manifest.json"
    assert not (MODELS_DIR / "unified_imr_model.joblib").exists(), "Stale monolithic joblib should be removed"
    assert (UNIFIED_BUNDLE_DIR / "tables" / "state_profiles.parquet").exists()
    assert (UNIFIED_BUNDLE_DIR / "estimators" / "structural_state_core.joblib").exists()

    model = load_unified_model()
    assert model.version == MODEL_VERSION
    for feat_list in (model.state_feature_names, model.district_feature_names, model.dynamic_feature_names):
        assert TARGET_IMR not in feat_list
        assert TARGET_NMR not in feat_list
        assert TARGET_U5MR not in feat_list
        assert not any("mortality" in f.lower() for f in feat_list)


def test_coherent_multi_outcome_nmr_imr_u5mr_across_all_36_states_and_80_years() -> None:
    model = load_unified_model()
    with pytest.raises(ValueError):
        model.predict_region("India", year=1960)
    with pytest.raises(ValueError):
        model.predict_region("Kerala", year=2051)

    for st in ["India"] + list(ALL_INDIA_STATES_36):
        for yr in (1971, 2000, 2015, 2024, 2037, 2050):
            r = model.predict_region(st, year=yr, area="Total")
            assert np.isfinite(r["pred_imr"]) and 1.0 <= r["pred_imr"] <= 230.0
            assert r["lower_90"] <= r["pred_imr"] <= r["upper_90"]
            # Mathematical coherence: 0 < NMR < IMR < U5MR everywhere!
            assert 0.0 < r["pred_nmr"] < r["pred_imr"] < r["pred_u5mr"]
            assert np.isclose(r["pred_nmr"] + r["pred_pnmr"], r["pred_imr"], atol=0.05)


def test_smooth_state_space_trajectories_zero_kerala_or_manipur_kinks() -> None:
    model = load_unified_model()

    # Kerala MUST decline smoothly from 2024 -> 2025 -> 2026 -> 2027 -> 2030 -> 2050 (ZERO upward kink!)
    kl = {yr: model.predict_region("Kerala", year=yr)["pred_imr"] for yr in (2015, 2024, 2025, 2026, 2027, 2030, 2050)}
    assert kl[2015] > kl[2024] >= kl[2025] >= kl[2026] >= kl[2027] > kl[2030] > kl[2050] >= 2.0

    # Manipur declines smoothly via state-space filter without hardcoded state branching
    mn = {yr: model.predict_region("Manipur", year=yr)["pred_imr"] for yr in (2024, 2025, 2026, 2030, 2050)}
    assert mn[2024] >= mn[2025] >= mn[2026] >= mn[2030] >= mn[2050] >= 1.8

    # Uttar Pradesh & All-India smooth monotonic decline
    up = {yr: model.predict_region("Uttar Pradesh", year=yr)["pred_imr"] for yr in (2015, 2024, 2025, 2026, 2035, 2050)}
    assert abs(up[2024] - 35.0) <= 1.8
    assert up[2015] > up[2024] > up[2025] > up[2026] > up[2035] > up[2050] >= 5.0

    ind = {yr: model.predict_region("India", year=yr)["pred_imr"] for yr in (1971, 2015, 2024, 2025, 2026, 2035, 2050)}
    assert abs(ind[2024] - 24.0) <= 1.5
    assert ind[1971] > ind[2015] > ind[2024] > ind[2025] > ind[2026] > ind[2035] > ind[2050] >= 5.0


def test_honest_v7_strict_causal_validation_oos_conformal_and_ahs() -> None:
    report = json.loads((METRICS_DIR / "evaluation_report.json").read_text(encoding="utf-8"))
    assert report["unified_model_overview"]["model_version"] == MODEL_VERSION

    # 1. Strict causal near-term (NFHS-5 only, zero CV override)
    w1 = report["validation_h1_unseen_2024_major22"]["winner_metrics"]
    assert w1["unwt_r2_pct"] >= 97.5
    assert w1["popwt_r2_pct"] >= 98.5
    assert w1["unwt_wape_acc_pct"] >= 95.0
    assert w1["unwt_mae"] < report["validation_h1_unseen_2024_major22"]["baselines"]["Naive_Persistence"]["unwt_mae"]

    a34 = report["validation_unified_unseen_2024_all34"]["metrics"]
    assert a34["unwt_r2_pct"] >= 88.5
    assert a34["popwt_r2_pct"] >= 98.0

    w2 = report["validation_h2_unseen_2024"]["winner_metrics"]
    assert w2["unwt_r2_pct"] >= 93.0
    assert w2["unwt_mae"] < report["validation_h2_unseen_2024"]["baseline_naive_2yr"]["unwt_mae"]

    # 2. Long-horizon 54-yr rolling & strictly OOS expanding temporal conformal calibration
    lh = report["validation_long_horizon_to_2050"]
    rst_25 = next(r for r in lh["rolling_54yr_state_panel"] if int(r["horizon_years"]) == 25)
    assert rst_25["unwt_r2_pct"] >= 74.0
    assert rst_25["unwt_wape_pct"] >= 80.5

    ind_25 = lh["headline_25yr_india_54yr_rolling"]
    assert ind_25["r2_pct"] >= 88.0
    assert ind_25["wape_acc_pct"] >= 90.0

    diag = pd.read_csv(METRICS_DIR / "unified_diagnostics_audit.csv")
    assert (diag["n_oos_conformal_pairs"] >= 50).all()
    assert (diag["empirical_90pi_coverage_pct"] >= 84.0).all()
    assert (diag["empirical_90pi_coverage_pct"] <= 96.0).all()
    # Forecast-conditioned high-IMR bias dramatically reduced vs v6.0 (-8.40)
    assert (diag["mean_bias_pred_high_imr"].abs() < 3.0).all()
    assert (diag["mean_bias_all"].abs() < 2.5).all()

    # 3. External AHS 284-district ground-truth validation
    ahs = report["validation_ahs_284_districts"]
    assert ahs["available"] is True
    assert ahs["n_ahs_districts"] == 284
    assert ahs["state_reconciled_transfer_284_districts"]["unwt_wape_acc_pct"] >= 80.0
    assert ahs["state_reconciled_transfer_284_districts"]["spearman_rho_pct"] >= 60.0
    assert ahs["ahs_mean_reconciled_transfer_284_districts"]["unwt_r2_pct"] >= 45.0
    assert ahs["cross_decade_concordance_2012_vs_2024"]["imr_2012_vs_2024_pearson_r"] >= 0.50

    # 4. Coherent NMR/U5MR schedule validation
    coh = report["validation_coherent_nmr_u5mr"]
    assert coh["india_1971_2024_nmr"]["unwt_r2_pct"] >= 93.0
    assert coh["india_1971_2024_u5mr"]["unwt_r2_pct"] >= 97.0
    assert coh["nfhs5_states_nmr"]["unwt_r2_pct"] >= 96.0
    assert coh["nfhs5_states_u5mr"]["unwt_r2_pct"] >= 96.0


def test_714_districts_fay_herriot_pop_weighted_reconciliation_and_sdg32() -> None:
    state_sum = pd.read_csv(PREDICTIONS_DIR / "nfhs6_state_imr_predictions.csv")
    ddf = pd.read_csv(PREDICTIONS_DIR / "nfhs6_district_imr_estimates.csv")
    sdg_df = pd.read_csv(PREDICTIONS_DIR / "sdg_target_milestones.csv")

    assert len(ddf) == 714
    assert (ddf["est_nmr_2024"] < ddf["est_imr_2024"]).all()
    assert (ddf["est_imr_2024"] < ddf["est_u5mr_2024"]).all()
    assert ((ddf["fay_herriot_shrinkage_weight"] > 0.0) & (ddf["fay_herriot_shrinkage_weight"] <= 1.0)).all()

    tot_s = state_sum[(state_sum["area"] == "Total") & (state_sum["state"] != "India")]
    parent_24 = tot_s.set_index("state")["pred_2024_imr"].to_dict()
    for st, grp in ddf.groupby("state"):
        popwt_mean = float(np.average(grp["est_imr_2024"], weights=grp["est_pop_2024"]))
        assert abs(popwt_mean - float(parent_24[st])) <= 0.05, f"Pop-wt reconcile gap exceeded for {st}"

    # True UN SDG Target 3.2 columns present and valid
    for col in ("year_nmr_le_12_baseline", "year_nmr_le_12_accelerated", "year_u5mr_le_25_baseline", "year_u5mr_le_25_accelerated"):
        assert col in sdg_df.columns
    kl_sdg = sdg_df[sdg_df["state"] == "Kerala"].iloc[0]
    assert kl_sdg["year_nmr_le_12_baseline"] == "Achieved (<=2024)"
    assert kl_sdg["year_u5mr_le_25_baseline"] == "Achieved (<=2024)"


def test_policy_monotonicity_bootstrap_cis_tfr_accounting_and_budget_optimizer() -> None:
    model = load_unified_model()
    assert model.policy_engine is not None
    base_df, _ = model._get_state_profile_df("Uttar Pradesh", 2024, "Total")

    for lv in POLICY_LEVERS:
        feat = str(lv["feature"])
        direction = float(POLICY_LEVER_DIRECTIONS[feat])
        cur = float(base_df[feat].iloc[0])
        step = 0.4 if "fertility" in feat.lower() else 5.0
        imp_val = float(np.clip(cur - direction * step, float(lv["min"]), float(lv["max"])))
        if abs(imp_val - cur) > 1e-4:
            sim_imp = model.simulate_policy("Uttar Pradesh", {feat: imp_val}, year=2024, compute_shapley=False)
            assert sim_imp["monotone_engine_used"] is True
            assert sim_imp["delta_imr"] < 0.0
            assert sim_imp["delta_imr_lower90"] <= sim_imp["delta_imr"] <= sim_imp["delta_imr_upper90"]
            assert sim_imp["simulated_nmr"] < sim_imp["baseline_nmr"]
            assert sim_imp["simulated_u5mr"] < sim_imp["baseline_u5mr"]
            assert np.isclose(sum(sim_imp["attributions"].values()), sim_imp["delta_imr"], atol=0.03)

    # TFR birth-denominator accounting check
    ov_ed = model.get_policy_preset_overrides("Uttar Pradesh", "Girls' Education & Delayed Marriage", year=2024)
    sim_ed = model.simulate_policy("Uttar Pradesh", ov_ed, year=2024, compute_shapley=False)
    assert sim_ed["birth_volume_change_thousands"] < 0.0
    assert sim_ed["deaths_averted_total_incl_tfr_births"] > sim_ed["deaths_averted_rate_effect"]

    # District preset helper centralized on model
    d_ov = model.get_district_policy_preset_overrides("Uttar Pradesh", "Lucknow", "NHM Maternal Care Boost", year=2024)
    d_sim = model.simulate_district_policy("Uttar Pradesh", "Lucknow", d_ov, year=2024)
    assert d_sim["delta_imr_lower90"] <= d_sim["delta_imr"] <= d_sim["delta_imr_upper90"]

    # Budget Allocation Optimizer
    plan = model.optimize_budget_allocation("Uttar Pradesh", budget_inr_crore=250.0, year=2024)
    assert 0.0 < plan["spent_inr_crore"] <= 250.0
    assert plan["optimized_imr"] < plan["baseline_imr"]
    assert plan["est_annual_lives_saved"] > 0
    assert len(plan["allocations"]) >= 1


def test_policy_brief_markdown_and_pdf_plus_csv_ood_warnings(tmp_path: Path) -> None:
    model = load_unified_model()
    md = model.generate_state_policy_brief("Uttar Pradesh")
    assert "UN SDG Target 3.2 Countdown (NMR <= 12 & U5MR <= 25)" in md
    assert "90% CI" in md

    pdf_bytes = model.generate_state_policy_brief_pdf("Uttar Pradesh")
    assert pdf_bytes.startswith(b"%PDF")
    assert len(pdf_bytes) > 15_000

    # Sparse/OOD CSV triggers quality diagnostics
    sparse_df = pd.DataFrame(
        [
            {"region": "SparseRegion", "ANC: 4+ visits (%)": 50.0},
            {"region": "OODRegion", "ANC: 4+ visits (%)": 999.0, "Children under 5 stunted (%)": 999.0, "Institutional births (%)": -50.0},
        ]
    )
    scored = model.predict_dataframe(sparse_df)
    assert "missing_feature_pct" in scored.columns
    assert "ood_feature_count" in scored.columns
    assert "quality_warning" in scored.columns
    assert scored.loc[0, "missing_feature_pct"] > 30.0
    assert "High Imputation" in scored.loc[0, "quality_warning"]
    assert scored.loc[1, "ood_feature_count"] >= 3


def test_pseudoreplication_free_research_analytics_and_dynamic_ablations() -> None:
    rep = json.loads((METRICS_DIR / "evaluation_report.json").read_text(encoding="utf-8"))
    tables = json.loads((METRICS_DIR / "research_paper_tables.json").read_text(encoding="utf-8"))

    # Unique state-wave design (66 obs, NOT 220 duplicated annual rows!)
    ms = tables["mechanisms_and_regimes_summary"]
    assert ms["n_unique_state_wave_obs"] == 66
    assert ms["n_clusters_states"] == 22
    assert ms["wild_cluster_bootstrap_draws"] >= 2000

    mech_df = pd.DataFrame(tables["mechanisms_and_regimes_table"]).set_index("indicator")
    assert "wild_cluster_boot_p" in mech_df.columns
    assert "fd_fdr_q" in mech_df.columns
    assert "regime_shift_fdr_q" in mech_df.columns
    assert abs(float(mech_df.loc["Demographic Dividend Index (Schooling / TFR)", "pooled_wave_r"])) >= 0.78

    # Dynamic ablation study has Naive 2-Year Persistence AND dynamic Uniform Global B3 Peers
    abl_df = pd.DataFrame(tables["component_ablation_study"])
    assert abl_df["ablation_variant"].str.contains("Naive 2-Year Persistence").any()
    assert abl_df["ablation_variant"].str.contains("Uniform Global B3 Peers").any()

    # 2050 empirical convergence sensitivity band present
    sens_df = pd.DataFrame(tables["district_inequality_sensitivity_2050"])
    assert set(sens_df["convergence_scenario"]) == {"slow_no_convergence", "empirical_baseline", "fast_convergence"}

    # Birth-weighted national counterfactual packages match evaluation_report India 2024 baseline identically!
    pkg_df = pd.DataFrame(tables["national_counterfactual_packages"])
    ind_24 = float(rep["india_unified_summary"]["india_pred_2024_imr"])
    assert np.allclose(pkg_df["baseline_india_imr_2024"].to_numpy(), ind_24, atol=0.05)

    # Spatial Moran's I white noise on residuals
    sp = tables["spatial_morans_i_audit"]
    assert float(sp["official_2024_srs_imr"]["perm_p_two_sided"]) < 0.02
    assert float(sp["unified_2024_residuals"]["perm_p_two_sided"]) > 0.15


def test_single_source_of_truth_paper_readme_parity_and_figures() -> None:
    rep = json.loads((METRICS_DIR / "evaluation_report.json").read_text(encoding="utf-8"))
    ms_md = (PROJECT_ROOT / "paper" / "manuscript.md").read_text(encoding="utf-8")
    ms_tex = (PROJECT_ROOT / "paper" / "manuscript.tex").read_text(encoding="utf-8")
    gen_tex = (PROJECT_ROOT / "paper" / "generated_metrics.tex").read_text(encoding="utf-8")
    readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    pdf_path = PROJECT_ROOT / "paper" / "manuscript.pdf"

    assert pdf_path.exists() and pdf_path.stat().st_size > 200_000
    assert "\\input{generated_metrics}" in ms_tex
    assert f"{rep['validation_h1_unseen_2024_major22']['winner_metrics']['unwt_r2_pct']:.2f}" in gen_tex
    assert f"{rep['validation_h1_unseen_2024_major22']['winner_metrics']['unwt_r2_pct']:.2f}%" in ms_md
    assert f"{rep['validation_h1_unseen_2024_major22']['winner_metrics']['unwt_r2_pct']:.2f}%" in readme
    assert f"{rep['india_unified_summary']['india_pred_2024_nmr']:.2f}" in ms_md
    assert f"v{MODEL_VERSION}" in readme
    assert "NMR <= 12" in readme and "U5MR <= 25" in readme

    expected_figs = [
        "01_unified_model_accuracy_overview.png",
        "02_unseen_2024_backtest_all34.png",
        "03_long_horizon_25yr_validation.png",
        "04_india_80yr_trajectories_1971_2050.png",
        "05_state_rankings_2024_to_2050.png",
        "06_feature_importance_drivers.png",
        "07_district_risk_distribution.png",
        "08_policy_scenarios_and_sdg_2050.png",
        "09_rural_urban_equity_and_bias_audit.png",
        "10_ahs_validation_and_policy_leverage.png",
        "11_research_paper_mechanisms_and_inequality.png",
    ]
    for fn in expected_figs:
        p = FIGURES_DIR / fn
        assert p.exists() and p.stat().st_size > 10_000, f"Missing figure: {fn}"


def test_spike_immunity_state_space_and_fallback() -> None:
    clean_hist = {2019: 14.0, 2020: 13.5, 2021: 13.0, 2022: 12.5, 2023: 12.0}
    spiked_hist = {2019: 14.0, 2020: 13.5, 2021: 13.0, 2022: 12.5, 2023: 27.0}
    y_clean = smooth_anchor_at_t0(clean_hist, 2023, floor=1.8, pop_m=1.2)
    y_spiked = smooth_anchor_at_t0(spiked_hist, 2023, floor=1.8, pop_m=1.2)
    assert y_clean is not None and y_spiked is not None
    assert abs(y_spiked - y_clean) < 3.5

    sm_clean = smooth_srs_state_space(clean_hist, state="Mizoram", max_year=2023)
    sm_spiked = smooth_srs_state_space(spiked_hist, state="Mizoram", max_year=2023)
    assert abs(sm_spiked[2023] - sm_clean[2023]) < 4.0


def test_zero_emojis_and_em_dashes_across_entire_repository() -> None:
    tracked = subprocess.check_output(
        ["git", "-C", str(PROJECT_ROOT), "ls-files", "--cached", "--others", "--exclude-standard"], text=True
    ).splitlines()
    emoji_hits = []
    emdash_hits = []
    for rel in tracked:
        p = PROJECT_ROOT / rel
        if not p.exists() or p.suffix.lower() in (".png", ".jpg", ".jpeg", ".pdf", ".joblib", ".parquet", ".geojson"):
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


def test_universal_cli_direct_queries_and_custom_csv(tmp_path: Path) -> None:
    scripts_dir = PROJECT_ROOT / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    from predict_dataset import run_prediction

    out6, _ = run_prediction(input_path=RAW_STATE_CSV, round_filter="NFHS-6", area_filter="Total", year=2024, use_state_history=False)
    assert len(out6) == 35
    assert (out6["pred_imr"] > 0).all()
    assert (out6["pred_nmr"] < out6["pred_imr"]).all()
    assert (out6["pred_imr"] < out6["pred_u5mr"]).all()

    out6_h, _ = run_prediction(input_path=RAW_STATE_CSV, round_filter="NFHS-6", area_filter="Total", year=2024, use_state_history=True)
    up_h = float(out6_h.loc[out6_h["state"] == "Uttar Pradesh", "pred_imr"].iloc[0])
    assert abs(up_h - 35.0) <= 1.8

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
    assert float(spearmanr([1, 2], out_syn["pred_imr"]).statistic) >= 0.9999
