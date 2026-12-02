"""Tests for leakage hygiene, predictions, uncertainty intervals, simulator, and artifacts."""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from imr_predictor.config import (
    FIGURES_DIR,
    METRICS_DIR,
    MODELS_DIR,
    PREDICTIONS_DIR,
    ROUND_YEAR_MAP,
    TARGET_IMR,
    TARGET_U5MR,
)
from imr_predictor.data_pipeline import add_engineered_features
from imr_predictor.modeling import compute_local_attributions, predict_with_intervals


def test_no_target_leakage_in_saved_models() -> None:
    for fname in ["state_imr_model.joblib", "state_u5mr_model.joblib", "district_imr_model.joblib"]:
        bundle = joblib.load(MODELS_DIR / fname)
        feats = bundle["feature_names"]
        assert TARGET_IMR not in feats
        assert TARGET_U5MR not in feats
        assert not any("mortality" in f.lower() for f in feats)


def test_state_predictions_validity_and_srs_correlation() -> None:
    df = pd.read_csv(PREDICTIONS_DIR / "nfhs6_state_imr_predictions.csv")
    assert len(df) == 108  # India + 35 states * 3 areas
    assert set(df["area"].unique()) == {"Total", "Rural", "Urban"}

    assert df["nfhs6_pred_imr"].notna().all()
    assert (df["nfhs6_pred_imr"] > 0).all()
    assert (df["nfhs6_imr_lower90"] <= df["nfhs6_pred_imr"]).all()
    assert (df["nfhs6_pred_imr"] <= df["nfhs6_imr_upper90"]).all()

    india_tot = df[(df["state"] == "India") & (df["area"] == "Total")].iloc[0]
    assert 12.0 <= india_tot["nfhs6_pred_imr"] <= 40.0

    srs_sub = df[(df["area"] == "Total") & (df["state"] != "India") & df["srs_reference_imr"].notna()]
    rho, _ = spearmanr(srs_sub["srs_reference_imr"], srs_sub["nfhs6_pred_imr"])
    assert rho > 0.70, f"Unexpectedly low SRS correlation: {rho}"


def test_district_predictions_validity() -> None:
    ddf = pd.read_csv(PREDICTIONS_DIR / "nfhs6_district_imr_estimates.csv")
    assert len(ddf) >= 650
    assert ddf["nfhs6_est_imr"].notna().all()
    assert (ddf["nfhs6_est_imr"] > 0).all()
    assert (ddf["nfhs6_imr_lower90"] <= ddf["nfhs6_est_imr"]).all()
    assert (ddf["nfhs6_est_imr"] <= ddf["nfhs6_imr_upper90"]).all()
    valid_tiers = {"Low (<15)", "Moderate (15-25)", "High (25-35)", "Critical (>=35)"}
    assert set(ddf["risk_tier"].unique()).issubset(valid_tiers)
    assert set(ddf["data_reliability"].unique()).issubset({"High", "Medium", "Low"})


def test_evaluation_report_and_figures_exist() -> None:
    report = json.loads((METRICS_DIR / "evaluation_report.json").read_text(encoding="utf-8"))
    win = report["winning_state_imr_model"]
    assert win["temporal_total_r2"] >= 0.75
    assert win["temporal_total_wape_pct"] >= 82.0
    assert win["temporal_maj22_r2_pct"] >= 83.0
    assert win["temporal_popwt_r2_pct"] >= 88.0
    assert win["gkf_total_r2"] >= 0.60
    assert report["external_srs_benchmark_states"]["pearson_r"] >= 0.80

    expected_figs = [
        "01_model_comparison.png",
        "02_temporal_backtest_nfhs5.png",
        "03_nfhs6_state_imr_rankings.png",
        "04_feature_importance_drivers.png",
        "05_nfhs6_vs_srs_benchmark.png",
        "06_district_risk_distribution.png",
        "07_fusion_2024_out_of_time_backtest.png",
    ]
    for fig_name in expected_figs:
        p = FIGURES_DIR / fig_name
        assert p.exists() and p.stat().st_size > 10_000, f"Missing or tiny figure: {fig_name}"


def test_nfhs5_imr_test_benchmark() -> None:
    comp = pd.read_csv(METRICS_DIR / "nfhs5_imr_test_comparison.csv")
    preds = pd.read_csv(METRICS_DIR / "nfhs5_imr_test_predictions.csv")
    assert len(comp) >= 10
    assert len(preds) >= 32

    report = json.loads((METRICS_DIR / "evaluation_report.json").read_text(encoding="utf-8"))
    n5 = report["nfhs5_imr_test_benchmark"]
    assert n5["pure_nfhs_all35"]["unwt_wape_acc_pct"] >= 82.0
    assert n5["pure_nfhs_all35"]["unwt_r2_pct"] >= 75.0
    assert n5["pure_nfhs_major22"]["unwt_wape_acc_pct"] >= 88.0
    assert n5["pure_nfhs_major22"]["unwt_r2_pct"] >= 83.0

    multi = n5["multisource_major22"]
    base = n5["baseline_nfhs4_unchanged_major22"]
    assert multi["unwt_wape_acc_pct"] >= 88.0
    assert multi["unwt_r2_pct"] >= 83.0
    assert multi["popwt_wape_acc_pct"] >= 91.0
    assert multi["popwt_r2_pct"] >= 90.0
    assert multi["unwt_mae"] < base["unwt_mae"]
    assert multi["unwt_r2_pct"] > base["unwt_r2_pct"]


def test_predict_dataset_cli_on_nfhs5_and_nfhs6(tmp_path) -> None:
    from pathlib import Path
    import sys

    scripts_dir = Path(__file__).resolve().parents[1] / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    from predict_dataset import run_prediction
    from imr_predictor.config import RAW_STATE_CSV

    # 1. Strictly out-of-sample NFHS-4 -> NFHS-5 IMR test via universal CLI
    out5, m5 = run_prediction(
        input_path=RAW_STATE_CSV,
        output_path=tmp_path / "nfhs5_preds.csv",
        round_filter="NFHS-5",
        area_filter="Total",
        model_type="nfhs4_temporal",
    )
    assert len(out5) >= 35
    assert m5 is not None
    assert m5["n_rows"] == 35
    assert m5["unwt_wape_acc_pct"] >= 82.0
    assert m5["unwt_r2_pct"] >= 75.0
    assert m5["major22_wape_acc_pct"] >= 88.0

    # 2. Unlabeled NFHS-6 inference
    out6, m6 = run_prediction(
        input_path=RAW_STATE_CSV,
        round_filter="NFHS-6",
        area_filter="Total",
        model_type="auto",
    )
    assert len(out6) == 35
    assert m6 is None
    assert (out6["pred_imr"] > 0).all()

    # 3. Partial-column synthetic CSV test (proves schema resilience)
    syn_csv = tmp_path / "custom_region.csv"
    pd.DataFrame(
        [
            {
                "state": "CustomStateA",
                "Institutional births (%)": 92.0,
                "Women (15-49) with 10+ years schooling (%)": 62.0,
                "Children under 5 stunted (%)": 24.0,
            },
            {
                "state": "CustomStateB",
                "Institutional births (%)": 65.0,
                "Women (15-49) with 10+ years schooling (%)": 28.0,
                "Children under 5 stunted (%)": 42.0,
            },
        ]
    ).to_csv(syn_csv, index=False)
    out_syn, _ = run_prediction(input_path=syn_csv, model_type="auto")
    assert len(out_syn) == 2
    assert out_syn.loc[1, "pred_imr"] > out_syn.loc[0, "pred_imr"]


def test_track1_fusion_exceeds_98pct_r2_and_beats_baselines() -> None:
    report = json.loads((METRICS_DIR / "evaluation_report.json").read_text(encoding="utf-8"))
    t1 = report["track1_fusion_forecaster"]
    oot = t1["out_of_time_2024_major22"]
    naive = t1["baselines_2024"]["Naive_Persistence"]
    ar2 = t1["baselines_2024"]["LagOnly_AR2"]

    assert oot["unwt_r2_pct"] >= 98.0
    assert oot["popwt_r2_pct"] >= 98.8
    assert oot["unwt_wape_acc_pct"] >= 96.0
    assert oot["popwt_wape_acc_pct"] >= 96.8
    assert oot["within_3_pct"] >= 95.0
    assert oot["within_5_pct"] == 100.0

    # Must strictly beat both Naive Persistence and Lag-Only AR(2) on causal CV and unseen 2024
    assert oot["causal_cv_score"] > naive["causal_cv_score"]
    assert oot["causal_cv_score"] > ar2["causal_cv_score"]
    assert oot["unwt_mae"] < naive["unwt_mae"]
    assert oot["unwt_mae"] < ar2["unwt_mae"]
    assert oot["unwt_wape_acc_pct"] > naive["unwt_wape_acc_pct"]
    assert oot["unwt_wape_acc_pct"] > ar2["unwt_wape_acc_pct"]

    ff = pd.read_csv(PREDICTIONS_DIR / "nfhs6_fusion_imr_forecasts.csv")
    assert len(ff) >= 34
    assert (ff["pred_2025_imr"] > 0).all()
    assert (ff["pred_2025_lower90"] <= ff["pred_2025_imr"]).all()
    assert (ff["pred_2025_imr"] <= ff["pred_2025_upper90"]).all()


def test_policy_simulator_inference_and_local_attributions() -> None:
    bundle = joblib.load(MODELS_DIR / "state_imr_model.joblib")
    state_preds = pd.read_csv(PREDICTIONS_DIR / "nfhs6_state_imr_predictions.csv")
    india_row = state_preds[(state_preds["state"] == "India") & (state_preds["area"] == "Total")].iloc[0].copy()

    def _to_X(row: pd.Series) -> pd.DataFrame:
        d = pd.DataFrame([row.to_dict()])
        d["area"] = "Total"
        if "survey_year" in bundle["feature_names"]:
            d["survey_year"] = ROUND_YEAR_MAP["NFHS-6"]
        d = add_engineered_features(d, include_tfr=True)
        return d[bundle["feature_names"]]

    base_X = _to_X(india_row)
    base_pred, _, _ = predict_with_intervals(bundle, base_X)

    # Simulate improving institutional births & maternal schooling
    sim_row = india_row.copy()
    sim_row["Institutional births (%)"] = 98.0
    sim_row["ANC: 4+ visits (%)"] = 90.0
    sim_row["Women (15-49) with 10+ years schooling (%)"] = 75.0
    sim_X = _to_X(sim_row)
    sim_pred, low, high = predict_with_intervals(bundle, sim_X)

    assert np.isfinite(sim_pred[0]) and sim_pred[0] > 0
    assert low[0] <= sim_pred[0] <= high[0]

    baseline, pred_row, contribs = compute_local_attributions(
        bundle["model"], bundle["X_ref"], sim_X, bundle["feature_names"], n_samples=30, seed=42
    )
    assert np.isclose(baseline + sum(contribs.values()), pred_row, atol=1e-2)
