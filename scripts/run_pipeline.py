"""End-to-end orchestrator for NFHS-6 IMR data processing, Track 1 & 2 modeling, inference, and figures."""

from __future__ import annotations

import json
import os
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from imr_predictor.data_pipeline import (
    build_district_datasets,
    build_multisource_fusion_panel,
    build_state_panel,
    load_srs_reference,
)
from imr_predictor.inference import (
    generate_district_estimates,
    generate_fusion_forecasts,
    generate_state_predictions,
    save_metrics_and_reports,
)
from imr_predictor.modeling import (
    evaluate_nfhs5_imr_test,
    train_all_production_models,
    train_fusion_forecaster,
)
from imr_predictor.reporting import generate_all_figures


def main() -> int:
    print("1/6 Building harmonized state panel (NFHS-3 to NFHS-6)...")
    panel_df = build_state_panel(save_outputs=True)
    print(f"    State panel shape: {panel_df.shape}")

    print("2/6 Building NFHS-6 and NFHS-5 district datasets...")
    district_n6, district_n5 = build_district_datasets(save_outputs=True)
    print(f"    Districts parsed: {len(district_n6)}")

    print("3/6 Building causal Multi-Source NFHS + SRS Fusion panel (2018-2025)...")
    fusion_df, forecast_2025_df = build_multisource_fusion_panel(panel_df, save_outputs=True)
    print(f"    Fusion panel: {fusion_df.shape}, 2025 forecast inputs: {forecast_2025_df.shape}")

    print("4/6 Training Track 1 Multi-Source Fusion Forecaster (strict out-of-time 2024 + LOSO CV)...")
    fusion_artifacts = train_fusion_forecaster(fusion_df, forecast_2025_df, save_models=True)
    fb = fusion_artifacts["fusion_bundle"]
    oot = fb["oot_2024_metrics"]
    print(
        f"    Track 1 Winner: {fb['model_name']} | "
        f"Unseen 2024 Unwt R2={oot['unwt_r2_pct']:.2f}% WAPE={oot['unwt_wape_acc_pct']:.2f}% MAE={oot['unwt_mae']:.2f} | "
        f"PopWt R2={oot['popwt_r2_pct']:.2f}% WAPE={oot['popwt_wape_acc_pct']:.2f}% MAE={oot['popwt_mae']:.2f} | "
        f"Within +-3={oot['within_3_pct']:.1f}% +-5={oot['within_5_pct']:.1f}% | 90% PI Cov={fb['oot_2024_pi_coverage_90']:.1%}"
    )

    print("5/6 Running Track 2 Pure-NFHS dual-validation benchmark & training state/district models...")
    artifacts = train_all_production_models(panel_df, save_models=True)
    win = artifacts["state_comparison_df"].iloc[0]
    print(
        f"    Track 2 Pure-NFHS Winner: {win['model']} (include_year={win['include_year']}) | "
        f"NFHS-5 All-35 WAPE={win['temporal_total_wape_pct']:.2f}% R2={win['temporal_total_r2_pct']:.2f}% | "
        f"Maj-22 WAPE={win['temporal_maj22_wape_pct']:.2f}% R2={win['temporal_maj22_r2_pct']:.2f}% | "
        f"PopWt WAPE={win['temporal_popwt_wape_pct']:.2f}% R2={win['temporal_popwt_r2_pct']:.2f}%"
    )

    nfhs5_test_artifacts = evaluate_nfhs5_imr_test(
        panel_df, artifacts["temporal_backtest_df"], winning_pure_model=str(win["model"])
    )
    n5s = nfhs5_test_artifacts["nfhs5_test_summary"]
    n5m = n5s["multisource_major22"]
    print(
        f"    NFHS-5 Dataset IMR Test ({n5s['multisource_winner_name']}, Major-22): "
        f"Unwt WAPE={n5m['unwt_wape_acc_pct']:.2f}% R2={n5m['unwt_r2_pct']:.2f}% MAE={n5m['unwt_mae']:.2f} | "
        f"PopWt WAPE={n5m['popwt_wape_acc_pct']:.2f}% R2={n5m['popwt_r2_pct']:.2f}%"
    )

    print("6/6 Generating NFHS-6 forecasts, state/district predictions, reports & 7 figures...")
    srs_df = load_srs_reference()
    fusion_forecasts = generate_fusion_forecasts(fusion_artifacts)
    state_preds = generate_state_predictions(
        panel_df,
        artifacts["state_imr_bundle"],
        artifacts["state_u5mr_bundle"],
        srs_df,
    )
    district_preds = generate_district_estimates(
        district_n6,
        district_n5,
        artifacts["district_imr_bundle"],
        artifacts["importance_df"],
    )
    report = save_metrics_and_reports(
        artifacts,
        state_preds,
        district_preds,
        fusion_artifacts=fusion_artifacts,
        fusion_forecasts=fusion_forecasts,
        nfhs5_test_artifacts=nfhs5_test_artifacts,
    )

    figures = generate_all_figures(
        artifacts["state_comparison_df"],
        artifacts["temporal_backtest_df"],
        state_preds,
        artifacts["importance_df"],
        district_preds,
        winning_model_name=str(win["model"]),
        fusion_comp_df=fusion_artifacts["fusion_comparison_df"],
        backtest_2024_df=fusion_artifacts["backtest_2024_df"],
    )
    print(f"    Generated {len(figures)} figures.")

    print("\n=== TRACK 1 (MULTI-SOURCE FUSION) ACCURACY SUMMARY ===")
    print(json.dumps(report["track1_fusion_forecaster"], indent=2))
    print("\n=== TRACK 2 (PURE-NFHS) INDIA SUMMARY ===")
    print(json.dumps(report["nfhs6_india_summary"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
