"""End-to-end orchestrator for the Single Unified Indian IMR Prediction Platform (2015-2026)."""

from __future__ import annotations

import json
import os
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from imr_predictor.data_pipeline import build_district_datasets, build_state_panel
from imr_predictor.inference import (
    generate_unified_district_estimates,
    generate_unified_state_predictions,
    save_unified_metrics_and_reports,
)
from imr_predictor.reporting import generate_unified_figures
from imr_predictor.unified_model import train_unified_imr_model


def main() -> int:
    print("1/4 Building harmonized NFHS-3..6 state panel & 714-district datasets...")
    panel_df = build_state_panel(save_outputs=True)
    district_n6, district_n5 = build_district_datasets(save_outputs=True)
    print(f"    State panel: {panel_df.shape} | Districts parsed: {len(district_n6)}")

    print("2/4 Training & strictly validating ONE UnifiedIMRModel (canonical SRS-harmonized IMR scale, 2015-2026)...")
    artifacts = train_unified_imr_model(panel_df, district_n6, district_n5, save_models=True)
    h1_m = artifacts["h1_oot_2024_major22"]
    all34_m = artifacts["oot_2024_all34_combined"]
    h2_m = artifacts["h2_oot_2024_major22"]
    st_m = artifacts["struct_oot_2024_row"]

    print(
        f"    [h=1 Unseen 2024 Maj-22 ({artifacts['h1_winner_name']})] "
        f"Unwt R2={h1_m['unwt_r2_pct']:.2f}% WAPE={h1_m['unwt_wape_acc_pct']:.2f}% MAE={h1_m['unwt_mae']:.2f} | "
        f"PopWt R2={h1_m['popwt_r2_pct']:.2f}% WAPE={h1_m['popwt_wape_acc_pct']:.2f}% | Within +-3={h1_m['within_3_pct']:.1f}%"
    )
    print(
        f"    [Unified ALL-34 Unseen 2024] "
        f"Unwt R2={all34_m['unwt_r2_pct']:.2f}% WAPE={all34_m['unwt_wape_acc_pct']:.2f}% MAE={all34_m['unwt_mae']:.2f} | "
        f"PopWt R2={all34_m['popwt_r2_pct']:.2f}% WAPE={all34_m['popwt_wape_acc_pct']:.2f}%"
    )
    print(
        f"    [h=2 Unseen 2024 Maj-22 ({artifacts['h2_winner_name']}, validates 2026)] "
        f"Unwt R2={h2_m['unwt_r2_pct']:.2f}% WAPE={h2_m['unwt_wape_acc_pct']:.2f}% MAE={h2_m['unwt_mae']:.2f} | "
        f"All-34 R2={h2_m['all34_unwt_r2_pct']:.2f}%"
    )
    print(
        f"    [h=0 Zero-Lag Structural Core ({artifacts['struct_winner_name']})] "
        f"Maj-22 R2={st_m['oot2024_maj22_r2_pct']:.2f}% WAPE={st_m['oot2024_maj22_wape_pct']:.2f}% "
        f"PopWt R2={st_m['oot2024_maj22_popwt_r2_pct']:.2f}% | All-34 WAPE={st_m['oot2024_all34_wape_pct']:.2f}%"
    )

    print("3/4 Generating unified 2015-2026 state trajectories, reconciled 714-district tables & evaluation report...")
    model = artifacts["unified_model"]
    traj_df, state_summary_df = generate_unified_state_predictions(model)
    district_df = generate_unified_district_estimates(model)
    report = save_unified_metrics_and_reports(artifacts, state_summary_df, district_df)
    print(
        f"    Saved {len(traj_df)} state-area-year rows (2015-2026) | "
        f"{len(state_summary_df)} 2024-2026 summary rows | {len(district_df)} reconciled districts"
    )

    print("4/4 Generating 6 publication-grade figures...")
    figures = generate_unified_figures(artifacts, state_summary_df, district_df)
    print(f"    Generated {len(figures)} figures.")

    print("\n=== UNIFIED INDIA HEADLINE SUMMARY (ONE CANONICAL SCALE, 2015-2026) ===")
    print(json.dumps(report["india_unified_summary"], indent=2))
    print("\n=== UNIFIED MODEL COMPONENTS & RECONCILIATION CHECK ===")
    print(json.dumps(report["unified_model_overview"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
