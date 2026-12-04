"""End-to-end orchestrator for the Single Unified Indian IMR Platform (1971-2050)."""

from __future__ import annotations

import json
import os
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from imr_predictor.data_pipeline import build_district_datasets, build_state_panel
from imr_predictor.inference import (
    generate_top_state_interventions,
    generate_unified_district_estimates,
    generate_unified_scenarios_and_sdg,
    generate_unified_state_predictions,
    save_unified_metrics_and_reports,
)
from imr_predictor.reporting import generate_unified_figures
from imr_predictor.research_analytics import run_research_analytics
from imr_predictor.unified_model import train_unified_imr_model


def main() -> int:
    print("1/5 Building harmonized NFHS-3..6 state panel & 714-district datasets...")
    panel_df = build_state_panel(save_outputs=True)
    district_n6, district_n5 = build_district_datasets(save_outputs=True)
    print(f"    State panel: {panel_df.shape} | Districts parsed: {len(district_n6)}")

    print("2/5 Training & strictly validating ONE UnifiedIMRModel (1971-2050, NFHS-4/5/6 + 54-yr SRS + UN IGME B3)...")
    artifacts = train_unified_imr_model(panel_df, district_n6, district_n5, save_models=True)
    h1_m = artifacts["h1_oot_2024_major22"]
    all34_m = artifacts["oot_2024_all34_combined"]
    h2_m = artifacts["h2_oot_2024_major22"]
    st_m = artifacts["struct_oot_2024_row"]
    lh = artifacts["long_horizon_eval"]
    lh_oot = lh["oot_2024_long_horizon_df"].set_index("horizon_years")
    lh_ind = lh["rolling_india_54yr_df"].set_index("horizon_years")

    print(
        f"    [h=1 Unseen 2024 Maj-22 ({artifacts['h1_winner_name']})] "
        f"Unwt R2={h1_m['unwt_r2_pct']:.2f}% WAPE={h1_m['unwt_wape_acc_pct']:.2f}% MAE={h1_m['unwt_mae']:.2f} | "
        f"PopWt R2={h1_m['popwt_r2_pct']:.2f}%"
    )
    print(
        f"    [Unified ALL-34 Unseen 2024] "
        f"Unwt R2={all34_m['unwt_r2_pct']:.2f}% WAPE={all34_m['unwt_wape_acc_pct']:.2f}% | PopWt R2={all34_m['popwt_r2_pct']:.2f}%"
    )
    print(
        f"    [h=2 Unseen 2024 Maj-22 ({artifacts['h2_winner_name']}, validates 2026)] "
        f"Unwt R2={h2_m['unwt_r2_pct']:.2f}% WAPE={h2_m['unwt_wape_acc_pct']:.2f}% MAE={h2_m['unwt_mae']:.2f}"
    )
    for h_yr in (5, 9, 10, 15, 20, 24, 25):
        r = lh_oot.loc[h_yr]
        print(
            f"    [h={h_yr:2d}yr Out-of-Time ({int(r['origin_year'])}->2024)] "
            f"Maj WAPE={r['maj_unwt_wape_pct']:.2f}% PopWAPE={r['maj_popwt_wape_pct']:.2f}% "
            f"R2={r['maj_unwt_r2_pct']:.2f}% PopR2={r['maj_popwt_r2_pct']:.2f}% MAE={r['maj_unwt_mae']:.2f} | "
            f"All({int(r['n_all_states'])}) WAPE={r['all_states_unwt_wape_pct']:.2f}%"
        )
    print(
        f"    [All-India 54-Yr Rolling 25yr (1975-2024)] "
        f"WAPE={lh_ind.loc[25, 'wape_acc_pct']:.2f}% R2={lh_ind.loc[25, 'r2_pct']:.2f}% MAE={lh_ind.loc[25, 'mae']:.2f}"
    )
    print(
        f"    [h=0 Zero-Lag Structural Core ({artifacts['struct_winner_name']})] "
        f"Maj-22 R2={st_m['oot2024_maj22_r2_pct']:.2f}% WAPE={st_m['oot2024_maj22_wape_pct']:.2f}% PopWt R2={st_m['oot2024_maj22_popwt_r2_pct']:.2f}%"
    )

    print("3/5 Generating 80-year trajectories (1971-2050), 3-scenario forecasts, SDG milestones, Rural-Urban equity, top interventions & 714-district tables...")
    model = artifacts["unified_model"]
    traj_80yr_df, state_summary_df = generate_unified_state_predictions(model)
    district_df = generate_unified_district_estimates(model)
    scenarios_df, sdg_df, equity_df = generate_unified_scenarios_and_sdg(model)
    interventions_df = generate_top_state_interventions(model)
    report = save_unified_metrics_and_reports(artifacts, state_summary_df, district_df, sdg_df=sdg_df, equity_df=equity_df)
    print(
        f"    Saved {len(traj_80yr_df)} state-area-year rows (1971-2050) | "
        f"{len(scenarios_df)} 3-scenario rows | {len(sdg_df)} SDG rows | {len(equity_df)} equity rows | "
        f"{len(interventions_df)} intervention rows | {len(district_df)} districts"
    )

    print("4/5 Running reproducible research analytics (significance tests, ablations, obstetric regimes, 714-district inequality & Moran's I)...")
    research_results = run_research_analytics(
        artifacts,
        artifacts["structural_panel_df"],
        state_summary_df,
        district_df,
    )
    sp = research_results["spatial_audit"]
    print(
        f"    Saved research tables -> outputs/metrics/research_paper_tables.json | "
        f"Moran's I: Official 2024={sp['official_2024_srs_imr']['morans_i']:+.3f} (p={sp['official_2024_srs_imr']['perm_p_two_sided']:.4f}) vs "
        f"Residuals={sp['unified_2024_residuals']['morans_i']:+.3f} (p={sp['unified_2024_residuals']['perm_p_two_sided']:.4f})"
    )

    print("5/5 Generating 11 publication-grade figures...")
    figures = generate_unified_figures(
        artifacts,
        traj_80yr_df,
        state_summary_df,
        district_df,
        scenarios_df=scenarios_df,
        sdg_df=sdg_df,
        equity_df=equity_df,
        interventions_df=interventions_df,
        research_results=research_results,
    )
    print(f"    Generated {len(figures)} figures.")

    print("\n=== UNIFIED INDIA HEADLINE TRAJECTORY (1971 -> 2015 NFHS-4 -> 2024 -> 2050) ===")
    print(json.dumps(report["india_unified_summary"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
