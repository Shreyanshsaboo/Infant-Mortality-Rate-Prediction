"""End-to-end orchestrator for the Unified Indian Child Mortality Platform (v7.0, 1971-2050)."""

from __future__ import annotations

import json
import os
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from imr_predictor.config import DATA_CHECKSUMS_PATH, MODEL_VERSION, PROJECT_ROOT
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
from imr_predictor.schemas import verify_checksums
from imr_predictor.training.trainer import train_unified_imr_model


def main() -> int:
    print(f"=== Unified Indian Child Mortality Platform v{MODEL_VERSION} ===")
    if DATA_CHECKSUMS_PATH.exists():
        chk_res = verify_checksums(DATA_CHECKSUMS_PATH, PROJECT_ROOT)
        failed = [k for k, ok in chk_res.items() if not ok]
        if failed:
            print(f"    [WARN] Data checksum mismatch detected: {failed}")
        else:
            print(f"0/5 Verified all {len(chk_res)} SHA-256 data provenance checksums.")

    print("1/5 Building harmonized NFHS-3..6 state panel & 714-district datasets...")
    panel_df = build_state_panel(save_outputs=True)
    district_n6, district_n5 = build_district_datasets(save_outputs=True)
    print(f"    State panel: {panel_df.shape} | Districts parsed: {len(district_n6)}")

    print("2/5 Training & strictly causally validating UnifiedIMRModel v7.0 (zero look-ahead, OOS conformal, coherent NMR/IMR/U5MR)...")
    model, artifacts = train_unified_imr_model(panel_df, district_n6, district_n5)
    ts = artifacts["training_summary"]
    h1_m = ts["h1_oot_2024_major22"]
    all34_m = ts["oot_2024_all34_combined"]
    h2_m = ts["h2_oot_2024_major22"]
    st_m = ts["structural_oot_2024_state"]
    lh_oot = artifacts["oot_2024_long_horizon_df"].set_index("horizon_years")
    lh_ind = artifacts["rolling_india_54yr_df"].set_index("horizon_years")
    diag_idx = artifacts["diagnostics_audit_df"].set_index("horizon_years")

    print(
        f"    [h=1 Strict Causal 2024 Maj-22 ({ts['selected_h1_model']})] "
        f"Unwt R2={h1_m['unwt_r2_pct']:.2f}% WAPE={h1_m['unwt_wape_acc_pct']:.2f}% MAE={h1_m['unwt_mae']:.2f} | "
        f"PopWt R2={h1_m['popwt_r2_pct']:.2f}% | OOS 90% PI Cov={ts['oot_2024_major22_pi_coverage_90']*100:.1f}%"
    )
    print(
        f"    [Unified ALL-34 Strict Causal 2024] "
        f"Unwt R2={all34_m['unwt_r2_pct']:.2f}% WAPE={all34_m['unwt_wape_acc_pct']:.2f}% | PopWt R2={all34_m['popwt_r2_pct']:.2f}%"
    )
    print(
        f"    [h=2 Strict Causal 2024 Maj-22 ({ts['selected_h2_model']}, w_rec={ts['h2_recursive_weight']:.2f})] "
        f"Unwt R2={h2_m['unwt_r2_pct']:.2f}% WAPE={h2_m['unwt_wape_acc_pct']:.2f}% MAE={h2_m['unwt_mae']:.2f}"
    )
    for h_yr in (5, 9, 10, 15, 20, 24, 25):
        r = lh_oot.loc[h_yr]
        print(
            f"    [h={h_yr:2d}yr Out-of-Time ({int(r['origin_year'])}->2024)] "
            f"Maj WAPE={r['maj_unwt_wape_pct']:.2f}% PopWAPE={r['maj_popwt_wape_pct']:.2f}% "
            f"R2={r['maj_unwt_r2_pct']:.2f}% MAE={r['maj_unwt_mae']:.2f}"
        )
    print(
        f"    [54-Yr Rolling 25yr Audit] "
        f"India WAPE={lh_ind.loc[25, 'wape_acc_pct']:.2f}% R2={lh_ind.loc[25, 'r2_pct']:.2f}% | "
        f"OOS 90% PI Cov={diag_idx.loc[25, 'empirical_90pi_coverage_pct']:.1f}% | "
        f"Mean Bias All={diag_idx.loc[25, 'mean_bias_all']:+.2f}, Pred>=30={diag_idx.loc[25, 'mean_bias_pred_high_imr']:+.2f}"
    )
    print(
        f"    [h=0 Clean Structural Core ({ts['selected_structural_model']})] "
        f"All-34 R2={st_m['oot2024_all34_r2_pct']:.2f}% Maj-22 R2={st_m['oot2024_maj22_r2_pct']:.2f}% | "
        f"District Core Maj-22 R2={ts['district_oot_2024_maj22']['unwt_r2_pct']:.2f}%"
    )
    ahs = ts.get("ahs_district_validation", {})
    if ahs.get("available"):
        rec_a = ahs["state_reconciled_transfer_284_districts"]
        conc_a = ahs["cross_decade_concordance_2012_vs_2024"]
        print(
            f"    [AHS 2012-13 284-District External Validation] "
            f"Reconciled WAPE={rec_a['unwt_wape_acc_pct']:.2f}% Spearman={rec_a['spearman_rho_pct']:.2f}% "
            f"Within-State rho={ahs['mean_within_state_spearman_rho']:.3f} | "
            f"2012-vs-2024 r={conc_a.get('imr_2012_vs_2024_pearson_r', 0.0):.3f}"
        )

    print("3/5 Generating 80-year coherent NMR/IMR/U5MR trajectories, SDG 3.2 milestones, equity, interventions & 714-district tables...")
    traj_80yr_df, state_summary_df = generate_unified_state_predictions(model)
    district_df = generate_unified_district_estimates(model)
    scenarios_df, sdg_df, equity_df = generate_unified_scenarios_and_sdg(model)
    interventions_df = generate_top_state_interventions(model)
    report = save_unified_metrics_and_reports(
        model, artifacts, state_summary_df, district_df, sdg_df=sdg_df, equity_df=equity_df
    )
    print(
        f"    Saved {len(traj_80yr_df)} state-area-year rows | {len(scenarios_df)} scenario rows | "
        f"{len(sdg_df)} SDG 3.2 rows | {len(district_df)} districts (max pop-wt reconcile gap={report['unified_model_overview']['district_parent_state_max_popwt_gap']:.4f})"
    )

    print("4/5 Running pseudoreplication-free research analytics (wild cluster bootstrap, BH-FDR, dynamic ablations, inequality sensitivity & Moran's I)...")
    research_results = run_research_analytics(
        model=model,
        artifacts=artifacts,
        state_summary_df=state_summary_df,
        district_df=district_df,
    )
    sp = research_results["spatial_audit"]
    ms = research_results["payload"]["mechanisms_and_regimes_summary"]
    print(
        f"    Unique state-wave panel: n={ms['n_unique_state_wave_obs']} ({ms['n_clusters_states']} state clusters, {ms['wild_cluster_bootstrap_draws']} WCB draws) | "
        f"Moran's I: Official 2024={sp['official_2024_srs_imr']['morans_i']:+.3f} (p={sp['official_2024_srs_imr']['perm_p_two_sided']:.4f}) vs "
        f"Residuals={sp['unified_2024_residuals']['morans_i']:+.3f} (p={sp['unified_2024_residuals']['perm_p_two_sided']:.4f})"
    )

    print("5/6 Generating 11 publication-grade v7.0 figures...")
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
    print(f"    Generated {len(figures)} figures in outputs/figures/.")

    print("6/6 Synchronizing paper/generated_metrics.tex, manuscript.{md,tex,pdf} & README.md...")
    from pathlib import Path

    scripts_dir = str(Path(__file__).resolve().parent)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from build_paper_assets import build_all_paper_assets

    build_all_paper_assets(compile_pdf=True)

    print("\n=== UNIFIED INDIA HEADLINE TRAJECTORY (COHERENT NMR / IMR / U5MR) ===")
    print(json.dumps(report["india_unified_summary"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
