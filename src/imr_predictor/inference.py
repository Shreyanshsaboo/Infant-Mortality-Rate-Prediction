"""Generate unified state trajectories (2015-2026), reconciled 714-district estimates, and evaluation reports."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from imr_predictor.config import (
    ALL_INDIA_STATES_36,
    MAX_SUPPORTED_YEAR,
    METRICS_DIR,
    MIN_SUPPORTED_YEAR,
    PREDICTIONS_DIR,
    STATE_BASE_FEATURES,
)
from imr_predictor.modeling import compute_local_attributions
from imr_predictor.unified_model import UnifiedIMRModel


def generate_unified_state_predictions(
    model: UnifiedIMRModel,
    trajectory_path: Path = PREDICTIONS_DIR / "unified_state_imr_2015_2026.csv",
    summary_path: Path = PREDICTIONS_DIR / "nfhs6_state_imr_predictions.csv",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate full 2015-2026 trajectories + 2024/2025/2026 state summary across all 36 States/UTs + India."""
    # 1. Full 2015-2026 Total trajectories + 2024-2026 Rural & Urban strata
    tot_all_years = model.predict_all_states(
        years=range(MIN_SUPPORTED_YEAR, MAX_SUPPORTED_YEAR + 1),
        areas=("Total",),
        include_india=True,
    )
    ru_recent = model.predict_all_states(
        years=(2024, 2025, 2026),
        areas=("Rural", "Urban"),
        include_india=True,
    )
    traj_df = (
        pd.concat([tot_all_years, ru_recent], ignore_index=True)
        .sort_values(["state", "area", "year"])
        .reset_index(drop=True)
    )

    trajectory_path.parent.mkdir(parents=True, exist_ok=True)
    traj_df.to_csv(trajectory_path, index=False)

    # 2. NFHS-6 Era Unified Summary Table (2024, 2025, 2026) for all 36 States/UTs + India x (Total, Rural, Urban)
    states = ["India"] + list(ALL_INDIA_STATES_36)
    areas = ("Total", "Rural", "Urban")
    exclude_meta = {"is_rural", "is_urban"}

    rows: list[dict[str, Any]] = []
    idx_counter = 0
    for st in states:
        for ar in areas:
            r20 = model.predict_region(st, year=2020, area=ar)
            r24 = model.predict_region(st, year=2024, area=ar)
            r25 = model.predict_region(st, year=2025, area=ar)
            r26 = model.predict_region(st, year=2026, area=ar)

            # Local Shapley drivers on the unified structural core
            prof_df, _ = model._get_state_profile_df(st, 2024, area=ar)
            _, _, contribs = compute_local_attributions(
                model.structural_state_core,
                model.X_ref_state,
                prof_df,
                model.state_feature_names,
                n_samples=30,
                seed=100 + idx_counter,
            )
            idx_counter += 1
            filtered = {k: v for k, v in contribs.items() if k not in exclude_meta}
            sorted_risk = sorted(filtered.items(), key=lambda kv: kv[1], reverse=True)
            sorted_prot = sorted(filtered.items(), key=lambda kv: kv[1])

            item: dict[str, Any] = {
                "state": st,
                "area": ar,
                "pred_2020_imr": r20["pred_imr"],
                "pred_2024_imr": r24["pred_imr"],
                "lower90_2024": r24["lower_90"],
                "upper90_2024": r24["upper_90"],
                "official_srs_2024": r24["official_srs_imr"],
                "pred_2025_imr": r25["pred_imr"],
                "lower90_2025": r25["lower_90"],
                "upper90_2025": r25["upper_90"],
                "pred_2026_imr": r26["pred_imr"],
                "lower90_2026": r26["lower_90"],
                "upper90_2026": r26["upper_90"],
                "change_2020_to_2024": round(r24["pred_imr"] - r20["pred_imr"], 2),
                "change_2024_to_2026": round(r26["pred_imr"] - r24["pred_imr"], 2),
                "risk_tier_2024": r24["risk_tier"],
                "risk_tier_2026": r26["risk_tier"],
                "nfhs_round_used": r24["nfhs_round_used"],
                "mode_used_2024": r24["mode_used"],
                "top_risk_driver_1": f"{sorted_risk[0][0]} ({sorted_risk[0][1]:+.2f})",
                "top_risk_driver_2": f"{sorted_risk[1][0]} ({sorted_risk[1][1]:+.2f})",
                "top_protective_driver": f"{sorted_prot[0][0]} ({sorted_prot[0][1]:+.2f})",
            }
            for feat in STATE_BASE_FEATURES:
                val = prof_df[feat].iloc[0] if feat in prof_df.columns else np.nan
                item[feat] = round(float(val), 2) if pd.notna(val) else np.nan
            rows.append(item)

    summary_df = (
        pd.DataFrame(rows)
        .sort_values(["area", "pred_2024_imr"], ascending=[True, False])
        .reset_index(drop=True)
    )
    summary_df.to_csv(summary_path, index=False)

    # Remove stale legacy Track 1 separate forecast file if present
    legacy_fusion_csv = PREDICTIONS_DIR / "nfhs6_fusion_imr_forecasts.csv"
    if legacy_fusion_csv.exists():
        legacy_fusion_csv.unlink()

    return traj_df, summary_df


def generate_unified_district_estimates(
    model: UnifiedIMRModel,
    save_path: Path = PREDICTIONS_DIR / "nfhs6_district_imr_estimates.csv",
) -> pd.DataFrame:
    """Generate reconciled unified IMR across all 714 districts for 2024, 2025, and 2026."""
    d24 = model.predict_all_districts(year=2024).rename(
        columns={
            "parent_state_imr": "parent_state_2024_imr",
            "unified_est_imr": "est_imr_2024",
            "imr_lower90": "lower90_2024",
            "imr_upper90": "upper90_2024",
            "est_imr_change_vs_2020": "change_2020_to_2024",
        }
    ).drop(columns=["year"])

    d25 = model.predict_all_districts(year=2025)[["state", "district", "unified_est_imr", "imr_lower90", "imr_upper90"]].rename(
        columns={"unified_est_imr": "est_imr_2025", "imr_lower90": "lower90_2025", "imr_upper90": "upper90_2025"}
    )
    d26 = model.predict_all_districts(year=2026)[["state", "district", "unified_est_imr", "imr_lower90", "imr_upper90"]].rename(
        columns={"unified_est_imr": "est_imr_2026", "imr_lower90": "lower90_2026", "imr_upper90": "upper90_2026"}
    )

    merged = d24.merge(d25, on=["state", "district"], how="left").merge(d26, on=["state", "district"], how="left")
    merged["change_2024_to_2026"] = np.round(merged["est_imr_2026"] - merged["est_imr_2024"], 2)

    front = [
        "state",
        "district",
        "parent_state_2024_imr",
        "est_imr_2024",
        "lower90_2024",
        "upper90_2024",
        "est_imr_2025",
        "lower90_2025",
        "upper90_2025",
        "est_imr_2026",
        "lower90_2026",
        "upper90_2026",
        "ecological_ratio",
        "est_imr_2020",
        "change_2020_to_2024",
        "change_2024_to_2026",
        "risk_tier",
        "data_reliability",
        "small_sample_flag_ratio",
        "boundary_change_single_round",
        "missing_feature_count",
        "top_risk_driver",
    ]
    ordered = front + [c for c in merged.columns if c not in front]
    merged = merged[ordered].sort_values("est_imr_2024", ascending=False).reset_index(drop=True)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(save_path, index=False)
    return merged


def save_unified_metrics_and_reports(
    artifacts: dict[str, Any],
    state_summary_df: pd.DataFrame,
    district_df: pd.DataFrame,
    metrics_dir: Path = METRICS_DIR,
) -> dict[str, Any]:
    """Persist unified benchmark CSVs, explainability artifacts, and evaluation_report.json."""
    metrics_dir.mkdir(parents=True, exist_ok=True)

    # Remove stale legacy Dual-Track metric CSVs so outputs/metrics stays clean
    for stale in (
        "model_comparison.csv",
        "temporal_backtest_predictions.csv",
        "fusion_model_comparison.csv",
        "fusion_2024_backtest.csv",
        "nfhs5_imr_test_comparison.csv",
        "nfhs5_imr_test_predictions.csv",
    ):
        sp = metrics_dir / stale
        if sp.exists():
            sp.unlink()

    artifacts["h1_comparison_df"].to_csv(metrics_dir / "unified_h1_model_comparison.csv", index=False)
    artifacts["h2_comparison_df"].to_csv(metrics_dir / "unified_h2_model_comparison.csv", index=False)
    artifacts["structural_comparison_df"].to_csv(metrics_dir / "unified_structural_comparison.csv", index=False)
    artifacts["backtest_2024_all34_df"].to_csv(metrics_dir / "unified_2024_backtest_all34.csv", index=False)
    artifacts["backtest_2024_h2_df"].to_csv(metrics_dir / "unified_2024_h2_backtest_all34.csv", index=False)
    artifacts["importance_df"].to_csv(metrics_dir / "feature_importance.csv", index=False)
    (metrics_dir / "partial_dependence.json").write_text(
        json.dumps(artifacts["partial_dependence"], indent=2), encoding="utf-8"
    )

    tot = state_summary_df[state_summary_df["area"] == "Total"].copy()
    india_row = tot[tot["state"] == "India"].iloc[0]
    states_tot = tot[tot["state"] != "India"].copy()
    srs_matched = states_tot[states_tot["official_srs_2024"].notna()]
    srs_r, _ = pearsonr(srs_matched["official_srs_2024"], srs_matched["pred_2024_imr"])
    srs_rho, _ = spearmanr(srs_matched["official_srs_2024"], srs_matched["pred_2024_imr"])

    h1_comp_idx = artifacts["h1_comparison_df"].set_index("model")
    h2_comp_idx = artifacts["h2_comparison_df"].set_index("model")
    model: UnifiedIMRModel = artifacts["unified_model"]

    # Verify Uttar Pradesh & Kerala 2024-2026 headline sanity check
    up_row = states_tot[states_tot["state"] == "Uttar Pradesh"].iloc[0]
    kl_row = states_tot[states_tot["state"] == "Kerala"].iloc[0]

    # Verify exact district-to-parent-state reconciliation error
    dist_state_means = district_df.groupby("state")["est_imr_2024"].mean()
    parent_map = states_tot.set_index("state")["pred_2024_imr"].to_dict()
    max_reconcile_gap = float(
        max(abs(float(dist_state_means[st]) - float(parent_map[st])) for st in dist_state_means.index if st in parent_map)
    )

    report: dict[str, Any] = {
        "unified_model_overview": {
            "artifact_path": "outputs/models/unified_imr_model.joblib",
            "canonical_scale": "India Official Annual SRS-Harmonized IMR (deaths per 1,000 live births)",
            "supported_years": [MIN_SUPPORTED_YEAR, MAX_SUPPORTED_YEAR],
            "states_covered": int(len(states_tot)),
            "districts_covered": int(len(district_df)),
            "components": {
                "dynamic_h1_refiner": artifacts["h1_winner_name"],
                "dynamic_h2_refiner": artifacts["h2_winner_name"],
                "structural_state_core": artifacts["struct_winner_name"],
                "structural_district_core": "ElasticNet_Sqrt",
            },
            "conformal_q90_halfwidths": {k: round(float(v), 3) for k, v in model.conformal_q90.items()},
            "district_parent_state_max_mean_gap": round(max_reconcile_gap, 4),
        },
        "validation_h1_unseen_2024_major22": {
            "description": "1-Year-Ahead (Train <= 2023 -> Untouched 2024, Major-22 States; validates 2025 horizon)",
            "winner_metrics": artifacts["h1_oot_2024_major22"],
            "pi_coverage_90": artifacts["oot_2024_major22_pi_coverage_90"],
            "loso_cv_major22": artifacts["h1_loso_major22"],
            "loso_cv_all34": artifacts["h1_loso_all34"],
            "baselines": {
                "Naive_Persistence": h1_comp_idx.loc["Naive_Persistence"].to_dict(),
                "LagOnly_AR2": h1_comp_idx.loc["LagOnly_AR2"].to_dict(),
            },
        },
        "validation_unified_unseen_2024_all34": {
            "description": "Unified ALL-34 States/UTs Combined Untouched 2024 (h=1 Major-22 + h=2 Smaller-12)",
            "metrics": artifacts["oot_2024_all34_combined"],
            "pi_coverage_90": artifacts["oot_2024_all34_pi_coverage_90"],
            "pearson_r_vs_srs_2024": round(float(srs_r), 4),
            "spearman_rho_vs_srs_2024": round(float(srs_rho), 4),
        },
        "validation_h2_unseen_2024": {
            "description": "2-Year-Ahead (Train <= 2022 -> Untouched 2024; directly validates 2026 horizon)",
            "winner_metrics": artifacts["h2_oot_2024_major22"],
            "pi_coverage_90_major22": artifacts["oot_2024_h2_major22_pi_coverage_90"],
            "baseline_naive_2yr": h2_comp_idx.loc["Naive_2Yr_Persistence"].to_dict(),
        },
        "validation_h0_structural_zero_lag": {
            "description": "Zero-Lag Structural Core (Train <= 2022 -> Untouched 2024, Zero Lags / Zero State IDs; validates unseen regions, Ladakh, custom CSVs & Policy Simulator)",
            "state_core_metrics": artifacts["struct_oot_2024_row"],
            "district_core_all34": artifacts["dist_oot_2024_all34"],
            "district_core_major22": artifacts["dist_oot_2024_maj22"],
        },
        "india_unified_summary": {
            "india_official_srs_2024": float(india_row["official_srs_2024"]),
            "india_pred_2024_imr": float(india_row["pred_2024_imr"]),
            "india_2024_lower90": float(india_row["lower90_2024"]),
            "india_2024_upper90": float(india_row["upper90_2024"]),
            "india_pred_2025_imr": float(india_row["pred_2025_imr"]),
            "india_pred_2026_imr": float(india_row["pred_2026_imr"]),
            "uttar_pradesh_2024_official": float(up_row["official_srs_2024"]),
            "uttar_pradesh_2024_pred": float(up_row["pred_2024_imr"]),
            "uttar_pradesh_2025_pred": float(up_row["pred_2025_imr"]),
            "uttar_pradesh_2026_pred": float(up_row["pred_2026_imr"]),
            "kerala_2024_official": float(kl_row["official_srs_2024"]),
            "kerala_2024_pred": float(kl_row["pred_2024_imr"]),
            "kerala_2025_pred": float(kl_row["pred_2025_imr"]),
            "kerala_2026_pred": float(kl_row["pred_2026_imr"]),
        },
        "district_risk_tier_counts_2024": district_df["risk_tier"].value_counts().to_dict(),
        "top_10_features": artifacts["importance_df"].head(10).to_dict(orient="records"),
    }

    (metrics_dir / "evaluation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
