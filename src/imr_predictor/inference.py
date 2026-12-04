"""Generate 80-year unified state trajectories (1971-2050), reconciled 714-district estimates, and reports."""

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
    NFHS4_START_YEAR,
    PREDICTIONS_DIR,
    STATE_BASE_FEATURES,
)
from imr_predictor.modeling import compute_local_attributions
from imr_predictor.unified_model import UnifiedIMRModel


def generate_unified_state_predictions(
    model: UnifiedIMRModel,
    trajectory_80yr_path: Path = PREDICTIONS_DIR / "unified_state_imr_1971_2050.csv",
    trajectory_nfhs4_path: Path = PREDICTIONS_DIR / "unified_state_imr_2015_2050.csv",
    summary_path: Path = PREDICTIONS_DIR / "nfhs6_state_imr_predictions.csv",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate full 1971-2050 trajectories, 2015-2050 NFHS-4-onward trajectories, and state milestone summary."""
    # 1. Full 80-year (1971-2050) Total trajectories across all 36 States/UTs + All-India
    tot_80yr = model.predict_all_states(
        years=range(MIN_SUPPORTED_YEAR, MAX_SUPPORTED_YEAR + 1),
        areas=("Total",),
        include_india=True,
    )
    # Rural & Urban strata across key NFHS-4 -> 2050 milestone years
    ru_milestones = model.predict_all_states(
        years=(2015, 2020, 2024, 2025, 2026, 2030, 2035, 2040, 2045, 2050),
        areas=("Rural", "Urban"),
        include_india=True,
    )
    traj_80yr_df = (
        pd.concat([tot_80yr, ru_milestones], ignore_index=True)
        .sort_values(["state", "area", "year"])
        .reset_index(drop=True)
    )

    trajectory_80yr_path.parent.mkdir(parents=True, exist_ok=True)
    traj_80yr_df.to_csv(trajectory_80yr_path, index=False)

    traj_nfhs4_df = traj_80yr_df[traj_80yr_df["year"] >= NFHS4_START_YEAR].reset_index(drop=True)
    traj_nfhs4_df.to_csv(trajectory_nfhs4_path, index=False)

    # Remove superseded 2015-2026 filename so outputs/predictions stays tidy
    old_2026 = PREDICTIONS_DIR / "unified_state_imr_2015_2026.csv"
    if old_2026.exists():
        old_2026.unlink()

    # 2. Unified State/UT Summary Table (2015 NFHS-4 -> 2020 NFHS-5 -> 2024 NFHS-6 -> 2030 -> 2040 -> 2050)
    states = ["India"] + list(ALL_INDIA_STATES_36)
    areas = ("Total", "Rural", "Urban")
    exclude_meta = {"is_rural", "is_urban"}

    # Fast lookup dictionary from precomputed trajectory frame
    t_lookup = {
        (str(r["state"]), str(r["area"]), int(r["year"])): r
        for _, r in traj_nfhs4_df.iterrows()
    }

    rows: list[dict[str, Any]] = []
    idx_counter = 0
    for st in states:
        for ar in areas:
            r15 = t_lookup[(st, ar, 2015)]
            r20 = t_lookup[(st, ar, 2020)]
            r24 = t_lookup[(st, ar, 2024)]
            r25 = t_lookup[(st, ar, 2025)]
            r26 = t_lookup[(st, ar, 2026)]
            r30 = t_lookup[(st, ar, 2030)]
            r35 = t_lookup[(st, ar, 2035)]
            r40 = t_lookup[(st, ar, 2040)]
            r50 = t_lookup[(st, ar, 2050)]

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
                "pred_2015_imr": float(r15["pred_imr"]),
                "pred_2020_imr": float(r20["pred_imr"]),
                "pred_2024_imr": float(r24["pred_imr"]),
                "lower90_2024": float(r24["lower_90"]),
                "upper90_2024": float(r24["upper_90"]),
                "official_srs_2024": r24["official_srs_imr"],
                "pred_2025_imr": float(r25["pred_imr"]),
                "lower90_2025": float(r25["lower_90"]),
                "upper90_2025": float(r25["upper_90"]),
                "pred_2026_imr": float(r26["pred_imr"]),
                "lower90_2026": float(r26["lower_90"]),
                "upper90_2026": float(r26["upper_90"]),
                "pred_2030_imr": float(r30["pred_imr"]),
                "pred_2035_imr": float(r35["pred_imr"]),
                "pred_2040_imr": float(r40["pred_imr"]),
                "pred_2050_imr": float(r50["pred_imr"]),
                "lower90_2050": float(r50["lower_90"]),
                "upper90_2050": float(r50["upper_90"]),
                "change_2015_to_2024": round(float(r24["pred_imr"]) - float(r15["pred_imr"]), 2),
                "change_2020_to_2024": round(float(r24["pred_imr"]) - float(r20["pred_imr"]), 2),
                "change_2024_to_2050": round(float(r50["pred_imr"]) - float(r24["pred_imr"]), 2),
                "risk_tier_2024": str(r24["risk_tier"]),
                "risk_tier_2050": str(r50["risk_tier"]),
                "nfhs_round_used": str(r24["nfhs_round_used"]),
                "mode_used_2024": str(r24["mode_used"]),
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
    return traj_80yr_df, summary_df


def generate_unified_district_estimates(
    model: UnifiedIMRModel,
    save_path: Path = PREDICTIONS_DIR / "nfhs6_district_imr_estimates.csv",
) -> pd.DataFrame:
    """Generate reconciled unified IMR across all 714 districts for 2024, 2025, 2026, 2030, 2040, and 2050."""
    d24 = model.predict_all_districts(year=2024).rename(
        columns={
            "parent_state_imr": "parent_state_2024_imr",
            "unified_est_imr": "est_imr_2024",
            "imr_lower90": "lower90_2024",
            "imr_upper90": "upper90_2024",
            "est_imr_change_vs_2020": "change_2020_to_2024",
        }
    ).drop(columns=["year"])

    merged = d24.copy()
    for yr in (2025, 2026, 2030, 2040, 2050):
        dy = model.predict_all_districts(year=yr)[["state", "district", "unified_est_imr", "imr_lower90", "imr_upper90"]].rename(
            columns={
                "unified_est_imr": f"est_imr_{yr}",
                "imr_lower90": f"lower90_{yr}",
                "imr_upper90": f"upper90_{yr}",
            }
        )
        merged = merged.merge(dy, on=["state", "district"], how="left")

    merged["change_2024_to_2050"] = np.round(merged["est_imr_2050"] - merged["est_imr_2024"], 2)

    front = [
        "state",
        "district",
        "parent_state_2024_imr",
        "est_imr_2024",
        "lower90_2024",
        "upper90_2024",
        "est_imr_2025",
        "est_imr_2026",
        "est_imr_2030",
        "est_imr_2040",
        "est_imr_2050",
        "lower90_2050",
        "upper90_2050",
        "ecological_ratio",
        "est_imr_2020",
        "change_2020_to_2024",
        "change_2024_to_2050",
        "risk_tier",
        "data_reliability",
        "small_sample_flag_ratio",
        "boundary_change_single_round",
        "missing_feature_count",
        "top_risk_driver",
        "secondary_risk_driver",
    ]
    ordered = front + [c for c in merged.columns if c not in front]
    merged = merged[ordered].sort_values("est_imr_2024", ascending=False).reset_index(drop=True)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(save_path, index=False)
    return merged


def generate_unified_scenarios_and_sdg(
    model: UnifiedIMRModel,
    scenarios_path: Path = PREDICTIONS_DIR / "unified_scenarios_2024_2050.csv",
    sdg_path: Path = PREDICTIONS_DIR / "sdg_target_milestones.csv",
    equity_path: Path = PREDICTIONS_DIR / "rural_urban_equity_gap.csv",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Generate 3-scenario (Baseline, Accelerated SDG 3.2, Conservative) trajectories, SDG milestones & Rural-Urban equity."""
    scenarios_df = model.predict_all_scenarios(years=range(2024, MAX_SUPPORTED_YEAR + 1), include_india=True)
    sdg_df = model.compute_sdg_milestones(include_india=True)
    equity_df = model.compute_rural_urban_equity(years=(2015, 2024, 2035, 2050), include_india=True)
    scenarios_path.parent.mkdir(parents=True, exist_ok=True)
    scenarios_df.to_csv(scenarios_path, index=False)
    sdg_df.to_csv(sdg_path, index=False)
    equity_df.to_csv(equity_path, index=False)
    return scenarios_df, sdg_df, equity_df


def generate_top_state_interventions(
    model: UnifiedIMRModel,
    save_path: Path = PREDICTIONS_DIR / "top_state_interventions.csv",
    top_k: int = 3,
) -> pd.DataFrame:
    """Export top highest-leverage actionable public-health interventions for India & all 36 States/UTs."""
    frames = [
        model.recommend_top_interventions(st, year=2024, area="Total", step_pp=10.0, top_k=top_k)
        for st in ["India"] + list(ALL_INDIA_STATES_36)
    ]
    out_df = pd.concat(frames, ignore_index=True)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(save_path, index=False)
    return out_df


def save_unified_metrics_and_reports(
    artifacts: dict[str, Any],
    state_summary_df: pd.DataFrame,
    district_df: pd.DataFrame,
    sdg_df: pd.DataFrame | None = None,
    equity_df: pd.DataFrame | None = None,
    metrics_dir: Path = METRICS_DIR,
) -> dict[str, Any]:
    """Persist short-horizon + 54-year long-horizon benchmark CSVs, explainability, and evaluation_report.json."""
    metrics_dir.mkdir(parents=True, exist_ok=True)

    artifacts["h1_comparison_df"].to_csv(metrics_dir / "unified_h1_model_comparison.csv", index=False)
    artifacts["h2_comparison_df"].to_csv(metrics_dir / "unified_h2_model_comparison.csv", index=False)
    artifacts["structural_comparison_df"].to_csv(metrics_dir / "unified_structural_comparison.csv", index=False)
    artifacts["backtest_2024_all34_df"].to_csv(metrics_dir / "unified_2024_backtest_all34.csv", index=False)
    artifacts["backtest_2024_h2_df"].to_csv(metrics_dir / "unified_2024_h2_backtest_all34.csv", index=False)

    lh = artifacts["long_horizon_eval"]
    lh["oot_2024_long_horizon_df"].to_csv(metrics_dir / "unified_long_horizon_2024_backtest.csv", index=False)
    lh["rolling_state_long_horizon_df"].to_csv(metrics_dir / "unified_rolling_54yr_state_backtest.csv", index=False)
    lh["rolling_india_54yr_df"].to_csv(metrics_dir / "unified_rolling_54yr_india_backtest.csv", index=False)
    lh["diagnostics_audit_df"].to_csv(metrics_dir / "unified_diagnostics_audit.csv", index=False)
    lh["backtest_25yr_1999_to_2024_df"].to_csv(metrics_dir / "unified_backtest_25yr_1999_to_2024.csv", index=False)
    lh["backtest_20yr_2004_to_2024_df"].to_csv(metrics_dir / "unified_backtest_20yr_2004_to_2024.csv", index=False)
    lh["backtest_nfhs4_2015_to_2024_df"].to_csv(metrics_dir / "unified_backtest_nfhs4_2015_to_2024.csv", index=False)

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

    up_row = states_tot[states_tot["state"] == "Uttar Pradesh"].iloc[0]
    kl_row = states_tot[states_tot["state"] == "Kerala"].iloc[0]
    mp_row = states_tot[states_tot["state"] == "Madhya Pradesh"].iloc[0]
    br_row = states_tot[states_tot["state"] == "Bihar"].iloc[0]

    dist_state_means = district_df.groupby("state")["est_imr_2024"].mean()
    parent_map = states_tot.set_index("state")["pred_2024_imr"].to_dict()
    max_reconcile_gap = float(
        max(abs(float(dist_state_means[st]) - float(parent_map[st])) for st in dist_state_means.index if st in parent_map)
    )

    lh_oot_idx = lh["oot_2024_long_horizon_df"].set_index("horizon_years")
    lh_ind_idx = lh["rolling_india_54yr_df"].set_index("horizon_years")

    report: dict[str, Any] = {
        "unified_model_overview": {
            "artifact_path": "outputs/models/unified_imr_model.joblib",
            "canonical_scale": "India Official Annual SRS-Harmonized IMR (deaths per 1,000 live births)",
            "supported_years": [MIN_SUPPORTED_YEAR, MAX_SUPPORTED_YEAR],
            "nfhs4_start_year": NFHS4_START_YEAR,
            "states_covered": int(len(states_tot)),
            "districts_covered": int(len(district_df)),
            "components": {
                "dynamic_h1_refiner": artifacts["h1_winner_name"],
                "dynamic_h2_refiner": artifacts["h2_winner_name"],
                "long_horizon_engine": model.model_metadata.get(
                    "long_horizon_engine", "UN_IGME_B3_LevelAdaptive_RegionalPeers_TheilSen_WeightedNFHS_v5"
                ),
                "policy_engine": model.model_metadata.get(
                    "policy_engine", "LOSOCV_SignConstrained_Monotone_Ridge_12Levers_v5"
                ),
                "structural_state_core": artifacts["struct_winner_name"],
                "structural_district_core": model.model_metadata.get(
                    "structural_district_winner", "Unified_District_Ensemble_SVR_v5"
                ),
                "conformal_pi_mode": "Heteroscedastic_Sqrt_Conformal_NearTerm_LogExcess_LongHorizon",
            },
            "conformal_q90_halfwidths": {k: round(float(v), 3) for k, v in model.conformal_q90.items()},
            "long_horizon_log_excess_q90": lh["horizon_q90_log_excess"],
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
        "validation_long_horizon_to_2050": {
            "description": "Strictly Out-of-Time 5-to-25-Year Historical Backtests (UN IGME B3 learned strictly <= t0; validates 2024 -> 2050)",
            "oot_2024_by_horizon": lh["oot_2024_long_horizon_df"].to_dict(orient="records"),
            "rolling_54yr_state_panel": lh["rolling_state_long_horizon_df"].to_dict(orient="records"),
            "rolling_54yr_all_india": lh["rolling_india_54yr_df"].to_dict(orient="records"),
            "headline_25yr_1999_to_2024_states": lh_oot_idx.loc[25].to_dict(),
            "headline_20yr_2004_to_2024_states": lh_oot_idx.loc[20].to_dict(),
            "headline_9yr_nfhs4_2015_to_2024_states": lh_oot_idx.loc[9].to_dict(),
            "headline_25yr_india_54yr_rolling": lh_ind_idx.loc[25].to_dict(),
            "headline_20yr_india_54yr_rolling": lh_ind_idx.loc[20].to_dict(),
        },
        "validation_h0_structural_zero_lag": {
            "description": "Zero-Lag Structural Core (Train <= 2022 -> Untouched 2024, Zero Lags / Zero State IDs; validates unseen regions, Ladakh, custom CSVs & Policy Simulator)",
            "state_core_metrics": artifacts["struct_oot_2024_row"],
            "district_core_all34": artifacts["dist_oot_2024_all34"],
            "district_core_major22": artifacts["dist_oot_2024_maj22"],
        },
        "india_unified_summary": {
            "india_srs_1971": 129.0,
            "india_srs_2000": 68.0,
            "india_pred_2015_nfhs4": float(india_row["pred_2015_imr"]),
            "india_official_srs_2024": float(india_row["official_srs_2024"]),
            "india_pred_2024_imr": float(india_row["pred_2024_imr"]),
            "india_2024_lower90": float(india_row["lower90_2024"]),
            "india_2024_upper90": float(india_row["upper90_2024"]),
            "india_pred_2025_imr": float(india_row["pred_2025_imr"]),
            "india_pred_2026_imr": float(india_row["pred_2026_imr"]),
            "india_pred_2030_imr": float(india_row["pred_2030_imr"]),
            "india_pred_2035_imr": float(india_row["pred_2035_imr"]),
            "india_pred_2040_imr": float(india_row["pred_2040_imr"]),
            "india_pred_2050_imr": float(india_row["pred_2050_imr"]),
            "india_2050_lower90": float(india_row["lower90_2050"]),
            "india_2050_upper90": float(india_row["upper90_2050"]),
            "uttar_pradesh_2015_pred": float(up_row["pred_2015_imr"]),
            "uttar_pradesh_2024_official": float(up_row["official_srs_2024"]),
            "uttar_pradesh_2024_pred": float(up_row["pred_2024_imr"]),
            "uttar_pradesh_2025_pred": float(up_row["pred_2025_imr"]),
            "uttar_pradesh_2026_pred": float(up_row["pred_2026_imr"]),
            "uttar_pradesh_2030_pred": float(up_row["pred_2030_imr"]),
            "uttar_pradesh_2040_pred": float(up_row["pred_2040_imr"]),
            "uttar_pradesh_2050_pred": float(up_row["pred_2050_imr"]),
            "madhya_pradesh_2024_pred": float(mp_row["pred_2024_imr"]),
            "madhya_pradesh_2050_pred": float(mp_row["pred_2050_imr"]),
            "bihar_2024_pred": float(br_row["pred_2024_imr"]),
            "bihar_2050_pred": float(br_row["pred_2050_imr"]),
            "kerala_2015_pred": float(kl_row["pred_2015_imr"]),
            "kerala_2024_official": float(kl_row["official_srs_2024"]),
            "kerala_2024_pred": float(kl_row["pred_2024_imr"]),
            "kerala_2025_pred": float(kl_row["pred_2025_imr"]),
            "kerala_2026_pred": float(kl_row["pred_2026_imr"]),
            "kerala_2030_pred": float(kl_row["pred_2030_imr"]),
            "kerala_2040_pred": float(kl_row["pred_2040_imr"]),
            "kerala_2050_pred": float(kl_row["pred_2050_imr"]),
        },
        "district_risk_tier_counts_2024": district_df["risk_tier"].value_counts().to_dict(),
        "policy_engine_monotone_12_levers": artifacts.get("policy_engine_metrics", {}),
        "diagnostics_audit_by_horizon": lh["diagnostics_audit_df"].to_dict(orient="records"),
        "sdg_milestones_india": (
            sdg_df[sdg_df["state"] == "India"].iloc[0].to_dict()
            if sdg_df is not None and not sdg_df[sdg_df["state"] == "India"].empty
            else {}
        ),
        "rural_urban_equity_india": (
            equity_df[equity_df["state"] == "India"].iloc[0].to_dict()
            if equity_df is not None and not equity_df[equity_df["state"] == "India"].empty
            else {}
        ),
        "top_10_features": artifacts["importance_df"].head(10).to_dict(orient="records"),
    }

    (metrics_dir / "evaluation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
