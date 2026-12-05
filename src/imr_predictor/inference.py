"""Generate 80-year coherent state trajectories (1971-2050), Fay-Herriot 714-district estimates, and v7.0 reports."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from imr_predictor.config import (
    ALL_INDIA_STATES_36,
    CONFOUNDED_PROXY_FEATURES,
    MAX_SUPPORTED_YEAR,
    METRICS_DIR,
    MIN_SUPPORTED_YEAR,
    MODEL_VERSION,
    NFHS4_START_YEAR,
    PREDICTIONS_DIR,
    STATE_CLEAN_BASE_FEATURES,
)
from imr_predictor.modeling import compute_local_attributions
from imr_predictor.models.unified import UnifiedIMRModel, _json_sanitize


def generate_unified_state_predictions(
    model: UnifiedIMRModel,
    trajectory_80yr_path: Path = PREDICTIONS_DIR / "unified_state_imr_1971_2050.csv",
    trajectory_nfhs4_path: Path = PREDICTIONS_DIR / "unified_state_imr_2015_2050.csv",
    summary_path: Path = PREDICTIONS_DIR / "nfhs6_state_imr_predictions.csv",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate full 1971-2050 coherent NMR/IMR/U5MR trajectories and state milestone summary."""
    tot_80yr = model.predict_all_states(
        years=range(MIN_SUPPORTED_YEAR, MAX_SUPPORTED_YEAR + 1),
        areas=("Total",),
        include_india=True,
    )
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

    states = ["India"] + list(ALL_INDIA_STATES_36)
    areas = ("Total", "Rural", "Urban")
    exclude_meta = {"is_rural", "is_urban"} | set(CONFOUNDED_PROXY_FEATURES)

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
                "pred_2024_nmr": float(r24.get("pred_nmr", np.nan)),
                "pred_2024_pnmr": float(r24.get("pred_pnmr", np.nan)),
                "pred_2024_u5mr": float(r24.get("pred_u5mr", np.nan)),
                "neonatal_share_2024_pct": float(r24.get("neonatal_share_pct", np.nan)),
                "official_srs_2024": r24["official_srs_imr"],
                "pred_2025_imr": float(r25["pred_imr"]),
                "lower90_2025": float(r25["lower_90"]),
                "upper90_2025": float(r25["upper_90"]),
                "pred_2026_imr": float(r26["pred_imr"]),
                "lower90_2026": float(r26["lower_90"]),
                "upper90_2026": float(r26["upper_90"]),
                "pred_2030_imr": float(r30["pred_imr"]),
                "pred_2030_nmr": float(r30.get("pred_nmr", np.nan)),
                "pred_2030_u5mr": float(r30.get("pred_u5mr", np.nan)),
                "pred_2035_imr": float(r35["pred_imr"]),
                "pred_2040_imr": float(r40["pred_imr"]),
                "pred_2050_imr": float(r50["pred_imr"]),
                "pred_2050_nmr": float(r50.get("pred_nmr", np.nan)),
                "pred_2050_u5mr": float(r50.get("pred_u5mr", np.nan)),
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
            for feat in STATE_CLEAN_BASE_FEATURES:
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
    """Generate Fay-Herriot shrunk, population-weighted reconciled coherent NMR/IMR/U5MR for all 714 districts."""
    d24 = model.predict_all_districts(year=2024).rename(
        columns={
            "parent_state_imr": "parent_state_2024_imr",
            "unified_est_imr": "est_imr_2024",
            "imr_lower90": "lower90_2024",
            "imr_upper90": "upper90_2024",
            "est_nmr": "est_nmr_2024",
            "est_pnmr": "est_pnmr_2024",
            "est_u5mr": "est_u5mr_2024",
            "est_imr_change_vs_2020": "change_2020_to_2024",
        }
    ).drop(columns=["year"])

    merged = d24.copy()
    for yr in (2025, 2026, 2030, 2040, 2050):
        dy = model.predict_all_districts(year=yr)[
            ["state", "district", "unified_est_imr", "imr_lower90", "imr_upper90", "est_nmr", "est_u5mr"]
        ].rename(
            columns={
                "unified_est_imr": f"est_imr_{yr}",
                "imr_lower90": f"lower90_{yr}",
                "imr_upper90": f"upper90_{yr}",
                "est_nmr": f"est_nmr_{yr}",
                "est_u5mr": f"est_u5mr_{yr}",
            }
        )
        merged = merged.merge(dy, on=["state", "district"], how="left")

    merged["change_2024_to_2050"] = np.round(merged["est_imr_2050"] - merged["est_imr_2024"], 2)

    front = [
        "state",
        "district",
        "est_pop_2024",
        "parent_state_2024_imr",
        "est_imr_2024",
        "lower90_2024",
        "upper90_2024",
        "est_nmr_2024",
        "est_pnmr_2024",
        "est_u5mr_2024",
        "neonatal_share_pct",
        "est_imr_2025",
        "est_imr_2026",
        "est_imr_2030",
        "est_imr_2040",
        "est_imr_2050",
        "lower90_2050",
        "upper90_2050",
        "est_nmr_2050",
        "est_u5mr_2050",
        "ecological_ratio",
        "fay_herriot_shrinkage_weight",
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
    ordered = [c for c in front if c in merged.columns] + [c for c in merged.columns if c not in front]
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
    """Generate 3-scenario coherent trajectories, official UN SDG 3.2 milestones & Rural-Urban equity."""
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
    """Export top highest-leverage actionable public-health interventions with 90% CIs across India & 36 States/UTs."""
    frames = [
        model.recommend_top_interventions(st, year=2024, area="Total", step_pp=10.0, top_k=top_k)
        for st in ["India"] + list(ALL_INDIA_STATES_36)
    ]
    out_df = pd.concat(frames, ignore_index=True)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(save_path, index=False)
    return out_df


def save_unified_metrics_and_reports(
    model: UnifiedIMRModel,
    artifacts: dict[str, Any],
    state_summary_df: pd.DataFrame,
    district_df: pd.DataFrame,
    sdg_df: pd.DataFrame | None = None,
    equity_df: pd.DataFrame | None = None,
    metrics_dir: Path = METRICS_DIR,
) -> dict[str, Any]:
    """Persist short-horizon + 54-year long-horizon benchmark CSVs, explainability, and v7.0 evaluation_report.json."""
    metrics_dir.mkdir(parents=True, exist_ok=True)
    ts = artifacts["training_summary"]

    artifacts["h1_comparison_df"].to_csv(metrics_dir / "unified_h1_model_comparison.csv", index=False)
    artifacts["h2_comparison_df"].to_csv(metrics_dir / "unified_h2_model_comparison.csv", index=False)
    artifacts["structural_comparison_df"].to_csv(metrics_dir / "unified_structural_comparison.csv", index=False)
    artifacts["backtest_2024_all34_df"].to_csv(metrics_dir / "unified_2024_backtest_all34.csv", index=False)
    artifacts["backtest_2024_h2_df"].to_csv(metrics_dir / "unified_2024_h2_backtest_all34.csv", index=False)

    artifacts["oot_2024_long_horizon_df"].to_csv(metrics_dir / "unified_long_horizon_2024_backtest.csv", index=False)
    artifacts["rolling_state_long_horizon_df"].to_csv(metrics_dir / "unified_rolling_54yr_state_backtest.csv", index=False)
    artifacts["rolling_india_54yr_df"].to_csv(metrics_dir / "unified_rolling_54yr_india_backtest.csv", index=False)
    artifacts["diagnostics_audit_df"].to_csv(metrics_dir / "unified_diagnostics_audit.csv", index=False)
    artifacts["backtest_25yr_1999_to_2024_df"].to_csv(metrics_dir / "unified_backtest_25yr_1999_to_2024.csv", index=False)
    artifacts["backtest_20yr_2004_to_2024_df"].to_csv(metrics_dir / "unified_backtest_20yr_2004_to_2024.csv", index=False)
    artifacts["backtest_nfhs4_2015_to_2024_df"].to_csv(metrics_dir / "unified_backtest_nfhs4_2015_to_2024.csv", index=False)

    artifacts["feature_importance_df"].to_csv(metrics_dir / "feature_importance.csv", index=False)
    (metrics_dir / "partial_dependence.json").write_text(
        json.dumps(_json_sanitize(model.partial_dependence), indent=2), encoding="utf-8"
    )

    tot = state_summary_df[state_summary_df["area"] == "Total"].copy()
    india_row = tot[tot["state"] == "India"].iloc[0]
    states_tot = tot[tot["state"] != "India"].copy()
    srs_matched = states_tot[states_tot["official_srs_2024"].notna()]
    srs_r, _ = pearsonr(srs_matched["official_srs_2024"], srs_matched["pred_2024_imr"])
    srs_rho, _ = spearmanr(srs_matched["official_srs_2024"], srs_matched["pred_2024_imr"])

    h1_comp_idx = artifacts["h1_comparison_df"].set_index("model")
    h2_comp_idx = artifacts["h2_comparison_df"].set_index("model")

    up_row = states_tot[states_tot["state"] == "Uttar Pradesh"].iloc[0]
    kl_row = states_tot[states_tot["state"] == "Kerala"].iloc[0]
    mp_row = states_tot[states_tot["state"] == "Madhya Pradesh"].iloc[0]
    br_row = states_tot[states_tot["state"] == "Bihar"].iloc[0]

    # Exact population-weighted parent-state reconciliation check
    parent_map = states_tot.set_index("state")["pred_2024_imr"].to_dict()
    popwt_gaps = []
    for st, grp in district_df.groupby("state"):
        if st in parent_map:
            wm = float(np.average(grp["est_imr_2024"].to_numpy(dtype=float), weights=grp["est_pop_2024"].to_numpy(dtype=float)))
            popwt_gaps.append(abs(wm - float(parent_map[st])))
    max_reconcile_gap_popwt = float(max(popwt_gaps)) if popwt_gaps else 0.0

    lh_oot_idx = artifacts["oot_2024_long_horizon_df"].set_index("horizon_years")
    lh_ind_idx = artifacts["rolling_india_54yr_df"].set_index("horizon_years")

    report: dict[str, Any] = {
        "unified_model_overview": {
            "model_version": MODEL_VERSION,
            "artifact_path": "outputs/models/unified_v7",
            "canonical_scale": "India Official Annual SRS-Harmonized IMR with Coherent NMR <= IMR <= U5MR (deaths per 1,000 live births)",
            "supported_years": [MIN_SUPPORTED_YEAR, MAX_SUPPORTED_YEAR],
            "nfhs4_start_year": NFHS4_START_YEAR,
            "states_covered": int(len(states_tot)),
            "districts_covered": int(len(district_df)),
            "strict_forecasting_alignment": "NFHS-3(2007), NFHS-4(2017), NFHS-5(2021), NFHS-6(2025) strictly <= origin_year",
            "components": {
                "dynamic_h1_refiner": ts["selected_h1_model"],
                "dynamic_h2_refiner": ts["selected_h2_model"],
                "long_horizon_engine": "Hierarchical_StateSpace_B3_PreCutoffTuned_OOSConformal_v7",
                "coherent_mortality_engine": "Coherent_UNIGME_NFHS_NMR_IMR_U5MR_Schedule_v7",
                "policy_engine": "ConfounderControlled_RegimeSpecific_AnscombeSqrt_Monotone_B200Boot_v7",
                "structural_state_core": ts["selected_structural_model"],
                "structural_district_core": "Clean_District_Ensemble_FayHerriot_PopWeightedRaked_v7",
                "conformal_pi_mode": "Strictly_OOS_PreCutoff_Sqrt_Conformal_NearTerm_ExpandingTemporal_LogExcess_LongHorizon",
            },
            "selected_b3_hyperparameters": ts["selected_b3_hyperparameters"],
            "cross_state_residual_corr": ts["cross_state_residual_corr"],
            "conformal_q90_halfwidths": {k: round(float(v), 3) for k, v in model.conformal_q90.items()},
            "long_horizon_log_excess_q90": ts["horizon_q90_log_excess"],
            "district_parent_state_max_popwt_gap": round(max_reconcile_gap_popwt, 4),
            "district_population_matches": ts.get("district_population_matches", {}),
        },
        "validation_h1_unseen_2024_major22": {
            "description": "Strict Causal 1-Year-Ahead (Train <= 2023 + NFHS-5 -> Untouched 2024, Major-22 States; zero CV overrides)",
            "winner_metrics": ts["h1_oot_2024_major22"],
            "pi_coverage_90": ts["oot_2024_major22_pi_coverage_90"],
            "baselines": {
                "Naive_Persistence": h1_comp_idx.loc["Naive_Persistence"].to_dict(),
                "LagOnly_AR2": h1_comp_idx.loc["LagOnly_AR2"].to_dict(),
            },
        },
        "validation_unified_unseen_2024_all34": {
            "description": "Strict Causal Unified ALL-34 States/UTs Combined Untouched 2024 (h=1 Major-22 + h=2 Smaller-12, NFHS-5 only)",
            "metrics": ts["oot_2024_all34_combined"],
            "pi_coverage_90": ts["oot_2024_all34_pi_coverage_90"],
            "pearson_r_vs_srs_2024": round(float(srs_r), 4),
            "spearman_rho_vs_srs_2024": round(float(srs_rho), 4),
        },
        "validation_h2_unseen_2024": {
            "description": "Strict Causal 2-Year-Ahead (Train <= 2022 + NFHS-5 -> Untouched 2024; zero CV overrides)",
            "winner_metrics": ts["h2_oot_2024_major22"],
            "pi_coverage_90_major22": ts["oot_2024_h2_major22_pi_coverage_90"],
            "baseline_naive_2yr": h2_comp_idx.loc["Naive_2Yr_Persistence"].to_dict(),
        },
        "validation_long_horizon_to_2050": {
            "description": "Strictly Out-of-Time 5-to-25-Year Historical Backtests (Pre-cutoff tuned B3, strictly OOS expanding temporal conformal PIs)",
            "oot_2024_by_horizon": artifacts["oot_2024_long_horizon_df"].to_dict(orient="records"),
            "rolling_54yr_state_panel": artifacts["rolling_state_long_horizon_df"].to_dict(orient="records"),
            "rolling_54yr_all_india": artifacts["rolling_india_54yr_df"].to_dict(orient="records"),
            "headline_25yr_1999_to_2024_states": lh_oot_idx.loc[25].to_dict(),
            "headline_20yr_2004_to_2024_states": lh_oot_idx.loc[20].to_dict(),
            "headline_9yr_nfhs4_2015_to_2024_states": lh_oot_idx.loc[9].to_dict(),
            "headline_25yr_india_54yr_rolling": lh_ind_idx.loc[25].to_dict(),
            "headline_20yr_india_54yr_rolling": lh_ind_idx.loc[20].to_dict(),
            "uniform_peer_b3_ablation": ts["uniform_peer_b3_ablation"],
        },
        "validation_h0_structural_zero_lag": {
            "description": "Contemporaneous Nowcasting Core (Clean Non-Proxy Features, Train <= 2022 -> Untouched 2024, Zero Lags / Zero State IDs)",
            "state_core_metrics": ts["structural_oot_2024_state"],
            "proxy_feature_audit": ts["proxy_feature_audit"],
            "district_core_all34": ts["district_oot_2024_all34"],
            "district_core_major22": ts["district_oot_2024_maj22"],
        },
        "validation_ahs_284_districts": ts.get("ahs_district_validation", {}),
        "validation_coherent_nmr_u5mr": ts.get("coherent_schedule_validation", {}),
        "empirical_convergence_rates": ts.get("empirical_convergence_rates", {}),
        "india_unified_summary": {
            "india_srs_1971": 129.0,
            "india_srs_2000": 68.0,
            "india_pred_2015_nfhs4": float(india_row["pred_2015_imr"]),
            "india_official_srs_2024": float(india_row["official_srs_2024"]),
            "india_pred_2024_imr": float(india_row["pred_2024_imr"]),
            "india_pred_2024_nmr": float(india_row["pred_2024_nmr"]),
            "india_pred_2024_u5mr": float(india_row["pred_2024_u5mr"]),
            "india_2024_lower90": float(india_row["lower90_2024"]),
            "india_2024_upper90": float(india_row["upper90_2024"]),
            "india_pred_2025_imr": float(india_row["pred_2025_imr"]),
            "india_pred_2026_imr": float(india_row["pred_2026_imr"]),
            "india_pred_2030_imr": float(india_row["pred_2030_imr"]),
            "india_pred_2030_nmr": float(india_row["pred_2030_nmr"]),
            "india_pred_2030_u5mr": float(india_row["pred_2030_u5mr"]),
            "india_pred_2035_imr": float(india_row["pred_2035_imr"]),
            "india_pred_2040_imr": float(india_row["pred_2040_imr"]),
            "india_pred_2050_imr": float(india_row["pred_2050_imr"]),
            "india_pred_2050_nmr": float(india_row["pred_2050_nmr"]),
            "india_pred_2050_u5mr": float(india_row["pred_2050_u5mr"]),
            "india_2050_lower90": float(india_row["lower90_2050"]),
            "india_2050_upper90": float(india_row["upper90_2050"]),
            "uttar_pradesh_2015_pred": float(up_row["pred_2015_imr"]),
            "uttar_pradesh_2024_official": float(up_row["official_srs_2024"]),
            "uttar_pradesh_2024_pred": float(up_row["pred_2024_imr"]),
            "uttar_pradesh_2024_nmr": float(up_row["pred_2024_nmr"]),
            "uttar_pradesh_2024_u5mr": float(up_row["pred_2024_u5mr"]),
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
            "kerala_2024_nmr": float(kl_row["pred_2024_nmr"]),
            "kerala_2024_u5mr": float(kl_row["pred_2024_u5mr"]),
            "kerala_2025_pred": float(kl_row["pred_2025_imr"]),
            "kerala_2026_pred": float(kl_row["pred_2026_imr"]),
            "kerala_2030_pred": float(kl_row["pred_2030_imr"]),
            "kerala_2040_pred": float(kl_row["pred_2040_imr"]),
            "kerala_2050_pred": float(kl_row["pred_2050_imr"]),
        },
        "district_risk_tier_counts_2024": district_df["risk_tier"].value_counts().to_dict(),
        "policy_engine_monotone_12_levers": ts.get("policy_engine_fit", {}),
        "diagnostics_audit_by_horizon": artifacts["diagnostics_audit_df"].to_dict(orient="records"),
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
        "top_10_features": artifacts["feature_importance_df"].head(10).to_dict(orient="records"),
    }

    (metrics_dir / "evaluation_report.json").write_text(
        json.dumps(_json_sanitize(report), indent=2), encoding="utf-8"
    )
    return report
