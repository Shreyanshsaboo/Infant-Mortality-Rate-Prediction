"""Generate NFHS-6 state and district predictions, external SRS validation, and evaluation reports."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error

from imr_predictor.config import (
    DISTRICT_BASE_FEATURES,
    METRICS_DIR,
    PREDICTIONS_DIR,
    STATE_BASE_FEATURES,
    TARGET_IMR,
    TARGET_U5MR,
    assign_risk_tier,
)
from imr_predictor.data_pipeline import load_srs_reference
from imr_predictor.modeling import compute_local_attributions, predict_with_intervals


def _assign_data_reliability(small_sample_ratio: float, missing_count: int) -> str:
    if small_sample_ratio < 0.15 and missing_count <= 2:
        return "High"
    if small_sample_ratio < 0.35 and missing_count <= 5:
        return "Medium"
    return "Low"


def generate_state_predictions(
    panel_df: pd.DataFrame,
    state_imr_bundle: dict[str, Any],
    state_u5mr_bundle: dict[str, Any],
    srs_df: pd.DataFrame,
    save_path: Path = PREDICTIONS_DIR / "nfhs6_state_imr_predictions.csv",
) -> pd.DataFrame:
    """Predict NFHS-6 IMR & U5MR (with 90% PIs) for All-India and all 35 States/UTs."""
    n6 = panel_df[panel_df["round"] == "NFHS-6"].copy().reset_index(drop=True)
    n5 = panel_df[panel_df["round"] == "NFHS-5"][["state", "area", TARGET_IMR, TARGET_U5MR]].rename(
        columns={
            TARGET_IMR: "nfhs5_actual_imr",
            TARGET_U5MR: "nfhs5_actual_u5mr",
        }
    )

    imr_pred, imr_low, imr_high = predict_with_intervals(state_imr_bundle, n6)
    u5_pred, u5_low, u5_high = predict_with_intervals(state_u5mr_bundle, n6)

    out = pd.DataFrame(
        {
            "state": n6["state"],
            "area": n6["area"],
            "nfhs6_pred_imr": np.round(imr_pred, 2),
            "nfhs6_imr_lower90": np.round(imr_low, 2),
            "nfhs6_imr_upper90": np.round(imr_high, 2),
            "nfhs6_pred_u5mr": np.round(u5_pred, 2),
            "nfhs6_u5mr_lower90": np.round(u5_low, 2),
            "nfhs6_u5mr_upper90": np.round(u5_high, 2),
        }
    )
    out = out.merge(n5, on=["state", "area"], how="left")
    out["imr_change_vs_nfhs5"] = np.round(out["nfhs6_pred_imr"] - out["nfhs5_actual_imr"], 2)

    # Merge SRS reference (published at Total level)
    out = out.merge(srs_df[["state", "srs_reference_imr"]], on="state", how="left")
    out.loc[out["area"] != "Total", "srs_reference_imr"] = np.nan

    # Compute local drivers for each NFHS-6 row using Monte-Carlo Shapley
    model = state_imr_bundle["model"]
    X_ref = state_imr_bundle["X_ref"]
    feat_names = state_imr_bundle["feature_names"]
    exclude_meta = {"is_rural", "is_urban", "survey_year"}

    risk_1, risk_2, prot_1 = [], [], []
    for idx in range(len(n6)):
        _, _, contribs = compute_local_attributions(
            model,
            X_ref,
            n6.iloc[idx],
            feat_names,
            n_samples=35,
            seed=100 + idx,
        )
        filtered = {k: v for k, v in contribs.items() if k not in exclude_meta}
        sorted_risk = sorted(filtered.items(), key=lambda kv: kv[1], reverse=True)
        sorted_prot = sorted(filtered.items(), key=lambda kv: kv[1])
        risk_1.append(f"{sorted_risk[0][0]} ({sorted_risk[0][1]:+.2f})")
        risk_2.append(f"{sorted_risk[1][0]} ({sorted_risk[1][1]:+.2f})")
        prot_1.append(f"{sorted_prot[0][0]} ({sorted_prot[0][1]:+.2f})")

    out["top_risk_driver_1"] = risk_1
    out["top_risk_driver_2"] = risk_2
    out["top_protective_driver"] = prot_1

    # Append all NFHS-6 base features for dashboard & simulator baselines
    for feat in STATE_BASE_FEATURES:
        out[feat] = np.round(n6[feat].to_numpy(dtype=float), 2)

    # Order columns cleanly
    front_cols = [
        "state",
        "area",
        "nfhs5_actual_imr",
        "nfhs6_pred_imr",
        "nfhs6_imr_lower90",
        "nfhs6_imr_upper90",
        "imr_change_vs_nfhs5",
        "nfhs5_actual_u5mr",
        "nfhs6_pred_u5mr",
        "nfhs6_u5mr_lower90",
        "nfhs6_u5mr_upper90",
        "srs_reference_imr",
        "top_risk_driver_1",
        "top_risk_driver_2",
        "top_protective_driver",
    ]
    ordered_cols = front_cols + [c for c in STATE_BASE_FEATURES if c not in front_cols]
    out = out[ordered_cols].sort_values(["area", "nfhs6_pred_imr"], ascending=[True, False]).reset_index(drop=True)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(save_path, index=False)
    return out


def generate_district_estimates(
    district_n6: pd.DataFrame,
    district_n5: pd.DataFrame,
    district_bundle: dict[str, Any],
    importance_df: pd.DataFrame,
    save_path: Path = PREDICTIONS_DIR / "nfhs6_district_imr_estimates.csv",
) -> pd.DataFrame:
    """Estimate NFHS-6 and NFHS-5 IMR across ~714 districts with risk tiers & reliability flags."""
    n6_pred, n6_low, n6_high = predict_with_intervals(district_bundle, district_n6)

    # Compute NFHS-5 model-estimated IMR where boundary_change_single_round == False & sufficient data
    n5_pred, _, _ = predict_with_intervals(district_bundle, district_n5)
    valid_n5_mask = (
        (~district_n5["boundary_change_single_round"].astype(bool))
        & (district_n5["missing_feature_count"] <= 6)
    )
    n5_est = np.where(valid_n5_mask, np.round(n5_pred, 2), np.nan)
    est_change = np.where(valid_n5_mask, np.round(n6_pred - n5_pred, 2), np.nan)

    # Fast, deterministic district top-risk driver using standardized deviations weighted by log elasticity
    X_ref = district_bundle["X_ref"]
    ref_means = X_ref[DISTRICT_BASE_FEATURES].mean()
    ref_stds = X_ref[DISTRICT_BASE_FEATURES].std().replace(0.0, 1.0)
    elasticity_map = dict(zip(importance_df["feature"], importance_df["log_std_coef"]))

    drivers = []
    for idx in range(len(district_n6)):
        row = district_n6.iloc[idx]
        best_feat = "N/A"
        best_score = -np.inf
        for feat in DISTRICT_BASE_FEATURES:
            val = row[feat]
            if pd.isna(val):
                continue
            z = (float(val) - float(ref_means[feat])) / float(ref_stds[feat])
            risk_contrib = z * float(elasticity_map.get(feat, 0.0))
            if risk_contrib > best_score:
                best_score = risk_contrib
                best_feat = feat
        drivers.append(best_feat)

    out = pd.DataFrame(
        {
            "state": district_n6["state"],
            "district": district_n6["district"],
            "nfhs6_est_imr": np.round(n6_pred, 2),
            "nfhs6_imr_lower90": np.round(n6_low, 2),
            "nfhs6_imr_upper90": np.round(n6_high, 2),
            "nfhs5_est_imr": n5_est,
            "est_imr_change": est_change,
            "risk_tier": [assign_risk_tier(v) for v in n6_pred],
            "data_reliability": [
                _assign_data_reliability(float(r), int(m))
                for r, m in zip(
                    district_n6["small_sample_flag_ratio"],
                    district_n6["missing_feature_count"],
                )
            ],
            "small_sample_flag_ratio": np.round(district_n6["small_sample_flag_ratio"], 3),
            "boundary_change_single_round": district_n6["boundary_change_single_round"],
            "missing_feature_count": district_n6["missing_feature_count"],
            "top_risk_driver": drivers,
        }
    )

    # Include key interpretable district indicators for filtering/inspection
    key_dist_cols = [
        "ANC: 4+ visits (%)",
        "Institutional births (%)",
        "Children under 5 stunted (%)",
        "Children under 5 underweight (%)",
        "Women (15-49) with 10+ years schooling (%)",
        "Women 20-24 married before age 18 (%)",
        "Child received measles/MCV 1st dose (%)",
    ]
    for c in key_dist_cols:
        if c in district_n6.columns:
            out[c] = np.round(district_n6[c].to_numpy(dtype=float), 1)

    out = out.sort_values("nfhs6_est_imr", ascending=False).reset_index(drop=True)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(save_path, index=False)
    return out


def generate_fusion_forecasts(
    fusion_artifacts: dict[str, Any],
    save_path: Path = PREDICTIONS_DIR / "nfhs6_fusion_imr_forecasts.csv",
) -> pd.DataFrame:
    """Generate 2025 forward IMR forecasts and merge unseen 2024 out-of-time backtest results."""
    bundle = fusion_artifacts["fusion_bundle"]
    model = bundle["model"]
    fcols = bundle["feature_names"]
    f25 = fusion_artifacts["forecast_2025_input_df"].copy().reset_index(drop=True)
    bt24 = fusion_artifacts["backtest_2024_df"][
        ["state", "pred_2024_imr", "residual", "abs_error"]
    ].copy()

    pred_2025 = np.clip(model.predict(f25[fcols]), 0.0, None)
    q90 = np.where(f25["is_major_22"].to_numpy(dtype=bool), bundle["q90_major"], bundle["q90_all"])
    low_2025 = np.clip(pred_2025 - q90, 0.0, None)
    high_2025 = pred_2025 + q90

    out = pd.DataFrame(
        {
            "state": f25["state"],
            "is_major_state": f25["is_major_22"],
            "srs_2024_actual": f25["imr_lag1"],
            "pred_2025_imr": np.round(pred_2025, 2),
            "pred_2025_lower90": np.round(low_2025, 2),
            "pred_2025_upper90": np.round(high_2025, 2),
            "projected_change_2024_to_2025": np.round(pred_2025 - f25["imr_lag1"].to_numpy(dtype=float), 2),
            "risk_tier_2025": [assign_risk_tier(v) for v in pred_2025],
            "pop_m": f25["pop_m"],
        }
    )
    out = out.merge(bt24, on="state", how="left")
    out = out.sort_values("pred_2025_imr", ascending=False).reset_index(drop=True)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(save_path, index=False)
    return out


def save_metrics_and_reports(
    training_artifacts: dict[str, Any],
    state_preds: pd.DataFrame,
    district_preds: pd.DataFrame,
    metrics_dir: Path = METRICS_DIR,
    fusion_artifacts: dict[str, Any] | None = None,
    fusion_forecasts: pd.DataFrame | None = None,
    nfhs5_test_artifacts: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Persist benchmark tables, partial dependence, feature importance, and evaluation_report.json."""
    metrics_dir.mkdir(parents=True, exist_ok=True)

    state_comp = training_artifacts["state_comparison_df"]
    temp_df = training_artifacts["temporal_backtest_df"]
    imp_df = training_artifacts["importance_df"]
    pd_curves = training_artifacts["partial_dependence"]

    state_comp.to_csv(metrics_dir / "model_comparison.csv", index=False)
    temp_df.to_csv(metrics_dir / "temporal_backtest_predictions.csv", index=False)
    imp_df.to_csv(metrics_dir / "feature_importance.csv", index=False)
    (metrics_dir / "partial_dependence.json").write_text(
        json.dumps(pd_curves, indent=2), encoding="utf-8"
    )

    if fusion_artifacts is not None:
        fusion_artifacts["fusion_comparison_df"].to_csv(metrics_dir / "fusion_model_comparison.csv", index=False)
        fusion_artifacts["backtest_2024_df"].to_csv(metrics_dir / "fusion_2024_backtest.csv", index=False)

    if nfhs5_test_artifacts is not None:
        nfhs5_test_artifacts["nfhs5_test_comparison_df"].to_csv(
            metrics_dir / "nfhs5_imr_test_comparison.csv", index=False
        )
        nfhs5_test_artifacts["nfhs5_test_predictions_df"].to_csv(
            metrics_dir / "nfhs5_imr_test_predictions.csv", index=False
        )

    # Post-hoc SRS external comparison on Total (excluding India or including states)
    tot = state_preds[(state_preds["area"] == "Total") & (state_preds["srs_reference_imr"].notna())].copy()
    tot_states = tot[tot["state"] != "India"]
    srs_pearson, _ = pearsonr(tot_states["srs_reference_imr"], tot_states["nfhs6_pred_imr"])
    srs_spearman, _ = spearmanr(tot_states["srs_reference_imr"], tot_states["nfhs6_pred_imr"])
    srs_mae = float(mean_absolute_error(tot_states["srs_reference_imr"], tot_states["nfhs6_pred_imr"]))
    srs_rmse = float(np.sqrt(mean_squared_error(tot_states["srs_reference_imr"], tot_states["nfhs6_pred_imr"])))

    india_row = tot[tot["state"] == "India"].iloc[0]
    win_row = state_comp.iloc[0].to_dict()
    u5_win_row = training_artifacts["u5mr_comparison_df"].iloc[0].to_dict()
    dist_win_row = training_artifacts["district_compat_comparison_df"].iloc[0].to_dict()

    report = {
        "winning_state_imr_model": {
            "model_name": str(win_row["model"]),
            "include_year": bool(win_row["include_year"]),
            "gkf_total_mae": float(win_row["gkf_total_mae"]),
            "gkf_total_rmse": float(win_row["gkf_total_rmse"]),
            "gkf_total_r2": float(win_row["gkf_total_r2"]),
            "gkf_total_spearman": float(win_row["gkf_total_spearman"]),
            "temporal_total_mae": float(win_row["temporal_total_mae"]),
            "temporal_total_rmse": float(win_row["temporal_total_rmse"]),
            "temporal_total_r2": float(win_row["temporal_total_r2"]),
            "temporal_total_wape_pct": float(win_row["temporal_total_wape_pct"]),
            "temporal_total_r2_pct": float(win_row["temporal_total_r2_pct"]),
            "temporal_maj22_wape_pct": float(win_row["temporal_maj22_wape_pct"]),
            "temporal_maj22_r2_pct": float(win_row["temporal_maj22_r2_pct"]),
            "temporal_popwt_wape_pct": float(win_row["temporal_popwt_wape_pct"]),
            "temporal_popwt_r2_pct": float(win_row["temporal_popwt_r2_pct"]),
            "temporal_total_spearman": float(win_row["temporal_total_spearman"]),
            "temporal_total_bias": float(win_row["temporal_total_bias"]),
            "temporal_90pct_pi_coverage": float(training_artifacts["temporal_pi_coverage_90"]),
            "conformal_q90": round(float(training_artifacts["state_imr_bundle"]["conformal_q90"]), 3),
        },
        "survey_year_ablation": {
            "without_year_best": training_artifacts["ablation_no_year_best"],
            "with_year_best": training_artifacts["ablation_with_year_best"],
        },
        "winning_state_u5mr_model": {
            "model_name": str(u5_win_row["model"]),
            "gkf_total_rmse": float(u5_win_row["gkf_total_rmse"]),
            "gkf_total_r2": float(u5_win_row["gkf_total_r2"]),
            "temporal_total_rmse": float(u5_win_row["temporal_total_rmse"]),
            "temporal_total_r2": float(u5_win_row["temporal_total_r2"]),
        },
        "winning_district_compat_model": {
            "model_name": str(dist_win_row["model"]),
            "gkf_total_rmse": float(dist_win_row["gkf_total_rmse"]),
            "gkf_total_r2": float(dist_win_row["gkf_total_r2"]),
            "temporal_total_rmse": float(dist_win_row["temporal_total_rmse"]),
            "temporal_total_r2": float(dist_win_row["temporal_total_r2"]),
        },
        "nfhs6_india_summary": {
            "india_nfhs5_actual_imr": float(india_row["nfhs5_actual_imr"]),
            "india_nfhs6_pred_imr": float(india_row["nfhs6_pred_imr"]),
            "india_nfhs6_imr_lower90": float(india_row["nfhs6_imr_lower90"]),
            "india_nfhs6_imr_upper90": float(india_row["nfhs6_imr_upper90"]),
            "india_nfhs5_actual_u5mr": float(india_row["nfhs5_actual_u5mr"]),
            "india_nfhs6_pred_u5mr": float(india_row["nfhs6_pred_u5mr"]),
            "india_srs_reference_imr": float(india_row["srs_reference_imr"]),
            "surveyed_states_count": int(len(tot_states)),
            "surveyed_districts_count": int(len(district_preds)),
        },
        "external_srs_benchmark_states": {
            "n_states": int(len(tot_states)),
            "pearson_r": round(float(srs_pearson), 4),
            "spearman_rho": round(float(srs_spearman), 4),
            "mae_vs_srs": round(srs_mae, 3),
            "rmse_vs_srs": round(srs_rmse, 3),
        },
        "district_risk_tier_counts": district_preds["risk_tier"].value_counts().to_dict(),
        "top_10_features": imp_df.head(10).to_dict(orient="records"),
    }

    if fusion_artifacts is not None:
        fb = fusion_artifacts["fusion_bundle"]
        fc = fusion_artifacts["fusion_comparison_df"].set_index("model")
        naive_m = fc.loc["Naive_Persistence"].to_dict()
        ar2_m = fc.loc["LagOnly_AR2"].to_dict()
        oot_m = fb["oot_2024_metrics"]
        national_2025 = None
        if fusion_forecasts is not None and not fusion_forecasts.empty:
            national_2025 = round(
                float(np.average(fusion_forecasts["pred_2025_imr"], weights=fusion_forecasts["pop_m"])), 2
            )
        report["track1_fusion_forecaster"] = {
            "model_name": fb["model_name"],
            "n_training_rows": fb.get("n_training_rows"),
            "panel_years": fb.get("panel_years"),
            "causal_cv_2021_2023": fb.get("causal_cv_2021_2023"),
            "out_of_time_2024_major22": oot_m,
            "oot_2024_pi_coverage_90": fb["oot_2024_pi_coverage_90"],
            "loso_cv_major22": fb["loso_major_metrics"],
            "loso_cv_all34": fb["loso_all34_metrics"],
            "baselines_2024": {
                "Naive_Persistence": naive_m,
                "LagOnly_AR2": ar2_m,
            },
            "india_pop_weighted_2025_forecast": national_2025,
        }

    if nfhs5_test_artifacts is not None:
        report["nfhs5_imr_test_benchmark"] = nfhs5_test_artifacts["nfhs5_test_summary"]

    (metrics_dir / "evaluation_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report
