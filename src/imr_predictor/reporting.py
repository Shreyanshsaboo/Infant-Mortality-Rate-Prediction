"""Generate publication-grade evaluation and prediction figures."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from imr_predictor.config import FIGURES_DIR, TARGET_IMR

sns.set_theme(style="whitegrid", context="notebook")


def generate_all_figures(
    comp_df: pd.DataFrame,
    temporal_df: pd.DataFrame,
    state_preds: pd.DataFrame,
    imp_df: pd.DataFrame,
    district_preds: pd.DataFrame,
    winning_model_name: str,
    figures_dir: Path = FIGURES_DIR,
    fusion_comp_df: pd.DataFrame | None = None,
    backtest_2024_df: pd.DataFrame | None = None,
) -> list[Path]:
    """Generate 6 publication-quality PNG charts and return their file paths."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    # 1. Model comparison (Temporal RMSE vs GroupKFold RMSE)
    fig, ax = plt.subplots(figsize=(10, 5.5))
    plot_comp = comp_df.sort_values("composite_score", ascending=True)
    y_pos = np.arange(len(plot_comp))
    h = 0.36
    ax.barh(y_pos - h / 2, plot_comp["temporal_total_rmse"], height=h, label="Temporal Backtest RMSE (NFHS-3/4 -> NFHS-5)", color="#1f77b4")
    ax.barh(y_pos + h / 2, plot_comp["gkf_total_rmse"], height=h, label="5-Fold GroupKFold RMSE (State-Grouped)", color="#ff7f0e")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(plot_comp["model"])
    ax.invert_yaxis()
    ax.set_xlabel("RMSE (Infant deaths per 1,000 live births)")
    ax.set_title("Model Benchmark: State-Grouped CV vs Forward Temporal Backtest (Total Stratum)")
    ax.legend(loc="lower right")
    plt.tight_layout()
    p1 = figures_dir / "01_model_comparison.png"
    fig.savefig(p1, dpi=180)
    plt.close(fig)
    saved.append(p1)

    # 2. Temporal backtest actual vs predicted (NFHS-5 Total)
    t_sub = temporal_df[
        (temporal_df["model"] == winning_model_name) & (temporal_df["area"] == "Total")
    ].copy()
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    ax.scatter(t_sub[TARGET_IMR], t_sub["predicted"], s=65, alpha=0.85, color="#1f77b4", edgecolors="white")
    lims = [
        0,
        max(t_sub[TARGET_IMR].max(), t_sub["predicted"].max()) * 1.1,
    ]
    ax.plot(lims, lims, "--", color="#d62728", linewidth=1.5, label="Perfect Calibration (y = x)")
    t_sub["abs_err"] = (t_sub["predicted"] - t_sub[TARGET_IMR]).abs()
    for _, r in t_sub.nlargest(6, "abs_err").iterrows():
        ax.annotate(r["state"], (r[TARGET_IMR], r["predicted"]), fontsize=8, xytext=(4, 4), textcoords="offset points")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("Actual NFHS-5 IMR (per 1,000 live births)")
    ax.set_ylabel(f"Predicted NFHS-5 IMR ({winning_model_name})")
    ax.set_title("Out-of-Time Backtest (Trained on NFHS-3 & NFHS-4 -> Tested on NFHS-5)")
    ax.legend()
    plt.tight_layout()
    p2 = figures_dir / "02_temporal_backtest_nfhs5.png"
    fig.savefig(p2, dpi=180)
    plt.close(fig)
    saved.append(p2)

    # 3. NFHS-6 State IMR Rankings with 90% PIs & NFHS-5 comparison
    st = state_preds[(state_preds["area"] == "Total") & (state_preds["state"] != "India")].sort_values(
        "nfhs6_pred_imr", ascending=True
    )
    fig, ax = plt.subplots(figsize=(10, 10.5))
    y_idx = np.arange(len(st))
    err_low = np.maximum(st["nfhs6_pred_imr"] - st["nfhs6_imr_lower90"], 0)
    err_high = np.maximum(st["nfhs6_imr_upper90"] - st["nfhs6_pred_imr"], 0)
    ax.errorbar(
        st["nfhs6_pred_imr"],
        y_idx,
        xerr=[err_low, err_high],
        fmt="o",
        color="#0d6efd",
        ecolor="#9ec5fe",
        elinewidth=2.5,
        capsize=3,
        label="NFHS-6 Predicted IMR (90% PI)",
    )
    valid_n5 = st[st["nfhs5_actual_imr"].notna()]
    ax.scatter(
        valid_n5["nfhs5_actual_imr"],
        y_idx[st["nfhs5_actual_imr"].notna()],
        marker="D",
        s=32,
        color="#6c757d",
        alpha=0.8,
        label="NFHS-5 Actual IMR",
    )
    ax.set_yticks(y_idx)
    ax.set_yticklabels(st["state"], fontsize=9)
    ax.set_xlabel("Infant Mortality Rate (per 1,000 live births)")
    ax.set_title("NFHS-6 (2023-24) Predicted IMR Across 35 Indian States/UTs vs NFHS-5 Actual")
    ax.legend(loc="lower right")
    plt.tight_layout()
    p3 = figures_dir / "03_nfhs6_state_imr_rankings.png"
    fig.savefig(p3, dpi=180)
    plt.close(fig)
    saved.append(p3)

    # 4. Top 15 Feature Importance (OOF Permutation RMSE Impact)
    top_imp = imp_df.head(15).iloc[::-1]
    colors = ["#d62728" if "Risk" in d else "#198754" for d in top_imp["direction"]]
    fig, ax = plt.subplots(figsize=(10, 6.5))
    ax.barh(top_imp["feature"], top_imp["rmse_importance_mean"], xerr=top_imp["rmse_importance_std"], color=colors, alpha=0.88)
    ax.set_xlabel("Out-of-Fold Permutation Importance (RMSE Increase when Permuted)")
    ax.set_title("Top 15 IMR Predictors (Red = Risk Factor, Green = Protective Factor)")
    plt.tight_layout()
    p4 = figures_dir / "04_feature_importance_drivers.png"
    fig.savefig(p4, dpi=180)
    plt.close(fig)
    saved.append(p4)

    # 5. NFHS-6 Predicted IMR vs External SRS Benchmark
    srs_sub = state_preds[(state_preds["area"] == "Total") & (state_preds["state"] != "India") & (state_preds["srs_reference_imr"].notna())].copy()
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    ax.scatter(srs_sub["srs_reference_imr"], srs_sub["nfhs6_pred_imr"], s=65, color="#6f42c1", alpha=0.85, edgecolors="white")
    max_v = max(srs_sub["srs_reference_imr"].max(), srs_sub["nfhs6_pred_imr"].max()) * 1.1
    ax.plot([0, max_v], [0, max_v], "--", color="#6c757d", label="y = x reference")
    for _, r in srs_sub.nlargest(7, "nfhs6_pred_imr").iterrows():
        ax.annotate(r["state"], (r["srs_reference_imr"], r["nfhs6_pred_imr"]), fontsize=8, xytext=(4, 4), textcoords="offset points")
    ax.set_xlim(0, max_v)
    ax.set_ylim(0, max_v)
    ax.set_xlabel("Official SRS (2023-24) State IMR Benchmark")
    ax.set_ylabel("Model-Predicted NFHS-6 State IMR")
    ax.set_title("External Consistency Check: NFHS-6 Predictions vs SRS Benchmarks")
    ax.legend()
    plt.tight_layout()
    p5 = figures_dir / "05_nfhs6_vs_srs_benchmark.png"
    fig.savefig(p5, dpi=180)
    plt.close(fig)
    saved.append(p5)

    # 6. District Risk Tier & IMR Distribution
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].hist(district_preds["nfhs6_est_imr"], bins=28, color="#0dcaf0", edgecolor="#055160", alpha=0.85)
    axes[0].axvline(district_preds["nfhs6_est_imr"].median(), color="#d62728", linestyle="--", label=f"Median: {district_preds['nfhs6_est_imr'].median():.1f}")
    axes[0].set_title(f"Distribution of NFHS-6 Estimated IMR ({len(district_preds)} Districts)")
    axes[0].set_xlabel("Estimated District IMR (per 1,000 live births)")
    axes[0].set_ylabel("Number of Districts")
    axes[0].legend()

    tier_order = ["Low (<15)", "Moderate (15-25)", "High (25-35)", "Critical (>=35)"]
    tier_counts = district_preds["risk_tier"].value_counts().reindex(tier_order, fill_value=0)
    tier_colors = ["#198754", "#ffc107", "#fd7e14", "#dc3545"]
    axes[1].bar(tier_counts.index, tier_counts.values, color=tier_colors, edgecolor="#333333", alpha=0.9)
    for i, v in enumerate(tier_counts.values):
        axes[1].text(i, v + 5, str(v), ha="center", fontweight="bold")
    axes[1].set_title("Districts by NFHS-6 IMR Risk Tier")
    axes[1].set_ylabel("Number of Districts")
    axes[1].tick_params(axis="x", rotation=15)

    plt.tight_layout()
    p6 = figures_dir / "06_district_risk_distribution.png"
    fig.savefig(p6, dpi=180)
    plt.close(fig)
    saved.append(p6)

    # 7. Track 1 Multi-Source Fusion 2024 Out-of-Time Validation & Baseline Comparison
    if fusion_comp_df is not None and backtest_2024_df is not None:
        fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
        bt = backtest_2024_df.copy()
        axes[0].errorbar(
            bt["actual_2024_imr"],
            bt["pred_2024_imr"],
            yerr=[
                np.maximum(bt["pred_2024_imr"] - bt["lower_90"], 0),
                np.maximum(bt["upper_90"] - bt["pred_2024_imr"], 0),
            ],
            fmt="o",
            color="#0d6efd",
            ecolor="#9ec5fe",
            elinewidth=1.8,
            capsize=3,
            label="Unseen 2024 Prediction (90% CI)",
        )
        max_lim = max(bt["actual_2024_imr"].max(), bt["pred_2024_imr"].max()) * 1.12
        axes[0].plot([0, max_lim], [0, max_lim], "--", color="#dc3545", linewidth=1.4, label="Perfect Fit (y = x)")
        for _, r in bt.nlargest(5, "abs_error").iterrows():
            axes[0].annotate(r["state"], (r["actual_2024_imr"], r["pred_2024_imr"]), fontsize=8, xytext=(4, 4), textcoords="offset points")
        axes[0].set_xlim(0, max_lim)
        axes[0].set_ylim(0, max_lim)
        axes[0].set_xlabel("Official 2024 IMR (per 1,000 live births)")
        axes[0].set_ylabel("Predicted 2024 IMR (NFHS-6 + SRS Fusion)")
        axes[0].set_title("Track 1 Out-of-Time Validation (Train <=2023 -> Test Unseen 2024)")
        axes[0].legend(loc="upper left", fontsize=8)

        show_models = fusion_comp_df.head(6).iloc[::-1]
        y_pos = np.arange(len(show_models))
        h = 0.27
        axes[1].barh(y_pos - h, show_models["unwt_wape_acc_pct"], height=h, color="#198754", label="Unweighted WAPE Accuracy (%)")
        axes[1].barh(y_pos, show_models["unwt_r2_pct"], height=h, color="#0d6efd", label="Unweighted R² (%)")
        axes[1].barh(y_pos + h, show_models["popwt_r2_pct"], height=h, color="#6f42c1", label="Pop-Weighted R² (%)")
        axes[1].axvline(95.0, color="#fd7e14", linestyle="--", linewidth=1.2, label="95% Target")
        axes[1].axvline(98.0, color="#dc3545", linestyle="--", linewidth=1.2, label="98% R² Milestone")
        axes[1].set_yticks(y_pos)
        axes[1].set_yticklabels(show_models["model"], fontsize=8)
        axes[1].set_xlim(90, 100)
        axes[1].set_xlabel("Accuracy (%)")
        axes[1].set_title("Unseen 2024 Out-of-Time Accuracy (%) vs Baselines")
        axes[1].legend(loc="lower right", fontsize=7.5)

        plt.tight_layout()
        p7 = figures_dir / "07_fusion_2024_out_of_time_backtest.png"
        fig.savefig(p7, dpi=180)
        plt.close(fig)
        saved.append(p7)

    return saved
