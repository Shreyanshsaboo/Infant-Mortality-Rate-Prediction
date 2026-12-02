"""Generate 6 publication-grade figures for the Single Unified Indian IMR Model (2015-2026)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from imr_predictor.config import FIGURES_DIR

sns.set_theme(style="whitegrid", context="notebook")


def generate_unified_figures(
    artifacts: dict[str, Any],
    state_summary_df: pd.DataFrame,
    district_df: pd.DataFrame,
    figures_dir: Path = FIGURES_DIR,
) -> list[Path]:
    """Generate 6 unified diagnostic & forecasting PNG charts and clean legacy Dual-Track files."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    # Remove stale legacy figure names
    for stale in (
        "01_model_comparison.png",
        "02_temporal_backtest_nfhs5.png",
        "03_nfhs6_state_imr_rankings.png",
        "04_feature_importance_drivers.png",
        "05_nfhs6_vs_srs_benchmark.png",
        "07_fusion_2024_out_of_time_backtest.png",
    ):
        sp = figures_dir / stale
        if sp.exists():
            sp.unlink()

    saved: list[Path] = []

    # 1. Unified Accuracy Overview across h=1, h=2, All-34, and h=0 vs Baselines
    h1_m = artifacts["h1_oot_2024_major22"]
    all34_m = artifacts["oot_2024_all34_combined"]
    h2_m = artifacts["h2_oot_2024_major22"]
    st_m = artifacts["struct_oot_2024_row"]
    h1_comp = artifacts["h1_comparison_df"].set_index("model")
    naive_m = h1_comp.loc["Naive_Persistence"]
    ar2_m = h1_comp.loc["LagOnly_AR2"]

    labels = [
        "Unified 1-Yr Ahead\n(Maj-22, validates 2025)",
        "Unified All-34 Combined\n(Maj-22 h=1 + Small-12 h=2)",
        "Unified 2-Yr Ahead\n(Maj-22, validates 2026)",
        "Unified Zero-Lag Core\n(Maj-22, unseen regions)",
        "Baseline: Lag-Only AR(2)\n(1-Yr Ahead Maj-22)",
        "Baseline: Naive Persistence\n(1-Yr Ahead Maj-22)",
    ]
    r2_vals = [
        float(h1_m["unwt_r2_pct"]),
        float(all34_m["unwt_r2_pct"]),
        float(h2_m["unwt_r2_pct"]),
        float(st_m["oot2024_maj22_r2_pct"]),
        float(ar2_m["unwt_r2_pct"]),
        float(naive_m["unwt_r2_pct"]),
    ]
    wape_vals = [
        float(h1_m["unwt_wape_acc_pct"]),
        float(all34_m["unwt_wape_acc_pct"]),
        float(h2_m["unwt_wape_acc_pct"]),
        float(st_m["oot2024_maj22_wape_pct"]),
        float(ar2_m["unwt_wape_acc_pct"]),
        float(naive_m["unwt_wape_acc_pct"]),
    ]
    pop_r2_vals = [
        float(h1_m["popwt_r2_pct"]),
        float(all34_m["popwt_r2_pct"]),
        float(h2_m["popwt_r2_pct"]),
        float(st_m["oot2024_maj22_popwt_r2_pct"]),
        float(ar2_m["popwt_r2_pct"]),
        float(naive_m["popwt_r2_pct"]),
    ]

    fig, ax = plt.subplots(figsize=(11.5, 5.8))
    y_pos = np.arange(len(labels))
    h = 0.26
    ax.barh(y_pos - h, wape_vals, height=h, color="#198754", label="Unweighted WAPE Accuracy (%)")
    ax.barh(y_pos, r2_vals, height=h, color="#0d6efd", label="Unweighted R² (%)")
    ax.barh(y_pos + h, pop_r2_vals, height=h, color="#6f42c1", label="Population-Weighted R² (%)")
    ax.axvline(95.0, color="#fd7e14", linestyle="--", linewidth=1.2, label="95% High-Accuracy Target")
    ax.axvline(98.0, color="#dc3545", linestyle="--", linewidth=1.2, label="98% R² Milestone")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(75, 100.5)
    ax.set_xlabel("Strictly Out-of-Time Unseen 2024 Accuracy (%)")
    ax.set_title("Single Unified IMR Model: Strictly Out-of-Time Accuracy Across All Horizons (Untouched 2024)")
    ax.legend(loc="lower left", fontsize=8.5)
    plt.tight_layout()
    p1 = figures_dir / "01_unified_model_accuracy_overview.png"
    fig.savefig(p1, dpi=180)
    plt.close(fig)
    saved.append(p1)

    # 2. Unseen 2024 Out-of-Time Backtest across ALL 34 SRS States
    bt34 = artifacts["backtest_2024_all34_df"].copy()
    fig, ax = plt.subplots(figsize=(8.0, 6.8))
    for is_maj, color, lbl in [(True, "#0d6efd", "Major-22 States (h=1, <=2023)"), (False, "#fd7e14", "Smaller-12 States/UTs (h=2, <=2022)")]:
        sub = bt34[bt34["is_major_state"] == is_maj]
        ax.errorbar(
            sub["actual_2024_imr"],
            sub["pred_2024_imr"],
            yerr=[
                np.maximum(sub["pred_2024_imr"] - sub["lower_90"], 0.0),
                np.maximum(sub["upper_90"] - sub["pred_2024_imr"], 0.0),
            ],
            fmt="o",
            color=color,
            ecolor="#b6d4fe" if is_maj else "#ffe69c",
            elinewidth=1.8,
            capsize=3,
            label=lbl,
        )
    max_lim = max(bt34["actual_2024_imr"].max(), bt34["pred_2024_imr"].max()) * 1.12
    ax.plot([0, max_lim], [0, max_lim], "--", color="#dc3545", linewidth=1.4, label="Perfect Calibration (y = x)")
    for _, r in bt34.nlargest(6, "abs_error").iterrows():
        ax.annotate(r["state"], (r["actual_2024_imr"], r["pred_2024_imr"]), fontsize=8, xytext=(4, 4), textcoords="offset points")
    for st_hi in ("Uttar Pradesh", "Kerala", "Madhya Pradesh", "Bihar"):
        hit = bt34[bt34["state"] == st_hi]
        if not hit.empty:
            r = hit.iloc[0]
            ax.annotate(r["state"], (r["actual_2024_imr"], r["pred_2024_imr"]), fontsize=8, fontweight="bold", xytext=(4, -10), textcoords="offset points")
    ax.set_xlim(0, max_lim)
    ax.set_ylim(0, max_lim)
    ax.set_xlabel("Official RGI SRS 2024 IMR (per 1,000 live births)")
    ax.set_ylabel("Unified Model Out-of-Time Predicted 2024 IMR")
    ax.set_title(
        f"Strictly Out-of-Time 2024 Validation (All 34 States: R²={all34_m['unwt_r2_pct']:.2f}%, "
        f"Maj-22 R²={h1_m['unwt_r2_pct']:.2f}%)"
    )
    ax.legend(loc="upper left", fontsize=8.5)
    plt.tight_layout()
    p2 = figures_dir / "02_unseen_2024_backtest_all34.png"
    fig.savefig(p2, dpi=180)
    plt.close(fig)
    saved.append(p2)

    # 3. 2-Year-Ahead Backtest (Train <= 2022 -> Test Unseen 2024; Validates 2026!)
    bt_h2 = artifacts["backtest_2024_h2_df"].copy()
    fig, ax = plt.subplots(figsize=(8.0, 6.8))
    for is_maj, color, lbl in [(True, "#6f42c1", "Major-22 States (2-Yr Horizon)"), (False, "#20c997", "Smaller-12 States/UTs (2-Yr Horizon)")]:
        sub = bt_h2[bt_h2["is_major_state"] == is_maj]
        ax.errorbar(
            sub["actual_2024_imr"],
            sub["pred_2024_h2_imr"],
            yerr=[
                np.maximum(sub["pred_2024_h2_imr"] - sub["lower_90"], 0.0),
                np.maximum(sub["upper_90"] - sub["pred_2024_h2_imr"], 0.0),
            ],
            fmt="o",
            color=color,
            ecolor="#d8c4f8" if is_maj else "#a9ebd9",
            elinewidth=1.6,
            capsize=3,
            label=lbl,
        )
    m2 = max(bt_h2["actual_2024_imr"].max(), bt_h2["pred_2024_h2_imr"].max()) * 1.12
    ax.plot([0, m2], [0, m2], "--", color="#dc3545", linewidth=1.4, label="Perfect Calibration (y = x)")
    for _, r in bt_h2.nlargest(6, "abs_error").iterrows():
        ax.annotate(r["state"], (r["actual_2024_imr"], r["pred_2024_h2_imr"]), fontsize=8, xytext=(4, 4), textcoords="offset points")
    ax.set_xlim(0, m2)
    ax.set_ylim(0, m2)
    ax.set_xlabel("Official RGI SRS 2024 IMR (per 1,000 live births)")
    ax.set_ylabel("Unified Model 2-Year-Ahead Predicted 2024 IMR (from <=2022)")
    ax.set_title(
        f"2-Year-Ahead Validation (Directly Validating 2026): Maj-22 R²={h2_m['unwt_r2_pct']:.2f}%, "
        f"WAPE={h2_m['unwt_wape_acc_pct']:.2f}%"
    )
    ax.legend(loc="upper left", fontsize=8.5)
    plt.tight_layout()
    p3 = figures_dir / "03_unseen_2024_h2_validation.png"
    fig.savefig(p3, dpi=180)
    plt.close(fig)
    saved.append(p3)

    # 4. Unified State/UT IMR Rankings & 2024 -> 2026 Forecast Trajectories (All 36 States/UTs)
    st = state_summary_df[(state_summary_df["area"] == "Total") & (state_summary_df["state"] != "India")].sort_values(
        "pred_2024_imr", ascending=True
    )
    fig, ax = plt.subplots(figsize=(10.5, 10.8))
    y_idx = np.arange(len(st))
    ax.errorbar(
        st["pred_2024_imr"],
        y_idx,
        xerr=[
            np.maximum(st["pred_2024_imr"] - st["lower90_2024"], 0.0),
            np.maximum(st["upper90_2024"] - st["pred_2024_imr"], 0.0),
        ],
        fmt="o",
        color="#0d6efd",
        ecolor="#9ec5fe",
        elinewidth=2.2,
        capsize=3,
        label="2024 Unified Predicted IMR (90% PI)",
    )
    ax.scatter(st["pred_2026_imr"], y_idx, marker="s", s=34, color="#198754", zorder=4, label="2026 Unified Forecast IMR")
    valid_srs = st["official_srs_2024"].notna()
    ax.scatter(
        st.loc[valid_srs, "official_srs_2024"],
        y_idx[valid_srs],
        marker="D",
        s=28,
        color="#dc3545",
        alpha=0.85,
        zorder=5,
        label="Official SRS 2024 Actual",
    )
    ax.set_yticks(y_idx)
    ax.set_yticklabels(st["state"], fontsize=8.8)
    ax.set_xlabel("Canonical Infant Mortality Rate (deaths per 1,000 live births)")
    ax.set_title("Unified IMR Across All 36 Indian States/UTs: 2024 Out-of-Time vs Official SRS & 2026 Forecast")
    ax.legend(loc="lower right", fontsize=8.8)
    plt.tight_layout()
    p4 = figures_dir / "04_india_state_trajectories_2015_2026.png"
    fig.savefig(p4, dpi=180)
    plt.close(fig)
    saved.append(p4)

    # 5. Global OOF Permutation Importance (Canonical Structural Core)
    imp_df = artifacts["importance_df"]
    top_imp = imp_df.head(15).iloc[::-1]
    colors = ["#dc3545" if "Risk" in d else "#198754" for d in top_imp["direction"]]
    fig, ax = plt.subplots(figsize=(10.5, 6.5))
    ax.barh(top_imp["feature"], top_imp["rmse_importance_mean"], xerr=top_imp["rmse_importance_std"], color=colors, alpha=0.88)
    ax.set_xlabel("Out-of-Fold Permutation Importance (Canonical IMR RMSE Increase)")
    ax.set_title("Top 15 Structural IMR Predictors Across India (Red = Risk Factor, Green = Protective)")
    plt.tight_layout()
    p5 = figures_dir / "05_feature_importance_drivers.png"
    fig.savefig(p5, dpi=180)
    plt.close(fig)
    saved.append(p5)

    # 6. Reconciled 714-District Unified IMR Distribution & Risk Tiers (2024)
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.2))
    axes[0].hist(district_df["est_imr_2024"], bins=28, color="#0dcaf0", edgecolor="#055160", alpha=0.88)
    axes[0].axvline(
        district_df["est_imr_2024"].median(),
        color="#dc3545",
        linestyle="--",
        linewidth=1.5,
        label=f"Median: {district_df['est_imr_2024'].median():.1f}",
    )
    axes[0].set_title(f"Unified Canonical 2024 IMR Across {len(district_df)} Districts (Parent-State Reconciled)")
    axes[0].set_xlabel("Estimated District IMR (per 1,000 live births)")
    axes[0].set_ylabel("Number of Districts")
    axes[0].legend()

    tier_order = ["Low (<15)", "Moderate (15-25)", "High (25-35)", "Critical (>=35)"]
    tier_counts = district_df["risk_tier"].value_counts().reindex(tier_order, fill_value=0)
    tier_colors = ["#198754", "#ffc107", "#fd7e14", "#dc3545"]
    axes[1].bar(tier_counts.index, tier_counts.values, color=tier_colors, edgecolor="#333333", alpha=0.9)
    for i, v in enumerate(tier_counts.values):
        axes[1].text(i, v + 5, str(v), ha="center", fontweight="bold")
    axes[1].set_title("714 Indian Districts by 2024 Unified IMR Risk Tier")
    axes[1].set_ylabel("Number of Districts")
    axes[1].tick_params(axis="x", rotation=15)

    plt.tight_layout()
    p6 = figures_dir / "06_district_risk_distribution.png"
    fig.savefig(p6, dpi=180)
    plt.close(fig)
    saved.append(p6)

    return saved
