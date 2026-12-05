"""Generate 11 publication-grade v7.0 figures (100% dynamic, zero hardcoded metrics, true UN SDG 3.2)."""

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

from imr_predictor.config import FIGURES_DIR, MODEL_VERSION, SDG32_NMR_TARGET, SDG32_U5MR_TARGET

sns.set_theme(style="whitegrid", context="notebook")


def generate_unified_figures(
    artifacts: dict[str, Any],
    traj_80yr_df: pd.DataFrame,
    state_summary_df: pd.DataFrame,
    district_df: pd.DataFrame,
    scenarios_df: pd.DataFrame | None = None,
    sdg_df: pd.DataFrame | None = None,
    equity_df: pd.DataFrame | None = None,
    interventions_df: pd.DataFrame | None = None,
    research_results: dict[str, Any] | None = None,
    figures_dir: Path = FIGURES_DIR,
) -> list[Path]:
    """Generate 11 publication-grade PNG charts for the v7.0 Unified Child Mortality Platform."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    for stale in (
        "03_unseen_2024_h2_validation.png",
        "04_india_state_trajectories_2015_2026.png",
        "05_feature_importance_drivers.png",
        "06_district_risk_distribution.png",
        "09_rural_urban_equity_and_v4_ablation.png",
        "10_v5_scientific_evolution_and_policy_leverage.png",
    ):
        sp = figures_dir / stale
        if sp.exists():
            sp.unlink()

    saved: list[Path] = []
    ts = artifacts["training_summary"]
    lh_oot = artifacts["oot_2024_long_horizon_df"]
    lh_ind = artifacts["rolling_india_54yr_df"].set_index("horizon_years")
    diag_df = artifacts["diagnostics_audit_df"].set_index("horizon_years")

    h1_m = ts["h1_oot_2024_major22"]
    all34_m = ts["oot_2024_all34_combined"]
    h2_m = ts["h2_oot_2024_major22"]

    # 1. Multi-Horizon Strictly Out-of-Time Accuracy Curve (1 yr -> 25 yr)
    horizons = [1, 2, 5, 9, 10, 15, 20, 24, 25]
    lh_map = lh_oot.set_index("horizon_years").to_dict(orient="index")
    wape_maj = [float(h1_m["unwt_wape_acc_pct"]), float(h2_m["unwt_wape_acc_pct"])] + [
        float(lh_map[h]["maj_unwt_wape_pct"]) for h in [5, 9, 10, 15, 20, 24, 25]
    ]
    pop_wape = [float(h1_m["popwt_wape_acc_pct"]), float(h2_m["popwt_wape_acc_pct"])] + [
        float(lh_map[h]["maj_popwt_wape_pct"]) for h in [5, 9, 10, 15, 20, 24, 25]
    ]
    naive_wape = [
        float(artifacts["h1_comparison_df"].set_index("model").loc["Naive_Persistence", "unwt_wape_acc_pct"]),
        float(artifacts["h2_comparison_df"].set_index("model").loc["Naive_2Yr_Persistence", "unwt_wape_acc_pct"]),
    ] + [float(lh_map[h]["naive_baseline_wape_pct"]) for h in [5, 9, 10, 15, 20, 24, 25]]

    fig, ax = plt.subplots(figsize=(11.4, 5.6))
    x_pos = np.arange(len(horizons))
    h_to_x = {h: i for i, h in enumerate(horizons)}
    ax.plot(x_pos, pop_wape, "-o", color="#6f42c1", linewidth=2.5, markersize=7, label="Unified Model Pop-Weighted WAPE Accuracy (%)")
    ax.plot(x_pos, wape_maj, "-s", color="#0d6efd", linewidth=2.5, markersize=7, label="Unified Model Unweighted WAPE Accuracy (Major States %)")
    ind_h = [5, 10, 15, 20, 25]
    ind_x = [h_to_x[h] for h in ind_h]
    ind_w = [float(lh_ind.loc[h, "wape_acc_pct"]) for h in ind_h]
    ax.plot(ind_x, ind_w, "--D", color="#198754", linewidth=2.2, markersize=7, label="All-India 54-Yr Rolling National WAPE Accuracy (%)")
    ax.plot(x_pos, naive_wape, ":^", color="#6c757d", linewidth=1.8, markersize=6, label="Naive Persistence Baseline")
    ax.axhline(75.0, color="#dc3545", linestyle="--", linewidth=1.6, label="75% Target Accuracy Threshold")
    for idx_pt, w_pt in enumerate(wape_maj):
        ax.annotate(f"{w_pt:.1f}%", (x_pos[idx_pt], w_pt), xytext=(0, -14), textcoords="offset points", ha="center", va="top", fontsize=8.3, fontweight="bold", color="#084298")
    ax.set_xlabel("Strictly Causal Out-of-Time Forecast Horizon (Years Ahead -> Untouched 2024)")
    ax.set_ylabel("Accuracy (WAPE %)")
    ax.set_ylim(30, 103)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(["1yr\n(2025)", "2yr\n(2026)", "5yr\n(2029)", "9yr\n(NFHS-4)", "10yr\n(2034)", "15yr\n(2039)", "20yr\n(2044)", "24yr\n(2048)", "25yr\n(2049-50)"])
    ax.set_title(f"Unified Child Mortality Platform v{MODEL_VERSION}: Zero-Look-Ahead Out-of-Time Accuracy (1 to 25 Years)")
    ax.legend(loc="lower left", fontsize=8.4)
    plt.tight_layout()
    p1 = figures_dir / "01_unified_model_accuracy_overview.png"
    fig.savefig(p1, dpi=180)
    plt.close(fig)
    saved.append(p1)

    # 2. Unseen 2024 Out-of-Time Backtest across ALL 34 SRS States (Strictly Pre-2024 OOS Conformal PIs)
    bt34 = artifacts["backtest_2024_all34_df"].copy()
    fig, ax = plt.subplots(figsize=(8.0, 6.6))
    for is_maj, color, lbl in [(True, "#0d6efd", "Major-22 States (h=1, <=2023 + NFHS-5)"), (False, "#fd7e14", "Smaller-12 States/UTs (h=2, <=2022 + NFHS-5)")]:
        sub = bt34[bt34["is_major_state"] == is_maj]
        ax.errorbar(
            sub["actual_2024_imr"],
            sub["pred_2024_imr"],
            yerr=[np.maximum(sub["pred_2024_imr"] - sub["lower_90"], 0.0), np.maximum(sub["upper_90"] - sub["pred_2024_imr"], 0.0)],
            fmt="o", color=color, ecolor="#b6d4fe" if is_maj else "#ffe69c", elinewidth=1.8, capsize=3, label=lbl,
        )
    max_lim = max(bt34["actual_2024_imr"].max(), bt34["pred_2024_imr"].max()) * 1.12
    ax.plot([0, max_lim], [0, max_lim], "--", color="#dc3545", linewidth=1.4, label="Perfect Calibration (y = x)")
    for st_hi in ("Uttar Pradesh", "Kerala", "Madhya Pradesh", "Bihar", "Maharashtra", "Tamil Nadu"):
        hit = bt34[bt34["state"] == st_hi]
        if not hit.empty:
            r = hit.iloc[0]
            ax.annotate(r["state"], (r["actual_2024_imr"], r["pred_2024_imr"]), fontsize=8, fontweight="bold", xytext=(4, -10), textcoords="offset points")
    ax.set_xlim(0, max_lim)
    ax.set_ylim(0, max_lim)
    ax.set_xlabel("Official RGI SRS 2024 IMR (per 1,000 live births)")
    ax.set_ylabel("Strict Causal Out-of-Time Predicted 2024 IMR")
    ax.set_title(f"Strict Causal Unseen 2024 Validation (All-34 R2={all34_m['unwt_r2_pct']:.2f}%, Maj-22 R2={h1_m['unwt_r2_pct']:.2f}%)")
    ax.legend(loc="upper left", fontsize=8.4)
    plt.tight_layout()
    p2 = figures_dir / "02_unseen_2024_backtest_all34.png"
    fig.savefig(p2, dpi=180)
    plt.close(fig)
    saved.append(p2)

    # 3. 25-Year (1999 -> 2024) & 20-Year (2004 -> 2024) Strictly Out-of-Time Validation
    bt25 = artifacts["backtest_25yr_1999_to_2024_df"]
    bt20 = artifacts["backtest_20yr_2004_to_2024_df"]
    bt20_maj = bt20[bt20["is_major_state"]]

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.8))
    axes[0].scatter(bt25["actual_2024_imr"], bt25["pred_2024_from_1999"], s=65, color="#6f42c1", alpha=0.88, edgecolors="white")
    lim25 = max(bt25["actual_2024_imr"].max(), bt25["pred_2024_from_1999"].max()) * 1.12
    axes[0].plot([0, lim25], [0, lim25], "--", color="#dc3545", linewidth=1.4, label="Perfect Calibration (y = x)")
    for _, r in bt25.iterrows():
        if r["state"] in {"Uttar Pradesh", "Madhya Pradesh", "Bihar", "Odisha", "Assam", "Rajasthan", "Kerala", "Tamil Nadu", "Maharashtra"}:
            axes[0].annotate(r["state"], (r["actual_2024_imr"], r["pred_2024_from_1999"]), fontsize=7.8, xytext=(4, 3), textcoords="offset points")
    m25 = lh_map[25]
    axes[0].set_xlim(0, lim25)
    axes[0].set_ylim(0, lim25)
    axes[0].set_xlabel("Actual Official RGI SRS 2024 IMR")
    axes[0].set_ylabel("Predicted 2024 IMR (Trained Strictly <= 1999)")
    axes[0].set_title(f"25-Year Horizon (1999 -> 2024, Validates 2050)\nWAPE={m25['maj_unwt_wape_pct']:.1f}% | R2={m25['maj_unwt_r2_pct']:.1f}% | MAE={m25['maj_unwt_mae']:.2f}")
    axes[0].legend(loc="upper left", fontsize=8)

    axes[1].scatter(bt20_maj["actual_2024_imr"], bt20_maj["pred_2024_from_2004"], s=65, color="#198754", alpha=0.88, edgecolors="white")
    lim20 = max(bt20_maj["actual_2024_imr"].max(), bt20_maj["pred_2024_from_2004"].max()) * 1.12
    axes[1].plot([0, lim20], [0, lim20], "--", color="#dc3545", linewidth=1.4, label="Perfect Calibration (y = x)")
    for _, r in bt20_maj.iterrows():
        if r["state"] in {"Uttar Pradesh", "Madhya Pradesh", "Bihar", "Chhattisgarh", "Odisha", "Kerala", "Tamil Nadu", "Maharashtra", "West Bengal"}:
            axes[1].annotate(r["state"], (r["actual_2024_imr"], r["pred_2024_from_2004"]), fontsize=7.8, xytext=(4, 3), textcoords="offset points")
    m20 = lh_map[20]
    axes[1].set_xlim(0, lim20)
    axes[1].set_ylim(0, lim20)
    axes[1].set_xlabel("Actual Official RGI SRS 2024 IMR")
    axes[1].set_ylabel("Predicted 2024 IMR (Trained Strictly <= 2004)")
    axes[1].set_title(f"20-Year Horizon (2004 -> 2024, Validates 2044)\nWAPE={m20['maj_unwt_wape_pct']:.1f}% | PopWAPE={m20['maj_popwt_wape_pct']:.1f}% | MAE={m20['maj_unwt_mae']:.2f}")
    axes[1].legend(loc="upper left", fontsize=8)

    plt.tight_layout()
    p3 = figures_dir / "03_long_horizon_25yr_validation.png"
    fig.savefig(p3, dpi=180)
    plt.close(fig)
    saved.append(p3)

    # 4. 80-Year Grand Trajectory (1971 -> 2050)
    fig, ax = plt.subplots(figsize=(12.2, 6.4))
    palette = {
        "India": ("#111111", 3.0),
        "Uttar Pradesh": ("#dc3545", 2.2),
        "Madhya Pradesh": ("#fd7e14", 2.0),
        "Bihar": ("#6f42c1", 2.0),
        "Maharashtra": ("#0dcaf0", 2.0),
        "Tamil Nadu": ("#20c997", 2.0),
        "Kerala": ("#198754", 2.2),
    }
    tot_tr = traj_80yr_df[traj_80yr_df["area"] == "Total"]
    for st, (col, lw) in palette.items():
        sub = tot_tr[tot_tr["state"] == st].sort_values("year")
        hist_sub = sub[sub["year"] <= 2024]
        fc_sub = sub[sub["year"] >= 2024]
        ax.plot(hist_sub["year"], hist_sub["pred_imr"], "-", color=col, linewidth=lw, alpha=0.85, label=f"{st} ({fc_sub.iloc[0]['pred_imr']:.1f} -> {fc_sub.iloc[-1]['pred_imr']:.1f} by 2050)")
        ax.plot(fc_sub["year"], fc_sub["pred_imr"], "--", color=col, linewidth=lw)
        if st in {"India", "Uttar Pradesh", "Kerala"}:
            ax.fill_between(fc_sub["year"], fc_sub["lower_90"], fc_sub["upper_90"], color=col, alpha=0.10)
            obs = hist_sub[hist_sub["official_srs_imr"].notna()]
            ax.scatter(obs["year"], obs["official_srs_imr"], color=col, s=16, alpha=0.75, zorder=4)

    ax.axvline(2015, color="#6c757d", linestyle=":", linewidth=1.2)
    ax.text(2015.5, 148, "NFHS-4\n(2015)", fontsize=8, color="#495057")
    ax.axvline(2024, color="#0d6efd", linestyle="--", linewidth=1.4)
    ax.text(2024.6, 114, "NFHS-6\nForecast Start\n(2024 -> 2050)", fontsize=8.3, fontweight="bold", color="#0d6efd")
    ax.set_xlim(1971, 2051)
    ax.set_ylim(0, 170)
    ax.set_xlabel("Year (54-Year Official SRS History 1971-2024 + State-Space Forecast 2025-2050)")
    ax.set_ylabel("Infant Mortality Rate (deaths per 1,000 live births)")
    ax.set_title(f"80-Year Indian IMR Trajectory (1971-2050, v{MODEL_VERSION}): Solid = Causal History, Dashed = Smooth State-Space Forecast")
    ax.legend(loc="upper right", fontsize=8.2, framealpha=0.92)
    plt.tight_layout()
    p4 = figures_dir / "04_india_80yr_trajectories_1971_2050.png"
    fig.savefig(p4, dpi=180)
    plt.close(fig)
    saved.append(p4)

    # 5. All 36 States/UTs Shift Chart: 2015 -> 2024 -> 2050
    st_df = state_summary_df[(state_summary_df["area"] == "Total") & (state_summary_df["state"] != "India")].sort_values(
        "pred_2024_imr", ascending=True
    )
    fig, ax = plt.subplots(figsize=(10.8, 10.8))
    y_idx = np.arange(len(st_df))
    for i, (_, r) in enumerate(st_df.iterrows()):
        ax.plot([r["pred_2050_imr"], r["pred_2015_imr"]], [i, i], color="#dee2e6", linewidth=2.2, zorder=1)
    ax.scatter(st_df["pred_2015_imr"], y_idx, marker="^", s=34, color="#6c757d", zorder=3, label="2015 Unified IMR (NFHS-4 Start)")
    ax.scatter(st_df["pred_2024_imr"], y_idx, marker="o", s=44, color="#0d6efd", zorder=4, label="2024 Unified IMR (NFHS-6 Era)")
    ax.scatter(st_df["pred_2050_imr"], y_idx, marker="s", s=40, color="#198754", zorder=5, label="2050 Unified Forecast IMR")
    ax.set_yticks(y_idx)
    ax.set_yticklabels(st_df["state"], fontsize=8.8)
    ax.set_xlabel("Canonical Infant Mortality Rate (deaths per 1,000 live births)")
    ax.set_title("35-Year Transformation Across All 36 Indian States/UTs: 2015 (NFHS-4) -> 2024 -> 2050")
    ax.legend(loc="lower right", fontsize=9)
    plt.tight_layout()
    p5 = figures_dir / "05_state_rankings_2024_to_2050.png"
    fig.savefig(p5, dpi=180)
    plt.close(fig)
    saved.append(p5)

    # 6. Global OOF Permutation Importance (Clean Non-Proxy Features)
    imp_df = artifacts["feature_importance_df"]
    top_imp = imp_df.head(15).iloc[::-1]
    colors = ["#dc3545" if "Risk" in str(d) else "#198754" for d in top_imp["direction"]]
    fig, ax = plt.subplots(figsize=(10.5, 6.5))
    ax.barh(top_imp["feature"], top_imp["rmse_importance_mean"], xerr=top_imp["rmse_importance_std"], color=colors, alpha=0.88)
    ax.set_xlabel("Out-of-Fold Permutation Importance (Canonical IMR RMSE Increase)")
    ax.set_title("Top 15 Clean Non-Proxy Structural IMR Predictors (Red = Risk Factor, Green = Protective)")
    plt.tight_layout()
    p6 = figures_dir / "06_feature_importance_drivers.png"
    fig.savefig(p6, dpi=180)
    plt.close(fig)
    saved.append(p6)

    # 7. Fay-Herriot Reconciled 714-District Unified IMR Shift (2024 vs 2050)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))
    axes[0].hist(district_df["est_imr_2024"], bins=26, color="#0d6efd", alpha=0.55, edgecolor="#084298", label=f"2024 (Median: {district_df['est_imr_2024'].median():.1f})")
    axes[0].hist(district_df["est_imr_2050"], bins=20, color="#198754", alpha=0.72, edgecolor="#0f5132", label=f"2050 Forecast (Median: {district_df['est_imr_2050'].median():.1f})")
    axes[0].set_title("714 Indian Districts: Fay-Herriot Reconciled IMR Shift (2024 -> 2050)")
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
    p7 = figures_dir / "07_district_risk_distribution.png"
    fig.savefig(p7, dpi=180)
    plt.close(fig)
    saved.append(p7)

    # 8. Coherent Multi-Outcome Scenarios (NMR <= IMR <= U5MR) & Official UN SDG Target 3.2 Countdown
    if scenarios_df is not None and not scenarios_df.empty and sdg_df is not None and not sdg_df.empty:
        fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.8))
        ind_sc = scenarios_df[scenarios_df["state"] == "India"].sort_values("year")
        axes[0].fill_between(ind_sc["year"], ind_sc["accelerated_sdg_u5mr"], ind_sc["conservative_u5mr"], color="#dc3545", alpha=0.12)
        axes[0].plot(ind_sc["year"], ind_sc["baseline_u5mr"], "-", color="#dc3545", linewidth=2.3, label=f"All-India U5MR ({ind_sc.iloc[0]['baseline_u5mr']:.1f} -> {ind_sc.iloc[-1]['baseline_u5mr']:.1f})")
        axes[0].plot(ind_sc["year"], ind_sc["accelerated_sdg_u5mr"], "--", color="#dc3545", linewidth=1.4)

        axes[0].fill_between(ind_sc["year"], ind_sc["accelerated_sdg_imr"], ind_sc["conservative_imr"], color="#0d6efd", alpha=0.12)
        axes[0].plot(ind_sc["year"], ind_sc["baseline_imr"], "-", color="#0d6efd", linewidth=2.4, label=f"All-India IMR ({ind_sc.iloc[0]['baseline_imr']:.1f} -> {ind_sc.iloc[-1]['baseline_imr']:.1f})")

        axes[0].fill_between(ind_sc["year"], ind_sc["accelerated_sdg_nmr"], ind_sc["conservative_nmr"], color="#198754", alpha=0.14)
        axes[0].plot(ind_sc["year"], ind_sc["baseline_nmr"], "-", color="#198754", linewidth=2.3, label=f"All-India NMR ({ind_sc.iloc[0]['baseline_nmr']:.1f} -> {ind_sc.iloc[-1]['baseline_nmr']:.1f})")
        axes[0].plot(ind_sc["year"], ind_sc["accelerated_sdg_nmr"], "--", color="#198754", linewidth=1.4)

        axes[0].axhline(SDG32_U5MR_TARGET, color="#dc3545", linestyle=":", linewidth=1.5, label="UN SDG 3.2 U5MR <= 25")
        axes[0].axhline(SDG32_NMR_TARGET, color="#198754", linestyle=":", linewidth=1.6, label="UN SDG 3.2 NMR <= 12")
        axes[0].set_xlim(2024, 2050)
        axes[0].set_ylim(0, 36)
        axes[0].set_xlabel("Year (2024 to 2050)")
        axes[0].set_ylabel("Deaths per 1,000 Live Births")
        axes[0].set_title("Coherent All-India Child Mortality Scenarios (0 < NMR < IMR < U5MR)\nSolid=Baseline | Dashed=Accelerated SDG 3.2 | Band=Conservative-SDG", fontsize=10.2)
        axes[0].legend(loc="upper right", fontsize=7.9)

        focus_sts = ["Madhya Pradesh", "Chhattisgarh", "Uttar Pradesh", "Assam", "Odisha", "Bihar", "Rajasthan", "India", "Jharkhand", "Gujarat"]
        sdg_sub = sdg_df[sdg_df["state"].isin(focus_sts)].copy()

        def _parse_yr(val: object) -> float:
            s = str(val)
            if "Achieved" in s:
                return 2024.0
            if s.startswith(">"):
                return 2052.0
            return float(s)

        sdg_sub["b_yr"] = sdg_sub["year_nmr_le_12_baseline"].map(_parse_yr)
        sdg_sub["a_yr"] = sdg_sub["year_nmr_le_12_accelerated"].map(_parse_yr)
        sdg_sub = sdg_sub.sort_values("b_yr", ascending=True).reset_index(drop=True)
        y_pos = np.arange(len(sdg_sub))
        axes[1].hlines(y_pos, sdg_sub["a_yr"], sdg_sub["b_yr"], color="#adb5bd", linewidth=2.5, zorder=1)
        axes[1].scatter(sdg_sub["b_yr"], y_pos, color="#dc3545", s=60, zorder=3, label="Baseline Year Reaching UN SDG 3.2 (NMR <= 12)")
        axes[1].scatter(sdg_sub["a_yr"], y_pos, color="#198754", s=65, marker="D", zorder=4, label="Accelerated Year Reaching UN SDG 3.2 (NMR <= 12)")
        for i, (_, r) in enumerate(sdg_sub.iterrows()):
            saved_y = int(r["years_accelerated_to_sdg32_nmr"])
            if saved_y > 0:
                axes[1].annotate(f"-{saved_y} yrs", (r["a_yr"], i), xytext=(-6, 0), textcoords="offset points", ha="right", va="center", fontsize=8.0, fontweight="bold", color="#198754")
        axes[1].axvline(2030, color="#0d6efd", linestyle="--", linewidth=1.3, label="UN SDG 2030 Target")
        axes[1].set_yticks(y_pos)
        axes[1].set_yticklabels(sdg_sub["state"], fontsize=8.8)
        axes[1].set_xlim(2023, 2054)
        axes[1].set_xlabel("Projected Year Crossing Official UN SDG Target 3.2 (NMR <= 12)")
        axes[1].set_title("Official UN SDG Target 3.2 Neonatal Countdown (NMR <= 12)")
        axes[1].legend(loc="lower right", fontsize=8.0)

        plt.tight_layout()
        p8 = figures_dir / "08_policy_scenarios_and_sdg_2050.png"
        fig.savefig(p8, dpi=180)
        plt.close(fig)
        saved.append(p8)

    # 9. Rural-Urban Equity Gap Closing & Dynamic Long-Horizon Bias / OOS Conformal Calibration Audit
    if equity_df is not None and not equity_df.empty:
        fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.8))
        eq_top = equity_df[equity_df["state"].isin(["India", "Madhya Pradesh", "Uttar Pradesh", "Chhattisgarh", "Assam", "Odisha", "Rajasthan", "Bihar", "Jharkhand", "Gujarat", "Haryana"])].copy()
        eq_top = eq_top.sort_values("gap_r_minus_u_2024", ascending=True).reset_index(drop=True)
        y_e = np.arange(len(eq_top))
        axes[0].hlines(y_e, eq_top["gap_r_minus_u_2050"], eq_top["gap_r_minus_u_2024"], color="#adb5bd", linewidth=2.4, zorder=1)
        axes[0].scatter(eq_top["gap_r_minus_u_2015"], y_e, color="#6c757d", marker="^", s=45, zorder=2, label="2015 Gap (Rural - Urban)")
        axes[0].scatter(eq_top["gap_r_minus_u_2024"], y_e, color="#dc3545", s=62, zorder=3, label="2024 Gap (Rural - Urban)")
        axes[0].scatter(eq_top["gap_r_minus_u_2050"], y_e, color="#198754", marker="s", s=58, zorder=4, label="2050 Forecast Gap")
        axes[0].axvline(0.0, color="#333333", linestyle=":", linewidth=1.1)
        axes[0].set_yticks(y_e)
        axes[0].set_yticklabels(eq_top["state"], fontsize=8.8)
        axes[0].set_xlabel("Rural Minus Urban IMR Disparity (deaths per 1,000 live births)")
        axes[0].set_title("Rural-Urban Child Survival Equity Gap\nEmpirical Convergence Projection (2015 -> 2024 -> 2050)", fontsize=10.4)
        axes[0].legend(loc="lower right", fontsize=8.0)

        # Right panel: Strictly Out-of-Sample Expanding Temporal Conformal 90% PI Coverage & Bias Audit
        h_list = [5, 10, 15, 20, 25]
        cov_vals = [float(diag_df.loc[h, "empirical_90pi_coverage_pct"]) for h in h_list]
        bias_all = [float(diag_df.loc[h, "mean_bias_all"]) for h in h_list]
        bias_pred_hi = [float(diag_df.loc[h, "mean_bias_pred_high_imr"]) for h in h_list]
        x_h = np.arange(len(h_list))

        ax_b = axes[1]
        bars_c = ax_b.bar(x_h, cov_vals, width=0.48, color="#0d6efd", alpha=0.80, label="Strictly OOS 90% PI Coverage (%)")
        ax_b.axhline(90.0, color="#198754", linestyle="--", linewidth=1.6, label="Nominal 90% Conformal Target")
        for b, cv in zip(bars_c, cov_vals):
            ax_b.text(b.get_x() + b.get_width() / 2.0, cv + 1.0, f"{cv:.1f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#084298")
        ax_b.set_ylim(60, 104)
        ax_b.set_xticks(x_h)
        ax_b.set_xticklabels([f"h={h}yr" for h in h_list])
        ax_b.set_ylabel("OOS Empirical 90% PI Coverage (%)", color="#084298")
        ax_b.set_title("Strictly Out-of-Sample Temporal Conformal Calibration\n& Mean Forecast Bias Across 54-Year Rolling Horizons", fontsize=10.3)

        ax_r = ax_b.twinx()
        ax_r.plot(x_h, bias_all, "-o", color="#dc3545", linewidth=2.0, label="Mean Bias All States (IMR pts)")
        ax_r.plot(x_h, bias_pred_hi, "--s", color="#fd7e14", linewidth=1.8, label="Mean Bias High-IMR Forecast (>=30)")
        ax_r.axhline(0.0, color="#6c757d", linestyle=":", linewidth=1.0)
        ax_r.set_ylim(-6.5, 6.5)
        ax_r.set_ylabel("Mean Signed Forecast Error (Pred - Actual)", color="#842029")
        lines1, lbls1 = ax_b.get_legend_handles_labels()
        lines2, lbls2 = ax_r.get_legend_handles_labels()
        ax_b.legend(lines1 + lines2, lbls1 + lbls2, loc="lower left", fontsize=7.6)

        plt.tight_layout()
        p9 = figures_dir / "09_rural_urban_equity_and_bias_audit.png"
        fig.savefig(p9, dpi=180)
        plt.close(fig)
        saved.append(p9)

    # 10. External AHS 284-District Ground-Truth Benchmark & High-Burden Policy Leverage with 90% CIs
    if interventions_df is not None and not interventions_df.empty:
        fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.9))

        # Left panel: Dynamic validation summary across external benchmarks (AHS 284 Districts + Coherent NMR/U5MR)
        ahs = ts.get("ahs_district_validation", {})
        coh = ts.get("coherent_schedule_validation", {})
        bench_labels = [
            "AHS 284-Dist\nState-Rec WAPE",
            "AHS 284-Dist\nRank Corr (rho)",
            "AHS-NFHS6\n12-Yr Corr (r)",
            "NFHS-5 States\nNMR R2",
            "NFHS-5 States\nU5MR R2",
            "India 54-Yr\nNMR R2",
            "India 54-Yr\nU5MR R2",
        ]
        bench_vals = [
            float(ahs.get("state_reconciled_transfer_284_districts", {}).get("unwt_wape_acc_pct", 0.0)),
            float(ahs.get("state_reconciled_transfer_284_districts", {}).get("spearman_rho_pct", 0.0)),
            float(ahs.get("cross_decade_concordance_2012_vs_2024", {}).get("imr_2012_vs_2024_pearson_r", 0.0)) * 100.0,
            float(coh.get("nfhs5_states_nmr", {}).get("unwt_r2_pct", 0.0)),
            float(coh.get("nfhs5_states_u5mr", {}).get("unwt_r2_pct", 0.0)),
            float(coh.get("india_1971_2024_nmr", {}).get("unwt_r2_pct", 0.0)),
            float(coh.get("india_1971_2024_u5mr", {}).get("unwt_r2_pct", 0.0)),
        ]
        b_cols = ["#6f42c1", "#6f42c1", "#8540f5", "#198754", "#20c997", "#0d6efd", "#3d8bfd"]
        x_b = np.arange(len(bench_labels))
        bars_v = axes[0].bar(x_b, bench_vals, width=0.58, color=b_cols, alpha=0.88)
        for b, val in zip(bars_v, bench_vals):
            axes[0].text(b.get_x() + b.get_width() / 2.0, val + 1.2, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
        axes[0].set_xticks(x_b)
        axes[0].set_xticklabels(bench_labels, fontsize=7.7)
        axes[0].set_ylim(0, 108)
        axes[0].set_ylabel("Validation Score / Correlation (%)")
        axes[0].set_title(f"External District Validation (AHS 2012-13, n=284)\n& Coherent Multi-Outcome NMR/U5MR Accuracy (v{MODEL_VERSION})", fontsize=10.3)

        # Right panel: Highest-Leverage Policy Action per State with Bootstrap 90% CI Uncertainty!
        top1_states = interventions_df[interventions_df["state"] != "India"].groupby("state", as_index=False).first()
        top1_states = top1_states.sort_values("est_annual_lives_saved", ascending=False).head(10).iloc[::-1]
        labels_p = [f"{r['state']}\n({str(r['lever'])[:24]})" for _, r in top1_states.iterrows()]
        bars_p = axes[1].barh(labels_p, top1_states["est_annual_lives_saved"], color="#198754", alpha=0.88)
        for b, (_, r) in zip(bars_p, top1_states.iterrows()):
            ci_str = (
                f"[{r['delta_imr_lower90']:+.2f}, {r['delta_imr_upper90']:+.2f}]"
                if "delta_imr_lower90" in r.index
                else f"({r['delta_imr']:+.2f})"
            )
            axes[1].text(
                b.get_width() + 180,
                b.get_y() + b.get_height() / 2.0,
                f"{int(r['est_annual_lives_saved']):,}/yr {ci_str}",
                va="center",
                fontsize=7.5,
                fontweight="bold",
                color="#14532d",
            )
        axes[1].set_xlim(0, float(top1_states["est_annual_lives_saved"].max()) * 1.42)
        axes[1].set_xlabel("Estimated Annual Infant Lives Saved (+10pp / -0.4 TFR Step)")
        axes[1].set_title(f"Highest-Leverage Policy Action per State (with 90% Cluster-Boot CI)\nConfounder-Adjusted Anscombe Sqrt Policy Engine v{MODEL_VERSION}", fontsize=10.2)

        plt.tight_layout()
        p10 = figures_dir / "10_ahs_validation_and_policy_leverage.png"
        fig.savefig(p10, dpi=180)
        plt.close(fig)
        saved.append(p10)

    # 11. Pseudoreplication-Free Mechanisms (Wild Cluster Bootstrap), 714-District Inequality Sensitivity & Spatial Audit
    if research_results is not None:
        mech_df = research_results["mech_df"]
        ineq_yr = research_results["ineq_year_df"].set_index("year")
        ineq_st = research_results["ineq_state_df"].head(8).iloc[::-1]
        ineq_sens = research_results.get("ineq_sens_rows", [])
        sp_aud = research_results["spatial_audit"]

        fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.9))

        # Panel A: Unique State-Wave Obstetric Transition Regime Shift
        regime_order = [
            ("Child received BCG (%)", "BCG Vaccination"),
            ("Child received measles/MCV 1st dose (%)", "Measles MCV1"),
            ("Children under 5 underweight (%)", "Child Underweight"),
            ("ANC: 4+ visits (%)", "ANC 4+ Visits"),
            ("Mother took IFA 100+ days (%)", "Maternal IFA 100+d"),
            ("Continuum of Maternal Care (ANC4 x Inst x PNC2d)^(1/3)", "Continuum of Care*"),
            ("Maternal Autonomy Index (Schooling x Non-Child-Marriage)", "Maternal Autonomy*"),
            ("Demographic Dividend Index (Schooling / TFR)", "Demographic Dividend*"),
        ]
        m_idx = mech_df.set_index("indicator")
        r_lbls, r_hi_v, r_lo_v = [], [], []
        for raw_c, nice_c in regime_order:
            if raw_c in m_idx.index:
                p_wcb = float(m_idx.loc[raw_c, "wild_cluster_boot_p"])
                q_fdr = float(m_idx.loc[raw_c, "regime_shift_fdr_q"])
                tag = " **" if q_fdr < 0.05 else (" *" if p_wcb < 0.05 else "")
                r_lbls.append(nice_c + tag)
                r_hi_v.append(abs(float(m_idx.loc[raw_c, "high_imr_regime_r"])))
                r_lo_v.append(abs(float(m_idx.loc[raw_c, "low_imr_regime_r"])))
        y_pos = np.arange(len(r_lbls))
        bh = 0.36
        axes[0].barh(y_pos + bh / 2.0, r_hi_v, height=bh, color="#d9534f", alpha=0.85, label="High-IMR Lagged (>=25)")
        axes[0].barh(y_pos - bh / 2.0, r_lo_v, height=bh, color="#0d6efd", alpha=0.90, label="Transition/Low-IMR (<25)")
        for yp, v_hi, v_lo in zip(y_pos, r_hi_v, r_lo_v):
            axes[0].text(v_hi + 0.012, yp + bh / 2.0, f"{v_hi:.2f}", va="center", fontsize=7.5, color="#842029")
            axes[0].text(v_lo + 0.012, yp - bh / 2.0, f"{v_lo:.2f}", va="center", fontsize=7.5, fontweight="bold", color="#084298")
        axes[0].set_yticks(y_pos)
        axes[0].set_yticklabels(r_lbls, fontsize=8.2)
        axes[0].set_xlim(0.0, 0.94)
        axes[0].set_xlabel("Unique State-Wave |r| with Canonical IMR (Zero Pseudoreplication)")
        axes[0].set_title("A. Obstetric Regime Shift (Unique Waves)\n(*WCB p<0.05, **BH-FDR q<0.05)", fontsize=10.1, fontweight="bold")
        axes[0].legend(loc="lower right", fontsize=7.6)

        # Panel B: 714-District Internal State Spread + Sensitivity Band Box
        y_st = np.arange(len(ineq_st))
        for yi, (_, r) in enumerate(ineq_st.iterrows()):
            axes[1].plot([r["min_imr_2024"], r["max_imr_2024"]], [yi, yi], color="#6c757d", linewidth=2.4, zorder=2)
            axes[1].scatter(r["min_imr_2024"], yi, color="#198754", s=58, zorder=3, label="Lowest District" if yi == 0 else "")
            axes[1].scatter(r["max_imr_2024"], yi, color="#dc3545", s=58, zorder=3, label="Highest District" if yi == 0 else "")
            axes[1].text(
                r["max_imr_2024"] + 0.9,
                yi,
                f"+{r['range_imr_2024']:.1f} ({r['max_min_ratio_2024']:.1f}x)",
                va="center",
                fontsize=7.7,
                fontweight="bold",
                color="#842029",
            )
        axes[1].set_yticks(y_st)
        axes[1].set_yticklabels([f"{r['state']} (n={int(r['n_districts'])})" for _, r in ineq_st.iterrows()], fontsize=8.3)
        axes[1].set_xlim(5, 64)
        axes[1].set_ylim(-2.2, len(ineq_st) - 0.35)
        axes[1].set_xlabel("2024 Fay-Herriot Reconciled District IMR Range")
        axes[1].set_title("B. Within-State District Disparities\n(Fay-Herriot Pop-Weighted & Convergence Sensitivity)", fontsize=10.1, fontweight="bold")
        axes[1].legend(loc="lower right", fontsize=7.6)
        if 2024 in ineq_yr.index and 2050 in ineq_yr.index:
            b24, w24 = ineq_yr.loc[2024, "var_between_pct"], ineq_yr.loc[2024, "var_within_pct"]
            sens_map = {r["convergence_scenario"]: r for r in ineq_sens}
            s_lo = sens_map.get("slow_no_convergence", {}).get("var_between_pct", ineq_yr.loc[2050, "var_between_pct"])
            s_hi = sens_map.get("fast_convergence", {}).get("var_between_pct", ineq_yr.loc[2050, "var_between_pct"])
            box_txt = (
                f"714-District Variance Split:\n"
                f"2024: {b24:.1f}% Between / {w24:.1f}% Within\n"
                f"2050 Band: {s_lo:.1f}% to {s_hi:.1f}% Between"
            )
            axes[1].text(
                0.02,
                0.02,
                box_txt,
                transform=axes[1].transAxes,
                fontsize=7.2,
                va="bottom",
                ha="left",
                bbox={"boxstyle": "round,pad=0.32", "facecolor": "#f8f9fa", "edgecolor": "#adb5bd", "alpha": 0.96},
            )

        # Panel C: GeoJSON Border-Adjacency Moran's I Spatial Audit
        sp_keys = [
            ("official_2024_srs_imr", "Official 2024\nSRS IMR", "#dc3545"),
            ("unified_2024_residuals", "2024 Model\nResiduals", "#198754"),
            ("backtest_25yr_residuals", "25-Yr Backtest\nResiduals", "#20c997"),
            ("forecast_2050_imr", "2050 Unified\nForecast IMR", "#0d6efd"),
        ]
        sp_lbls = [lbl for _, lbl, _ in sp_keys]
        sp_vals = [float(sp_aud[k]["morans_i"]) for k, _, _ in sp_keys]
        sp_ps = [float(sp_aud[k]["perm_p_two_sided"]) for k, _, _ in sp_keys]
        sp_cols = [c for _, _, c in sp_keys]
        x_sp = np.arange(len(sp_lbls))
        bars_sp = axes[2].bar(x_sp, sp_vals, width=0.56, color=sp_cols, alpha=0.88)
        axes[2].axhline(0.0, color="#212529", linewidth=1.0)
        for b, val, pv in zip(bars_sp, sp_vals, sp_ps):
            sig_txt = f"I={val:+.3f}\np<0.001*" if pv < 0.001 else (f"I={val:+.3f}\np={pv:.3f}*" if pv < 0.05 else f"I={val:+.3f}\np={pv:.2f} (NS)")
            axes[2].text(b.get_x() + b.get_width() / 2.0, max(val, 0.0) + 0.018, sig_txt, ha="center", va="bottom", fontsize=8.0, fontweight="bold" if pv < 0.05 else "normal", color="#212529")
        axes[2].set_xticks(x_sp)
        axes[2].set_xticklabels(sp_lbls, fontsize=8.3)
        axes[2].set_ylim(-0.15, 0.62)
        axes[2].set_ylabel("Row-Standardized Moran's I (5,000 Permutations)")
        axes[2].set_title(f"C. Spatial Autocorrelation Audit\n({sp_aud['n_geojson_states']} States, {sp_aud['n_shared_border_edges']} Shared Borders)", fontsize=10.1, fontweight="bold")

        plt.tight_layout()
        p11 = figures_dir / "11_research_paper_mechanisms_and_inequality.png"
        fig.savefig(p11, dpi=200)
        plt.close(fig)
        saved.append(p11)

    return saved
