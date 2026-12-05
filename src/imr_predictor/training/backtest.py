"""Strictly leak-free multi-horizon backtests, nested pre-cutoff B3 tuning, and OOS temporal conformal calibration (v7.0)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from imr_predictor.config import STATE_POP_MILLIONS
from imr_predictor.modeling import compute_conformal_quantile, compute_eval_metrics
from imr_predictor.models.demographic import (
    HierarchicalStateSpaceB3,
    build_causal_nfhs_readiness_residuals,
    fit_igme_forecaster_strict,
    smooth_anchor_at_t0,
)


def tune_b3_hyperparameters_pre_cutoff(
    srs_history: dict[str, dict[int, float]],
    major_22_states: set[str],
    countries_df: pd.DataFrame,
    panel_df: pd.DataFrame | None = None,
    tune_max_target_year: int = 2019,
    floor: float = 1.8,
) -> dict[str, float]:
    """Select B3 regional-weighting & shrinkage hyperparameters strictly on historical targets <= tune_max_target_year.

    Minimizes a composite of rolling multi-horizon MAE (h=10, 20) and high-IMR bias magnitude strictly
    before the untouched 2024 evaluation period (ZERO tuning against 2024!).
    """
    candidates = [
        {"india_weight": 0.15, "sa_high_imr_boost": 1.5, "sa_imr_midpoint": 85.0, "eb_shrink": 0.77, "nfhs_readiness_coef": 0.014},
        {"india_weight": 0.25, "sa_high_imr_boost": 2.0, "sa_imr_midpoint": 65.0, "eb_shrink": 0.74, "nfhs_readiness_coef": 0.012},
        {"india_weight": 0.35, "sa_high_imr_boost": 2.5, "sa_imr_midpoint": 50.0, "eb_shrink": 0.70, "nfhs_readiness_coef": 0.012},
        {"india_weight": 0.45, "sa_high_imr_boost": 2.5, "sa_imr_midpoint": 45.0, "eb_shrink": 0.68, "nfhs_readiness_coef": 0.012},
        {"india_weight": 0.55, "sa_high_imr_boost": 3.0, "sa_imr_midpoint": 42.0, "eb_shrink": 0.65, "nfhs_readiness_coef": 0.010},
    ]

    best_cfg = candidates[2]
    best_loss = np.inf
    tune_origins = [1971, 1981, 1990, 1995, 1999, 2004, 2009]
    nfhs_cache: dict[int, dict[str, float]] = {}

    for cfg in candidates:
        errs: list[float] = []
        pred_hi_signed: list[float] = []
        for h in (10, 20):
            for t0 in tune_origins:
                t_tgt = t0 + h
                if t_tgt > tune_max_target_year:
                    continue
                fc = fit_igme_forecaster_strict(
                    countries_df,
                    max_year=t0,
                    srs_history=srs_history,
                    major_22_states=major_22_states,
                    floor=floor,
                    india_weight=cfg["india_weight"],
                    eb_shrink=cfg["eb_shrink"],
                    sa_high_imr_boost=cfg["sa_high_imr_boost"],
                    sa_imr_midpoint=cfg["sa_imr_midpoint"],
                    nfhs_readiness_coef=cfg["nfhs_readiness_coef"],
                )
                if t0 not in nfhs_cache:
                    nfhs_cache[t0] = build_causal_nfhs_readiness_residuals(panel_df, srs_history, max_year=t0, floor=floor)
                nf_map = nfhs_cache[t0]
                for st in sorted(major_22_states):
                    hmap = srs_history.get(st, {})
                    if t_tgt not in hmap:
                        continue
                    pop_m = float(STATE_POP_MILLIONS.get(st, 1.0))
                    y0 = smooth_anchor_at_t0(hmap, t0, floor=floor, pop_m=pop_m, state=st, expected_arr_fn=fc.expected_arr)
                    if y0 is None:
                        continue
                    d0 = fc.estimate_state_delta(hmap, t0, pop_m, state=st)
                    nudge = float(np.clip(nf_map.get(st, 0.0) * cfg["nfhs_readiness_coef"], -0.020, 0.020))
                    yp = fc.project_forward(y0, steps=h, delta_0=d0, nfhs_nudge=nudge)
                    yt = float(hmap[t_tgt])
                    errs.append(abs(yp - yt))
                    # Condition strictly on forecast yp >= 30 (proper calibration check without outcome-selection bias!)
                    if yp >= 30.0:
                        pred_hi_signed.append(yp - yt)

        if not errs:
            continue
        mae_v = float(np.mean(errs))
        hi_bias_v = abs(float(np.mean(pred_hi_signed))) if pred_hi_signed else 0.0
        loss = mae_v + 0.35 * hi_bias_v
        if loss < best_loss:
            best_loss = loss
            best_cfg = dict(cfg)

    return best_cfg


def _estimate_cross_state_residual_corr(pair_records: list[dict[str, Any]]) -> float:
    """Estimate average pairwise cross-state residual correlation across target years for national PI simulation."""
    if not pair_records:
        return 0.35
    df = pd.DataFrame(pair_records)
    piv = df.pivot_table(index="target_year", columns="state", values="signed_log_res", aggfunc="mean")
    if piv.shape[0] < 5 or piv.shape[1] < 5:
        return 0.35
    # Keep states with >= 5 target years
    valid_cols = [c for c in piv.columns if piv[c].notna().sum() >= 5]
    if len(valid_cols) < 5:
        return 0.35
    corr_mat = piv[valid_cols].corr().to_numpy(dtype=float)
    tri_u = corr_mat[np.triu_indices_from(corr_mat, k=1)]
    tri_u = tri_u[np.isfinite(tri_u)]
    if len(tri_u) == 0:
        return 0.35
    return round(float(np.clip(np.mean(tri_u), 0.10, 0.75)), 3)


def evaluate_long_horizon_backtests(
    srs_history: dict[str, dict[int, float]],
    major_22_states: set[str],
    countries_df: pd.DataFrame,
    panel_df: pd.DataFrame | None = None,
    floor: float = 1.8,
    b3_params: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Run 100% strictly leak-free multi-horizon backtests (5 to 25 years) with STRICTLY OOS temporal conformal coverage."""
    cfg = b3_params or tune_b3_hyperparameters_pre_cutoff(
        srs_history=srs_history,
        major_22_states=major_22_states,
        countries_df=countries_df,
        panel_df=panel_df,
        tune_max_target_year=2019,
        floor=floor,
    )
    india_weight = float(cfg["india_weight"])
    eb_shrink = float(cfg["eb_shrink"])
    sa_boost = float(cfg["sa_high_imr_boost"])
    sa_mid = float(cfg["sa_imr_midpoint"])
    nfhs_coef = float(cfg["nfhs_readiness_coef"])

    state_keys = [s for s in sorted(srs_history.keys()) if s != "India"]
    ind_hist = srs_history.get("India", {})

    fc_cache: dict[int, HierarchicalStateSpaceB3] = {}
    nfhs_cache: dict[int, dict[str, float]] = {}

    def _get_fc(t0: int) -> HierarchicalStateSpaceB3:
        if t0 not in fc_cache:
            fc_cache[t0] = fit_igme_forecaster_strict(
                countries_df,
                max_year=t0,
                srs_history=srs_history,
                major_22_states=major_22_states,
                floor=floor,
                india_weight=india_weight,
                eb_shrink=eb_shrink,
                sa_high_imr_boost=sa_boost,
                sa_imr_midpoint=sa_mid,
                nfhs_readiness_coef=nfhs_coef,
            )
        return fc_cache[t0]

    def _get_nfhs_resid(t0: int) -> dict[str, float]:
        if t0 not in nfhs_cache:
            nfhs_cache[t0] = build_causal_nfhs_readiness_residuals(panel_df, srs_history, max_year=t0, floor=floor)
        return nfhs_cache[t0]

    def _predict_state_set(t0: int, target_yr: int) -> dict[str, float]:
        fc = _get_fc(t0)
        nf_map = _get_nfhs_resid(t0)
        h = target_yr - t0
        out: dict[str, float] = {}
        for st in state_keys:
            pop_m = float(STATE_POP_MILLIONS.get(st, 1.0))
            y0 = smooth_anchor_at_t0(srs_history[st], t0, floor=floor, pop_m=pop_m, state=st, expected_arr_fn=fc.expected_arr)
            if y0 is None:
                continue
            d0 = fc.estimate_state_delta(srs_history[st], t0, pop_m, state=st)
            nudge = float(np.clip(nf_map.get(st, 0.0) * nfhs_coef, -0.020, 0.020))
            out[st] = fc.project_forward(y0, steps=h, delta_0=d0, nfhs_nudge=nudge)
        return out

    # 1. Untouched 2024 state backtests across horizons h = 5, 9, 10, 15, 20, 24, 25
    oot_2024_rows: list[dict[str, Any]] = []
    per_state_25yr_rows: list[dict[str, Any]] = []
    per_state_20yr_rows: list[dict[str, Any]] = []
    per_state_nfhs4_rows: list[dict[str, Any]] = []

    for t0 in (2019, 2015, 2014, 2009, 2004, 2000, 1999):
        h = 2024 - t0
        preds = _predict_state_set(t0, 2024)
        maj_sts = [st for st in sorted(major_22_states) if st in preds and 2024 in srs_history[st]]
        all_sts = [st for st in state_keys if st in preds and 2024 in srs_history[st]]

        m_maj = compute_eval_metrics(
            [srs_history[st][2024] for st in maj_sts],
            [preds[st] for st in maj_sts],
            [float(STATE_POP_MILLIONS.get(st, 1.0)) for st in maj_sts],
        )
        m_all = compute_eval_metrics(
            [srs_history[st][2024] for st in all_sts],
            [preds[st] for st in all_sts],
            [float(STATE_POP_MILLIONS.get(st, 1.0)) for st in all_sts],
        )
        naive_preds = [
            float(val)
            for st in maj_sts
            if (val := smooth_anchor_at_t0(srs_history[st], t0, floor=floor, state=st)) is not None
        ]
        naive_maj = compute_eval_metrics(
            [srs_history[st][2024] for st in maj_sts],
            naive_preds,
            [float(STATE_POP_MILLIONS.get(st, 1.0)) for st in maj_sts],
        )
        oot_2024_rows.append(
            {
                "horizon_years": h,
                "origin_year": t0,
                "target_year": 2024,
                "label": f"{t0} -> 2024 ({h}yr)" + (" [NFHS-4 Start]" if t0 == 2015 else ""),
                "n_major_states": len(maj_sts),
                "n_all_states": len(all_sts),
                "maj_unwt_wape_pct": m_maj["unwt_wape_acc_pct"],
                "maj_unwt_r2_pct": m_maj["unwt_r2_pct"],
                "maj_unwt_mae": m_maj["unwt_mae"],
                "maj_popwt_wape_pct": m_maj["popwt_wape_acc_pct"],
                "maj_popwt_r2_pct": m_maj["popwt_r2_pct"],
                "maj_spearman_rho_pct": m_maj["spearman_rho_pct"],
                "all_states_unwt_wape_pct": m_all["unwt_wape_acc_pct"],
                "all_states_popwt_wape_pct": m_all["popwt_wape_acc_pct"],
                "naive_baseline_wape_pct": naive_maj["unwt_wape_acc_pct"],
                "naive_baseline_mae": naive_maj["unwt_mae"],
            }
        )

        if t0 == 1999:
            for st in maj_sts:
                per_state_25yr_rows.append(
                    {
                        "state": st,
                        "srs_1999": srs_history[st].get(1999, np.nan),
                        "actual_2024_imr": srs_history[st][2024],
                        "pred_2024_from_1999": round(preds[st], 2),
                        "residual": round(preds[st] - srs_history[st][2024], 2),
                        "abs_error": round(abs(preds[st] - srs_history[st][2024]), 2),
                    }
                )
        elif t0 == 2004:
            for st in all_sts:
                per_state_20yr_rows.append(
                    {
                        "state": st,
                        "is_major_state": st in major_22_states,
                        "srs_2004": srs_history[st].get(2004, np.nan),
                        "actual_2024_imr": srs_history[st][2024],
                        "pred_2024_from_2004": round(preds[st], 2),
                        "residual": round(preds[st] - srs_history[st][2024], 2),
                        "abs_error": round(abs(preds[st] - srs_history[st][2024]), 2),
                    }
                )
        elif t0 == 2015:
            for st in all_sts:
                per_state_nfhs4_rows.append(
                    {
                        "state": st,
                        "is_major_state": st in major_22_states,
                        "srs_2015_nfhs4": srs_history[st].get(2015, np.nan),
                        "actual_2024_imr": srs_history[st][2024],
                        "pred_2024_from_2015": round(preds[st], 2),
                        "residual": round(preds[st] - srs_history[st][2024], 2),
                        "abs_error": round(abs(preds[st] - srs_history[st][2024]), 2),
                    }
                )

    # 2. 54-Year Rolling State Panel Backtests + STRICTLY OUT-OF-SAMPLE EXPANDING TEMPORAL CONFORMAL CALIBRATION!
    rolling_state_rows: list[dict[str, Any]] = []
    diagnostics_audit_rows: list[dict[str, Any]] = []
    horizon_q90_z: dict[int, float] = {1: 0.14, 2: 0.18}
    candidate_origins = [1971, 1981, 1985, 1990, 1991, 1995, 1998, 1999, 2000, 2002, 2004, 2006, 2008, 2009, 2010, 2012, 2014, 2015, 2017, 2019]
    corr_records_h10: list[dict[str, Any]] = []

    for h in (5, 10, 15, 20, 25):
        records: list[dict[str, Any]] = []
        origins = [y for y in candidate_origins if y + h <= 2024]
        for t0 in origins:
            t_tgt = t0 + h
            preds = _predict_state_set(t0, t_tgt)
            for st in sorted(major_22_states):
                if st in preds and t_tgt in srs_history[st]:
                    yt_v = float(srs_history[st][t_tgt])
                    yp_v = float(preds[st])
                    s_log = float(np.log(max(yp_v - floor, 0.25)) - np.log(max(yt_v - floor, 0.25)))
                    rec = {
                        "state": st,
                        "origin_year": t0,
                        "target_year": t_tgt,
                        "y_true": yt_v,
                        "y_pred": yp_v,
                        "pop_m": float(STATE_POP_MILLIONS.get(st, 1.0)),
                        "abs_log_res": abs(s_log),
                        "signed_log_res": s_log,
                    }
                    records.append(rec)
                    if h == 10:
                        corr_records_h10.append(rec)

        rec_df = pd.DataFrame(records)
        yts_arr = rec_df["y_true"].to_numpy(dtype=float)
        yps_arr = rec_df["y_pred"].to_numpy(dtype=float)
        pws_arr = rec_df["pop_m"].to_numpy(dtype=float)
        m_roll = compute_eval_metrics(yts_arr, yps_arr, pws_arr)

        # STRICTLY OUT-OF-SAMPLE TEMPORAL CONFORMAL EVALUATION:
        # For each target year T in the second half (after >= 25 prior calibration pairs with target_year < T),
        # compute q90 strictly on target_year < T and evaluate coverage on target_year == T!
        oos_covered: list[bool] = []
        unique_targets = sorted(rec_df["target_year"].unique().tolist())
        for t_eval in unique_targets:
            cal_sub = rec_df[rec_df["target_year"] < t_eval]
            eval_sub = rec_df[rec_df["target_year"] == t_eval]
            if len(cal_sub) < 25 or eval_sub.empty:
                continue
            q_cal = float(np.clip(compute_conformal_quantile(cal_sub["abs_log_res"].to_numpy(dtype=float), alpha=0.10), 0.16, 0.72))
            ex_p = np.maximum(eval_sub["y_pred"].to_numpy(dtype=float) - floor, 0.25)
            lo_e = np.maximum(floor + ex_p * np.exp(-q_cal), 0.5)
            hi_e = floor + ex_p * np.exp(q_cal)
            yt_e = eval_sub["y_true"].to_numpy(dtype=float)
            oos_covered.extend(((yt_e >= lo_e) & (yt_e <= hi_e)).tolist())

        oos_emp_cov = round(float(np.mean(oos_covered) * 100.0), 1) if oos_covered else np.nan
        # Production quantile calibrated on all historical pairs <= 2024 for forward 2025-2050 intervals
        q90_prod = compute_conformal_quantile(rec_df["abs_log_res"].to_numpy(dtype=float), alpha=0.10)
        horizon_q90_z[h] = round(float(np.clip(q90_prod, 0.18, 0.70)), 4)

        signed_err = yps_arr - yts_arr
        high_m = yts_arr >= 30.0
        low_m = yts_arr < 30.0
        pred_high_m = yps_arr >= 30.0
        diagnostics_audit_rows.append(
            {
                "horizon_years": h,
                "n_pairs": int(len(rec_df)),
                "n_oos_conformal_pairs": int(len(oos_covered)),
                "empirical_90pi_coverage_pct": oos_emp_cov,
                "mean_bias_all": round(float(np.mean(signed_err)), 2),
                "mean_bias_high_imr": round(float(np.mean(signed_err[high_m])) if np.any(high_m) else 0.0, 2),
                "mean_bias_pred_high_imr": round(float(np.mean(signed_err[pred_high_m])) if np.any(pred_high_m) else 0.0, 2),
                "mean_bias_lower_imr": round(float(np.mean(signed_err[low_m])) if np.any(low_m) else 0.0, 2),
                "median_abs_error": round(float(np.median(np.abs(signed_err))), 2),
                "log_excess_q90": horizon_q90_z[h],
            }
        )
        rolling_state_rows.append(
            {
                "horizon_years": h,
                "n_state_year_pairs": int(len(rec_df)),
                "n_oos_conformal_pairs": int(len(oos_covered)),
                "origin_span": f"{origins[0]}-{origins[-1]}",
                "unwt_wape_pct": m_roll["unwt_wape_acc_pct"],
                "unwt_r2_pct": m_roll["unwt_r2_pct"],
                "unwt_mae": m_roll["unwt_mae"],
                "popwt_wape_pct": m_roll["popwt_wape_acc_pct"],
                "popwt_r2_pct": m_roll["popwt_r2_pct"],
                "spearman_rho_pct": m_roll["spearman_rho_pct"],
                "empirical_90pi_coverage_pct": oos_emp_cov,
                "log_excess_q90": horizon_q90_z[h],
            }
        )

    running_max = 0.0
    for h_k in sorted(horizon_q90_z.keys()):
        running_max = max(running_max, horizon_q90_z[h_k])
        horizon_q90_z[h_k] = running_max
    horizon_q90_z[26] = round(horizon_q90_z[25] * 1.02, 4)

    cross_state_corr = _estimate_cross_state_residual_corr(corr_records_h10)

    # 3. All-India 54-Year National Rolling Backtest (1975-2024)
    rolling_india_rows: list[dict[str, Any]] = []
    for h in (5, 10, 15, 20, 25):
        yts, yps = [], []
        for t0 in range(1975, 2025 - h):
            fc = _get_fc(t0)
            if (t0 + h) not in ind_hist:
                continue
            y0 = smooth_anchor_at_t0(ind_hist, t0, floor=floor, pop_m=1400.0, state="India", expected_arr_fn=fc.expected_arr)
            if y0 is None:
                continue
            d0 = fc.estimate_state_delta(ind_hist, t0, pop_m=1400.0, state="India")
            yts.append(float(ind_hist[t0 + h]))
            yps.append(fc.project_forward(y0, steps=h, delta_0=d0))
        yts_a, yps_a = np.asarray(yts, dtype=float), np.asarray(yps, dtype=float)
        wape = float((1.0 - np.sum(np.abs(yts_a - yps_a)) / np.sum(yts_a)) * 100.0)
        mae = float(np.mean(np.abs(yts_a - yps_a)))
        r2 = float((1.0 - np.sum((yts_a - yps_a) ** 2) / np.sum((yts_a - np.mean(yts_a)) ** 2)) * 100.0)
        rolling_india_rows.append(
            {
                "horizon_years": h,
                "n_forecasts": int(len(yts)),
                "wape_acc_pct": round(wape, 2),
                "r2_pct": round(r2, 2),
                "mae": round(mae, 2),
            }
        )

    return {
        "selected_b3_hyperparameters": cfg,
        "cross_state_residual_corr": cross_state_corr,
        "oot_2024_long_horizon_df": pd.DataFrame(oot_2024_rows),
        "rolling_state_long_horizon_df": pd.DataFrame(rolling_state_rows),
        "rolling_india_54yr_df": pd.DataFrame(rolling_india_rows),
        "diagnostics_audit_df": pd.DataFrame(diagnostics_audit_rows),
        "backtest_25yr_1999_to_2024_df": pd.DataFrame(per_state_25yr_rows).sort_values("actual_2024_imr", ascending=False).reset_index(drop=True),
        "backtest_20yr_2004_to_2024_df": pd.DataFrame(per_state_20yr_rows).sort_values("actual_2024_imr", ascending=False).reset_index(drop=True),
        "backtest_nfhs4_2015_to_2024_df": pd.DataFrame(per_state_nfhs4_rows).sort_values("actual_2024_imr", ascending=False).reset_index(drop=True),
        "horizon_q90_log_excess": horizon_q90_z,
    }


def run_uniform_peer_b3_ablation(
    srs_history: dict[str, dict[int, float]],
    major_22_states: set[str],
    countries_df: pd.DataFrame,
    panel_df: pd.DataFrame | None = None,
    floor: float = 1.8,
) -> dict[str, float]:
    """Dynamically run the uniform-global-peer B3 ablation (sa_boost=0, india_weight=0.12) -- ZERO hardcoded numbers!"""
    abl = evaluate_long_horizon_backtests(
        srs_history=srs_history,
        major_22_states=major_22_states,
        countries_df=countries_df,
        panel_df=panel_df,
        floor=floor,
        b3_params={
            "india_weight": 0.12,
            "sa_high_imr_boost": 0.0,
            "sa_imr_midpoint": 100.0,
            "eb_shrink": 0.77,
            "nfhs_readiness_coef": 0.015,
        },
    )
    rst = abl["rolling_state_long_horizon_df"].set_index("horizon_years").loc[25]
    diag = abl["diagnostics_audit_df"].set_index("horizon_years").loc[25]
    ind = abl["rolling_india_54yr_df"].set_index("horizon_years").loc[25]
    return {
        "state_25yr_r2_pct": round(float(rst["unwt_r2_pct"]), 2),
        "state_25yr_wape_pct": round(float(rst["unwt_wape_pct"]), 2),
        "state_25yr_mae": round(float(rst["unwt_mae"]), 3),
        "state_25yr_high_imr_bias": round(float(diag["mean_bias_high_imr"]), 2),
        "india_25yr_r2_pct": round(float(ind["r2_pct"]), 2),
        "india_25yr_wape_pct": round(float(ind["wape_acc_pct"]), 2),
    }
