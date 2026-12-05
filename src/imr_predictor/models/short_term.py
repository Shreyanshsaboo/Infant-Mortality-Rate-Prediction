"""Strictly causal near-term forecasting refiners (h=1, h=2) with zero CV overrides & OOS conformal PIs (v7.0)."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import BayesianRidge, ElasticNet, HuberRegressor, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from imr_predictor.config import FUSION_CORE_FEATURES, FUSION_NFHS_FEATURES, canonicalize_state_name
from imr_predictor.data_pipeline import _compute_causal_lag_features, latest_released_nfhs_round
from imr_predictor.modeling import (
    ClippedBlender,
    SelectKBestTargetModel,
    WeightedTargetModel,
    compute_conformal_quantile,
    compute_eval_metrics,
    fit_with_weight,
    sqrt_conformal_interval,
)


def build_h1_candidates(random_state: int = 42) -> dict[str, Any]:
    """Candidate 1-year-ahead dynamic refiners (linear, robust, tree, and convex ensemble)."""
    r_k16 = SelectKBestTargetModel(Ridge(alpha=5.0), k=16, target_transform="linear")
    h_k16 = SelectKBestTargetModel(
        HuberRegressor(alpha=3.0, epsilon=1.25, max_iter=3000), k=16, target_transform="linear"
    )
    b_k16 = SelectKBestTargetModel(BayesianRidge(), k=16, target_transform="linear")
    r_k16_sq = SelectKBestTargetModel(Ridge(alpha=5.0), k=16, target_transform="sqrt")
    h_k16_sq = SelectKBestTargetModel(
        HuberRegressor(alpha=3.0, epsilon=1.25, max_iter=3000), k=16, target_transform="sqrt"
    )
    en_lin = WeightedTargetModel(
        ElasticNet(alpha=0.15, l1_ratio=0.35, max_iter=3000, random_state=random_state),
        target_transform="linear",
    )
    et_lin = WeightedTargetModel(
        ExtraTreesRegressor(n_estimators=120, max_depth=6, min_samples_leaf=3, random_state=random_state),
        target_transform="linear",
    )
    rf_lin = WeightedTargetModel(
        RandomForestRegressor(n_estimators=120, max_depth=6, min_samples_leaf=3, random_state=random_state),
        target_transform="linear",
    )
    h1_ens = ClippedBlender(
        estimators=[
            ("ridge_k16", clone(r_k16)),
            ("huber_k16", clone(h_k16)),
            ("bayes_k16", clone(b_k16)),
        ],
        weights=[0.45, 0.35, 0.20],
    )
    return {
        "Unified_H1_Ensemble": h1_ens,
        "Ridge_K16": r_k16,
        "Huber_K16": h_k16,
        "BayesianRidge_K16": b_k16,
        "Ridge_K16_Sqrt": r_k16_sq,
        "Huber_K16_Sqrt": h_k16_sq,
        "ElasticNet": en_lin,
        "ExtraTrees": et_lin,
        "RandomForest": rf_lin,
    }


def build_h2_candidates(random_state: int = 42) -> dict[str, Any]:
    """Candidate direct 2-year-ahead dynamic refiners."""
    r_k16_sq = SelectKBestTargetModel(Ridge(alpha=5.0), k=16, target_transform="sqrt")
    b_k16_sq = SelectKBestTargetModel(BayesianRidge(), k=16, target_transform="sqrt")
    h_k16_sq = SelectKBestTargetModel(
        HuberRegressor(alpha=3.0, epsilon=1.25, max_iter=3000), k=16, target_transform="sqrt"
    )
    r_k16_lin = SelectKBestTargetModel(Ridge(alpha=5.0), k=16, target_transform="linear")
    b_k16_lin = SelectKBestTargetModel(BayesianRidge(), k=16, target_transform="linear")
    h_k16_lin = SelectKBestTargetModel(
        HuberRegressor(alpha=3.0, epsilon=1.25, max_iter=3000), k=16, target_transform="linear"
    )
    h2_ens = ClippedBlender(
        estimators=[
            ("huber_k16_sq", clone(h_k16_sq)),
            ("ridge_k16_sq", clone(r_k16_sq)),
            ("bayes_k16_sq", clone(b_k16_sq)),
        ],
        weights=[0.40, 0.35, 0.25],
    )
    return {
        "Unified_H2_Ensemble": h2_ens,
        "Ridge_K16_Sqrt": r_k16_sq,
        "BayesianRidge_K16_Sqrt": b_k16_sq,
        "Huber_K16_Sqrt": h_k16_sq,
        "Ridge_K16_Lin": r_k16_lin,
        "BayesianRidge_K16_Lin": b_k16_lin,
        "Huber_K16_Lin": h_k16_lin,
    }


def _eval_h1_causal_cv(
    h1_df: pd.DataFrame,
    cols: list[str],
    est: Any | None,
    cv_years: tuple[int, ...] = (2020, 2021, 2022, 2023),
) -> tuple[dict[str, float], np.ndarray, np.ndarray, np.ndarray]:
    """Strictly expanding-window causal CV returning metrics AND pre-2024 OOS residuals for conformal calibration."""
    yt_list, yp_list, pw_list, maj_list = [], [], [], []
    for vy in cv_years:
        tr = h1_df[h1_df["year"] < vy]
        va = h1_df[h1_df["year"] == vy]
        if tr.empty or va.empty:
            continue
        if est is None:
            yp = np.clip(va["imr_lag1"].to_numpy(dtype=float), 0.5, None)
        else:
            sw = tr["births_w"].to_numpy(dtype=float)
            sw /= np.mean(sw)
            mf = clone(est)
            fit_with_weight(mf, tr[cols], tr["target_imr"].to_numpy(dtype=float), sample_weight=sw)
            yp = np.clip(mf.predict(va[cols]), 0.5, None)
        yt_list.append(va["target_imr"].to_numpy(dtype=float))
        yp_list.append(yp)
        pw_list.append(va["pop_m"].to_numpy(dtype=float))
        maj_list.append(va["is_major_22"].to_numpy(dtype=bool))

    yt_all = np.concatenate(yt_list)
    yp_all = np.concatenate(yp_list)
    pw_all = np.concatenate(pw_list)
    maj_all = np.concatenate(maj_list)
    m_maj = compute_eval_metrics(yt_all[maj_all], yp_all[maj_all], pw_all[maj_all])
    metrics = {
        "cv_unwt_wape_pct": m_maj["unwt_wape_acc_pct"],
        "cv_unwt_r2_pct": m_maj["unwt_r2_pct"],
        "cv_unwt_mae": m_maj["unwt_mae"],
        "causal_cv_score": round(0.5 * m_maj["unwt_wape_acc_pct"] + 0.5 * m_maj["unwt_r2_pct"], 2),
    }
    return metrics, yt_all, yp_all, maj_all


def _eval_h2_causal_cv(
    h2_df: pd.DataFrame,
    cols: list[str],
    est: Any | None,
    cv_years: tuple[int, ...] = (2021, 2022, 2023),
) -> tuple[dict[str, float], np.ndarray, np.ndarray, np.ndarray]:
    """Strictly expanding-window causal CV for h=2 (training rows <= vy - 2 when possible) returning OOS residuals."""
    yt_list, yp_list, pw_list, maj_list = [], [], [], []
    for vy in cv_years:
        tr = h2_df[h2_df["year"] <= vy - 2] if (h2_df["year"] <= vy - 2).sum() >= 20 else h2_df[h2_df["year"] < vy]
        va = h2_df[h2_df["year"] == vy]
        if tr.empty or va.empty:
            continue
        if est is None:
            yp = np.clip(va["imr_lag1"].to_numpy(dtype=float), 0.5, None)
        else:
            sw = tr["births_w"].to_numpy(dtype=float)
            sw /= np.mean(sw)
            mf = clone(est)
            fit_with_weight(mf, tr[cols], tr["target_imr"].to_numpy(dtype=float), sample_weight=sw)
            yp = np.clip(mf.predict(va[cols]), 0.5, None)
        yt_list.append(va["target_imr"].to_numpy(dtype=float))
        yp_list.append(yp)
        pw_list.append(va["pop_m"].to_numpy(dtype=float))
        maj_list.append(va["is_major_22"].to_numpy(dtype=bool))

    yt_all = np.concatenate(yt_list)
    yp_all = np.concatenate(yp_list)
    pw_all = np.concatenate(pw_list)
    maj_all = np.concatenate(maj_list)
    m_maj = compute_eval_metrics(yt_all[maj_all], yp_all[maj_all], pw_all[maj_all])
    metrics = {
        "cv_unwt_wape_pct": m_maj["unwt_wape_acc_pct"],
        "cv_unwt_r2_pct": m_maj["unwt_r2_pct"],
        "cv_unwt_mae": m_maj["unwt_mae"],
        "causal_cv_score": round(0.5 * m_maj["unwt_wape_acc_pct"] + 0.5 * m_maj["unwt_r2_pct"], 2),
    }
    return metrics, yt_all, yp_all, maj_all


def _recursive_h2_rollout_strict(
    h1_mdl: Any,
    target_df: pd.DataFrame,
    srs_idx: pd.DataFrame,
    nf_rec_map: dict[str, pd.DataFrame],
    fcols: list[str],
) -> np.ndarray:
    """Strictly causal 2-step recursive rollout using ONLY NFHS rounds released <= origin_year (yr - 2)."""
    out_p: list[float] = []
    for _, row_t in target_df.iterrows():
        st_r = str(row_t["state"])
        yr_r = int(row_t["year"])
        origin_yr = yr_r - 2
        # ZERO LOOK-AHEAD: standing at origin_yr = yr - 2, only NFHS rounds published <= origin_yr exist!
        rd_avail = latest_released_nfhs_round(origin_yr)
        nf_tbl = nf_rec_map[rd_avail]
        sr = srs_idx.loc[st_r]
        h_yrs = [hy for hy in range(2015, origin_yr + 1) if f"y{hy}" in sr.index and pd.notna(sr[f"y{hy}"])]
        h_vals = [float(sr[f"y{hy}"]) for hy in h_yrs]
        row1 = {**_compute_causal_lag_features(h_yrs, h_vals, yr_r - 1)}
        for c in FUSION_NFHS_FEATURES:
            row1[c] = float(nf_tbl.loc[st_r, c]) if st_r in nf_tbl.index and c in nf_tbl.columns and pd.notna(nf_tbl.loc[st_r, c]) else np.nan
        y_mid = float(np.clip(h1_mdl.predict(pd.DataFrame([row1])[fcols])[0], 0.5, None))
        row2 = {**_compute_causal_lag_features(h_yrs + [yr_r - 1], h_vals + [y_mid], yr_r)}
        for c in FUSION_NFHS_FEATURES:
            row2[c] = row1[c]
        out_p.append(float(np.clip(h1_mdl.predict(pd.DataFrame([row2])[fcols])[0], 0.5, None)))
    return np.asarray(out_p, dtype=float)


def train_and_validate_short_term(
    h1_df: pd.DataFrame,
    h2_df: pd.DataFrame,
    panel_df: pd.DataFrame,
    srs_panel_df: pd.DataFrame,
    random_state: int = 42,
) -> dict[str, Any]:
    """Train, strictly causally select (ZERO manual overrides), and OOS-conformal-calibrate h=1 & h=2 refiners."""
    fcols = list(FUSION_CORE_FEATURES)
    ar2_cols = ["imr_lag1", "imr_lag2", "imr_vel", "imr_log_lag1"]

    # 1. h=1 strictly causal <=2023 training & expanding-window CV -> untouched 2024 evaluation
    tr1 = h1_df[h1_df["year"] <= 2023].copy().reset_index(drop=True)
    te1 = h1_df[h1_df["year"] == 2024].copy().reset_index(drop=True)
    y_tr1 = tr1["target_imr"].to_numpy(dtype=float)
    sw_tr1 = tr1["births_w"].to_numpy(dtype=float)
    sw_tr1 /= np.mean(sw_tr1)
    y_te1 = te1["target_imr"].to_numpy(dtype=float)
    pw_te1 = te1["pop_m"].to_numpy(dtype=float)

    h1_rows: list[dict[str, Any]] = []
    h1_oot_models: dict[str, Any] = {}
    h1_oot_preds: dict[str, np.ndarray] = {}
    h1_cv_resids: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cv_n, _, _, _ = _eval_h1_causal_cv(h1_df, ["imr_lag1"], None)
        yp_n = np.clip(te1["imr_lag1"].to_numpy(dtype=float), 0.5, None)
        h1_rows.append({"model": "Naive_Persistence", **cv_n, **compute_eval_metrics(y_te1, yp_n, pw_te1)})

        ar2 = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("regressor", HuberRegressor(alpha=3.0, epsilon=1.25, max_iter=3000))])
        cv_a, _, _, _ = _eval_h1_causal_cv(h1_df, ar2_cols, ar2)
        ar2_fit = clone(ar2)
        fit_with_weight(ar2_fit, tr1[ar2_cols], y_tr1, sample_weight=sw_tr1)
        yp_a = np.clip(ar2_fit.predict(te1[ar2_cols]), 0.5, None)
        h1_rows.append({"model": "LagOnly_AR2", **cv_a, **compute_eval_metrics(y_te1, yp_a, pw_te1)})

        h1_cands = build_h1_candidates(random_state=random_state)
        for mname, est in h1_cands.items():
            cv_m, yt_c, yp_c, maj_c = _eval_h1_causal_cv(h1_df, fcols, est)
            fitted = clone(est)
            fit_with_weight(fitted, tr1[fcols], y_tr1, sample_weight=sw_tr1)
            yp = np.clip(fitted.predict(te1[fcols]), 0.5, None)
            h1_oot_models[mname] = fitted
            h1_oot_preds[mname] = yp
            h1_cv_resids[mname] = (yt_c, yp_c, maj_c)
            h1_rows.append({"model": mname, **cv_m, **compute_eval_metrics(y_te1, yp, pw_te1)})

    # STRICT CAUSAL CV WINNER: ZERO manual tie-breaker override!
    h1_comp_df = pd.DataFrame(h1_rows).sort_values(["causal_cv_score", "cv_unwt_mae"], ascending=[False, True]).reset_index(drop=True)
    h1_ml_comp = h1_comp_df[~h1_comp_df["model"].isin(["Naive_Persistence", "LagOnly_AR2"])].reset_index(drop=True)
    h1_win_name = str(h1_ml_comp.iloc[0]["model"])
    h1_win_est = h1_cands[h1_win_name]
    h1_oot_2024_model = h1_oot_models[h1_win_name]
    h1_win_row_dict = h1_ml_comp.iloc[0].to_dict()

    # STRICTLY PRE-2024 OUT-OF-SAMPLE CONFORMAL CALIBRATION (zero 2024 leakage!)
    yt_c1, yp_c1, maj_c1 = h1_cv_resids[h1_win_name]
    q90_h1_major = compute_conformal_quantile(np.abs(yt_c1[maj_c1] - yp_c1[maj_c1]), alpha=0.10)
    q90_h1_all = compute_conformal_quantile(np.abs(yt_c1 - yp_c1), alpha=0.10)
    q90_h1_major_sqrt = compute_conformal_quantile(
        np.abs(np.sqrt(np.clip(yt_c1[maj_c1], 0.5, None)) - np.sqrt(np.clip(yp_c1[maj_c1], 0.5, None))), alpha=0.10
    )
    q90_h1_all_sqrt = compute_conformal_quantile(
        np.abs(np.sqrt(np.clip(yt_c1, 0.5, None)) - np.sqrt(np.clip(yp_c1, 0.5, None))), alpha=0.10
    )

    # Fit production h=1 refiner on full <= 2024 history (for 2025+ forward forecasting)
    y_h1_full = h1_df["target_imr"].to_numpy(dtype=float)
    sw_h1_full = h1_df["births_w"].to_numpy(dtype=float)
    sw_h1_full /= np.mean(sw_h1_full)
    tr1_22 = h1_df[h1_df["year"] <= 2022].copy().reset_index(drop=True)
    sw_tr1_22 = tr1_22["births_w"].to_numpy(dtype=float)
    sw_tr1_22 /= np.mean(sw_tr1_22)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        h1_final_model = clone(h1_win_est)
        fit_with_weight(h1_final_model, h1_df[fcols], y_h1_full, sample_weight=sw_h1_full)
        h1_oot_2022_model = clone(h1_win_est)
        fit_with_weight(h1_oot_2022_model, tr1_22[fcols], tr1_22["target_imr"].to_numpy(dtype=float), sample_weight=sw_tr1_22)

    # 2. h=2 strictly causal <=2022 training + nested CV tuning of recursive blend weight -> untouched 2024 test
    srs_p = srs_panel_df.copy()
    srs_p["state"] = srs_p["state"].map(canonicalize_state_name)
    srs_idx = srs_p.set_index("state")
    tot_nf = panel_df[(panel_df["area"] == "Total") & (panel_df["state"] != "India")].copy()
    nf_rec_map = {rd: tot_nf[tot_nf["round"] == rd].set_index("state") for rd in ("NFHS-3", "NFHS-4", "NFHS-5", "NFHS-6")}

    tr2 = h2_df[h2_df["year"] <= 2022].copy().reset_index(drop=True)
    te2 = h2_df[h2_df["year"] == 2024].copy().reset_index(drop=True)
    y_tr2 = tr2["target_imr"].to_numpy(dtype=float)
    sw_tr2 = tr2["births_w"].to_numpy(dtype=float)
    sw_tr2 /= np.mean(sw_tr2)
    y_te2 = te2["target_imr"].to_numpy(dtype=float)
    pw_te2 = te2["pop_m"].to_numpy(dtype=float)
    m22_te2 = te2["is_major_22"].to_numpy(dtype=bool)

    h2_rows: list[dict[str, Any]] = []
    h2_oot_models: dict[str, Any] = {}
    h2_oot_preds: dict[str, np.ndarray] = {}
    h2_cv_resids: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cv_n2, _, _, _ = _eval_h2_causal_cv(h2_df, ["imr_lag1"], None)
        yp_n2 = np.clip(te2["imr_lag1"].to_numpy(dtype=float), 0.5, None)
        m2_maj_n = compute_eval_metrics(y_te2[m22_te2], yp_n2[m22_te2], pw_te2[m22_te2])
        m2_all_n = compute_eval_metrics(y_te2, yp_n2, pw_te2)
        h2_rows.append(
            {
                "model": "Naive_2Yr_Persistence",
                **cv_n2,
                **m2_maj_n,
                "all34_unwt_r2_pct": m2_all_n["unwt_r2_pct"],
                "all34_unwt_wape_pct": m2_all_n["unwt_wape_acc_pct"],
                "all34_popwt_r2_pct": m2_all_n["popwt_r2_pct"],
            }
        )

        h2_cands = build_h2_candidates(random_state=random_state)
        for mname, est in h2_cands.items():
            cv_m, yt_c, yp_c, maj_c = _eval_h2_causal_cv(h2_df, fcols, est)
            fitted = clone(est)
            fit_with_weight(fitted, tr2[fcols], y_tr2, sample_weight=sw_tr2)
            yp = np.clip(fitted.predict(te2[fcols]), 0.5, None)
            h2_oot_models[mname] = fitted
            h2_oot_preds[mname] = yp
            h2_cv_resids[mname] = (yt_c, yp_c, maj_c)
            m2_maj = compute_eval_metrics(y_te2[m22_te2], yp[m22_te2], pw_te2[m22_te2])
            m2_all = compute_eval_metrics(y_te2, yp, pw_te2)
            h2_rows.append(
                {
                    "model": mname,
                    **cv_m,
                    **m2_maj,
                    "all34_unwt_r2_pct": m2_all["unwt_r2_pct"],
                    "all34_unwt_wape_pct": m2_all["unwt_wape_acc_pct"],
                    "all34_popwt_r2_pct": m2_all["popwt_r2_pct"],
                }
            )

        # Learn recursive-vs-direct blend weight strictly on causal pre-2024 CV (2021-2023)
        cv_pr_list, cv_pd_list, cv_yt_list, cv_pw_list, cv_maj_list = [], [], [], [], []
        # Best direct h=2 candidate strictly by causal CV
        direct_df = pd.DataFrame([r for r in h2_rows if r["model"] != "Naive_2Yr_Persistence"]).sort_values(
            ["causal_cv_score", "cv_unwt_mae"], ascending=[False, True]
        )
        best_direct_name = str(direct_df.iloc[0]["model"])
        best_direct_est = h2_cands[best_direct_name]

        for vy in (2021, 2022, 2023):
            tr_a = h1_df[h1_df["year"] <= vy - 2] if (h1_df["year"] <= vy - 2).sum() >= 20 else h1_df[h1_df["year"] < vy]
            tr_b = h2_df[h2_df["year"] <= vy - 2] if (h2_df["year"] <= vy - 2).sum() >= 20 else h2_df[h2_df["year"] < vy]
            va_b = h2_df[h2_df["year"] == vy]
            sw_a = tr_a["births_w"].to_numpy(dtype=float)
            sw_a /= np.mean(sw_a)
            sw_b = tr_b["births_w"].to_numpy(dtype=float)
            sw_b /= np.mean(sw_b)
            m_a = clone(h1_win_est)
            fit_with_weight(m_a, tr_a[fcols], tr_a["target_imr"].to_numpy(dtype=float), sample_weight=sw_a)
            m_b = clone(best_direct_est)
            fit_with_weight(m_b, tr_b[fcols], tr_b["target_imr"].to_numpy(dtype=float), sample_weight=sw_b)
            cv_pr_list.append(_recursive_h2_rollout_strict(m_a, va_b, srs_idx, nf_rec_map, fcols))
            cv_pd_list.append(np.clip(m_b.predict(va_b[fcols]), 0.5, None))
            cv_yt_list.append(va_b["target_imr"].to_numpy(dtype=float))
            cv_pw_list.append(va_b["pop_m"].to_numpy(dtype=float))
            cv_maj_list.append(va_b["is_major_22"].to_numpy(dtype=bool))

        cv_pr = np.concatenate(cv_pr_list)
        cv_pd = np.concatenate(cv_pd_list)
        cv_yt = np.concatenate(cv_yt_list)
        cv_pw = np.concatenate(cv_pw_list)
        cv_maj = np.concatenate(cv_maj_list)

        best_w_rec = 0.0
        best_hyb_sc = -np.inf
        best_hyb_m: dict[str, float] = {}
        for w_cand in (0.0, 0.25, 0.40, 0.50, 0.65, 0.80, 1.0):
            p_blend = w_cand * cv_pr + (1.0 - w_cand) * cv_pd
            mc = compute_eval_metrics(cv_yt[cv_maj], p_blend[cv_maj], cv_pw[cv_maj])
            sc = 0.5 * mc["unwt_wape_acc_pct"] + 0.5 * mc["unwt_r2_pct"]
            if sc > best_hyb_sc:
                best_hyb_sc = sc
                best_w_rec = float(w_cand)
                best_hyb_m = mc

        cv_hyb_pred = best_w_rec * cv_pr + (1.0 - best_w_rec) * cv_pd
        h2_cv_resids["Unified_H2_Hybrid_Recursive"] = (cv_yt, cv_hyb_pred, cv_maj)
        yp2_rec_24 = _recursive_h2_rollout_strict(h1_oot_2022_model, te2, srs_idx, nf_rec_map, fcols)
        yp2_hyb_24 = best_w_rec * yp2_rec_24 + (1.0 - best_w_rec) * h2_oot_preds[best_direct_name]
        h2_oot_preds["Unified_H2_Hybrid_Recursive"] = yp2_hyb_24
        m2_maj_hyb = compute_eval_metrics(y_te2[m22_te2], yp2_hyb_24[m22_te2], pw_te2[m22_te2])
        m2_all_hyb = compute_eval_metrics(y_te2, yp2_hyb_24, pw_te2)
        h2_rows.append(
            {
                "model": "Unified_H2_Hybrid_Recursive",
                "cv_unwt_wape_pct": best_hyb_m["unwt_wape_acc_pct"],
                "cv_unwt_r2_pct": best_hyb_m["unwt_r2_pct"],
                "cv_unwt_mae": best_hyb_m["unwt_mae"],
                "causal_cv_score": round(best_hyb_sc, 2),
                **m2_maj_hyb,
                "all34_unwt_r2_pct": m2_all_hyb["unwt_r2_pct"],
                "all34_unwt_wape_pct": m2_all_hyb["unwt_wape_acc_pct"],
                "all34_popwt_r2_pct": m2_all_hyb["popwt_r2_pct"],
            }
        )

    # STRICT CAUSAL CV WINNER: ZERO manual override!
    h2_comp_df = pd.DataFrame(h2_rows).sort_values(["causal_cv_score", "cv_unwt_mae"], ascending=[False, True]).reset_index(drop=True)
    h2_ml_comp = h2_comp_df[h2_comp_df["model"] != "Naive_2Yr_Persistence"].reset_index(drop=True)
    h2_win_name = str(h2_ml_comp.iloc[0]["model"])
    if h2_win_name == "Unified_H2_Hybrid_Recursive":
        h2_base_name = best_direct_name
        h2_rec_weight = best_w_rec
    else:
        h2_base_name = h2_win_name
        h2_rec_weight = 0.0
    h2_win_est = h2_cands[h2_base_name]
    h2_oot_2024_model = h2_oot_models[h2_base_name]
    h2_win_row_dict = h2_ml_comp.iloc[0].to_dict()

    # STRICTLY PRE-2024 OUT-OF-SAMPLE CONFORMAL CALIBRATION FOR h=2
    yt_c2, yp_c2, maj_c2 = h2_cv_resids[h2_win_name]
    q90_h2_major = compute_conformal_quantile(np.abs(yt_c2[maj_c2] - yp_c2[maj_c2]), alpha=0.10)
    q90_h2_all = compute_conformal_quantile(np.abs(yt_c2 - yp_c2), alpha=0.10)
    q90_h2_major_sqrt = compute_conformal_quantile(
        np.abs(np.sqrt(np.clip(yt_c2[maj_c2], 0.5, None)) - np.sqrt(np.clip(yp_c2[maj_c2], 0.5, None))), alpha=0.10
    )
    q90_h2_all_sqrt = compute_conformal_quantile(
        np.abs(np.sqrt(np.clip(yt_c2, 0.5, None)) - np.sqrt(np.clip(yp_c2, 0.5, None))), alpha=0.10
    )

    y_h2_full = h2_df["target_imr"].to_numpy(dtype=float)
    sw_h2_full = h2_df["births_w"].to_numpy(dtype=float)
    sw_h2_full /= np.mean(sw_h2_full)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        h2_final_model = clone(h2_win_est)
        fit_with_weight(h2_final_model, h2_df[fcols], y_h2_full, sample_weight=sw_h2_full)

    # Assemble strictly OOS 2024 backtest tables using strictly pre-2024 conformal quantiles
    yp1_24 = h1_oot_preds[h1_win_name]
    lo1_24, hi1_24 = zip(*[sqrt_conformal_interval(float(v), q90_h1_major_sqrt) for v in yp1_24])
    bt1 = pd.DataFrame(
        {
            "state": te1["state"],
            "is_major_state": True,
            "horizon_used": 1,
            "prior_srs_imr": te1["imr_lag1"],
            "actual_2024_imr": y_te1,
            "pred_2024_imr": np.round(yp1_24, 2),
            "lower_90": np.round(lo1_24, 2),
            "upper_90": np.round(hi1_24, 2),
            "residual": np.round(yp1_24 - y_te1, 2),
            "abs_error": np.round(np.abs(yp1_24 - y_te1), 2),
            "pop_m": pw_te1,
        }
    )

    small_mask2 = ~m22_te2
    yp2_small = h2_oot_preds[h2_win_name][small_mask2]
    lo2_s, hi2_s = zip(*[sqrt_conformal_interval(float(v), q90_h2_all_sqrt) for v in yp2_small])
    te2_small = te2[small_mask2].reset_index(drop=True)
    y_te2_small = y_te2[small_mask2]
    bt2_small = pd.DataFrame(
        {
            "state": te2_small["state"],
            "is_major_state": False,
            "horizon_used": 2,
            "prior_srs_imr": te2_small["imr_lag1"],
            "actual_2024_imr": y_te2_small,
            "pred_2024_imr": np.round(yp2_small, 2),
            "lower_90": np.round(lo2_s, 2),
            "upper_90": np.round(hi2_s, 2),
            "residual": np.round(yp2_small - y_te2_small, 2),
            "abs_error": np.round(np.abs(yp2_small - y_te2_small), 2),
            "pop_m": pw_te2[small_mask2],
        }
    )
    backtest_2024_all34 = (
        pd.concat([bt1, bt2_small], ignore_index=True)
        .sort_values("actual_2024_imr", ascending=False)
        .reset_index(drop=True)
    )
    oot_2024_all34_metrics = compute_eval_metrics(
        backtest_2024_all34["actual_2024_imr"].to_numpy(),
        backtest_2024_all34["pred_2024_imr"].to_numpy(),
        backtest_2024_all34["pop_m"].to_numpy(),
    )
    oot_2024_major22_pi_cov = float(
        np.mean((bt1["actual_2024_imr"] >= bt1["lower_90"]) & (bt1["actual_2024_imr"] <= bt1["upper_90"]))
    )
    oot_2024_all34_pi_cov = float(
        np.mean(
            (backtest_2024_all34["actual_2024_imr"] >= backtest_2024_all34["lower_90"])
            & (backtest_2024_all34["actual_2024_imr"] <= backtest_2024_all34["upper_90"])
        )
    )

    yp2_all = h2_oot_preds[h2_win_name]
    lo2_all, hi2_all = zip(
        *[sqrt_conformal_interval(float(v), q90_h2_major_sqrt if is_m else q90_h2_all_sqrt) for v, is_m in zip(yp2_all, m22_te2)]
    )
    backtest_2024_h2_df = pd.DataFrame(
        {
            "state": te2["state"],
            "is_major_state": m22_te2,
            "srs_2022": te2["imr_lag1"],
            "actual_2024_imr": y_te2,
            "pred_2024_h2_imr": np.round(yp2_all, 2),
            "lower_90": np.round(lo2_all, 2),
            "upper_90": np.round(hi2_all, 2),
            "residual": np.round(yp2_all - y_te2, 2),
            "abs_error": np.round(np.abs(yp2_all - y_te2), 2),
            "pop_m": pw_te2,
        }
    ).sort_values("actual_2024_imr", ascending=False).reset_index(drop=True)
    oot_2024_h2_pi_cov_maj = float(
        np.mean(
            (backtest_2024_h2_df.loc[backtest_2024_h2_df["is_major_state"], "actual_2024_imr"] >= backtest_2024_h2_df.loc[backtest_2024_h2_df["is_major_state"], "lower_90"])
            & (backtest_2024_h2_df.loc[backtest_2024_h2_df["is_major_state"], "actual_2024_imr"] <= backtest_2024_h2_df.loc[backtest_2024_h2_df["is_major_state"], "upper_90"])
        )
    )

    return {
        "h1_comparison_df": h1_comp_df,
        "h2_comparison_df": h2_comp_df,
        "h1_winner_name": h1_win_name,
        "h2_winner_name": h2_win_name,
        "h2_base_name": h2_base_name,
        "h2_recursive_weight": h2_rec_weight,
        "h1_final_model": h1_final_model,
        "h2_final_model": h2_final_model,
        "h1_oot_2024_model": h1_oot_2024_model,
        "h1_oot_2022_model": h1_oot_2022_model,
        "h2_oot_2024_model": h2_oot_2024_model,
        "h1_oot_2024_major22": h1_win_row_dict,
        "h2_oot_2024_major22": h2_win_row_dict,
        "backtest_2024_all34_df": backtest_2024_all34,
        "backtest_2024_h2_df": backtest_2024_h2_df,
        "oot_2024_all34_combined": oot_2024_all34_metrics,
        "oot_2024_major22_pi_coverage_90": round(oot_2024_major22_pi_cov, 4),
        "oot_2024_all34_pi_coverage_90": round(oot_2024_all34_pi_cov, 4),
        "oot_2024_h2_major22_pi_coverage_90": round(oot_2024_h2_pi_cov_maj, 4),
        "conformal_q90_short": {
            "h1_major": float(q90_h1_major),
            "h1_all": float(q90_h1_all),
            "h1_major_sqrt": float(q90_h1_major_sqrt),
            "h1_all_sqrt": float(q90_h1_all_sqrt),
            "h2_major": float(q90_h2_major),
            "h2_all": float(q90_h2_all),
            "h2_major_sqrt": float(q90_h2_major_sqrt),
            "h2_all_sqrt": float(q90_h2_all_sqrt),
        },
        "h1_pre2024_oos_cv_major22": compute_eval_metrics(yt_c1[maj_c1], yp_c1[maj_c1]),
        "h1_pre2024_oos_cv_all34": compute_eval_metrics(yt_c1, yp_c1),
    }
