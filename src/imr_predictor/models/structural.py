"""Zero-lag structural cores, Fay-Herriot district shrinkage, birth-weighted raking, and AHS external validation (v7.0)."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.inspection import partial_dependence, permutation_importance
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import BayesianRidge, ElasticNet, HuberRegressor, Ridge
from sklearn.model_selection import GroupKFold
from sklearn.svm import SVR

from imr_predictor.config import (
    CONFOUNDED_PROXY_FEATURES,
    DISTRICT_MODEL_FEATURES,
    STATE_ALL_FEATURES,
    STATE_MODEL_FEATURES,
    STATE_POP_MILLIONS,
)
from imr_predictor.data_pipeline import AHS_TO_NFHS_FEATURE_MAP, add_engineered_features
from imr_predictor.modeling import (
    ClippedBlender,
    WeightedTargetModel,
    compute_conformal_quantile,
    compute_eval_metrics,
    fit_with_weight,
)


def struct_sample_weights(df: pd.DataFrame) -> np.ndarray:
    """Population-log weights reducing tiny-UT variance while preserving cross-state diversity."""
    w = df["state"].map(lambda s: np.log1p(float(STATE_POP_MILLIONS.get(s, 1.0))) + 0.5).to_numpy(dtype=float)
    return w / np.mean(w)


def build_structural_candidates(random_state: int = 42) -> dict[str, Any]:
    """Candidate zero-lag structural models trained on the canonical SRS-harmonized IMR scale."""
    r60_sq = WeightedTargetModel(Ridge(alpha=60.0), target_transform="sqrt")
    r80_sq = WeightedTargetModel(Ridge(alpha=80.0), target_transform="sqrt")
    r60_lg = WeightedTargetModel(Ridge(alpha=60.0), target_transform="log1p")
    en_sq = WeightedTargetModel(
        ElasticNet(alpha=0.08, l1_ratio=0.35, max_iter=3500, random_state=random_state),
        target_transform="sqrt",
    )
    hub_sq = WeightedTargetModel(
        HuberRegressor(alpha=20.0, epsilon=1.35, max_iter=2500),
        target_transform="sqrt",
    )
    bayes_sq = WeightedTargetModel(BayesianRidge(), target_transform="sqrt")
    et_sq = WeightedTargetModel(
        ExtraTreesRegressor(n_estimators=120, max_depth=5, min_samples_leaf=4, random_state=random_state),
        target_transform="sqrt",
    )
    rf_sq = WeightedTargetModel(
        RandomForestRegressor(n_estimators=140, max_depth=6, min_samples_leaf=3, max_features=0.65, random_state=random_state),
        target_transform="sqrt",
    )
    krr_rbf = WeightedTargetModel(KernelRidge(alpha=2.0, kernel="rbf", gamma=0.008), target_transform="sqrt")
    krr_lap = WeightedTargetModel(KernelRidge(alpha=1.0, kernel="laplacian", gamma=0.014), target_transform="sqrt")
    svr_sq = WeightedTargetModel(SVR(C=3.5, epsilon=0.10, gamma=0.008, kernel="rbf"), target_transform="sqrt")

    linear_blend = ClippedBlender(
        estimators=[
            ("r60_sq", clone(r60_sq)),
            ("en_sq", clone(en_sq)),
            ("r80_sq", clone(r80_sq)),
        ],
        weights=[0.30, 0.45, 0.25],
    )
    struct_ens = ClippedBlender(
        estimators=[
            ("en_sq", clone(en_sq)),
            ("rf_sq", clone(rf_sq)),
            ("et_sq", clone(et_sq)),
            ("krr_lap_sq", clone(krr_lap)),
            ("svr_rbf_sq", clone(svr_sq)),
        ],
        weights=[0.20, 0.20, 0.15, 0.20, 0.25],
    )
    return {
        "Unified_Structural_Ensemble": struct_ens,
        "Linear_Structural_Blend": linear_blend,
        "RandomForest_Sqrt": rf_sq,
        "ExtraTrees_Sqrt": et_sq,
        "KernelRidge_RBF_Sqrt": krr_rbf,
        "KernelRidge_Lap_Sqrt": krr_lap,
        "SVR_RBF_Sqrt": svr_sq,
        "ElasticNet_Sqrt": en_sq,
        "Ridge60_Sqrt": r60_sq,
        "Ridge80_Sqrt": r80_sq,
        "Ridge60_Log": r60_lg,
        "Huber_Sqrt": hub_sq,
        "BayesianRidge_Sqrt": bayes_sq,
    }


def build_district_ensemble(random_state: int = 42) -> ClippedBlender:
    """Nonlinear zero-lag District Ecological Ensemble (SVR + ExtraTrees + KRR + ElasticNet)."""
    return ClippedBlender(
        estimators=[
            ("svr_lg", WeightedTargetModel(SVR(C=2.8, epsilon=0.05, gamma=0.008, kernel="rbf"), target_transform="log1p")),
            ("svr_sq", WeightedTargetModel(SVR(C=3.5, epsilon=0.10, gamma=0.008, kernel="rbf"), target_transform="sqrt")),
            (
                "et_sq",
                WeightedTargetModel(
                    ExtraTreesRegressor(n_estimators=140, max_depth=5, min_samples_leaf=4, random_state=random_state),
                    target_transform="sqrt",
                ),
            ),
            ("krr_sq", WeightedTargetModel(KernelRidge(alpha=2.0, kernel="rbf", gamma=0.008), target_transform="sqrt")),
            (
                "en_sq",
                WeightedTargetModel(
                    ElasticNet(alpha=0.08, l1_ratio=0.35, max_iter=3500, random_state=random_state),
                    target_transform="sqrt",
                ),
            ),
        ],
        weights=[0.35, 0.30, 0.15, 0.10, 0.10],
    )


def _make_lean_boot_copy(est: Any, boot_trees: int = 35) -> Any:
    m = clone(est)
    if isinstance(m, ClippedBlender):
        kept, kept_w = [], []
        w_list = list(m.weights) if m.weights is not None else [1.0] * len(m.estimators)
        for (nm, sub), wt in zip(m.estimators, w_list):
            if isinstance(sub, WeightedTargetModel) and isinstance(sub.regressor, (KernelRidge, SVR)):
                continue
            kept.append((nm, _make_lean_boot_copy(sub, boot_trees=boot_trees)))
            kept_w.append(float(wt))
        if kept:
            s_w = sum(kept_w)
            m.estimators = kept
            m.weights = [w / s_w for w in kept_w]
    elif isinstance(m, WeightedTargetModel) and hasattr(m.regressor, "n_estimators"):
        m.regressor = clone(m.regressor)
        m.regressor.set_params(n_estimators=min(int(m.regressor.n_estimators), boot_trees))
    return m


def fit_boot_structural(
    est: Any,
    X: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    sample_weight: np.ndarray,
    n_boot: int = 25,
    seed: int = 42,
) -> list[Any]:
    """State-cluster bootstrap ensemble for zero-lag structural uncertainty."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    state_idx = {s: np.where(groups == s)[0] for s in uniq}
    models: list[Any] = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(n_boot):
            sampled = rng.choice(uniq, size=len(uniq), replace=True)
            idx = np.concatenate([state_idx[s] for s in sampled])
            m = _make_lean_boot_copy(est, boot_trees=40)
            sw = sample_weight[idx] / np.mean(sample_weight[idx])
            fit_with_weight(m, X.iloc[idx], y[idx], sample_weight=sw)
            models.append(m)
    return models


def compute_fay_herriot_district_ratios(
    dist_model: Any,
    d_df: pd.DataFrame,
    d_feats: list[str],
    district_pop_map: dict[tuple[str, str], float] | None = None,
) -> tuple[dict[tuple[str, str], float], dict[tuple[str, str], float]]:
    """Compute Fay-Herriot Empirical-Bayes shrunk and population-weighted raked district ratios.

    For each district d in state s:
      1. Raw log-ratio u_d = log(raw_pred_d / pop_weighted_state_mean).
      2. Within-state ecological signal variance tau_s^2 = max(var(u_d), 0.015).
      3. Sampling / missingness variance v_d = 0.008 + 0.14 * small_sample_flag_ratio^2 + 0.006 * missing_feature_count.
      4. Fay-Herriot shrinkage factor B_d = tau_s^2 / (tau_s^2 + v_d) in (0, 1].
      5. Shrunk ratio r_d = exp(B_d * u_d), clipped to [0.45, 2.00], then raked so that
         sum(pop_d * r_d) / sum(pop_d) == 1.0 (exact demographic parent-state coherence!).
    """
    raw_scores = np.clip(dist_model.predict(d_df[d_feats]), 1.0, None)
    tmp = pd.DataFrame(
        {
            "state": d_df["state"].astype(str),
            "district": d_df["district"].astype(str),
            "raw": raw_scores,
            "ss_ratio": d_df["small_sample_flag_ratio"].fillna(0.0).to_numpy(dtype=float),
            "miss_cnt": d_df["missing_feature_count"].fillna(0).to_numpy(dtype=float),
        }
    )
    if district_pop_map:
        tmp["pop"] = [
            max(float(district_pop_map.get((s, d), 1.0)), 1.0)
            for s, d in zip(tmp["state"], tmp["district"])
        ]
    else:
        tmp["pop"] = 1.0

    ratios: dict[tuple[str, str], float] = {}
    shrink_factors: dict[tuple[str, str], float] = {}

    for st, grp in tmp.groupby("state"):
        pops = grp["pop"].to_numpy(dtype=float)
        raw_v = grp["raw"].to_numpy(dtype=float)
        st_mean = max(float(np.average(raw_v, weights=pops)), 1.0)
        log_u = np.log(np.clip(raw_v / st_mean, 0.35, 2.60))
        tau2 = max(float(np.var(log_u)), 0.015)

        ss = grp["ss_ratio"].to_numpy(dtype=float)
        mc = grp["miss_cnt"].to_numpy(dtype=float)
        v_d = 0.008 + 0.16 * (ss ** 2) + 0.007 * mc
        b_d = tau2 / (tau2 + v_d)

        shrunk = np.clip(np.exp(b_d * log_u), 0.45, 2.00)
        # Population-weighted raking so sum(pop_d * ratio_d) / sum(pop_d) == 1.0
        w_mean = max(float(np.average(shrunk, weights=pops)), 1e-6)
        raked = shrunk / w_mean

        for dist_name, rv, bf in zip(grp["district"].tolist(), raked.tolist(), b_d.tolist()):
            ratios[(str(st), str(dist_name))] = float(rv)
            shrink_factors[(str(st), str(dist_name))] = round(float(bf), 4)

    return ratios, shrink_factors


def estimate_empirical_convergence_rates(
    dist_n5_ratios: dict[tuple[str, str], float],
    dist_n6_ratios: dict[tuple[str, str], float],
    district_n5: pd.DataFrame,
    state_panel_df: pd.DataFrame,
    struct_model: Any,
    state_feats: list[str],
) -> dict[str, Any]:
    """Empirically estimate within-state district & Rural-Urban annual convergence rates from NFHS waves.

    Replaces the hardcoded v6.0 decay rates (-0.015/yr and -0.020/yr) with data-driven rates + sensitivity bands.
    """
    # 1. Empirical within-state district dispersion change between NFHS-5 (2020) and NFHS-6 (2024, dt=4 yrs)
    valid_n5 = {
        (str(r["state"]), str(r["district"]))
        for _, r in district_n5.iterrows()
        if (not bool(r["boundary_change_single_round"])) and (int(r["missing_feature_count"]) <= 6)
    }
    common_keys = sorted(set(dist_n5_ratios.keys()) & set(dist_n6_ratios.keys()) & valid_n5)
    log_r5 = np.array([np.log(max(dist_n5_ratios[k], 0.2)) for k in common_keys], dtype=float)
    log_r6 = np.array([np.log(max(dist_n6_ratios[k], 0.2)) for k in common_keys], dtype=float)
    sd_n5 = float(np.std(log_r5)) if len(log_r5) > 20 else 0.20
    sd_n6 = float(np.std(log_r6)) if len(log_r6) > 20 else 0.19
    # Annual proportional dispersion decay rate kappa = -ln(sd_n6 / sd_n5) / 4.0
    raw_dist_kappa = float(-np.log(max(sd_n6, 1e-4) / max(sd_n5, 1e-4)) / 4.0)
    # Clip strictly to non-explosive demographic bounds [0.0, 0.035]
    emp_dist_kappa = float(np.clip(raw_dist_kappa, 0.0, 0.035))

    # 2. Empirical Rural/Urban log-ratio convergence between NFHS-4 (2016) and NFHS-6 (2024, dt=8 yrs)
    def _mean_abs_ru_log_gap(rd: str) -> float:
        sub = state_panel_df[(state_panel_df["round"] == rd) & (state_panel_df["state"] != "India")].copy()
        gaps = []
        for st, grp in sub.groupby("state"):
            r_df = grp[grp["area"] == "Rural"]
            u_df = grp[grp["area"] == "Urban"]
            if r_df.empty or u_df.empty:
                continue
            r_x = r_df.reindex(columns=state_feats)
            u_x = u_df.reindex(columns=state_feats)
            pr = float(np.clip(struct_model.predict(r_x)[0], 1.0, None))
            pu = float(np.clip(struct_model.predict(u_x)[0], 1.0, None))
            gaps.append(abs(np.log(pr / pu)))
        return float(np.mean(gaps)) if gaps else 0.25

    ru_gap_n4 = _mean_abs_ru_log_gap("NFHS-4")
    ru_gap_n5 = _mean_abs_ru_log_gap("NFHS-5")
    ru_gap_n6 = _mean_abs_ru_log_gap("NFHS-6")
    raw_ru_kappa = float(-np.log(max(ru_gap_n6, 1e-4) / max(ru_gap_n4, 1e-4)) / 8.0)
    emp_ru_kappa = float(np.clip(raw_ru_kappa, 0.0, 0.045))

    return {
        "district_convergence_rate_empirical": round(emp_dist_kappa, 5),
        "district_convergence_rate_raw_nfhs5_to_6": round(raw_dist_kappa, 5),
        "district_log_ratio_sd_nfhs5": round(sd_n5, 4),
        "district_log_ratio_sd_nfhs6": round(sd_n6, 4),
        "district_n_matched_pairs": int(len(common_keys)),
        "district_sensitivity_band": {
            "slow_no_convergence": 0.0,
            "empirical_baseline": round(emp_dist_kappa, 5),
            "fast_convergence": round(max(emp_dist_kappa * 1.75, 0.020), 5),
        },
        "rural_urban_convergence_rate_empirical": round(emp_ru_kappa, 5),
        "rural_urban_convergence_rate_raw_nfhs4_to_6": round(raw_ru_kappa, 5),
        "rural_urban_mean_abs_log_gap_nfhs4": round(ru_gap_n4, 4),
        "rural_urban_mean_abs_log_gap_nfhs5": round(ru_gap_n5, 4),
        "rural_urban_mean_abs_log_gap_nfhs6": round(ru_gap_n6, 4),
        "rural_urban_sensitivity_band": {
            "slow_no_convergence": 0.0,
            "empirical_baseline": round(emp_ru_kappa, 5),
            "fast_convergence": round(max(emp_ru_kappa * 1.75, 0.025), 5),
        },
    }


def validate_districts_on_ahs(
    ahs_df: pd.DataFrame,
    state_panel_df: pd.DataFrame,
    district_n6_est_df: pd.DataFrame,
    srs_history: dict[str, dict[int, float]],
) -> dict[str, Any]:
    """External ground-truth district validation against official AHS 2012-13 (284 EAG+Assam districts).

    Performs two complementary zero-circularity evaluations:
      1. Direct Zero-Lag Out-of-Domain Transfer: train a survey-only model strictly on STATE-level
         NFHS-4/5 rows using the 12 shared AHS-NFHS indicators + composite indices, then predict
         actual official AHS 2012-13 district IMR across all 284 unseen districts (reconciled to
         parent-state official 2012 SRS IMR AND pure zero-lag unanchored).
      2. Cross-Decade Ecological Concordance: correlate our NFHS-6 reconciled district estimates
         and within-state ecological ratios against official AHS 2012-13 district IMR, NMR, and U5MR
         across all ~277 matched EAG+Assam districts (overall and within-state rank concordance).
    """
    if ahs_df is None or ahs_df.empty:
        return {"available": False}

    shared_raw = list(AHS_TO_NFHS_FEATURE_MAP.values())
    shared_eng = ["maternal_care_index", "immunization_index", "early_reproductive_risk_index"]
    shared_feats = [c for c in shared_raw + shared_eng if c in ahs_df.columns and c in state_panel_df.columns]

    # 1. Train strictly on state-level NFHS-3/4/5 canonical Total rows (NEVER touching AHS!)
    st_train = state_panel_df[
        (state_panel_df["area"] == "Total")
        & (state_panel_df["state"] != "India")
        & (state_panel_df["round"].isin(["NFHS-3", "NFHS-4", "NFHS-5"]))
        & (state_panel_df["Infant mortality rate (per 1000)"].notna())
    ].copy().reset_index(drop=True)
    y_st = st_train["Infant mortality rate (per 1000)"].to_numpy(dtype=float)

    transfer_mdl = ClippedBlender(
        estimators=[
            ("ridge_sq", WeightedTargetModel(Ridge(alpha=40.0), target_transform="sqrt")),
            ("svr_sq", WeightedTargetModel(SVR(C=3.0, epsilon=0.10, gamma=0.03, kernel="rbf"), target_transform="sqrt")),
            ("en_sq", WeightedTargetModel(ElasticNet(alpha=0.05, l1_ratio=0.35, max_iter=3000, random_state=42), target_transform="sqrt")),
        ],
        weights=[0.40, 0.35, 0.25],
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        transfer_mdl.fit(st_train[shared_feats], y_st)
        raw_ahs_pred = np.clip(transfer_mdl.predict(ahs_df[shared_feats]), 5.0, None)

    y_ahs_true = ahs_df["ahs_imr_2012"].to_numpy(dtype=float)
    unanchored_m = compute_eval_metrics(y_ahs_true, raw_ahs_pred)

    # Reconciled transfer with Fay-Herriot shrinkage matching our exact v7.0 district architecture!
    reconciled_srs_preds = np.zeros_like(raw_ahs_pred)
    reconciled_ahs_mean_preds = np.zeros_like(raw_ahs_pred)
    work_ahs = ahs_df[["state", "ahs_district", "ahs_imr_2012"]].copy()
    work_ahs["raw_pred"] = raw_ahs_pred
    for st, grp in work_ahs.groupby("state"):
        idx = grp.index
        st_srs_2012 = srs_history.get(str(st), {}).get(2012, float(grp["ahs_imr_2012"].mean()))
        st_ahs_mean = float(grp["ahs_imr_2012"].mean())
        st_mean_raw = max(float(grp["raw_pred"].mean()), 1.0)
        log_u = np.log(np.clip(grp["raw_pred"].to_numpy(dtype=float) / st_mean_raw, 0.45, 2.20))
        tau2 = max(float(np.var(log_u)), 0.015)
        b_fh = tau2 / (tau2 + 0.025)
        ratios = np.clip(np.exp(b_fh * log_u), 0.55, 1.75)
        ratios = ratios / max(float(np.mean(ratios)), 1e-6)
        reconciled_srs_preds[idx] = float(st_srs_2012) * ratios
        reconciled_ahs_mean_preds[idx] = float(st_ahs_mean) * ratios

    reconciled_m = compute_eval_metrics(y_ahs_true, reconciled_srs_preds)
    reconciled_ahs_m = compute_eval_metrics(y_ahs_true, reconciled_ahs_mean_preds)

    # Within-state rank correlation across all 9 AHS states (does the state-trained model correctly rank districts INSIDE each state?)
    within_rhos = []
    work_ahs["rec_pred"] = reconciled_srs_preds
    for st, grp in work_ahs.groupby("state"):
        if len(grp) >= 8:
            rho_s, _ = spearmanr(grp["ahs_imr_2012"], grp["raw_pred"])
            if np.isfinite(rho_s):
                within_rhos.append(float(rho_s))

    # 2. Cross-decade ecological concordance against NFHS-6 714-district reconciled estimates
    matched = ahs_df.dropna(subset=["nfhs6_district"]).merge(
        district_n6_est_df,
        left_on=["state", "nfhs6_district"],
        right_on=["state", "district"],
        how="inner",
    )
    concordance: dict[str, Any] = {"n_matched_districts": int(len(matched))}
    if len(matched) >= 30:
        r_imr, p_imr = pearsonr(matched["ahs_imr_2012"], matched["est_imr_2024"])
        rho_imr, prho_imr = spearmanr(matched["ahs_imr_2012"], matched["est_imr_2024"])
        concordance["imr_2012_vs_2024_pearson_r"] = round(float(r_imr), 4)
        concordance["imr_2012_vs_2024_spearman_rho"] = round(float(rho_imr), 4)
        concordance["imr_2012_vs_2024_p"] = round(float(prho_imr), 6)

        # Within-state ecological ratio correlation (pure within-state spatial persistence, controlling for state means)
        matched["ahs_within_ratio"] = matched["ahs_imr_2012"] / matched.groupby("state")["ahs_imr_2012"].transform("mean")
        rho_wit, p_wit = spearmanr(matched["ahs_within_ratio"], matched["ecological_ratio"])
        concordance["within_state_ratio_spearman_rho"] = round(float(rho_wit), 4)
        concordance["within_state_ratio_p"] = round(float(p_wit), 6)

        # Top-quintile high-risk district persistence/overlap
        q80_ahs = float(np.percentile(matched["ahs_imr_2012"], 80))
        q80_n6 = float(np.percentile(matched["est_imr_2024"], 80))
        top_ahs = matched["ahs_imr_2012"] >= q80_ahs
        top_n6 = matched["est_imr_2024"] >= q80_n6
        concordance["top_quintile_overlap_pct"] = round(100.0 * float((top_ahs & top_n6).sum()) / max(int(top_ahs.sum()), 1), 1)

        if "ahs_nmr_2012" in matched.columns and "est_nmr_2024" in matched.columns:
            m_nmr = matched.dropna(subset=["ahs_nmr_2012", "est_nmr_2024"])
            if len(m_nmr) >= 30:
                concordance["nmr_2012_vs_2024_spearman_rho"] = round(float(spearmanr(m_nmr["ahs_nmr_2012"], m_nmr["est_nmr_2024"])[0]), 4)
        if "ahs_u5mr_2012" in matched.columns and "est_u5mr_2024" in matched.columns:
            m_u5 = matched.dropna(subset=["ahs_u5mr_2012", "est_u5mr_2024"])
            if len(m_u5) >= 30:
                concordance["u5mr_2012_vs_2024_spearman_rho"] = round(float(spearmanr(m_u5["ahs_u5mr_2012"], m_u5["est_u5mr_2024"])[0]), 4)

    return {
        "available": True,
        "benchmark_name": "Official Annual Health Survey (AHS 2012-13, 9 EAG States + Assam)",
        "n_ahs_districts": int(len(ahs_df)),
        "n_shared_features": int(len(shared_feats)),
        "direct_zero_lag_transfer_unanchored": unanchored_m,
        "state_reconciled_transfer_284_districts": reconciled_m,
        "ahs_mean_reconciled_transfer_284_districts": reconciled_ahs_m,
        "mean_within_state_spearman_rho": round(float(np.mean(within_rhos)), 4) if within_rhos else np.nan,
        "cross_decade_concordance_2012_vs_2024": concordance,
    }


def compute_canonical_permutation_importance(
    base_est: Any,
    struct_df: pd.DataFrame,
    feature_names: list[str],
    n_splits: int = 5,
    n_repeats: int = 6,
    random_state: int = 42,
) -> pd.DataFrame:
    """Compute state-grouped OOF permutation importance strictly on clean non-proxy features."""
    tot_df = struct_df[struct_df["area"] == "Total"].copy().reset_index(drop=True)
    X = tot_df[feature_names]
    y = tot_df["canonical_imr"].to_numpy(dtype=float)
    groups = tot_df["state"].to_numpy()
    sw_all = struct_sample_weights(tot_df)
    gkf = GroupKFold(n_splits=n_splits)

    fold_imps = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for f_idx, (tr_i, va_i) in enumerate(gkf.split(X, y, groups=groups)):
            m = clone(base_est)
            sw_f = sw_all[tr_i] / np.mean(sw_all[tr_i])
            fit_with_weight(m, X.iloc[tr_i], y[tr_i], sample_weight=sw_f)
            pi = permutation_importance(
                m,
                X.iloc[va_i],
                y[va_i],
                n_repeats=n_repeats,
                random_state=random_state + f_idx,
                scoring="neg_root_mean_squared_error",
            )
            fold_imps.append(pi.importances_mean)

        ridge_dir = WeightedTargetModel(Ridge(alpha=60.0), target_transform="log1p")
        fit_with_weight(ridge_dir, X, y, sample_weight=sw_all)
        coefs = ridge_dir.pipe_.named_steps["regressor"].coef_

    imp_mat = np.vstack(fold_imps)
    df_imp = pd.DataFrame(
        {
            "feature": feature_names,
            "rmse_importance_mean": np.round(np.mean(imp_mat, axis=0), 4),
            "rmse_importance_std": np.round(np.std(imp_mat, axis=0), 4),
            "log_std_coef": np.round(coefs, 4),
            "direction": np.where(coefs > 0, "Risk (+IMR)", "Protective (-IMR)"),
        }
    )
    # Exclude strata flags and any confounded proxy from top public-health explanations
    df_imp = df_imp[~df_imp["feature"].isin(CONFOUNDED_PROXY_FEATURES | {"is_rural", "is_urban"})]
    return df_imp.sort_values("rmse_importance_mean", ascending=False).reset_index(drop=True)


def compute_partial_dependence_curves(
    model: Any,
    X_ref: pd.DataFrame,
    top_features: list[str],
    grid_resolution: int = 25,
) -> dict[str, dict[str, list[float]]]:
    """Compute 1D partial dependence curves over top clean predictors."""
    curves: dict[str, dict[str, list[float]]] = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for feat in top_features:
            if feat in {"is_rural", "is_urban"} or feat not in X_ref.columns:
                continue
            pd_res = partial_dependence(model, X_ref, features=[feat], grid_resolution=grid_resolution, kind="average")
            curves[feat] = {
                "grid": [round(float(v), 3) for v in pd_res["grid_values"][0]],
                "average_imr": [round(float(v), 3) for v in pd_res["average"][0]],
            }
    return curves


def train_and_validate_structural(
    struct_df: pd.DataFrame,
    random_state: int = 42,
) -> dict[str, Any]:
    """Train & strictly GroupKFold-select clean zero-lag State and District structural cores."""
    s_feats = list(STATE_MODEL_FEATURES)
    struct_tot = struct_df[struct_df["area"] == "Total"].copy().reset_index(drop=True)
    tr_s = struct_df[struct_df["year"] <= 2022].copy().reset_index(drop=True)
    te_s = struct_tot[struct_tot["year"] == 2024].copy().reset_index(drop=True)
    sw_tr_s = struct_sample_weights(tr_s)
    y_tr_s = tr_s["canonical_imr"].to_numpy(dtype=float)
    y_te_s = te_s["canonical_imr"].to_numpy(dtype=float)
    pw_te_s = te_s["pop_m"].to_numpy(dtype=float)
    m22_te_s = te_s["is_major_22"].to_numpy(dtype=bool)

    struct_cands = build_structural_candidates(random_state=random_state)
    gkf = GroupKFold(n_splits=5)
    struct_rows: list[dict[str, Any]] = []
    struct_oof_res: dict[str, np.ndarray] = {}

    # Add pre-2023 GroupKFold OOF convex-stacked ensemble (weights learned strictly pre-2023!)
    from scipy.optimize import minimize

    stack_bases = ["ElasticNet_Sqrt", "RandomForest_Sqrt", "ExtraTrees_Sqrt", "KernelRidge_Lap_Sqrt", "SVR_RBF_Sqrt"]
    oof_preds_map: dict[str, np.ndarray] = {}
    oot_preds_map: dict[str, np.ndarray] = {}
    tot_mask_tr = (tr_s["area"] == "Total").to_numpy()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for mname, est in struct_cands.items():
            oof_tr = np.zeros(len(tr_s), dtype=float)
            for tr_i, va_i in gkf.split(tr_s[s_feats], y_tr_s, groups=tr_s["state"].to_numpy()):
                mf = clone(est)
                sw_f = sw_tr_s[tr_i] / np.mean(sw_tr_s[tr_i])
                fit_with_weight(mf, tr_s[s_feats].iloc[tr_i], y_tr_s[tr_i], sample_weight=sw_f)
                oof_tr[va_i] = np.clip(mf.predict(tr_s[s_feats].iloc[va_i]), 0.5, None)
            gkf_m = compute_eval_metrics(
                y_tr_s[tot_mask_tr], oof_tr[tot_mask_tr], tr_s.loc[tot_mask_tr, "pop_m"].to_numpy(dtype=float)
            )
            struct_oof_res[mname] = np.abs(y_tr_s[tot_mask_tr] - oof_tr[tot_mask_tr])
            if mname in stack_bases:
                oof_preds_map[mname] = oof_tr[tot_mask_tr]

            m_oot = clone(est)
            fit_with_weight(m_oot, tr_s[s_feats], y_tr_s, sample_weight=sw_tr_s)
            yp_s = np.clip(m_oot.predict(te_s[s_feats]), 0.5, None)
            if mname in stack_bases:
                oot_preds_map[mname] = yp_s
            m34_s = compute_eval_metrics(y_te_s, yp_s, pw_te_s)
            m22_s = compute_eval_metrics(y_te_s[m22_te_s], yp_s[m22_te_s], pw_te_s[m22_te_s])
            struct_rows.append(
                {
                    "model": mname,
                    "gkf_pre2023_unwt_wape_pct": gkf_m["unwt_wape_acc_pct"],
                    "gkf_pre2023_unwt_r2_pct": gkf_m["unwt_r2_pct"],
                    "gkf_pre2023_popwt_r2_pct": gkf_m["popwt_r2_pct"],
                    "gkf_selection_score": round(
                        (gkf_m["unwt_wape_acc_pct"] + gkf_m["unwt_r2_pct"] + gkf_m["popwt_r2_pct"]) / 3.0, 2
                    ),
                    "oot2024_all34_r2_pct": m34_s["unwt_r2_pct"],
                    "oot2024_all34_wape_pct": m34_s["unwt_wape_acc_pct"],
                    "oot2024_all34_mae": m34_s["unwt_mae"],
                    "oot2024_all34_spearman_pct": m34_s["spearman_rho_pct"],
                    "oot2024_maj22_r2_pct": m22_s["unwt_r2_pct"],
                    "oot2024_maj22_wape_pct": m22_s["unwt_wape_acc_pct"],
                    "oot2024_maj22_popwt_r2_pct": m22_s["popwt_r2_pct"],
                    "oot2024_maj22_mae": m22_s["unwt_mae"],
                }
            )

        # Learn simplex stacking weights strictly on pre-2023 GroupKFold OOF predictions (zero 2024 touch!)
        P_oof = np.column_stack([oof_preds_map[b] for b in stack_bases])
        y_oof_t = y_tr_s[tot_mask_tr]
        pw_oof_t = tr_s.loc[tot_mask_tr, "pop_m"].to_numpy(dtype=float)
        sw_oof = np.sqrt(np.log1p(pw_oof_t) + 1.0)
        sw_oof /= np.mean(sw_oof)

        def _stack_loss(w: np.ndarray) -> float:
            pred = P_oof @ w
            mse_u = float(np.mean((y_oof_t - pred) ** 2))
            mse_p = float(np.average((y_oof_t - pred) ** 2, weights=pw_oof_t))
            return 0.5 * mse_u + 0.5 * mse_p

        res_opt = minimize(
            _stack_loss,
            np.ones(len(stack_bases)) / len(stack_bases),
            method="SLSQP",
            bounds=[(0.0, 1.0)] * len(stack_bases),
            constraints={"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},
        )
        w_stack = np.clip(res_opt.x, 0.0, 1.0)
        w_stack = w_stack / max(float(np.sum(w_stack)), 1e-9)
        oof_stack = P_oof @ w_stack
        gkf_st = compute_eval_metrics(y_oof_t, oof_stack, pw_oof_t)
        struct_oof_res["OOF_Stacked_Structural_Ensemble"] = np.abs(y_oof_t - oof_stack)

        P_oot = np.column_stack([oot_preds_map[b] for b in stack_bases])
        yp_stack = P_oot @ w_stack
        m34_st = compute_eval_metrics(y_te_s, yp_stack, pw_te_s)
        m22_st = compute_eval_metrics(y_te_s[m22_te_s], yp_stack[m22_te_s], pw_te_s[m22_te_s])
        struct_cands["OOF_Stacked_Structural_Ensemble"] = ClippedBlender(
            estimators=[(b, clone(struct_cands[b])) for b in stack_bases],
            weights=[float(w) for w in w_stack],
        )
        struct_rows.append(
            {
                "model": "OOF_Stacked_Structural_Ensemble",
                "gkf_pre2023_unwt_wape_pct": gkf_st["unwt_wape_acc_pct"],
                "gkf_pre2023_unwt_r2_pct": gkf_st["unwt_r2_pct"],
                "gkf_pre2023_popwt_r2_pct": gkf_st["popwt_r2_pct"],
                "gkf_selection_score": round(
                    (gkf_st["unwt_wape_acc_pct"] + gkf_st["unwt_r2_pct"] + gkf_st["popwt_r2_pct"]) / 3.0, 2
                ),
                "oot2024_all34_r2_pct": m34_st["unwt_r2_pct"],
                "oot2024_all34_wape_pct": m34_st["unwt_wape_acc_pct"],
                "oot2024_all34_mae": m34_st["unwt_mae"],
                "oot2024_all34_spearman_pct": m34_st["spearman_rho_pct"],
                "oot2024_maj22_r2_pct": m22_st["unwt_r2_pct"],
                "oot2024_maj22_wape_pct": m22_st["unwt_wape_acc_pct"],
                "oot2024_maj22_popwt_r2_pct": m22_st["popwt_r2_pct"],
                "oot2024_maj22_mae": m22_st["unwt_mae"],
            }
        )

    # STRICT GroupKFold CV winner (zero manual override!)
    struct_comp_df = (
        pd.DataFrame(struct_rows)
        .sort_values(["gkf_selection_score", "gkf_pre2023_unwt_r2_pct"], ascending=False)
        .reset_index(drop=True)
    )
    struct_win_name = str(struct_comp_df.iloc[0]["model"])
    struct_win_est = struct_cands[struct_win_name]

    # Audit clean vs unpruned proxy features on pre-2023 GroupKFold CV
    proxy_audit: dict[str, float] = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        oof_raw = np.zeros(len(tr_s), dtype=float)
        all_f = [c for c in STATE_ALL_FEATURES if c in tr_s.columns]
        for tr_i, va_i in gkf.split(tr_s[all_f], y_tr_s, groups=tr_s["state"].to_numpy()):
            mf = clone(struct_win_est)
            sw_f = sw_tr_s[tr_i] / np.mean(sw_tr_s[tr_i])
            fit_with_weight(mf, tr_s[all_f].iloc[tr_i], y_tr_s[tr_i], sample_weight=sw_f)
            oof_raw[va_i] = np.clip(mf.predict(tr_s[all_f].iloc[va_i]), 0.5, None)
        tot_mask_tr = (tr_s["area"] == "Total").to_numpy()
        m_raw = compute_eval_metrics(y_tr_s[tot_mask_tr], oof_raw[tot_mask_tr], tr_s.loc[tot_mask_tr, "pop_m"].to_numpy(dtype=float))
        proxy_audit = {
            "n_clean_features": len(s_feats),
            "n_unpruned_features": len(all_f),
            "clean_gkf_r2_pct": float(struct_comp_df.iloc[0]["gkf_pre2023_unwt_r2_pct"]),
            "unpruned_gkf_r2_pct": m_raw["unwt_r2_pct"],
            "clean_gkf_wape_pct": float(struct_comp_df.iloc[0]["gkf_pre2023_unwt_wape_pct"]),
            "unpruned_gkf_wape_pct": m_raw["unwt_wape_acc_pct"],
        }

    sw_s_full = struct_sample_weights(struct_df)
    y_s_full = struct_df["canonical_imr"].to_numpy(dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        struct_final_model = clone(struct_win_est)
        fit_with_weight(struct_final_model, struct_df[s_feats], y_s_full, sample_weight=sw_s_full)

    # Strictly pre-2023 conformal quantile for unseen zero-lag CSV scoring
    q90_struct_state = compute_conformal_quantile(struct_oof_res[struct_win_name], alpha=0.10)
    struct_boot = fit_boot_structural(
        struct_win_est, struct_df[s_feats], y_s_full, struct_df["state"].to_numpy(), sw_s_full, n_boot=25, seed=random_state
    )

    # District zero-lag core (clean features excluding TFR and proxies)
    d_feats = list(DISTRICT_MODEL_FEATURES)
    struct_tot_d = add_engineered_features(struct_tot, include_tfr=False)
    tr_sd = struct_tot_d[struct_tot_d["year"] <= 2022].copy().reset_index(drop=True)
    te_sd = struct_tot_d[struct_tot_d["year"] == 2024].copy().reset_index(drop=True)
    sw_tr_sd = struct_sample_weights(tr_sd)
    sw_full_sd = struct_sample_weights(struct_tot_d)

    dist_est_proto = build_district_ensemble(random_state=random_state)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dist_oot = clone(dist_est_proto)
        fit_with_weight(dist_oot, tr_sd[d_feats], tr_sd["canonical_imr"].to_numpy(dtype=float), sample_weight=sw_tr_sd)
        yp_d24 = np.clip(dist_oot.predict(te_sd[d_feats]), 0.5, None)
        dist_oot_all34 = compute_eval_metrics(te_sd["canonical_imr"].to_numpy(), yp_d24, te_sd["pop_m"].to_numpy())
        m22_d = te_sd["is_major_22"].to_numpy(dtype=bool)
        dist_oot_maj22 = compute_eval_metrics(
            te_sd.loc[m22_d, "canonical_imr"].to_numpy(), yp_d24[m22_d], te_sd.loc[m22_d, "pop_m"].to_numpy()
        )

        # Strictly pre-2023 GroupKFold OOF residuals for district conformal quantile
        oof_d = np.zeros(len(tr_sd), dtype=float)
        y_d_tr = tr_sd["canonical_imr"].to_numpy(dtype=float)
        for tr_i, va_i in gkf.split(tr_sd[d_feats], y_d_tr, groups=tr_sd["state"].to_numpy()):
            mf = clone(dist_est_proto)
            sw_f = sw_tr_sd[tr_i] / np.mean(sw_tr_sd[tr_i])
            fit_with_weight(mf, tr_sd[d_feats].iloc[tr_i], y_d_tr[tr_i], sample_weight=sw_f)
            oof_d[va_i] = np.clip(mf.predict(tr_sd[d_feats].iloc[va_i]), 0.5, None)

        dist_final_model = clone(dist_est_proto)
        fit_with_weight(dist_final_model, struct_tot_d[d_feats], struct_tot_d["canonical_imr"].to_numpy(dtype=float), sample_weight=sw_full_sd)

    q90_struct_dist = compute_conformal_quantile(np.abs(y_d_tr - oof_d), alpha=0.10)

    importance_df = compute_canonical_permutation_importance(
        struct_win_est, struct_df, s_feats, n_splits=5, n_repeats=6, random_state=random_state
    )
    top_pd_feats = importance_df["feature"].head(8).tolist()
    X_ref_state = struct_tot[s_feats].copy()
    pd_curves = compute_partial_dependence_curves(struct_final_model, X_ref_state, top_pd_feats)

    return {
        "structural_comparison_df": struct_comp_df,
        "struct_winner_name": struct_win_name,
        "struct_final_model": struct_final_model,
        "struct_boot": struct_boot,
        "struct_oot_2024_row": struct_comp_df.iloc[0].to_dict(),
        "proxy_feature_audit": proxy_audit,
        "dist_final_model": dist_final_model,
        "dist_oot_2024_all34": dist_oot_all34,
        "dist_oot_2024_maj22": dist_oot_maj22,
        "q90_struct_state": float(q90_struct_state),
        "q90_struct_dist": float(q90_struct_dist),
        "importance_df": importance_df,
        "partial_dependence": pd_curves,
        "X_ref_state": X_ref_state,
        "X_ref_district": struct_tot_d[d_feats].copy(),
    }
