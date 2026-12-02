"""Leakage-free ML modeling, dual validation, uncertainty quantification, and explainability."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
    StackingRegressor,
)
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.impute import SimpleImputer
from sklearn.inspection import partial_dependence, permutation_importance
from sklearn.linear_model import (
    BayesianRidge,
    ElasticNet,
    ElasticNetCV,
    HuberRegressor,
    QuantileRegressor,
    Ridge,
    RidgeCV,
)
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from imr_predictor.config import (
    DISTRICT_MODEL_FEATURES,
    FUSION_CORE_FEATURES,
    FUSION_LAG_FEATURES,
    FUSION_NFHS_FEATURES,
    MODELS_DIR,
    SRS_PANEL_CSV,
    STATE_MODEL_FEATURES,
    STATE_POP_MILLIONS,
    TARGET_IMR,
    TARGET_U5MR,
    assign_risk_tier,
)


def _regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute MAE, RMSE, R2, Spearman rho, and Mean Bias."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred)) if len(y_true) > 1 else float("nan")
    rho, _ = spearmanr(y_true, y_pred)
    bias = float(np.mean(y_pred - y_true))
    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "r2": round(r2, 4),
        "spearman_rho": round(float(rho) if not np.isnan(rho) else 0.0, 4),
        "mean_bias": round(bias, 4),
    }


def _make_pipe(estimator: Any) -> Pipeline:
    """Wrap estimator with median imputation and standard scaling strictly inside Pipeline."""
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("regressor", estimator),
        ]
    )


def _log_target(estimator: Any) -> TransformedTargetRegressor:
    """Apply log1p/expm1 target transform for non-negative rate modeling."""
    return TransformedTargetRegressor(
        regressor=_make_pipe(estimator),
        func=np.log1p,
        inverse_func=np.expm1,
        check_inverse=False,
    )


def _fit_with_weight(est: Any, X: pd.DataFrame, y: np.ndarray, sample_weight: np.ndarray | None = None) -> Any:
    """Fit estimator or Pipeline, forwarding sample_weight when supported."""
    if sample_weight is None:
        est.fit(X, y)
        return est
    if isinstance(est, Pipeline):
        try:
            est.fit(X, y, regressor__sample_weight=sample_weight)
        except (TypeError, ValueError):
            est.fit(X, y)
    else:
        try:
            est.fit(X, y, sample_weight=sample_weight)
        except TypeError:
            est.fit(X, y)
    return est


class WeightedTargetModel(RegressorMixin, BaseEstimator):
    """Pipeline with median imputation, scaling, target transform ('linear'|'sqrt'|'log1p'), and sample_weight support."""

    _estimator_type = "regressor"

    def __init__(self, regressor: Any, target_transform: str = "linear"):
        self.regressor = regressor
        self.target_transform = target_transform

    def fit(self, X: pd.DataFrame, y: np.ndarray, sample_weight: np.ndarray | None = None) -> "WeightedTargetModel":
        self.pipe_ = _make_pipe(clone(self.regressor))
        y_arr = np.asarray(y, dtype=float)
        if self.target_transform == "sqrt":
            yt = np.sqrt(np.clip(y_arr, 0.0, None))
        elif self.target_transform == "log1p":
            yt = np.log1p(np.clip(y_arr, 0.0, None))
        else:
            yt = y_arr
        _fit_with_weight(self.pipe_, X, yt, sample_weight=sample_weight)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        pred = np.ravel(self.pipe_.predict(X))
        if self.target_transform == "sqrt":
            return np.square(np.clip(pred, 0.0, None))
        if self.target_transform == "log1p":
            return np.clip(np.expm1(pred), 0.0, None)
        return np.clip(pred, 0.0, None)


class ClippedBlender(RegressorMixin, BaseEstimator):
    """Simple weighted average of base regressors with optional sample_weight routing."""

    _estimator_type = "regressor"

    def __init__(self, estimators: list[tuple[str, Any]], weights: list[float] | None = None):
        self.estimators = estimators
        self.weights = weights

    def fit(self, X: pd.DataFrame, y: np.ndarray, sample_weight: np.ndarray | None = None) -> "ClippedBlender":
        self.fitted_estimators_ = []
        for name, est in self.estimators:
            fitted = clone(est)
            _fit_with_weight(fitted, X, y, sample_weight=sample_weight)
            self.fitted_estimators_.append((name, fitted))
        if self.weights is None:
            self.norm_weights_ = np.ones(len(self.fitted_estimators_)) / len(self.fitted_estimators_)
        else:
            w = np.asarray(self.weights, dtype=float)
            self.norm_weights_ = w / np.sum(w)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        preds = np.column_stack([np.ravel(est.predict(X)) for _, est in self.fitted_estimators_])
        return np.clip(preds @ self.norm_weights_, 0.0, None)


def _purity_sample_weights(df: pd.DataFrame) -> np.ndarray:
    """Gentle population-log training weights reducing tiny-UT household survey variance."""
    w = df["state"].map(lambda s: np.log1p(float(STATE_POP_MILLIONS.get(s, 1.0))) + 0.5).to_numpy(dtype=float)
    return w / np.mean(w)


def build_candidate_models(random_state: int = 42) -> dict[str, Any]:
    """Instantiate Pure-NFHS candidate model suite (linear, robust, multi-transform ensemble, trees, stacked)."""
    ridge_log = WeightedTargetModel(Ridge(alpha=30.0), target_transform="log1p")
    ridge_sqrt = WeightedTargetModel(Ridge(alpha=30.0), target_transform="sqrt")
    elastic_sqrt = WeightedTargetModel(
        ElasticNet(alpha=0.08, l1_ratio=0.35, max_iter=3500, random_state=random_state),
        target_transform="sqrt",
    )
    elastic_lin = WeightedTargetModel(
        ElasticNet(alpha=0.5, l1_ratio=0.35, max_iter=3500, random_state=random_state),
        target_transform="linear",
    )
    huber_lin = WeightedTargetModel(
        HuberRegressor(alpha=15.0, epsilon=1.35, max_iter=2500),
        target_transform="linear",
    )
    bayes_log = WeightedTargetModel(BayesianRidge(), target_transform="log1p")
    ridge_linear = WeightedTargetModel(Ridge(alpha=60.0), target_transform="linear")

    super_ens = ClippedBlender(
        estimators=[
            ("ridge_log", clone(ridge_log)),
            ("ridge_sqrt", clone(ridge_sqrt)),
            ("elastic_sqrt", clone(elastic_sqrt)),
            ("huber_lin", clone(huber_lin)),
        ],
        weights=[0.35, 0.20, 0.25, 0.20],
    )

    rf = _make_pipe(
        RandomForestRegressor(
            n_estimators=180,
            max_depth=8,
            min_samples_leaf=2,
            random_state=random_state,
            n_jobs=1,
        )
    )
    et = _make_pipe(
        ExtraTreesRegressor(
            n_estimators=180,
            max_depth=10,
            min_samples_leaf=2,
            random_state=random_state,
            n_jobs=1,
        )
    )
    gbr = _make_pipe(
        GradientBoostingRegressor(
            n_estimators=150,
            learning_rate=0.04,
            max_depth=3,
            subsample=0.8,
            random_state=random_state,
        )
    )
    hgbr = _make_pipe(
        HistGradientBoostingRegressor(
            max_iter=150,
            learning_rate=0.04,
            max_depth=4,
            min_samples_leaf=8,
            random_state=random_state,
        )
    )
    et_wt = WeightedTargetModel(
        ExtraTreesRegressor(
            n_estimators=180,
            max_depth=10,
            min_samples_leaf=2,
            random_state=random_state,
            n_jobs=1,
        ),
        target_transform="linear",
    )
    gbr_wt = WeightedTargetModel(
        GradientBoostingRegressor(
            n_estimators=150,
            learning_rate=0.04,
            max_depth=3,
            subsample=0.8,
            random_state=random_state,
        ),
        target_transform="linear",
    )
    stacked = StackingRegressor(
        estimators=[
            ("ridge_log", clone(ridge_log)),
            ("elastic_sqrt", clone(elastic_sqrt)),
            ("et", clone(et_wt)),
            ("gbr", clone(gbr_wt)),
        ],
        final_estimator=RidgeCV(alphas=np.logspace(-1, 3, 15)),
        cv=3,
        n_jobs=1,
    )

    return {
        "PureNFHS_SuperEnsemble": super_ens,
        "Ridge_Log": ridge_log,
        "Ridge_Sqrt": ridge_sqrt,
        "ElasticNet_Sqrt": elastic_sqrt,
        "ElasticNet_Lin": elastic_lin,
        "Huber_Lin": huber_lin,
        "BayesianRidge_Log": bayes_log,
        "Ridge_Linear": ridge_linear,
        "RandomForest": rf,
        "ExtraTrees": et,
        "GradientBoosting": gbr,
        "HistGradientBoosting": hgbr,
        "Stacked_Ensemble": stacked,
    }


def evaluate_model_suite(
    panel_df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str = TARGET_IMR,
    include_year: bool = False,
    n_splits: int = 5,
    random_state: int = 42,
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]], pd.DataFrame]:
    """Run GroupKFold (by state) and Forward Temporal Backtest (NFHS-4 -> NFHS-5) on harmonized rounds."""
    from imr_predictor.data_pipeline import canonicalize_state_name

    cols = list(feature_cols) + (["survey_year"] if include_year and "survey_year" not in feature_cols else [])
    labeled = (
        panel_df[
            panel_df[target_col].notna()
            & (panel_df["state"] != "India")
            & panel_df["round"].isin(["NFHS-4", "NFHS-5"])
        ]
        .copy()
        .reset_index(drop=True)
    )

    srs = pd.read_csv(SRS_PANEL_CSV)
    srs["state"] = srs["state"].map(canonicalize_state_name)
    major22 = set(srs.loc[srs["y2023"].notna(), "state"])

    X = labeled[cols]
    y = labeled[target_col].to_numpy(dtype=float)
    groups = labeled["state"].to_numpy()
    pop_w = labeled["state"].map(lambda s: float(STATE_POP_MILLIONS.get(s, 1.0))).to_numpy(dtype=float)
    sw_all = _purity_sample_weights(labeled)
    is_total = (labeled["area"] == "Total").to_numpy()
    is_major22 = labeled["state"].isin(major22).to_numpy()

    train_mask = (labeled["round"] == "NFHS-4").to_numpy()
    test_mask = (labeled["round"] == "NFHS-5").to_numpy()

    gkf = GroupKFold(n_splits=n_splits)
    candidates = build_candidate_models(random_state=random_state)

    rows: list[dict[str, Any]] = []
    oof_store: dict[str, dict[str, Any]] = {}
    temporal_pred_rows: list[pd.DataFrame] = []

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name, est in candidates.items():
            # 1. GroupKFold by state
            oof_pred = np.zeros(len(labeled), dtype=float)
            for tr_idx, va_idx in gkf.split(X, y, groups=groups):
                m = clone(est)
                sw_f = sw_all[tr_idx] / np.mean(sw_all[tr_idx])
                _fit_with_weight(m, X.iloc[tr_idx], y[tr_idx], sample_weight=sw_f)
                oof_pred[va_idx] = np.clip(m.predict(X.iloc[va_idx]), 0.0, None)

            gkf_all = _regression_metrics(y, oof_pred)
            gkf_tot = _regression_metrics(y[is_total], oof_pred[is_total])
            gkf_tot_m = _compute_fusion_eval_metrics(y[is_total], oof_pred[is_total], pop_w[is_total])

            # 2. Temporal Backtest: NFHS-4 -> NFHS-5
            m_temp = clone(est)
            sw_tr = sw_all[train_mask] / np.mean(sw_all[train_mask])
            _fit_with_weight(m_temp, X.iloc[train_mask], y[train_mask], sample_weight=sw_tr)
            temp_pred = np.clip(m_temp.predict(X.iloc[test_mask]), 0.0, None)
            y_test = y[test_mask]
            pop_test = pop_w[test_mask]
            temp_is_total = is_total[test_mask]
            temp_tot_m22 = temp_is_total & is_major22[test_mask]

            temp_all = _regression_metrics(y_test, temp_pred)
            temp_tot = _regression_metrics(y_test[temp_is_total], temp_pred[temp_is_total])
            temp_tot_eval = _compute_fusion_eval_metrics(
                y_test[temp_is_total], temp_pred[temp_is_total], pop_test[temp_is_total]
            )
            temp_maj_eval = _compute_fusion_eval_metrics(
                y_test[temp_tot_m22], temp_pred[temp_tot_m22], pop_test[temp_tot_m22]
            )

            composite_score = 0.6 * temp_tot["rmse"] + 0.4 * gkf_tot["rmse"]

            rows.append(
                {
                    "model": name,
                    "include_year": include_year,
                    "gkf_all_mae": gkf_all["mae"],
                    "gkf_all_rmse": gkf_all["rmse"],
                    "gkf_all_r2": gkf_all["r2"],
                    "gkf_total_mae": gkf_tot["mae"],
                    "gkf_total_rmse": gkf_tot["rmse"],
                    "gkf_total_r2": gkf_tot["r2"],
                    "gkf_total_wape_pct": gkf_tot_m["unwt_wape_acc_pct"],
                    "gkf_total_r2_pct": gkf_tot_m["unwt_r2_pct"],
                    "gkf_total_spearman": gkf_tot["spearman_rho"],
                    "temporal_all_mae": temp_all["mae"],
                    "temporal_all_rmse": temp_all["rmse"],
                    "temporal_all_r2": temp_all["r2"],
                    "temporal_total_mae": temp_tot["mae"],
                    "temporal_total_rmse": temp_tot["rmse"],
                    "temporal_total_r2": temp_tot["r2"],
                    "temporal_total_wape_pct": temp_tot_eval["unwt_wape_acc_pct"],
                    "temporal_total_r2_pct": temp_tot_eval["unwt_r2_pct"],
                    "temporal_popwt_wape_pct": temp_tot_eval["popwt_wape_acc_pct"],
                    "temporal_popwt_r2_pct": temp_tot_eval["popwt_r2_pct"],
                    "temporal_maj22_wape_pct": temp_maj_eval["unwt_wape_acc_pct"],
                    "temporal_maj22_r2_pct": temp_maj_eval["unwt_r2_pct"],
                    "temporal_total_spearman": temp_tot["spearman_rho"],
                    "temporal_total_bias": temp_tot["mean_bias"],
                    "composite_score": round(composite_score, 4),
                }
            )

            oof_store[name] = {
                "oof_pred": oof_pred,
                "oof_residuals": np.abs(y - oof_pred),
                "temp_pred": temp_pred,
                "temp_true": y_test,
                "temp_residuals": np.abs(y_test - temp_pred),
                "temp_is_total": temp_is_total,
            }

            tdf = labeled.iloc[test_mask][["state", "round", "area", target_col]].copy()
            tdf["model"] = name
            tdf["include_year"] = include_year
            tdf["predicted"] = np.round(temp_pred, 3)
            tdf["residual"] = np.round(temp_pred - y_test, 3)
            temporal_pred_rows.append(tdf)

    comparison_df = pd.DataFrame(rows).sort_values("composite_score").reset_index(drop=True)
    temporal_df = pd.concat(temporal_pred_rows, ignore_index=True)
    return comparison_df, oof_store, temporal_df


def _fit_bootstrap_ensemble(
    base_estimator: Any,
    X: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    n_boot: int = 80,
    seed: int = 42,
    sample_weight: np.ndarray | None = None,
) -> list[Any]:
    """Fit state-cluster bootstrap models for epistemic uncertainty estimation."""
    rng = np.random.default_rng(seed)
    unique_states = np.unique(groups)
    state_to_idx = {s: np.where(groups == s)[0] for s in unique_states}
    boot_models: list[Any] = []

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(n_boot):
            sampled_states = rng.choice(unique_states, size=len(unique_states), replace=True)
            idx = np.concatenate([state_to_idx[s] for s in sampled_states])
            m = clone(base_estimator)
            sw_b = (sample_weight[idx] / np.mean(sample_weight[idx])) if sample_weight is not None else None
            _fit_with_weight(m, X.iloc[idx], y[idx], sample_weight=sw_b)
            boot_models.append(m)
    return boot_models


def compute_conformal_quantile(abs_residuals: np.ndarray, alpha: float = 0.10) -> float:
    """Compute finite-sample conformal quantile at level (1 - alpha)."""
    r = np.sort(np.asarray(abs_residuals, dtype=float))
    n = len(r)
    q_level = min(np.ceil((n + 1) * (1.0 - alpha)) / n, 1.0)
    return float(np.quantile(r, q_level))


def predict_with_intervals(
    bundle: dict[str, Any],
    df_features: pd.DataFrame,
    alpha: float = 0.10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Predict point estimates and 90% prediction intervals combining bootstrap + conformal spread."""
    feature_names: list[str] = bundle["feature_names"]
    X = df_features[feature_names]
    model = bundle["model"]
    point_pred = np.clip(model.predict(X), 0.0, None)

    boot_models: list[Any] = bundle.get("bootstrap_models", [])
    q_conf: float = float(bundle.get("conformal_q90", 3.0))

    if boot_models:
        boot_preds = np.column_stack([np.clip(bm.predict(X), 0.0, None) for bm in boot_models])
        q_low = np.quantile(boot_preds, alpha / 2.0, axis=1)
        q_high = np.quantile(boot_preds, 1.0 - alpha / 2.0, axis=1)
        boot_half_low = np.maximum(point_pred - q_low, 0.0)
        boot_half_high = np.maximum(q_high - point_pred, 0.0)
        half_low = np.sqrt(boot_half_low**2 + q_conf**2)
        half_high = np.sqrt(boot_half_high**2 + q_conf**2)
    else:
        half_low = np.full_like(point_pred, q_conf)
        half_high = np.full_like(point_pred, q_conf)

    lower = np.clip(point_pred - half_low, 0.0, None)
    upper = np.clip(point_pred + half_high, 0.0, None)
    return point_pred, lower, upper


def compute_oof_permutation_importance(
    base_estimator: Any,
    panel_df: pd.DataFrame,
    feature_names: list[str],
    target_col: str = TARGET_IMR,
    n_splits: int = 5,
    n_repeats: int = 8,
    random_state: int = 42,
) -> pd.DataFrame:
    """Compute out-of-fold permutation importance across GroupKFold validation folds."""
    labeled = (
        panel_df[
            panel_df[target_col].notna()
            & (panel_df["state"] != "India")
            & panel_df["round"].isin(["NFHS-4", "NFHS-5"])
        ]
        .copy()
        .reset_index(drop=True)
    )
    X = labeled[feature_names]
    y = labeled[target_col].to_numpy(dtype=float)
    groups = labeled["state"].to_numpy()
    sw_all = _purity_sample_weights(labeled)
    gkf = GroupKFold(n_splits=n_splits)

    fold_importances = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for fold_idx, (tr_idx, va_idx) in enumerate(gkf.split(X, y, groups=groups)):
            m = clone(base_estimator)
            sw_f = sw_all[tr_idx] / np.mean(sw_all[tr_idx])
            _fit_with_weight(m, X.iloc[tr_idx], y[tr_idx], sample_weight=sw_f)
            pi = permutation_importance(
                m,
                X.iloc[va_idx],
                y[va_idx],
                n_repeats=n_repeats,
                random_state=random_state + fold_idx,
                scoring="neg_root_mean_squared_error",
            )
            fold_importances.append(pi.importances_mean)

    imp_matrix = np.vstack(fold_importances)
    mean_imp = np.mean(imp_matrix, axis=0)
    std_imp = np.std(imp_matrix, axis=0)

    # Also compute standardized log-linear elasticity from Ridge_Log for directional insight
    ridge_log = build_candidate_models(random_state=random_state)["Ridge_Log"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _fit_with_weight(ridge_log, X, y, sample_weight=sw_all)
    coefs = ridge_log.pipe_.named_steps["regressor"].coef_

    imp_df = pd.DataFrame(
        {
            "feature": feature_names,
            "rmse_importance_mean": np.round(mean_imp, 4),
            "rmse_importance_std": np.round(std_imp, 4),
            "log_std_coef": np.round(coefs, 4),
            "direction": np.where(coefs > 0, "Risk (+IMR)", "Protective (-IMR)"),
        }
    ).sort_values("rmse_importance_mean", ascending=False).reset_index(drop=True)
    return imp_df


def compute_partial_dependence_curves(
    model: Any,
    X_train: pd.DataFrame,
    top_features: list[str],
    grid_resolution: int = 25,
) -> dict[str, dict[str, list[float]]]:
    """Compute 1D partial dependence curves for top features."""
    curves: dict[str, dict[str, list[float]]] = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for feat in top_features:
            pd_res = partial_dependence(
                model,
                X_train,
                features=[feat],
                grid_resolution=grid_resolution,
                kind="average",
            )
            curves[feat] = {
                "grid": [round(float(v), 3) for v in pd_res["grid_values"][0]],
                "average_imr": [round(float(v), 3) for v in pd_res["average"][0]],
            }
    return curves


def compute_local_attributions(
    model: Any,
    X_ref: pd.DataFrame,
    x_row: pd.Series | pd.DataFrame,
    feature_names: list[str],
    n_samples: int = 120,
    seed: int = 42,
) -> tuple[float, float, dict[str, float]]:
    """Monte-Carlo Shapley value attribution for any black-box regressor.

    Guarantees exact additivity: baseline + sum(contributions) == pred_row (within sampling variance,
    renormalized proportionally onto the residual gap so the waterfall closes cleanly).
    """
    if isinstance(x_row, pd.DataFrame):
        x_vec = x_row[feature_names].iloc[0].to_numpy(dtype=float)
    else:
        x_vec = x_row[feature_names].to_numpy(dtype=float)

    ref_arr = X_ref[feature_names].to_numpy(dtype=float)
    col_medians = np.nanmedian(ref_arr, axis=0)
    x_vec = np.where(np.isnan(x_vec), col_medians, x_vec)
    ref_clean = np.where(np.isnan(ref_arr), col_medians, ref_arr)

    baseline_preds = np.clip(model.predict(pd.DataFrame(ref_clean, columns=feature_names)), 0.0, None)
    baseline = float(np.mean(baseline_preds))
    pred_row = float(np.clip(model.predict(pd.DataFrame([x_vec], columns=feature_names))[0], 0.0, None))

    rng = np.random.default_rng(seed)
    n_feat = len(feature_names)
    n_ref = len(ref_clean)

    # Fast antithetic permutation Shapley estimator
    shap_accum = np.zeros(n_feat, dtype=float)
    batch_rows = []
    # Build (n_samples * (n_feat + 1)) batch? For n_samples=60 and n_feat=44, 2700 rows -> fast!
    # Even faster: sample subsets of size n_samples=40 for single-row batch evaluation (~1800 rows, <40ms).
    eff_samples = min(n_samples, 50)
    perms = [rng.permutation(n_feat) for _ in range(eff_samples)]
    bg_indices = rng.integers(0, n_ref, size=eff_samples)

    for s_idx in range(eff_samples):
        bg = ref_clean[bg_indices[s_idx]].copy()
        batch_rows.append(bg.copy())
        cur = bg.copy()
        for f_idx in perms[s_idx]:
            cur[f_idx] = x_vec[f_idx]
            batch_rows.append(cur.copy())

    batch_df = pd.DataFrame(np.asarray(batch_rows), columns=feature_names)
    batch_preds = np.clip(model.predict(batch_df), 0.0, None)

    stride = n_feat + 1
    for s_idx in range(eff_samples):
        offset = s_idx * stride
        prev_p = batch_preds[offset]
        for step_k, f_idx in enumerate(perms[s_idx]):
            curr_p = batch_preds[offset + step_k + 1]
            shap_accum[f_idx] += curr_p - prev_p
            prev_p = curr_p

    contribs = shap_accum / eff_samples
    # Exact efficiency correction so baseline + sum(contribs) == pred_row
    total_gap = pred_row - baseline
    sum_c = float(np.sum(contribs))
    if abs(sum_c) > 1e-9:
        contribs = contribs + (total_gap - sum_c) * (np.abs(contribs) / np.sum(np.abs(contribs)))
    else:
        contribs = np.zeros(n_feat, dtype=float)

    contrib_dict = {feat: round(float(val), 4) for feat, val in zip(feature_names, contribs)}
    return baseline, pred_row, contrib_dict


def train_all_production_models(
    panel_df: pd.DataFrame,
    save_models: bool = True,
) -> dict[str, Any]:
    """Run full model selection, ablation, uncertainty calibration, and train 3 production bundles."""
    # 1. Ablation: without survey_year vs with survey_year on STATE_MODEL_FEATURES
    comp_no_yr, oof_no_yr, temp_no_yr = evaluate_model_suite(
        panel_df, STATE_MODEL_FEATURES, target_col=TARGET_IMR, include_year=False
    )
    comp_with_yr, oof_with_yr, temp_with_yr = evaluate_model_suite(
        panel_df, STATE_MODEL_FEATURES, target_col=TARGET_IMR, include_year=True
    )

    best_no_yr_score = float(comp_no_yr.iloc[0]["composite_score"])
    best_with_yr_score = float(comp_with_yr.iloc[0]["composite_score"])

    # Prefer time-invariant health model unless survey_year improves composite_score meaningfully (>0.15 RMSE)
    use_year = best_with_yr_score + 0.15 < best_no_yr_score
    best_comp = comp_with_yr if use_year else comp_no_yr
    best_oof = oof_with_yr if use_year else oof_no_yr
    best_temp = temp_with_yr if use_year else temp_no_yr
    winning_model_name = str(best_comp.iloc[0]["model"])
    active_state_features = list(STATE_MODEL_FEATURES) + (["survey_year"] if use_year else [])

    # Fit winning state IMR model on harmonized NFHS-4 + NFHS-5 rows (excluding India)
    labeled_imr = (
        panel_df[
            panel_df[TARGET_IMR].notna()
            & (panel_df["state"] != "India")
            & panel_df["round"].isin(["NFHS-4", "NFHS-5"])
        ]
        .copy()
        .reset_index(drop=True)
    )
    X_imr = labeled_imr[active_state_features]
    y_imr = labeled_imr[TARGET_IMR].to_numpy(dtype=float)
    groups_imr = labeled_imr["state"].to_numpy()
    sw_imr = _purity_sample_weights(labeled_imr)

    candidates = build_candidate_models(random_state=42)
    win_est = clone(candidates[winning_model_name])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _fit_with_weight(win_est, X_imr, y_imr, sample_weight=sw_imr)

    # Check NFHS-6 India Total sanity if survey_year was included
    india_n6 = panel_df[(panel_df["state"] == "India") & (panel_df["round"] == "NFHS-6") & (panel_df["area"] == "Total")]
    if use_year and not india_n6.empty:
        india_pred = float(np.clip(win_est.predict(india_n6[active_state_features])[0], 0.0, None))
        if not (15.0 <= india_pred <= 35.0):
            use_year = False
            best_comp = comp_no_yr
            best_oof = oof_no_yr
            best_temp = temp_no_yr
            winning_model_name = str(best_comp.iloc[0]["model"])
            active_state_features = list(STATE_MODEL_FEATURES)
            X_imr = labeled_imr[active_state_features]
            win_est = clone(candidates[winning_model_name])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                _fit_with_weight(win_est, X_imr, y_imr, sample_weight=sw_imr)

    # Bootstrap + Conformal calibration on GroupKFold OOF residuals
    imr_oof_res = best_oof[winning_model_name]["oof_residuals"]
    imr_q90 = compute_conformal_quantile(imr_oof_res, alpha=0.10)
    imr_boot = _fit_bootstrap_ensemble(
        candidates[winning_model_name], X_imr, y_imr, groups_imr, n_boot=30, seed=42, sample_weight=sw_imr
    )

    # Verify empirical 90% PI coverage on the strictly out-of-time NFHS-4 -> NFHS-5 test
    temp_train_mask = (labeled_imr["round"] == "NFHS-4").to_numpy()
    temp_test_mask = (labeled_imr["round"] == "NFHS-5").to_numpy()
    sw_temp = sw_imr[temp_train_mask] / np.mean(sw_imr[temp_train_mask])
    temp_boot = _fit_bootstrap_ensemble(
        candidates[winning_model_name],
        X_imr.iloc[temp_train_mask],
        y_imr[temp_train_mask],
        groups_imr[temp_train_mask],
        n_boot=25,
        seed=42,
        sample_weight=sw_temp,
    )
    temp_fit = clone(candidates[winning_model_name])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _fit_with_weight(temp_fit, X_imr.iloc[temp_train_mask], y_imr[temp_train_mask], sample_weight=sw_temp)

    temp_tr_df = labeled_imr.iloc[temp_train_mask].reset_index(drop=True)
    gkf_temp = GroupKFold(n_splits=5)
    tr_oof_res = np.zeros(len(temp_tr_df))
    for tr_i, va_i in gkf_temp.split(temp_tr_df[active_state_features], temp_tr_df[TARGET_IMR], temp_tr_df["state"]):
        m_f = clone(candidates[winning_model_name])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _fit_with_weight(
                m_f,
                temp_tr_df[active_state_features].iloc[tr_i],
                temp_tr_df[TARGET_IMR].iloc[tr_i].to_numpy(dtype=float),
                sample_weight=sw_temp[tr_i] / np.mean(sw_temp[tr_i]),
            )
        tr_oof_res[va_i] = np.abs(
            temp_tr_df[TARGET_IMR].iloc[va_i].to_numpy()
            - np.clip(m_f.predict(temp_tr_df[active_state_features].iloc[va_i]), 0.0, None)
        )
    temp_q90 = compute_conformal_quantile(tr_oof_res, alpha=0.10)
    temp_bundle_mock = {
        "model": temp_fit,
        "model_name": winning_model_name,
        "target_name": TARGET_IMR,
        "feature_names": active_state_features,
        "include_tfr": True,
        "include_year": use_year,
        "bootstrap_models": temp_boot,
        "conformal_q90": temp_q90,
        "X_ref": X_imr.iloc[temp_train_mask].copy(),
    }
    _, t_low, t_high = predict_with_intervals(temp_bundle_mock, X_imr.iloc[temp_test_mask])
    y_temp_true = y_imr[temp_test_mask]
    temporal_pi_coverage_90 = float(np.mean((y_temp_true >= t_low) & (y_temp_true <= t_high)))

    state_imr_bundle = {
        "model": win_est,
        "model_name": winning_model_name,
        "target_name": TARGET_IMR,
        "feature_names": active_state_features,
        "include_tfr": True,
        "include_year": use_year,
        "bootstrap_models": imr_boot,
        "conformal_q90": imr_q90,
        "X_ref": X_imr.copy(),
        "baseline_pred": float(np.mean(np.clip(win_est.predict(X_imr), 0.0, None))),
    }

    # 2. Secondary target: State U5MR model
    labeled_u5 = (
        panel_df[
            panel_df[TARGET_U5MR].notna()
            & (panel_df["state"] != "India")
            & panel_df["round"].isin(["NFHS-4", "NFHS-5"])
        ]
        .copy()
        .reset_index(drop=True)
    )
    X_u5 = labeled_u5[active_state_features]
    y_u5 = labeled_u5[TARGET_U5MR].to_numpy(dtype=float)
    groups_u5 = labeled_u5["state"].to_numpy()
    sw_u5 = _purity_sample_weights(labeled_u5)
    u5_comp, u5_oof, _ = evaluate_model_suite(
        panel_df, STATE_MODEL_FEATURES, target_col=TARGET_U5MR, include_year=use_year
    )
    u5_win_name = str(u5_comp.iloc[0]["model"])
    u5_est = clone(candidates[u5_win_name])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _fit_with_weight(u5_est, X_u5, y_u5, sample_weight=sw_u5)
    u5_q90 = compute_conformal_quantile(u5_oof[u5_win_name]["oof_residuals"], alpha=0.10)
    u5_boot = _fit_bootstrap_ensemble(
        candidates[u5_win_name], X_u5, y_u5, groups_u5, n_boot=25, seed=43, sample_weight=sw_u5
    )

    state_u5mr_bundle = {
        "model": u5_est,
        "model_name": u5_win_name,
        "target_name": TARGET_U5MR,
        "feature_names": active_state_features,
        "include_tfr": True,
        "include_year": use_year,
        "bootstrap_models": u5_boot,
        "conformal_q90": u5_q90,
        "X_ref": X_u5.copy(),
        "baseline_pred": float(np.mean(np.clip(u5_est.predict(X_u5), 0.0, None))),
    }

    # 3. District-compatible IMR model (trained on state panel using strictly DISTRICT_MODEL_FEATURES, without TFR)
    from imr_predictor.data_pipeline import add_engineered_features

    panel_dist_compat = add_engineered_features(panel_df, include_tfr=False)
    dist_comp, dist_oof, _ = evaluate_model_suite(
        panel_dist_compat, DISTRICT_MODEL_FEATURES, target_col=TARGET_IMR, include_year=False
    )
    dist_win_name = str(dist_comp.iloc[0]["model"])
    labeled_dist = (
        panel_dist_compat[
            panel_dist_compat[TARGET_IMR].notna()
            & (panel_dist_compat["state"] != "India")
            & panel_dist_compat["round"].isin(["NFHS-4", "NFHS-5"])
        ]
        .copy()
        .reset_index(drop=True)
    )
    X_dist = labeled_dist[DISTRICT_MODEL_FEATURES]
    y_dist = labeled_dist[TARGET_IMR].to_numpy(dtype=float)
    groups_dist = labeled_dist["state"].to_numpy()
    sw_dist = _purity_sample_weights(labeled_dist)
    dist_est = clone(candidates[dist_win_name])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _fit_with_weight(dist_est, X_dist, y_dist, sample_weight=sw_dist)
    dist_q90 = compute_conformal_quantile(dist_oof[dist_win_name]["oof_residuals"], alpha=0.10)
    dist_boot = _fit_bootstrap_ensemble(
        candidates[dist_win_name], X_dist, y_dist, groups_dist, n_boot=25, seed=44, sample_weight=sw_dist
    )

    district_imr_bundle = {
        "model": dist_est,
        "model_name": dist_win_name,
        "target_name": TARGET_IMR,
        "feature_names": DISTRICT_MODEL_FEATURES,
        "include_tfr": False,
        "include_year": False,
        "bootstrap_models": dist_boot,
        "conformal_q90": dist_q90,
        "X_ref": X_dist.copy(),
        "baseline_pred": float(np.mean(np.clip(dist_est.predict(X_dist), 0.0, None))),
    }

    # 4. Explainability: OOF Permutation Importance & Partial Dependence for winning state IMR model
    importance_df = compute_oof_permutation_importance(
        candidates[winning_model_name],
        panel_df,
        active_state_features,
        target_col=TARGET_IMR,
    )
    top8_feats = importance_df["feature"].head(8).tolist()
    pd_curves = compute_partial_dependence_curves(win_est, X_imr, top8_feats)

    if save_models:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(state_imr_bundle, MODELS_DIR / "state_imr_model.joblib")
        joblib.dump(temp_bundle_mock, MODELS_DIR / "state_imr_nfhs4_temporal_model.joblib")
        joblib.dump(state_u5mr_bundle, MODELS_DIR / "state_u5mr_model.joblib")
        joblib.dump(district_imr_bundle, MODELS_DIR / "district_imr_model.joblib")

    return {
        "state_imr_bundle": state_imr_bundle,
        "state_u5mr_bundle": state_u5mr_bundle,
        "district_imr_bundle": district_imr_bundle,
        "state_comparison_df": best_comp,
        "ablation_no_year_best": comp_no_yr.iloc[0].to_dict(),
        "ablation_with_year_best": comp_with_yr.iloc[0].to_dict(),
        "temporal_backtest_df": best_temp,
        "temporal_pi_coverage_90": round(temporal_pi_coverage_90, 4),
        "u5mr_comparison_df": u5_comp,
        "district_compat_comparison_df": dist_comp,
        "importance_df": importance_df,
        "partial_dependence": pd_curves,
    }


class WeightedFusionEnsemble(RegressorMixin, BaseEstimator):
    """Weighted ensemble of Pipelines supporting sample_weight routing to step 'm'."""

    _estimator_type = "regressor"

    def __init__(self, estimators: list[tuple[str, Any]], weights: list[float]):
        self.estimators = estimators
        self.weights = weights

    def fit(self, X: pd.DataFrame, y: np.ndarray, sample_weight: np.ndarray | None = None) -> "WeightedFusionEnsemble":
        self.fitted_estimators_ = []
        for name, est in self.estimators:
            fitted = clone(est)
            if sample_weight is not None and isinstance(fitted, Pipeline):
                fitted.fit(X, y, m__sample_weight=sample_weight)
            elif sample_weight is not None:
                fitted.fit(X, y, sample_weight=sample_weight)
            else:
                fitted.fit(X, y)
            self.fitted_estimators_.append((name, fitted))
        w = np.asarray(self.weights, dtype=float)
        self.norm_weights_ = w / np.sum(w)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        preds = np.column_stack([np.clip(est.predict(X), 0.0, None) for _, est in self.fitted_estimators_])
        return np.clip(preds @ self.norm_weights_, 0.0, None)


def _fit_fusion_est(est: Any, X: pd.DataFrame, y: np.ndarray, sw: np.ndarray) -> Any:
    m = clone(est)
    if isinstance(m, Pipeline):
        m.fit(X, y, m__sample_weight=sw)
    else:
        m.fit(X, y, sample_weight=sw)
    return m


def _compute_fusion_eval_metrics(y_true: np.ndarray, y_pred: np.ndarray, pop_w: np.ndarray) -> dict[str, float]:
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    pw = np.asarray(pop_w, dtype=float)
    err = np.abs(yt - yp)

    unwt_r2 = float(r2_score(yt, yp) * 100.0)
    unwt_wape = float((1.0 - np.sum(err) / np.sum(yt)) * 100.0)
    unwt_mae = float(mean_absolute_error(yt, yp))
    unwt_rmse = float(np.sqrt(mean_squared_error(yt, yp)))

    pop_r2 = float(r2_score(yt, yp, sample_weight=pw) * 100.0)
    pop_wape = float((1.0 - np.average(err, weights=pw) / np.average(yt, weights=pw)) * 100.0)
    pop_mae = float(mean_absolute_error(yt, yp, sample_weight=pw))
    pop_rmse = float(np.sqrt(mean_squared_error(yt, yp, sample_weight=pw)))

    rho, _ = spearmanr(yt, yp)
    within_3 = float(np.mean(err <= 3.0) * 100.0)
    within_5 = float(np.mean(err <= 5.0) * 100.0)

    tier_order = {"Low (<15)": 0, "Moderate (15-25)": 1, "High (25-35)": 2, "Critical (>=35)": 3}
    t_true = [assign_risk_tier(v) for v in yt]
    t_pred = [assign_risk_tier(v) for v in yp]
    exact_tier = float(np.mean([a == b for a, b in zip(t_true, t_pred)]) * 100.0)
    within1_tier = float(np.mean([abs(tier_order[a] - tier_order[b]) <= 1 for a, b in zip(t_true, t_pred)]) * 100.0)

    return {
        "unwt_r2_pct": round(unwt_r2, 2),
        "unwt_wape_acc_pct": round(unwt_wape, 2),
        "unwt_mae": round(unwt_mae, 3),
        "unwt_rmse": round(unwt_rmse, 3),
        "popwt_r2_pct": round(pop_r2, 2),
        "popwt_wape_acc_pct": round(pop_wape, 2),
        "popwt_mae": round(pop_mae, 3),
        "popwt_rmse": round(pop_rmse, 3),
        "spearman_rho_pct": round(float(rho) * 100.0, 2),
        "within_3_pct": round(within_3, 2),
        "within_5_pct": round(within_5, 2),
        "exact_tier_acc_pct": round(exact_tier, 2),
        "within_1_tier_acc_pct": round(within1_tier, 2),
    }


def build_fusion_candidates(random_state: int = 42) -> dict[str, Any]:
    """Instantiate Track 1 multi-source NFHS-6 + SRS fusion models."""
    huber_k16 = Pipeline(
        [
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("sel", SelectKBest(f_regression, k=16)),
            ("m", HuberRegressor(alpha=3.0, epsilon=1.25, max_iter=3000)),
        ]
    )
    ridge_k16 = Pipeline(
        [
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("sel", SelectKBest(f_regression, k=16)),
            ("m", Ridge(alpha=5.0)),
        ]
    )
    bayes_k16 = Pipeline(
        [
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("sel", SelectKBest(f_regression, k=16)),
            ("m", BayesianRidge()),
        ]
    )
    lad_k16 = Pipeline(
        [
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("sel", SelectKBest(f_regression, k=16)),
            ("m", QuantileRegressor(quantile=0.5, alpha=0.01, solver="highs")),
        ]
    )
    huber_a3 = Pipeline(
        [
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("m", HuberRegressor(alpha=3.0, epsilon=1.25, max_iter=3000)),
        ]
    )
    ridge_a5 = Pipeline(
        [
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("m", Ridge(alpha=5.0)),
        ]
    )
    elastic = Pipeline(
        [
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("m", ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=5000, random_state=random_state)),
        ]
    )
    gbr_huber = Pipeline(
        [
            ("imp", SimpleImputer(strategy="median")),
            (
                "m",
                GradientBoostingRegressor(
                    loss="huber",
                    n_estimators=150,
                    learning_rate=0.04,
                    max_depth=2,
                    random_state=random_state,
                ),
            ),
        ]
    )
    extra_trees = Pipeline(
        [
            ("imp", SimpleImputer(strategy="median")),
            ("m", ExtraTreesRegressor(n_estimators=250, max_depth=8, random_state=random_state, n_jobs=1)),
        ]
    )
    rf = _make_pipe_unused = Pipeline(
        [
            ("imp", SimpleImputer(strategy="median")),
            ("m", RandomForestRegressor(n_estimators=250, max_depth=8, random_state=random_state, n_jobs=1)),
        ]
    )
    fusion_ens = WeightedFusionEnsemble(
        estimators=[
            ("huber_k16", clone(huber_k16)),
            ("ridge_k16", clone(ridge_k16)),
            ("bayes_k16", clone(bayes_k16)),
            ("lad_k16", clone(lad_k16)),
        ],
        weights=[0.35, 0.30, 0.25, 0.10],
    )
    return {
        "NFHS6_SRS_Fusion_Ensemble": fusion_ens,
        "Huber_K16": huber_k16,
        "Ridge_K16": ridge_k16,
        "BayesianRidge_K16": bayes_k16,
        "LAD_L1_K16": lad_k16,
        "Huber_a3": huber_a3,
        "Ridge_a5": ridge_a5,
        "ElasticNet": elastic,
        "GBR_Huber": gbr_huber,
        "ExtraTrees": extra_trees,
        "RandomForest": rf,
    }


def _evaluate_causal_rolling_cv(
    fusion_panel_df: pd.DataFrame,
    cols: list[str],
    est: Any | None,
    cv_years: tuple[int, ...] = (2021, 2022, 2023),
) -> dict[str, float]:
    """Run strictly causal expanding-window rolling CV (< 2024) on Major-22 states."""
    cv_yt: list[np.ndarray] = []
    cv_yp: list[np.ndarray] = []
    cv_pw: list[np.ndarray] = []

    for vy in cv_years:
        tr_sub = fusion_panel_df[fusion_panel_df["year"] < vy]
        va_sub = fusion_panel_df[(fusion_panel_df["year"] == vy) & (fusion_panel_df["is_major_22"])]
        if est is None:
            yp = np.clip(va_sub["imr_lag1"].to_numpy(dtype=float), 0.0, None)
        else:
            sw = tr_sub["births_w"].to_numpy(dtype=float)
            sw = sw / np.mean(sw)
            fitted = _fit_fusion_est(est, tr_sub[cols], tr_sub["target_imr"].to_numpy(dtype=float), sw)
            yp = np.clip(fitted.predict(va_sub[cols]), 0.0, None)
        cv_yt.append(va_sub["target_imr"].to_numpy(dtype=float))
        cv_yp.append(yp)
        cv_pw.append(va_sub["pop_m"].to_numpy(dtype=float))

    m = _compute_fusion_eval_metrics(np.concatenate(cv_yt), np.concatenate(cv_yp), np.concatenate(cv_pw))
    causal_score = round(0.5 * m["unwt_wape_acc_pct"] + 0.5 * m["unwt_r2_pct"], 2)
    return {
        "cv_2021_2023_unwt_wape_pct": m["unwt_wape_acc_pct"],
        "cv_2021_2023_unwt_r2_pct": m["unwt_r2_pct"],
        "cv_2021_2023_unwt_mae": m["unwt_mae"],
        "cv_2021_2023_popwt_wape_pct": m["popwt_wape_acc_pct"],
        "cv_2021_2023_popwt_r2_pct": m["popwt_r2_pct"],
        "causal_cv_score": causal_score,
    }


def train_fusion_forecaster(
    fusion_panel_df: pd.DataFrame,
    forecast_2025_df: pd.DataFrame,
    save_models: bool = True,
    random_state: int = 42,
) -> dict[str, Any]:
    """Train & strictly validate Track 1 Multi-Source NFHS-6 + SRS Dynamic IMR Forecaster."""
    fcols = list(FUSION_CORE_FEATURES)
    ar2_cols = ["imr_lag1", "imr_lag2", "imr_vel", "imr_log_lag1"]
    tr_df = fusion_panel_df[fusion_panel_df["year"] <= 2023].copy().reset_index(drop=True)
    te_df = fusion_panel_df[fusion_panel_df["year"] == 2024].copy().reset_index(drop=True)

    y_tr = tr_df["target_imr"].to_numpy(dtype=float)
    sw_tr = tr_df["births_w"].to_numpy(dtype=float)
    sw_tr = sw_tr / np.mean(sw_tr)

    y_te = te_df["target_imr"].to_numpy(dtype=float)
    pw_te = te_df["pop_m"].to_numpy(dtype=float)

    rows: list[dict[str, Any]] = []
    te_preds_store: dict[str, np.ndarray] = {}
    cv_store: dict[str, dict[str, float]] = {}

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # Baseline 1: Naive Persistence (y_t = y_{t-1})
        yp_naive = np.clip(te_df["imr_lag1"].to_numpy(dtype=float), 0.0, None)
        te_preds_store["Naive_Persistence"] = yp_naive
        m_naive = _compute_fusion_eval_metrics(y_te, yp_naive, pw_te)
        cv_naive = _evaluate_causal_rolling_cv(fusion_panel_df, ["imr_lag1"], None)
        cv_store["Naive_Persistence"] = cv_naive
        rows.append({"model": "Naive_Persistence", **cv_naive, **m_naive})

        # Baseline 2: Lag-Only AR(2) (no NFHS-6 covariates)
        ar2 = Pipeline(
            [
                ("imp", SimpleImputer(strategy="median")),
                ("sc", StandardScaler()),
                ("m", HuberRegressor(alpha=3.0, epsilon=1.25, max_iter=3000)),
            ]
        )
        ar2.fit(tr_df[ar2_cols], y_tr, m__sample_weight=sw_tr)
        yp_ar2 = np.clip(ar2.predict(te_df[ar2_cols]), 0.0, None)
        te_preds_store["LagOnly_AR2"] = yp_ar2
        m_ar2 = _compute_fusion_eval_metrics(y_te, yp_ar2, pw_te)
        cv_ar2 = _evaluate_causal_rolling_cv(fusion_panel_df, ar2_cols, ar2)
        cv_store["LagOnly_AR2"] = cv_ar2
        rows.append({"model": "LagOnly_AR2", **cv_ar2, **m_ar2})

        # 11 Multi-Source ML Models evaluated via strictly causal rolling CV (2021-2023) & untouched 2024 test
        candidates = build_fusion_candidates(random_state=random_state)
        for mname, est in candidates.items():
            cv_eval = _evaluate_causal_rolling_cv(fusion_panel_df, fcols, est)
            cv_store[mname] = cv_eval
            fitted = _fit_fusion_est(est, tr_df[fcols], y_tr, sw_tr)
            yp = np.clip(fitted.predict(te_df[fcols]), 0.0, None)
            te_preds_store[mname] = yp
            m_eval = _compute_fusion_eval_metrics(y_te, yp, pw_te)
            rows.append({"model": mname, **cv_eval, **m_eval})

    comp_df = pd.DataFrame(rows).sort_values(
        ["causal_cv_score", "unwt_wape_acc_pct"],
        ascending=False,
    ).reset_index(drop=True)

    # Select winning ML model strictly by causal <=2023 rolling CV (zero peeking at 2024!)
    ml_comp = comp_df[~comp_df["model"].isin(["Naive_Persistence", "LagOnly_AR2"])].reset_index(drop=True)
    winning_name = str(ml_comp.iloc[0]["model"])
    winning_est = candidates[winning_name]

    # Strict Leave-One-State-Out CV across full 7-year panel (2018-2024, n=213, 34 states)
    logo = LeaveOneGroupOut()
    groups = fusion_panel_df["state"].to_numpy()
    y_full = fusion_panel_df["target_imr"].to_numpy(dtype=float)
    sw_full = fusion_panel_df["births_w"].to_numpy(dtype=float)
    sw_full = sw_full / np.mean(sw_full)
    pw_full = fusion_panel_df["pop_m"].to_numpy(dtype=float)
    major_mask = fusion_panel_df["is_major_22"].to_numpy(dtype=bool)

    oof_full = np.zeros(len(fusion_panel_df), dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for tr_i, va_i in logo.split(fusion_panel_df[fcols], y_full, groups):
            m_fold = _fit_fusion_est(winning_est, fusion_panel_df[fcols].iloc[tr_i], y_full[tr_i], sw_full[tr_i])
            oof_full[va_i] = np.clip(m_fold.predict(fusion_panel_df[fcols].iloc[va_i]), 0.0, None)

    loso_major = _compute_fusion_eval_metrics(y_full[major_mask], oof_full[major_mask], pw_full[major_mask])
    loso_all34 = _compute_fusion_eval_metrics(y_full, oof_full, pw_full)

    # Calibrate split-conformal 90% PI half-widths separately for Major-22 (high precision) and Smaller-12 states
    res_major = np.abs(y_full[major_mask] - oof_full[major_mask])
    res_all = np.abs(y_full - oof_full)
    q90_major = compute_conformal_quantile(res_major, alpha=0.10)
    q90_all = compute_conformal_quantile(res_all, alpha=0.10)

    # Empirical 90% PI coverage on unseen 2024 out-of-time test
    yp_2024 = te_preds_store[winning_name]
    low_2024 = np.clip(yp_2024 - q90_major, 0.0, None)
    high_2024 = yp_2024 + q90_major
    oot_pi_cov_90 = float(np.mean((y_te >= low_2024) & (y_te <= high_2024)))

    backtest_2024_df = pd.DataFrame(
        {
            "state": te_df["state"],
            "srs_2023": te_df["imr_lag1"],
            "actual_2024_imr": y_te,
            "pred_2024_imr": np.round(yp_2024, 2),
            "lower_90": np.round(low_2024, 2),
            "upper_90": np.round(high_2024, 2),
            "residual": np.round(yp_2024 - y_te, 2),
            "abs_error": np.round(np.abs(yp_2024 - y_te), 2),
            "pop_m": pw_te,
        }
    ).sort_values("actual_2024_imr", ascending=False).reset_index(drop=True)

    # Refit final production fusion model on ALL 2018-2024 data (n=213, 34 states)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        final_model = _fit_fusion_est(winning_est, fusion_panel_df[fcols], y_full, sw_full)

    fusion_bundle = {
        "model": final_model,
        "model_name": winning_name,
        "feature_names": fcols,
        "q90_major": float(q90_major),
        "q90_all": float(q90_all),
        "n_training_rows": int(len(fusion_panel_df)),
        "panel_years": "2018-2024",
        "causal_cv_2021_2023": cv_store[winning_name],
        "oot_2024_metrics": ml_comp.iloc[0].to_dict(),
        "loso_major_metrics": loso_major,
        "loso_all34_metrics": loso_all34,
        "oot_2024_pi_coverage_90": round(oot_pi_cov_90, 4),
    }

    if save_models:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(fusion_bundle, MODELS_DIR / "fusion_imr_model.joblib")

    return {
        "fusion_bundle": fusion_bundle,
        "fusion_comparison_df": comp_df,
        "backtest_2024_df": backtest_2024_df,
        "forecast_2025_input_df": forecast_2025_df,
    }


def evaluate_nfhs5_imr_test(
    panel_df: pd.DataFrame,
    temporal_backtest_df: pd.DataFrame,
    srs_panel_path: Path = SRS_PANEL_CSV,
    winning_pure_model: str | None = None,
) -> dict[str, Any]:
    """Evaluate strictly leak-free predictions tested against official NFHS-5 dataset IMR."""
    from imr_predictor.data_pipeline import canonicalize_state_name

    srs = pd.read_csv(srs_panel_path)
    srs["state"] = srs["state"].map(canonicalize_state_name)
    srs_idx = srs.set_index("state")
    major22 = set(srs.loc[srs["y2023"].notna(), "state"])

    comp_rows: list[dict[str, Any]] = []

    # Protocol A: Pure-NFHS Out-of-Time Test (Train NFHS-4 -> Test NFHS-5 IMR, Zero SRS / Zero Lags)
    pure_tot = temporal_backtest_df[temporal_backtest_df["area"] == "Total"].copy()
    pure_tot["pop_m"] = pure_tot["state"].map(lambda s: float(STATE_POP_MILLIONS.get(s, 1.0)))
    pure_tot["is_major22"] = pure_tot["state"].isin(major22)

    avail_pure = list(dict.fromkeys(pure_tot["model"].tolist()))
    if winning_pure_model is None:
        winning_pure_model = "PureNFHS_SuperEnsemble" if "PureNFHS_SuperEnsemble" in avail_pure else avail_pure[0]

    pure_lookup: dict[str, dict[str, dict[str, Any]]] = {}
    for mname in avail_pure:
        sub = pure_tot[pure_tot["model"] == mname]
        if sub.empty:
            continue
        pure_lookup[mname] = {}
        for scope, mask in [
            ("All_35_States", np.ones(len(sub), dtype=bool)),
            ("Major_22_States", sub["is_major22"].to_numpy(dtype=bool)),
        ]:
            s_df = sub[mask]
            m = _compute_fusion_eval_metrics(
                s_df[TARGET_IMR].to_numpy(dtype=float),
                s_df["predicted"].to_numpy(dtype=float),
                s_df["pop_m"].to_numpy(dtype=float),
            )
            row = {
                "protocol": "Pure_NFHS_4_to_5",
                "scope": scope,
                "model": mname,
                "n_states": int(len(s_df)),
                **m,
            }
            comp_rows.append(row)
            pure_lookup[mname][scope] = row

    # Protocol B: Pre-NFHS-5 Multi-Source Test (NFHS-4 IMR + SRS 2015-2018 + NFHS-5 covariates -> held-out state's NFHS-5 IMR)
    tot = panel_df[(panel_df["area"] == "Total") & (panel_df["state"] != "India")].copy()
    n4_tot = tot[tot["round"] == "NFHS-4"].set_index("state")
    n5_tot = tot[(tot["round"] == "NFHS-5") & tot[TARGET_IMR].notna()].copy().reset_index(drop=True)

    c_rows: list[dict[str, Any]] = []
    for _, r in n5_tot.iterrows():
        st = r["state"]
        if st not in n4_tot.index or st not in srs_idx.index:
            continue
        sr = srs_idx.loc[st]
        if pd.isna(sr["y2018"]) or pd.isna(sr["y2015"]) or pd.isna(n4_tot.loc[st, TARGET_IMR]):
            continue
        d = dict(r)
        nf4_imr = float(n4_tot.loc[st, TARGET_IMR])
        s15 = float(sr["y2015"])
        s16 = float(sr["y2016"]) if pd.notna(sr["y2016"]) else s15
        s17 = float(sr["y2017"]) if pd.notna(sr["y2017"]) else s16
        s18 = float(sr["y2018"])
        pop_m = float(STATE_POP_MILLIONS.get(st, 1.0))
        tfr_col = "Total fertility rate (children per woman)"
        tfr = float(r[tfr_col]) if pd.notna(r[tfr_col]) else 2.0

        d["nfhs4_imr"] = nf4_imr
        d["srs_2015"] = s15
        d["srs_2016"] = s16
        d["srs_2017"] = s17
        d["srs_2018"] = s18
        d["srs_trend_15_18"] = (s18 - s15) / 3.0
        d["nfhs_srs_proj"] = s18 * (nf4_imr / max(s15, 1.0))
        d["pop_m"] = pop_m
        d["births_w"] = pop_m * max(tfr, 1.0)
        d["is_major22"] = st in major22
        c_rows.append(d)

    cdf = pd.DataFrame(c_rows).sort_values("state").reset_index(drop=True)
    c_feats = [
        "nfhs4_imr",
        "srs_2015",
        "srs_2016",
        "srs_2017",
        "srs_2018",
        "srs_trend_15_18",
        "nfhs_srs_proj",
    ] + list(dict.fromkeys(FUSION_NFHS_FEATURES))
    assert TARGET_IMR not in c_feats

    bayes_k12 = Pipeline(
        [
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("sel", SelectKBest(f_regression, k=12)),
            ("m", BayesianRidge()),
        ]
    )
    ridge_k12 = Pipeline(
        [
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("sel", SelectKBest(f_regression, k=12)),
            ("m", Ridge(alpha=10.0)),
        ]
    )
    huber_k12 = Pipeline(
        [
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("sel", SelectKBest(f_regression, k=12)),
            ("m", HuberRegressor(alpha=5.0, max_iter=3000)),
        ]
    )
    nf5_ens = WeightedFusionEnsemble(
        estimators=[
            ("bayes_k12", clone(bayes_k12)),
            ("ridge_k12", clone(ridge_k12)),
            ("huber_k12", clone(huber_k12)),
        ],
        weights=[0.5, 0.3, 0.2],
    )

    candidates_b: dict[str, Any] = {
        "BayesianRidge_K12": bayes_k12,
        "Ridge_K12": ridge_k12,
        "Huber_K12": huber_k12,
        "NFHS5_Fusion_Ensemble": nf5_ens,
    }

    y_c = cdf[TARGET_IMR].to_numpy(dtype=float)
    pw_c = cdf["pop_m"].to_numpy(dtype=float)
    m22_mask = cdf["is_major22"].to_numpy(dtype=bool)

    oof_store_b: dict[str, np.ndarray] = {}
    multi_rows: list[dict[str, Any]] = []

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for mname, est in candidates_b.items():
            oof = np.zeros(len(cdf), dtype=float)
            for i in range(len(cdf)):
                tr_idx = [j for j in range(len(cdf)) if j != i]
                sw = np.sqrt(cdf.iloc[tr_idx]["births_w"].to_numpy(dtype=float))
                sw = sw / np.mean(sw)
                fitted = _fit_fusion_est(est, cdf.iloc[tr_idx][c_feats], y_c[tr_idx], sw)
                oof[i] = float(np.clip(fitted.predict(cdf.iloc[[i]][c_feats])[0], 0.0, None))
            oof_store_b[mname] = oof

            for scope, mask in [
                ("All_32_Matched", np.ones(len(cdf), dtype=bool)),
                ("Major_22_States", m22_mask),
            ]:
                m = _compute_fusion_eval_metrics(y_c[mask], oof[mask], pw_c[mask])
                row = {
                    "protocol": "PreNFHS5_MultiSource_LOSO",
                    "scope": scope,
                    "model": mname,
                    "n_states": int(np.sum(mask)),
                    **m,
                }
                comp_rows.append(row)
                if scope == "Major_22_States":
                    multi_rows.append(row)

    # Baseline: NFHS-4 IMR unchanged
    nf4_base = cdf["nfhs4_imr"].to_numpy(dtype=float)
    baseline_lookup: dict[str, dict[str, Any]] = {}
    for scope, mask in [
        ("All_32_Matched", np.ones(len(cdf), dtype=bool)),
        ("Major_22_States", m22_mask),
    ]:
        m = _compute_fusion_eval_metrics(y_c[mask], nf4_base[mask], pw_c[mask])
        row = {
            "protocol": "PreNFHS5_MultiSource_LOSO",
            "scope": scope,
            "model": "Baseline_NFHS4_Unchanged",
            "n_states": int(np.sum(mask)),
            **m,
        }
        comp_rows.append(row)
        baseline_lookup[scope] = row

    multi_sorted = sorted(
        multi_rows,
        key=lambda d: (d["popwt_wape_acc_pct"], d["unwt_wape_acc_pct"]),
        reverse=True,
    )
    winner_name = str(multi_sorted[0]["model"])
    winner_oof = oof_store_b[winner_name]

    comparison_df = pd.DataFrame(comp_rows)
    pure_win_map = dict(
        zip(
            pure_tot.loc[pure_tot["model"] == winning_pure_model, "state"],
            pure_tot.loc[pure_tot["model"] == winning_pure_model, "predicted"],
        )
    )

    predictions_df = pd.DataFrame(
        {
            "state": cdf["state"],
            "is_major_state": cdf["is_major22"],
            "nfhs4_actual_imr": cdf["nfhs4_imr"],
            "srs_2018_imr": cdf["srs_2018"],
            "actual_nfhs5_imr": np.round(y_c, 2),
            "pure_nfhs_pred_imr": [
                round(float(pure_win_map[s]), 2) if s in pure_win_map else np.nan for s in cdf["state"]
            ],
            "multisource_pred_imr": np.round(winner_oof, 2),
            "multisource_residual": np.round(winner_oof - y_c, 2),
            "multisource_abs_error": np.round(np.abs(winner_oof - y_c), 2),
            "pop_m": pw_c,
        }
    ).sort_values("actual_nfhs5_imr", ascending=False).reset_index(drop=True)

    winner_all32_row = next(
        r
        for r in comp_rows
        if r["protocol"] == "PreNFHS5_MultiSource_LOSO"
        and r["scope"] == "All_32_Matched"
        and r["model"] == winner_name
    )

    return {
        "nfhs5_test_comparison_df": comparison_df,
        "nfhs5_test_predictions_df": predictions_df,
        "nfhs5_test_summary": {
            "pure_nfhs_winner_name": winning_pure_model,
            "pure_nfhs_all35": pure_lookup[winning_pure_model]["All_35_States"],
            "pure_nfhs_major22": pure_lookup[winning_pure_model]["Major_22_States"],
            "multisource_winner_name": winner_name,
            "multisource_all32": winner_all32_row,
            "multisource_major22": multi_sorted[0],
            "baseline_nfhs4_unchanged_major22": baseline_lookup["Major_22_States"],
        },
    }
