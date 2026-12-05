"""Lean shared sklearn wrappers, evaluation metrics, conformal helpers, and local attributions (v7.0)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from imr_predictor.config import assign_risk_tier


def make_pipe(estimator: Any) -> Pipeline:
    """Wrap estimator with median imputation and standard scaling strictly inside Pipeline."""
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("regressor", estimator),
        ]
    )


def fit_with_weight(
    est: Any,
    X: pd.DataFrame,
    y: np.ndarray,
    sample_weight: np.ndarray | None = None,
) -> Any:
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
        self.pipe_ = make_pipe(clone(self.regressor))
        y_arr = np.asarray(y, dtype=float)
        if self.target_transform == "sqrt":
            yt = np.sqrt(np.clip(y_arr, 0.0, None))
        elif self.target_transform == "log1p":
            yt = np.log1p(np.clip(y_arr, 0.0, None))
        else:
            yt = y_arr
        fit_with_weight(self.pipe_, X, yt, sample_weight=sample_weight)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        pred = np.ravel(self.pipe_.predict(X))
        if self.target_transform == "sqrt":
            return np.square(np.clip(pred, 0.0, None))
        if self.target_transform == "log1p":
            return np.clip(np.expm1(pred), 0.0, None)
        return np.clip(pred, 0.0, None)


class SelectKBestTargetModel(RegressorMixin, BaseEstimator):
    """Median Imputer + StandardScaler + SelectKBest + Regressor with optional sqrt/log1p target transform."""

    _estimator_type = "regressor"

    def __init__(self, regressor: Any, k: int = 16, target_transform: str = "linear"):
        self.regressor = regressor
        self.k = k
        self.target_transform = target_transform

    def fit(self, X: pd.DataFrame, y: np.ndarray, sample_weight: np.ndarray | None = None) -> "SelectKBestTargetModel":
        eff_k = min(int(self.k), X.shape[1]) if hasattr(X, "shape") else int(self.k)
        self.pipe_ = Pipeline(
            [
                ("imp", SimpleImputer(strategy="median")),
                ("sc", StandardScaler()),
                ("sel", SelectKBest(f_regression, k=eff_k)),
                ("regressor", clone(self.regressor)),
            ]
        )
        y_arr = np.asarray(y, dtype=float)
        if self.target_transform == "sqrt":
            yt = np.sqrt(np.clip(y_arr, 0.0, None))
        elif self.target_transform == "log1p":
            yt = np.log1p(np.clip(y_arr, 0.0, None))
        else:
            yt = y_arr
        fit_with_weight(self.pipe_, X, yt, sample_weight=sample_weight)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        pred = np.ravel(self.pipe_.predict(X))
        if self.target_transform == "sqrt":
            return np.square(np.clip(pred, 0.0, None))
        if self.target_transform == "log1p":
            return np.clip(np.expm1(pred), 0.0, None)
        return np.clip(pred, 0.0, None)


class ClippedBlender(RegressorMixin, BaseEstimator):
    """Weighted convex blend of base regressors with optional sample_weight routing."""

    _estimator_type = "regressor"

    def __init__(self, estimators: list[tuple[str, Any]], weights: list[float] | None = None):
        self.estimators = estimators
        self.weights = weights

    def fit(self, X: pd.DataFrame, y: np.ndarray, sample_weight: np.ndarray | None = None) -> "ClippedBlender":
        self.fitted_estimators_ = []
        for name, est in self.estimators:
            fitted = clone(est)
            fit_with_weight(fitted, X, y, sample_weight=sample_weight)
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


def compute_conformal_quantile(abs_residuals: np.ndarray, alpha: float = 0.10) -> float:
    """Finite-sample split conformal quantile at miscoverage level alpha."""
    res = np.sort(np.asarray(abs_residuals, dtype=float))
    n = len(res)
    if n == 0:
        return 0.0
    level = min(np.ceil((n + 1) * (1.0 - alpha)) / n, 1.0)
    return float(np.quantile(res, level, method="higher"))


def sqrt_conformal_interval(pred: float, q_sqrt: float, min_imr: float = 0.5) -> tuple[float, float]:
    """Heteroscedastic 90% conformal PI in Anscombe sqrt(IMR) space."""
    sp = float(np.sqrt(max(float(pred), min_imr)))
    lo = float(np.square(max(sp - float(q_sqrt), np.sqrt(min_imr))))
    hi = float(np.square(sp + float(q_sqrt)))
    return lo, hi


def compute_eval_metrics(
    y_true: np.ndarray | list[float],
    y_pred: np.ndarray | list[float],
    pop_w: np.ndarray | list[float] | None = None,
) -> dict[str, float]:
    """Compute unweighted, population-weighted, rank, and tier evaluation metrics."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    pw = np.ones_like(yt) if pop_w is None else np.asarray(pop_w, dtype=float)
    err = np.abs(yt - yp)

    unwt_mae = float(mean_absolute_error(yt, yp))
    unwt_rmse = float(np.sqrt(mean_squared_error(yt, yp)))
    unwt_r2 = float(r2_score(yt, yp) * 100.0) if len(yt) > 1 else 0.0
    unwt_wape = float((1.0 - np.sum(err) / max(np.sum(yt), 1e-9)) * 100.0)

    pop_mae = float(np.average(err, weights=pw))
    pop_rmse = float(np.sqrt(np.average((yt - yp) ** 2, weights=pw)))
    pop_r2 = float(r2_score(yt, yp, sample_weight=pw) * 100.0) if len(yt) > 1 else 0.0
    pop_wape = float((1.0 - pop_mae / max(float(np.average(yt, weights=pw)), 1e-9)) * 100.0)

    rho, _ = spearmanr(yt, yp) if len(yt) > 2 else (np.nan, np.nan)
    tier_order = {"Low (<15)": 0, "Moderate (15-25)": 1, "High (25-35)": 2, "Critical (>=35)": 3}
    t_true = np.array([tier_order[assign_risk_tier(float(v))] for v in yt])
    t_pred = np.array([tier_order[assign_risk_tier(float(v))] for v in yp])

    return {
        "unwt_r2_pct": round(unwt_r2, 2),
        "unwt_wape_acc_pct": round(unwt_wape, 2),
        "unwt_mae": round(unwt_mae, 3),
        "unwt_rmse": round(unwt_rmse, 3),
        "popwt_r2_pct": round(pop_r2, 2),
        "popwt_wape_acc_pct": round(pop_wape, 2),
        "popwt_mae": round(pop_mae, 3),
        "popwt_rmse": round(pop_rmse, 3),
        "spearman_rho_pct": round(float(rho) * 100.0, 2) if np.isfinite(rho) else 0.0,
        "within_3_pct": round(float(np.mean(err <= 3.0) * 100.0), 2),
        "within_5_pct": round(float(np.mean(err <= 5.0) * 100.0), 2),
        "exact_tier_acc_pct": round(float(np.mean(t_true == t_pred) * 100.0), 2),
        "within_1_tier_acc_pct": round(float(np.mean(np.abs(t_true - t_pred) <= 1) * 100.0), 2),
    }


def compute_local_attributions(
    model: Any,
    X_ref: pd.DataFrame,
    row_df: pd.DataFrame,
    feature_names: list[str],
    n_samples: int = 35,
    seed: int = 42,
) -> tuple[float, float, dict[str, float]]:
    """Approximate Shapley-like local feature attributions relative to reference median baseline."""
    ref = X_ref[feature_names].copy()
    med = ref.median()
    x_row = row_df[feature_names].iloc[[0]].copy().fillna(med)
    base_row = pd.DataFrame([med.to_dict()])[feature_names]

    base_pred = float(np.clip(model.predict(base_row)[0], 0.0, None))
    row_pred = float(np.clip(model.predict(x_row)[0], 0.0, None))

    rng = np.random.default_rng(seed)
    n_f = len(feature_names)
    contribs = np.zeros(n_f, dtype=float)
    base_arr = base_row.to_numpy(dtype=float)[0]
    row_arr = x_row.to_numpy(dtype=float)[0]

    for _ in range(max(int(n_samples), 10)):
        perm = rng.permutation(n_f)
        curr = base_arr.copy()
        batch = [curr.copy()]
        for j in perm:
            curr[j] = row_arr[j]
            batch.append(curr.copy())
        preds = np.clip(model.predict(pd.DataFrame(batch, columns=feature_names)), 0.0, None)
        diffs = np.diff(preds)
        for pos, j in enumerate(perm):
            contribs[j] += diffs[pos]

    contribs /= max(int(n_samples), 10)
    total = float(np.sum(contribs))
    target_diff = row_pred - base_pred
    if abs(total) > 1e-9:
        contribs = contribs * (target_diff / total)
    return base_pred, row_pred, {f: round(float(c), 4) for f, c in zip(feature_names, contribs)}


# Backward-compatible private aliases
_fit_with_weight = fit_with_weight
_compute_fusion_eval_metrics = compute_eval_metrics
