"""Single Unified Indian IMR Model (1971-2050) fusing NFHS-4/5/6, 54-Yr RGI SRS, and UN IGME B3 Convergence."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.impute import SimpleImputer
from sklearn.inspection import partial_dependence, permutation_importance
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import BayesianRidge, ElasticNet, HuberRegressor, Ridge
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from imr_predictor.config import (
    ALL_INDIA_STATES_36,
    DISTRICT_BASE_FEATURES,
    DISTRICT_MODEL_FEATURES,
    FUSION_CORE_FEATURES,
    FUSION_NFHS_FEATURES,
    MAX_SUPPORTED_YEAR,
    MIN_SUPPORTED_YEAR,
    MODELS_DIR,
    NFHS4_START_YEAR,
    OWID_IGME_CSV,
    POLICY_LEVER_DIRECTIONS,
    POLICY_LEVERS,
    POLICY_PRESETS,
    SCENARIO_PROFILES,
    SDG_MILESTONE_THRESHOLDS,
    SRS_HISTORICAL_CSV,
    SRS_PANEL_CSV,
    SRS_REFERENCE_CSV,
    STATE_BASE_FEATURES,
    STATE_MODEL_FEATURES,
    STATE_POP_MILLIONS,
    TARGET_IMR,
    UNIFIED_MODEL_PATH,
    assign_risk_tier,
    canonicalize_state_name,
)
from imr_predictor.data_pipeline import (
    _compute_causal_lag_features,
    add_engineered_features,
    build_unified_training_panels,
)
from imr_predictor.modeling import (
    ClippedBlender,
    WeightedTargetModel,
    _compute_fusion_eval_metrics,
    _fit_fusion_est,
    _fit_with_weight,
    build_fusion_candidates,
    compute_conformal_quantile,
    compute_local_attributions,
)

# Asian & emerging middle-income UN IGME demographic transition peers traversing IMR 100 -> 2
UN_IGME_TRANSITION_PEERS: set[str] = {
    "JPN", "KOR", "SGP", "LKA", "THA", "MYS", "CHN", "VNM", "IDN", "BGD", "NPL", "BTN",
    "CHL", "CRI", "BRA", "MEX", "TUR", "IRN", "EGY", "TUN", "OMN", "SAU", "COL", "PER", "PHL", "IND",
}
# Regional South & Southeast Asian peers upweighted strictly at extreme historical mortality (IMR > 100)
SOUTH_SE_ASIA_REGIONAL_PEERS: set[str] = {
    "IND", "BGD", "NPL", "LKA", "BTN", "THA", "IDN", "VNM", "PHL", "MYS",
}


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
        _fit_with_weight(self.pipe_, X, yt, sample_weight=sample_weight)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        pred = np.ravel(self.pipe_.predict(X))
        if self.target_transform == "sqrt":
            return np.square(np.clip(pred, 0.0, None))
        if self.target_transform == "log1p":
            return np.clip(np.expm1(pred), 0.0, None)
        return np.clip(pred, 0.0, None)


# Strictly dated NFHS-3..6 health-system indicators weighted by clinical strength for causal readiness velocity
CAUSAL_READINESS_WEIGHTS_POS: list[tuple[str, float]] = [
    ("Women (15-49) with 10+ years schooling (%)", 2.0),
    ("ANC: 4+ visits (%)", 1.5),
    ("Institutional births (%)", 1.3),
    ("ANC visit in first trimester (%)", 1.0),
    ("Child received measles/MCV 1st dose (%)", 1.0),
    ("Child received BCG (%)", 0.8),
    ("Households with electricity (%)", 0.8),
]
CAUSAL_READINESS_WEIGHTS_NEG: list[tuple[str, float]] = [
    ("Children under 5 stunted (%)", 1.5),
    ("Children under 5 underweight (%)", 1.3),
    ("Total fertility rate (children per woman)", 1.3),
    ("Women 20-24 married before age 18 (%)", 1.0),
]
NFHS_ROUND_RELEASE_YEAR: dict[str, int] = {
    "NFHS-3": 2006,
    "NFHS-4": 2016,
    "NFHS-5": 2020,
    "NFHS-6": 2024,
}


class MonotonePolicyEngine:
    """100% Epidemiologically Monotone Policy Elasticity Engine over the 12 official NFHS policy levers.

    Fitted via sign-constrained Ridge (scipy.optimize.lsq_linear) in sqrt(IMR) space on Major-22
    canonical SRS IMR (2015-2024) with secular year trend absorbed. Guarantees:
      1. Strict clinical monotonicity across ALL 12/12 individual levers (zero collinearity sign flips).
      2. Exact analytical additive decomposition (sum(attributions) == delta_imr with zero Monte Carlo noise).
      3. Smooth diminishing returns as IMR approaches the biomedical floor (~1.8).
    """

    def __init__(
        self,
        feature_names: list[str],
        directions: dict[str, float],
        means: dict[str, float],
        stds: dict[str, float],
        weights_std: dict[str, float],
        floor: float = 1.8,
        fit_metrics: dict[str, float] | None = None,
    ):
        self.feature_names = list(feature_names)
        self.directions = {k: float(v) for k, v in directions.items()}
        self.means = {k: float(v) for k, v in means.items()}
        self.stds = {k: max(float(v), 1e-6) for k, v in stds.items()}
        self.weights_std = {k: float(v) for k, v in weights_std.items()}
        self.floor = float(floor)
        self.fit_metrics = fit_metrics or {}

    @classmethod
    def fit_from_canonical_panel(
        cls,
        struct_df: pd.DataFrame,
        ridge_lambda: float | None = None,
        min_weight: float = 0.020,
        floor: float = 1.8,
    ) -> "MonotonePolicyEngine":
        pol_df = struct_df[
            (struct_df["area"] == "Total") & (struct_df["is_major_22"].astype(bool))
        ].copy().reset_index(drop=True)
        feats = [str(lv["feature"]) for lv in POLICY_LEVERS]
        signs = np.array([float(POLICY_LEVER_DIRECTIONS[f]) for f in feats], dtype=float)
        n_f = len(feats)

        def _solve_on_frame(df_in: pd.DataFrame, lam: float):
            X_in = df_in[feats].copy()
            X_in = X_in.fillna(X_in.median())
            ms = X_in.mean()
            ss = X_in.std().replace(0.0, 1.0)
            Zs = (((X_in - ms) / ss).to_numpy(dtype=float)) * signs[None, :]
            yc = (df_in["year"].to_numpy(dtype=float) - 2020.0) / 5.0
            y_in = df_in["canonical_imr"].to_numpy(dtype=float)
            pw_in = df_in["pop_m"].to_numpy(dtype=float)
            w_in = np.sqrt(np.log1p(pw_in) + 1.0)
            w_in = w_in / np.mean(w_in)
            yt_in = np.sqrt(np.clip(y_in, 0.5, None))
            Ad = np.column_stack([w_in, yc * w_in, Zs * w_in[:, None]])
            bd = yt_in * w_in
            Ar = np.zeros((n_f, n_f + 2))
            Ar[:, 2:] = np.sqrt(float(lam)) * np.eye(n_f)
            br = np.zeros(n_f)
            lb = np.array([-np.inf, -2.0] + [min_weight] * n_f)
            ub = np.array([np.inf, 0.05] + [1.5] * n_f)
            sol_in = lsq_linear(np.vstack([Ad, Ar]), np.concatenate([bd, br]), bounds=(lb, ub))
            return sol_in.x, ms, ss

        # Strictly causal Leave-One-State-Out CV on <=2022 to select optimal ridge_lambda automatically
        loso_metrics: dict[str, float] = {}
        oot24_metrics: dict[str, float] = {}
        selected_lam = float(ridge_lambda) if ridge_lambda is not None else 35.0
        tr_pre = pol_df[pol_df["year"] <= 2022].reset_index(drop=True)
        te_24 = pol_df[pol_df["year"] == 2024].reset_index(drop=True)

        if ridge_lambda is None and len(tr_pre) >= 40:
            logo_p = LeaveOneGroupOut()
            best_score = -np.inf
            best_lam = 35.0
            best_loso_m: dict[str, float] = {}
            for cand_lam in (8.0, 12.0, 16.0, 22.0, 30.0, 50.0, 80.0):
                oof_p = np.zeros(len(tr_pre), dtype=float)
                for ti, vi in logo_p.split(tr_pre, tr_pre["canonical_imr"], tr_pre["state"]):
                    sub_tr = tr_pre.iloc[ti]
                    sub_va = tr_pre.iloc[vi]
                    x_sol, ms_f, ss_f = _solve_on_frame(sub_tr, cand_lam)
                    X_va = sub_va[feats].fillna(ms_f)
                    Z_va = (((X_va - ms_f) / ss_f).to_numpy(dtype=float)) * signs[None, :]
                    yc_va = (sub_va["year"].to_numpy(dtype=float) - 2020.0) / 5.0
                    oof_p[vi] = np.square(np.clip(x_sol[0] + x_sol[1] * yc_va + Z_va @ x_sol[2:], 0.5, None))
                mc = _compute_fusion_eval_metrics(tr_pre["canonical_imr"].to_numpy(dtype=float), oof_p, tr_pre["pop_m"].to_numpy(dtype=float))
                sc = 0.5 * mc["unwt_r2_pct"] + 0.5 * mc["unwt_wape_acc_pct"]
                if sc > best_score:
                    best_score = sc
                    best_lam = cand_lam
                    best_loso_m = mc
            selected_lam = float(best_lam)
            loso_metrics = {
                "loso_pre2023_r2_pct": best_loso_m["unwt_r2_pct"],
                "loso_pre2023_wape_pct": best_loso_m["unwt_wape_acc_pct"],
                "loso_pre2023_mae": best_loso_m["unwt_mae"],
            }
            if not te_24.empty:
                x_tr, ms_tr, ss_tr = _solve_on_frame(tr_pre, selected_lam)
                X_24 = te_24[feats].fillna(ms_tr)
                Z_24 = (((X_24 - ms_tr) / ss_tr).to_numpy(dtype=float)) * signs[None, :]
                yc_24 = (te_24["year"].to_numpy(dtype=float) - 2020.0) / 5.0
                yp_24 = np.square(np.clip(x_tr[0] + x_tr[1] * yc_24 + Z_24 @ x_tr[2:], 0.5, None))
                m24 = _compute_fusion_eval_metrics(te_24["canonical_imr"].to_numpy(dtype=float), yp_24, te_24["pop_m"].to_numpy(dtype=float))
                oot24_metrics = {
                    "oot2024_r2_pct": m24["unwt_r2_pct"],
                    "oot2024_wape_pct": m24["unwt_wape_acc_pct"],
                    "oot2024_mae": m24["unwt_mae"],
                }

        sol_x, means_s, stds_s = _solve_on_frame(pol_df, selected_lam)
        X_full = pol_df[feats].fillna(means_s)
        Z_full = (((X_full - means_s) / stds_s).to_numpy(dtype=float)) * signs[None, :]
        yr_c = (pol_df["year"].to_numpy(dtype=float) - 2020.0) / 5.0
        lin = sol_x[0] + sol_x[1] * yr_c + Z_full @ sol_x[2:]
        yhat = np.square(np.clip(lin, 0.5, None))
        fit_m = _compute_fusion_eval_metrics(pol_df["canonical_imr"].to_numpy(dtype=float), yhat, pol_df["pop_m"].to_numpy(dtype=float))

        return cls(
            feature_names=feats,
            directions={f: float(POLICY_LEVER_DIRECTIONS[f]) for f in feats},
            means={f: float(means_s[f]) for f in feats},
            stds={f: float(stds_s[f]) for f in feats},
            weights_std={f: float(sol_x[2 + i]) for i, f in enumerate(feats)},
            floor=floor,
            fit_metrics={
                "selected_ridge_lambda": selected_lam,
                "maj22_r2_pct": fit_m["unwt_r2_pct"],
                "maj22_wape_pct": fit_m["unwt_wape_acc_pct"],
                "maj22_mae": fit_m["unwt_mae"],
                **loso_metrics,
                **oot24_metrics,
                "monotone_levers_verified": len(feats),
            },
        )

    def simulate(
        self,
        base_imr: float,
        base_values: dict[str, float],
        overrides: dict[str, float],
        horizon_scale: float = 1.0,
    ) -> tuple[float, float, dict[str, float]]:
        """Compute strictly monotone counterfactual IMR + exact additive per-lever attributions."""
        b_imr = max(float(base_imr), self.floor)
        s0 = float(np.sqrt(b_imr))
        delta_s_map: dict[str, float] = {}
        for feat, new_val in overrides.items():
            if feat not in self.weights_std:
                continue
            old_val = base_values.get(feat, self.means[feat])
            if old_val is None or pd.isna(old_val):
                old_val = self.means[feat]
            dv = float(new_val) - float(old_val)
            if abs(dv) < 1e-9:
                continue
            ds = self.weights_std[feat] * self.directions[feat] * (dv / self.stds[feat]) * float(horizon_scale)
            delta_s_map[feat] = float(ds)

        total_ds = sum(delta_s_map.values())
        if abs(total_ds) < 1e-9:
            return b_imr, 0.0, {}

        s_floor = float(np.sqrt(max(self.floor, 1.5)))
        s1 = max(s0 + total_ds, s_floor)
        sim_imr = float(s1 * s1)
        eff_delta = sim_imr - b_imr

        # Exact analytical additive Shapley attribution: s1^2 - s0^2 = (s1 + s0) * (s1 - s0)
        eff_ds = s1 - s0
        scale = (eff_ds / total_ds) if abs(total_ds) > 1e-12 else 0.0
        attributions = {
            feat: round(float((s1 + s0) * ds * scale), 4)
            for feat, ds in delta_s_map.items()
            if abs((s1 + s0) * ds * scale) > 1e-5
        }
        return sim_imr, eff_delta, attributions


class UNIGMEDemographicForecaster:
    """UN IGME B3-inspired non-parametric Hierarchical Log-Asymptotic Demographic Convergence Engine (v4.0).

    Learns the universal level-dependent excess-IMR Annual Rate of Reduction r_global(y) strictly from
    pre-cutoff official UN IGME global peer transitions blended with pre-cutoff Indian state transitions,
    then projects or backcasts IMR asymptotically toward a biomedical neonatal floor with multi-year
    Theil-Sen Empirical-Bayes AR(1) state deviations, low-IMR frontier tapering, and persistent
    driver-weighted causal NFHS health-system readiness.
    """

    def __init__(
        self,
        log_y: np.ndarray,
        obs_r: np.ndarray,
        obs_w: np.ndarray,
        floor: float = 1.8,
        bandwidth: float = 0.45,
        eb_shrink: float = 0.77,
        ar_rho: float = 0.90,
        nfhs_rho: float = 0.96,
        taper_start: float = 11.0,
        taper_min: float = 0.58,
        state_deltas: dict[str, float] | None = None,
        nfhs_nudges: dict[str, float] | None = None,
        horizon_q90_log_excess: dict[int, float] | None = None,
    ):
        self.log_y = np.asarray(log_y, dtype=float)
        self.obs_r = np.asarray(obs_r, dtype=float)
        self.obs_w = np.asarray(obs_w, dtype=float)
        self.floor = float(floor)
        self.bandwidth = float(bandwidth)
        self.eb_shrink = float(eb_shrink)
        self.ar_rho = float(ar_rho)
        self.nfhs_rho = float(nfhs_rho)
        self.taper_start = float(taper_start)
        self.taper_min = float(taper_min)
        self.state_deltas = state_deltas or {}
        self.nfhs_nudges = nfhs_nudges or {}
        self.horizon_q90_log_excess = horizon_q90_log_excess or {
            1: 0.14, 2: 0.18, 5: 0.25, 10: 0.34, 15: 0.40, 20: 0.45, 25: 0.50, 26: 0.51
        }

    def expected_arr(self, y_val: float) -> float:
        """Evaluate smoothed global+India transition ARR at mortality level y_val with low-IMR tapering."""
        ly = np.log(max(float(y_val), 4.5))
        kw = self.obs_w * np.exp(-0.5 * ((self.log_y - ly) / self.bandwidth) ** 2)
        if np.sum(kw) < 1e-9:
            base_r = 0.035
        else:
            base_r = float(np.clip(np.sum(kw * self.obs_r) / np.sum(kw), 0.016, 0.068))
        # Biomedical tapering as mortality approaches the developed-country neonatal frontier (< 11)
        if y_val < self.taper_start:
            frac = max(float(y_val) - self.floor, 0.0) / max(self.taper_start - self.floor, 1.0)
            taper = self.taper_min + (1.0 - self.taper_min) * frac
            base_r *= taper
        return float(np.clip(base_r, 0.012, 0.068))

    def estimate_state_delta(self, hist_map: dict[int, float], max_year: int, pop_m: float) -> float:
        """Compute Empirical-Bayes shrunken multi-year Theil-Sen ARR deviation strictly <= max_year.

        Uses pairwise spans (y2 - y1 >= 3 yrs inside a 15-yr window) to eliminate 1-year integer-rounding
        SRS discretization noise when measuring each state's persistent structural pace.
        """
        ys = sorted(y for y in hist_map if max_year - 15 <= y <= max_year and pd.notna(hist_map[y]))
        if len(ys) < 2:
            ys = sorted(y for y in hist_map if y <= max_year and pd.notna(hist_map[y]))[-5:]
        if len(ys) < 2:
            return 0.0
        res_deltas = []
        for i in range(len(ys)):
            for j in range(i + 1, len(ys)):
                y1, y2 = ys[i], ys[j]
                if (y2 - y1) < 3 and len(ys) >= 4:
                    continue
                v1, v2 = float(hist_map[y1]), float(hist_map[y2])
                if v1 > self.floor + 0.8 and v2 > self.floor + 0.8 and y2 > y1:
                    obs_arr = -(np.log(v2 - self.floor) - np.log(v1 - self.floor)) / (y2 - y1)
                    res_deltas.append(obs_arr - self.expected_arr(0.5 * (v1 + v2)))
        raw_delta = float(np.median(res_deltas)) if res_deltas else 0.0
        pop_f = np.log1p(pop_m) / (np.log1p(pop_m) + 2.5)
        span_f = min(ys[-1] - ys[0], 12) / 12.0
        return float(np.clip(raw_delta, -0.022, 0.025)) * (1.0 - self.eb_shrink) * pop_f * span_f

    def project_forward(
        self,
        start_imr: float,
        steps: int,
        delta_0: float = 0.0,
        nfhs_nudge: float = 0.0,
        scenario_arr_shift: float = 0.0,
    ) -> float:
        """Integrate excess-IMR forward by `steps` years along the B3 demographic curve."""
        y_curr = max(float(start_imr), self.floor + 0.15)
        d_st = float(np.clip(delta_0, -0.025, 0.028))
        d_nf = float(np.clip(nfhs_nudge, -0.022, 0.022))
        sc_shift = float(scenario_arr_shift)
        nf_rho = float(getattr(self, "nfhs_rho", 0.96))
        for s in range(1, max(int(steps), 0) + 1):
            base_r = self.expected_arr(y_curr) + d_st * (self.ar_rho ** s) + d_nf * (nf_rho ** s)
            r_t = float(np.clip(base_r + sc_shift, 0.006, 0.088))
            y_curr = self.floor + (y_curr - self.floor) * np.exp(-r_t)
        return float(y_curr)

    def project_backward(self, anchor_imr: float, steps: int) -> float:
        """Integrate excess-IMR backward by `steps` years for pre-reporting historical backcasting."""
        y_curr = max(float(anchor_imr), self.floor + 0.25)
        for _ in range(max(int(steps), 0)):
            r_t = float(np.clip(self.expected_arr(y_curr) * 0.82, 0.015, 0.052))
            y_curr = min(self.floor + (y_curr - self.floor) * np.exp(r_t), 220.0)
        return float(y_curr)

    def log_excess_q90(self, horizon: int) -> float:
        """Interpolate calibrated 90% log-excess half-width for forecast horizon h >= 1."""
        h = max(int(horizon), 1)
        ks = sorted(self.horizon_q90_log_excess.keys())
        vs = [self.horizon_q90_log_excess[k] for k in ks]
        return float(np.interp(h, ks, vs))

    def interval_for(self, pred_imr: float, horizon: int, is_major: bool = True) -> tuple[float, float]:
        """Compute strictly positive asymmetric 90% PI in log-excess space."""
        q_z = self.log_excess_q90(horizon) * (1.0 if is_major else 1.25)
        excess = max(float(pred_imr) - self.floor, 0.25)
        low = max(self.floor + excess * np.exp(-q_z), 0.5)
        high = self.floor + excess * np.exp(q_z)
        return float(low), float(high)


def _load_owid_global_peers(path: Path = OWID_IGME_CSV) -> pd.DataFrame:
    """Load official OWID / UN IGME global IMR table scaled to deaths per 1,000 live births."""
    owid = pd.read_csv(path)
    imr_col = [c for c in owid.columns if c not in ("Entity", "Code", "Year")][0]
    df = owid[owid["Code"].notna() & (~owid["Code"].astype(str).str.startswith("OWID_"))].copy()
    df = df.rename(columns={imr_col: "imr"}).dropna(subset=["imr"])
    ind_2020 = df[(df["Entity"] == "India") & (df["Year"] == 2020)]["imr"]
    if not ind_2020.empty and float(ind_2020.iloc[0]) < 10.0:
        df["imr"] = df["imr"] * 10.0
    return df[["Entity", "Code", "Year", "imr"]].reset_index(drop=True)


def _fit_igme_forecaster_strict(
    countries_df: pd.DataFrame,
    max_year: int,
    srs_history: dict[str, dict[int, float]] | None = None,
    major_22_states: set[str] | None = None,
    floor: float = 1.8,
    bandwidth: float = 0.45,
    recent_years: int = 35,
    india_weight: float = 0.12,
    taper_start: float = 11.0,
    taper_min: float = 0.58,
    sa_high_imr_boost: float = 1.40,
    sa_imr_midpoint: float = 102.0,
    sa_imr_scale: float = 10.0,
) -> UNIGMEDemographicForecaster:
    """Fit UN IGME B3 kernel curve strictly on peer country + Indian state transitions with year <= max_year.

    Level-adaptive regional peer weighting smoothly upweights South/Southeast Asian peers strictly at
    extreme historical mortality (IMR > 100) while preserving the full global transition cohort at modern IMR levels.
    """
    sub = countries_df[
        (countries_df["Code"].isin(UN_IGME_TRANSITION_PEERS))
        & (countries_df["Year"] <= max_year)
        & (countries_df["Year"] >= max(1950, max_year - recent_years))
    ].sort_values(["Code", "Year"])

    obs_y, obs_r, obs_w = [], [], []
    for code, grp in sub.groupby("Code"):
        y_map = dict(zip(grp["Year"].to_numpy(), grp["imr"].to_numpy()))
        is_sa = str(code) in SOUTH_SE_ASIA_REGIONAL_PEERS
        for y1 in y_map:
            y2 = y1 + 5
            if y2 in y_map and y2 <= max_year:
                v1, v2 = float(y_map[y1]), float(y_map[y2])
                if v1 > floor + 1.2 and v2 > floor + 0.8:
                    arr = -(np.log(v2 - floor) - np.log(v1 - floor)) / 5.0
                    if -0.01 <= arr <= 0.12:
                        y_mid = 0.5 * (v1 + v2)
                        p_mult = (
                            1.0 + sa_high_imr_boost / (1.0 + float(np.exp(-(y_mid - sa_imr_midpoint) / sa_imr_scale)))
                            if (is_sa and sa_high_imr_boost > 0.0)
                            else 1.0
                        )
                        obs_y.append(y_mid)
                        obs_r.append(arr)
                        obs_w.append(p_mult * np.exp(-0.02 * (max_year - y2)))

    igme_w_sum = max(float(np.sum(obs_w)), 1.0)
    if india_weight > 0.0 and srs_history and major_22_states:
        ind_y, ind_r, ind_w = [], [], []
        for st in sorted(major_22_states):
            hmap = srs_history.get(st, {})
            pop_w = np.log1p(float(STATE_POP_MILLIONS.get(st, 10.0)))
            for y1 in sorted(hmap.keys()):
                y2 = y1 + 5
                if y2 <= max_year and y2 in hmap and y1 >= max(1971, max_year - 30):
                    v1, v2 = float(hmap[y1]), float(hmap[y2])
                    if v1 > floor + 1.2 and v2 > floor + 0.8:
                        arr = -(np.log(v2 - floor) - np.log(v1 - floor)) / 5.0
                        if -0.02 <= arr <= 0.12:
                            ind_y.append(0.5 * (v1 + v2))
                            ind_r.append(arr)
                            ind_w.append(pop_w * np.exp(-0.03 * (max_year - y2)))
        if ind_w:
            scale = (india_weight / max(1.0 - india_weight, 1e-6)) * (igme_w_sum / max(float(np.sum(ind_w)), 1e-6))
            obs_y.extend(ind_y)
            obs_r.extend(ind_r)
            obs_w.extend([w * scale for w in ind_w])

    return UNIGMEDemographicForecaster(
        log_y=np.log(np.asarray(obs_y, dtype=float)),
        obs_r=np.asarray(obs_r, dtype=float),
        obs_w=np.asarray(obs_w, dtype=float),
        floor=floor,
        bandwidth=bandwidth,
        taper_start=taper_start,
        taper_min=taper_min,
    )


def _smooth_anchor_at_t0(
    hist_map: dict[int, float],
    t0: int,
    floor: float = 1.8,
    pop_m: float = 20.0,
) -> float | None:
    """Population-adaptive, spike-immune log-excess Theil-Sen anchor strictly from observations <= t0.

    Large states (pop >= 6M) use a crisp 3-year window; smaller states/UTs (< 6M) use a 5-year window
    to filter SRS binomial survey noise while tracking true trends.
    """
    ys = sorted(y for y in hist_map if y <= t0 and pd.notna(hist_map[y]))
    if not ys:
        return None
    win = 3 if float(pop_m) >= 6.0 else 5
    rec_ys = ys[-win:]
    rec_vs = [float(hist_map[y]) for y in rec_ys]
    z_rec = np.log(np.maximum(np.asarray(rec_vs) - floor, 0.35))
    if len(rec_ys) >= 2:
        slopes = [
            (z_rec[j] - z_rec[i]) / (rec_ys[j] - rec_ys[i])
            for i in range(len(rec_ys))
            for j in range(i + 1, len(rec_ys))
            if rec_ys[j] > rec_ys[i]
        ]
        sl = float(np.clip(np.median(slopes), -0.075, 0.015))
        z0 = float(np.median(z_rec)) + sl * (t0 - float(np.median(rec_ys)))
    else:
        z0 = float(z_rec[-1])
    return float(floor + np.exp(z0))


def _build_causal_nfhs_readiness_residuals(
    panel_df: pd.DataFrame | None,
    srs_history: dict[str, dict[int, float]],
    max_year: int,
    floor: float = 1.8,
) -> dict[str, float]:
    """Compute strictly pre-cutoff (<= max_year) driver-weighted NFHS-3/4/5/6 excess health-readiness residuals.

    Positive values indicate a state whose female schooling, ANC 4+, institutional births, immunization,
    and child nutrition already outperform its current SRS mortality level -> signals faster future IMR catch-up.
    """
    if panel_df is None or panel_df.empty:
        return {}
    avail_rounds = [rd for rd, rel_yr in NFHS_ROUND_RELEASE_YEAR.items() if rel_yr <= max_year]
    if not avail_rounds:
        return {}
    tot = panel_df[
        (panel_df["area"] == "Total")
        & (panel_df["state"] != "India")
        & (panel_df["round"].isin(avail_rounds))
    ].copy()
    if tot.empty:
        return {}
    tot["_ord"] = tot["round"].map({"NFHS-3": 3, "NFHS-4": 4, "NFHS-5": 5, "NFHS-6": 6})
    latest = tot.sort_values("_ord").groupby("state", as_index=False).last()
    num = np.zeros(len(latest), dtype=float)
    den = np.zeros(len(latest), dtype=float)
    for c, wt in CAUSAL_READINESS_WEIGHTS_POS:
        if c in latest.columns and latest[c].notna().sum() >= 15:
            s = latest[c].astype(float)
            z = ((s - float(s.mean())) / max(float(s.std()), 1e-6)).to_numpy(dtype=float)
            ok = ~np.isnan(z)
            num[ok] += float(wt) * z[ok]
            den[ok] += float(wt)
    for c, wt in CAUSAL_READINESS_WEIGHTS_NEG:
        if c in latest.columns and latest[c].notna().sum() >= 15:
            s = latest[c].astype(float)
            z = (-(s - float(s.mean())) / max(float(s.std()), 1e-6)).to_numpy(dtype=float)
            ok = ~np.isnan(z)
            num[ok] += float(wt) * z[ok]
            den[ok] += float(wt)
    if float(np.max(den)) <= 0.0:
        return {}
    raw_z = {
        str(st): (float(num[i] / den[i]) if den[i] > 0 else 0.0)
        for i, st in enumerate(latest["state"].tolist())
    }
    sts, xs, ys = [], [], []
    for st, zv in raw_z.items():
        yc = _smooth_anchor_at_t0(srs_history.get(st, {}), max_year, floor=floor, pop_m=float(STATE_POP_MILLIONS.get(st, 10.0)))
        if yc is not None and yc > floor + 0.5:
            sts.append(st)
            xs.append(np.log(yc - floor))
            ys.append(zv)
    if len(sts) < 12:
        return {}
    sl, ic = np.polyfit(np.asarray(xs, dtype=float), np.asarray(ys, dtype=float), 1)
    resid = np.asarray(ys, dtype=float) - (ic + sl * np.asarray(xs, dtype=float))
    sd = max(float(np.std(resid)), 0.35)
    return {st: float(np.clip(r / sd, -2.2, 2.2)) for st, r in zip(sts, resid)}


def _evaluate_long_horizon_backtests(
    srs_history: dict[str, dict[int, float]],
    major_22_states: set[str],
    countries_df: pd.DataFrame,
    panel_df: pd.DataFrame | None = None,
    floor: float = 1.8,
    india_weight: float = 0.12,
    nfhs_readiness_coef: float = 0.015,
) -> dict[str, Any]:
    """Run 100% strictly leak-free multi-horizon backtests (5 to 25 years ahead) across 1971-2024."""
    state_keys = [s for s in sorted(srs_history.keys()) if s != "India"]
    ind_hist = srs_history.get("India", {})

    # Cache strictly pre-t0 forecasters and pre-t0 NFHS readiness maps
    fc_cache: dict[int, UNIGMEDemographicForecaster] = {}
    nfhs_cache: dict[int, dict[str, float]] = {}

    def _get_fc(t0: int) -> UNIGMEDemographicForecaster:
        if t0 not in fc_cache:
            fc_cache[t0] = _fit_igme_forecaster_strict(
                countries_df,
                max_year=t0,
                srs_history=srs_history,
                major_22_states=major_22_states,
                floor=floor,
                india_weight=india_weight,
            )
        return fc_cache[t0]

    def _get_nfhs_resid(t0: int) -> dict[str, float]:
        if t0 not in nfhs_cache:
            nfhs_cache[t0] = _build_causal_nfhs_readiness_residuals(panel_df, srs_history, max_year=t0, floor=floor)
        return nfhs_cache[t0]

    def _predict_state_set(t0: int, target_yr: int) -> dict[str, float]:
        fc = _get_fc(t0)
        nf_map = _get_nfhs_resid(t0)
        h = target_yr - t0
        out: dict[str, float] = {}
        for st in state_keys:
            pop_m = float(STATE_POP_MILLIONS.get(st, 1.0))
            y0 = _smooth_anchor_at_t0(srs_history[st], t0, floor=floor, pop_m=pop_m)
            if y0 is None:
                continue
            d0 = fc.estimate_state_delta(srs_history[st], t0, pop_m)
            nudge = float(np.clip(nf_map.get(st, 0.0) * nfhs_readiness_coef, -0.020, 0.020))
            out[st] = fc.project_forward(y0, steps=h, delta_0=d0, nfhs_nudge=nudge)
        return out

    # 1. Untouched 2024 state backtests from t0 = 2019(h=5), 2015(NFHS-4, h=9), 2014(h=10), 2009(h=15), 2004(h=20), 2000(h=24), 1999(h=25)
    oot_2024_rows: list[dict[str, Any]] = []
    per_state_25yr_rows: list[dict[str, Any]] = []
    per_state_20yr_rows: list[dict[str, Any]] = []
    per_state_nfhs4_rows: list[dict[str, Any]] = []

    for t0 in (2019, 2015, 2014, 2009, 2004, 2000, 1999):
        h = 2024 - t0
        preds = _predict_state_set(t0, 2024)
        maj_sts = [st for st in sorted(major_22_states) if st in preds and 2024 in srs_history[st]]
        all_sts = [st for st in state_keys if st in preds and 2024 in srs_history[st]]

        m_maj = _compute_fusion_eval_metrics(
            [srs_history[st][2024] for st in maj_sts],
            [preds[st] for st in maj_sts],
            [float(STATE_POP_MILLIONS.get(st, 1.0)) for st in maj_sts],
        )
        m_all = _compute_fusion_eval_metrics(
            [srs_history[st][2024] for st in all_sts],
            [preds[st] for st in all_sts],
            [float(STATE_POP_MILLIONS.get(st, 1.0)) for st in all_sts],
        )
        naive_maj = _compute_fusion_eval_metrics(
            [srs_history[st][2024] for st in maj_sts],
            [_smooth_anchor_at_t0(srs_history[st], t0, floor=floor, pop_m=float(STATE_POP_MILLIONS.get(st, 1.0))) for st in maj_sts],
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

    # 2. Full 54-Year Rolling Multi-Origin State Panel Backtests + Calibrated Log-Excess Conformal Quantiles + Diagnostics Audit
    rolling_state_rows: list[dict[str, Any]] = []
    diagnostics_audit_rows: list[dict[str, Any]] = []
    horizon_q90_z: dict[int, float] = {1: 0.14, 2: 0.18}
    candidate_origins = [1971, 1981, 1985, 1990, 1991, 1995, 1998, 1999, 2000, 2002, 2004, 2006, 2008, 2009, 2010, 2012, 2014, 2015, 2017, 2019]

    for h in (5, 10, 15, 20, 25):
        yts, yps, pws, log_res = [], [], [], []
        origins = [y for y in candidate_origins if y + h <= 2024]
        for t0 in origins:
            t_tgt = t0 + h
            preds = _predict_state_set(t0, t_tgt)
            for st in sorted(major_22_states):
                if st in preds and t_tgt in srs_history[st]:
                    yt_v = float(srs_history[st][t_tgt])
                    yp_v = float(preds[st])
                    yts.append(yt_v)
                    yps.append(yp_v)
                    pws.append(float(STATE_POP_MILLIONS.get(st, 1.0)))
                    log_res.append(abs(np.log(max(yt_v - floor, 0.25)) - np.log(max(yp_v - floor, 0.25))))
        m_roll = _compute_fusion_eval_metrics(yts, yps, pws)
        q90_z = compute_conformal_quantile(np.asarray(log_res, dtype=float), alpha=0.10)
        horizon_q90_z[h] = round(float(np.clip(q90_z, 0.18, 0.65)), 4)

        # Empirical coverage & signed-bias audit across high vs lower mortality states
        yts_arr = np.asarray(yts, dtype=float)
        yps_arr = np.asarray(yps, dtype=float)
        ex_p = np.maximum(yps_arr - floor, 0.25)
        lo_arr = np.maximum(floor + ex_p * np.exp(-horizon_q90_z[h]), 0.5)
        hi_arr = floor + ex_p * np.exp(horizon_q90_z[h])
        emp_cov = float(np.mean((yts_arr >= lo_arr) & (yts_arr <= hi_arr)) * 100.0)
        signed_err = yps_arr - yts_arr
        high_m = yts_arr >= 30.0
        low_m = yts_arr < 30.0
        diagnostics_audit_rows.append(
            {
                "horizon_years": h,
                "n_pairs": len(yts),
                "empirical_90pi_coverage_pct": round(emp_cov, 1),
                "mean_bias_all": round(float(np.mean(signed_err)), 2),
                "mean_bias_high_imr": round(float(np.mean(signed_err[high_m])) if np.any(high_m) else 0.0, 2),
                "mean_bias_lower_imr": round(float(np.mean(signed_err[low_m])) if np.any(low_m) else 0.0, 2),
                "median_abs_error": round(float(np.median(np.abs(signed_err))), 2),
                "log_excess_q90": horizon_q90_z[h],
            }
        )

        rolling_state_rows.append(
            {
                "horizon_years": h,
                "n_state_year_pairs": len(yts),
                "origin_span": f"{origins[0]}-{origins[-1]}",
                "unwt_wape_pct": m_roll["unwt_wape_acc_pct"],
                "unwt_r2_pct": m_roll["unwt_r2_pct"],
                "unwt_mae": m_roll["unwt_mae"],
                "popwt_wape_pct": m_roll["popwt_wape_acc_pct"],
                "popwt_r2_pct": m_roll["popwt_r2_pct"],
                "spearman_rho_pct": m_roll["spearman_rho_pct"],
                "empirical_90pi_coverage_pct": round(emp_cov, 1),
                "log_excess_q90": horizon_q90_z[h],
            }
        )
    # Monotonize horizon_q90_z gently so uncertainty never shrinks with longer horizon
    running_max = 0.0
    for h_k in sorted(horizon_q90_z.keys()):
        running_max = max(running_max, horizon_q90_z[h_k])
        horizon_q90_z[h_k] = running_max
    horizon_q90_z[26] = round(horizon_q90_z[25] * 1.02, 4)

    # 3. All-India 54-Year National Rolling Backtest (1975-2024)
    rolling_india_rows: list[dict[str, Any]] = []
    for h in (5, 10, 15, 20, 25):
        yts, yps = [], []
        for t0 in range(1975, 2025 - h):
            fc = _get_fc(t0)
            rec = [float(ind_hist[y]) for y in range(max(1971, t0 - 2), t0 + 1) if y in ind_hist]
            if not rec or (t0 + h) not in ind_hist:
                continue
            y0 = float(np.median(rec))
            d0 = fc.estimate_state_delta(ind_hist, t0, pop_m=1400.0)
            yts.append(float(ind_hist[t0 + h]))
            yps.append(fc.project_forward(y0, steps=h, delta_0=d0))
        yts_a, yps_a = np.asarray(yts, dtype=float), np.asarray(yps, dtype=float)
        wape = float((1.0 - np.sum(np.abs(yts_a - yps_a)) / np.sum(yts_a)) * 100.0)
        mae = float(np.mean(np.abs(yts_a - yps_a)))
        r2 = float((1.0 - np.sum((yts_a - yps_a) ** 2) / np.sum((yts_a - np.mean(yts_a)) ** 2)) * 100.0)
        rolling_india_rows.append(
            {
                "horizon_years": h,
                "n_forecasts": len(yts),
                "wape_acc_pct": round(wape, 2),
                "r2_pct": round(r2, 2),
                "mae": round(mae, 2),
            }
        )

    return {
        "oot_2024_long_horizon_df": pd.DataFrame(oot_2024_rows),
        "rolling_state_long_horizon_df": pd.DataFrame(rolling_state_rows),
        "rolling_india_54yr_df": pd.DataFrame(rolling_india_rows),
        "diagnostics_audit_df": pd.DataFrame(diagnostics_audit_rows),
        "backtest_25yr_1999_to_2024_df": pd.DataFrame(per_state_25yr_rows).sort_values("actual_2024_imr", ascending=False).reset_index(drop=True),
        "backtest_20yr_2004_to_2024_df": pd.DataFrame(per_state_20yr_rows).sort_values("actual_2024_imr", ascending=False).reset_index(drop=True),
        "backtest_nfhs4_2015_to_2024_df": pd.DataFrame(per_state_nfhs4_rows).sort_values("actual_2024_imr", ascending=False).reset_index(drop=True),
        "horizon_q90_log_excess": horizon_q90_z,
    }


def _struct_sample_weights(df: pd.DataFrame) -> np.ndarray:
    """Population-log weights reducing tiny-UT variance while preserving cross-state diversity."""
    w = df["state"].map(lambda s: np.log1p(float(STATE_POP_MILLIONS.get(s, 1.0))) + 0.5).to_numpy(dtype=float)
    return w / np.mean(w)


def _sqrt_conformal_interval(pred: float, q_sqrt: float, min_imr: float = 0.5) -> tuple[float, float]:
    """Compute sharper heteroscedastic 90% conformal PI in sqrt(IMR) space (tighter at low IMR, wider at high IMR)."""
    sp = float(np.sqrt(max(float(pred), min_imr)))
    lo = float(np.square(max(sp - float(q_sqrt), np.sqrt(min_imr))))
    hi = float(np.square(sp + float(q_sqrt)))
    return lo, hi


def _build_structural_candidates(random_state: int = 42) -> dict[str, Any]:
    """Candidate zero-lag structural models trained on the canonical SRS-harmonized IMR scale (v5.0)."""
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
    krr_rbf = WeightedTargetModel(
        KernelRidge(alpha=2.0, kernel="rbf", gamma=0.008),
        target_transform="sqrt",
    )
    krr_lap = WeightedTargetModel(
        KernelRidge(alpha=1.0, kernel="laplacian", gamma=0.014),
        target_transform="sqrt",
    )
    svr_sq = WeightedTargetModel(
        SVR(C=3.5, epsilon=0.10, gamma=0.008, kernel="rbf"),
        target_transform="sqrt",
    )
    linear_blend = ClippedBlender(
        estimators=[
            ("r60_sq", clone(r60_sq)),
            ("en_sq", clone(en_sq)),
            ("r60_lg", clone(r60_lg)),
            ("hub_sq", clone(hub_sq)),
        ],
        weights=[0.25, 0.35, 0.20, 0.20],
    )
    # v5.0 Nonlinear Structural Ensemble (50% Linear Suite + 15% RF + 12% RBF KRR + 13% Laplacian KRR + 10% RBF SVR)
    struct_ens = ClippedBlender(
        estimators=[
            ("linear_suite", clone(linear_blend)),
            ("rf_sq", clone(rf_sq)),
            ("krr_rbf_sq", clone(krr_rbf)),
            ("krr_lap_sq", clone(krr_lap)),
            ("svr_rbf_sq", clone(svr_sq)),
        ],
        weights=[0.50, 0.15, 0.12, 0.13, 0.10],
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


def _build_district_ensemble(random_state: int = 42) -> ClippedBlender:
    """v5.0 Nonlinear District Ecological Ensemble (35% SVR_Log + 30% SVR_Sqrt + 15% ET + 10% RBF KRR + 10% EN)."""
    return ClippedBlender(
        estimators=[
            (
                "svr_lg",
                WeightedTargetModel(SVR(C=2.8, epsilon=0.05, gamma=0.008, kernel="rbf"), target_transform="log1p"),
            ),
            (
                "svr_sq",
                WeightedTargetModel(SVR(C=3.5, epsilon=0.10, gamma=0.008, kernel="rbf"), target_transform="sqrt"),
            ),
            (
                "et_sq",
                WeightedTargetModel(
                    ExtraTreesRegressor(n_estimators=140, max_depth=5, min_samples_leaf=4, random_state=random_state),
                    target_transform="sqrt",
                ),
            ),
            (
                "krr_sq",
                WeightedTargetModel(KernelRidge(alpha=2.0, kernel="rbf", gamma=0.008), target_transform="sqrt"),
            ),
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


def _build_h2_candidates(random_state: int = 42) -> dict[str, Any]:
    """Candidate 2-year-ahead dynamic refiners (validates 2026 forecasts & 12 smaller states in 2024)."""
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


def _make_lean_boot_copy(est: Any, boot_trees: int = 35) -> Any:
    """Build a compact bootstrap replicate (Linear + lean Forest) to estimate epistemic variance cleanly & compactly."""
    m = clone(est)
    if isinstance(m, ClippedBlender):
        kept = []
        kept_w = []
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


def _fit_boot_structural(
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
            _fit_with_weight(m, X.iloc[idx], y[idx], sample_weight=sw)
            models.append(m)
    return models


def _assign_reliability(small_sample_ratio: float, missing_count: int) -> str:
    if small_sample_ratio < 0.15 and missing_count <= 2:
        return "High"
    if small_sample_ratio < 0.35 and missing_count <= 5:
        return "Medium"
    return "Low"


class UnifiedIMRModel(RegressorMixin, BaseEstimator):
    """ONE single unified Indian IMR predictor spanning 80 years (1971-2050).

    Covers all 36 Indian States/UTs + All-India, all 714 districts, Total/Rural/Urban strata,
    54-year historical tracking (1971-2024), NFHS-4/5/6 transition (2015-2024), near-term
    high-precision ML forecasts (2025-2026), long-horizon UN IGME B3 demographic projections
    (2027-2050), live policy simulation, and arbitrary external health CSVs, all on ONE canonical scale.
    """

    _estimator_type = "regressor"

    def __init__(
        self,
        structural_state_core: Any = None,
        structural_district_core: Any = None,
        dynamic_h1_refiner: Any = None,
        dynamic_h2_refiner: Any = None,
        dynamic_h1_oot_2024: Any = None,
        dynamic_h1_oot_2022: Any = None,
        dynamic_h2_oot_2024: Any = None,
        h2_recursive_weight: float = 0.60,
        demographic_forecaster: UNIGMEDemographicForecaster | None = None,
        policy_engine: MonotonePolicyEngine | None = None,
        structural_bootstrap: list[Any] | None = None,
        state_feature_names: list[str] | None = None,
        district_feature_names: list[str] | None = None,
        dynamic_feature_names: list[str] | None = None,
        X_ref_state: pd.DataFrame | None = None,
        X_ref_district: pd.DataFrame | None = None,
        state_profiles: dict[tuple[str, str, str], dict[str, float]] | None = None,
        srs_history: dict[str, dict[int, float]] | None = None,
        major_22_states: set[str] | None = None,
        district_n6_df: pd.DataFrame | None = None,
        district_n5_df: pd.DataFrame | None = None,
        district_n6_ratios: dict[tuple[str, str], float] | None = None,
        district_n5_ratios: dict[tuple[str, str], float] | None = None,
        district_top_drivers: dict[tuple[str, str], str] | None = None,
        district_secondary_drivers: dict[tuple[str, str], str] | None = None,
        conformal_q90: dict[str, float] | None = None,
        model_metadata: dict[str, Any] | None = None,
    ):
        self.structural_state_core = structural_state_core
        self.structural_district_core = structural_district_core
        self.dynamic_h1_refiner = dynamic_h1_refiner
        self.dynamic_h2_refiner = dynamic_h2_refiner
        self.dynamic_h1_oot_2024 = dynamic_h1_oot_2024
        self.dynamic_h1_oot_2022 = dynamic_h1_oot_2022
        self.dynamic_h2_oot_2024 = dynamic_h2_oot_2024
        self.h2_recursive_weight = float(h2_recursive_weight)
        self.demographic_forecaster = demographic_forecaster
        self.policy_engine = policy_engine
        self.structural_bootstrap = structural_bootstrap or []
        self.state_feature_names = state_feature_names or list(STATE_MODEL_FEATURES)
        self.district_feature_names = district_feature_names or list(DISTRICT_MODEL_FEATURES)
        self.dynamic_feature_names = dynamic_feature_names or list(FUSION_CORE_FEATURES)
        self.X_ref_state = X_ref_state
        self.X_ref_district = X_ref_district
        self.state_profiles = state_profiles or {}
        self.srs_history = srs_history or {}
        self.major_22_states = major_22_states or set()
        self.district_n6_df = district_n6_df
        self.district_n5_df = district_n5_df
        self.district_n6_ratios = district_n6_ratios or {}
        self.district_n5_ratios = district_n5_ratios or {}
        self.district_top_drivers = district_top_drivers or {}
        self.district_secondary_drivers = district_secondary_drivers or {}
        self.conformal_q90 = conformal_q90 or {}
        self.model_metadata = model_metadata or {}

        self._state_lookup_ci: dict[str, str] = {}
        for s in ALL_INDIA_STATES_36 + ["India"]:
            self._state_lookup_ci[s.lower()] = s
        self._stratum_cache: dict[tuple[str, int, str], dict[str, Any]] = {}

    # --- Internal Helpers ---

    def _validate_year(self, year: int) -> int:
        yr = int(year)
        if yr < MIN_SUPPORTED_YEAR or yr > MAX_SUPPORTED_YEAR:
            raise ValueError(
                f"Year {yr} is outside the supported unified model range "
                f"[{MIN_SUPPORTED_YEAR}, {MAX_SUPPORTED_YEAR}] (54-yr history + forecast through 2050)."
            )
        return yr

    def _resolve_state(self, state: str) -> str:
        raw = canonicalize_state_name(str(state).strip())
        if raw in self._state_lookup_ci.values():
            return raw
        low = raw.lower()
        if low in self._state_lookup_ci:
            return self._state_lookup_ci[low]
        matches = [v for k, v in self._state_lookup_ci.items() if low in k]
        if len(matches) == 1:
            return matches[0]
        raise ValueError(f"Unknown Indian state/UT '{state}'. Supported: India + 36 States/UTs.")

    def _resolve_area(self, area: str) -> str:
        norm = str(area).strip().title()
        if norm not in {"Total", "Rural", "Urban"}:
            raise ValueError(f"Invalid area '{area}'. Must be one of: Total, Rural, Urban.")
        return norm

    def _nfhs_round_for_year(self, state: str, year: int, area: str = "Total") -> str:
        if year >= 2023:
            order = ("NFHS-6", "NFHS-5", "NFHS-4")
        elif year >= 2019:
            order = ("NFHS-5", "NFHS-6", "NFHS-4")
        elif year >= 2012:
            order = ("NFHS-4", "NFHS-5", "NFHS-6")
        else:
            order = ("NFHS-3", "NFHS-4", "NFHS-5", "NFHS-6")
        for rd in order:
            if (state, rd, area) in self.state_profiles:
                return rd
        for rd in order:
            if (state, rd, "Total") in self.state_profiles:
                return rd
        return "NFHS-5"

    def _get_state_profile_df(self, state: str, year: int, area: str = "Total") -> tuple[pd.DataFrame, str]:
        rd = self._nfhs_round_for_year(state, year, area)
        prof = self.state_profiles.get((state, rd, area))
        if prof is None:
            prof = self.state_profiles.get((state, rd, "Total"))
        if prof is None:
            # Final fallback to NFHS-5/6 Total (e.g., Ladakh or Telangana pre-2014)
            for fallback_rd in ("NFHS-6", "NFHS-5", "NFHS-4"):
                if (state, fallback_rd, "Total") in self.state_profiles:
                    prof = self.state_profiles[(state, fallback_rd, "Total")]
                    rd = fallback_rd
                    break
        row = dict(prof or {})
        row["area"] = area
        df_one = pd.DataFrame([row])
        df_one = add_engineered_features(df_one, include_tfr=True)
        for c in self.state_feature_names:
            if c not in df_one.columns:
                df_one[c] = np.nan
        return df_one, rd

    def _predict_struct_with_pi(self, X_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        X_use = X_df[self.state_feature_names]
        pts = np.clip(self.structural_state_core.predict(X_use), 0.5, None)
        q_conf = float(self.conformal_q90.get("struct_state", 3.5))
        if self.structural_bootstrap:
            bp = np.column_stack([np.clip(bm.predict(X_use), 0.5, None) for bm in self.structural_bootstrap])
            ql = np.quantile(bp, 0.05, axis=1)
            qh = np.quantile(bp, 0.95, axis=1)
            hl = np.sqrt(np.maximum(pts - ql, 0.0) ** 2 + q_conf**2)
            hh = np.sqrt(np.maximum(qh - pts, 0.0) ** 2 + q_conf**2)
        else:
            hl = np.full_like(pts, q_conf)
            hh = np.full_like(pts, q_conf)
        return pts, np.clip(pts - hl, 0.0, None), pts + hh

    def _predict_state_total_core(self, state: str, year: int) -> dict[str, Any]:
        """Predict canonical Total IMR for a single State/UT (excluding India) across 1971-2050."""
        prof_df, rd = self._get_state_profile_df(state, year, area="Total")
        hist_map = self.srs_history.get(state, {})
        official_srs = hist_map.get(year, np.nan)
        is_major = state in self.major_22_states
        fc = self.demographic_forecaster

        # ------------------------------------------------------------------
        # REGIME A: LONG-HORIZON FORECAST (2027 - 2050)
        # Seamlessly stitched to the unified 2026 anchor via UN IGME B3 + NFHS-6 velocity
        # ------------------------------------------------------------------
        if year >= 2027:
            anchor_2026 = self._predict_state_stratum(state, 2026, "Total")
            y_2026 = float(anchor_2026["pred_imr"])
            steps_from_2026 = year - 2026
            h_from_2024 = year - 2024
            delta_0 = fc.state_deltas.get(state, 0.0) if fc is not None else 0.0
            nudge = fc.nfhs_nudges.get(state, 0.0) if fc is not None else 0.0
            pred = fc.project_forward(y_2026, steps=steps_from_2026, delta_0=delta_0, nfhs_nudge=nudge)
            low, high = fc.interval_for(pred, horizon=h_from_2024, is_major=is_major)
            return {
                "state": state,
                "area": "Total",
                "year": year,
                "pred_imr": round(pred, 2),
                "lower_90": round(low, 2),
                "upper_90": round(high, 2),
                "risk_tier": assign_risk_tier(pred),
                "mode_used": f"Unified Long-Horizon (UN IGME B3 + NFHS-6, h={h_from_2024}yr)",
                "nfhs_round_used": rd,
                "official_srs_imr": np.nan,
                "is_major_state": is_major,
            }

        # ------------------------------------------------------------------
        # REGIME B: MODERN NFHS-4/5/6 ERA & NEAR-TERM FORECAST (2015 - 2026)
        # ------------------------------------------------------------------
        prior_yrs = sorted(hy for hy in hist_map if hy < year and hy <= 2024 and pd.notna(hist_map[hy]))
        prior_vals = [float(hist_map[hy]) for hy in prior_yrs]

        if year >= NFHS4_START_YEAR and len(prior_yrs) >= 1:
            gap = year - prior_yrs[-1]
            # Manipur is low-IMR (SRS 2.0 in 2024) without NFHS-6 -> use causal SRS / B3 smoothly
            if state == "Manipur":
                y_anchor = _smooth_anchor_at_t0(
                    hist_map, min(year - 1, 2024), floor=fc.floor, pop_m=float(STATE_POP_MILLIONS.get(state, 3.2))
                )
                d0 = fc.estimate_state_delta(hist_map, min(year - 1, 2024), float(STATE_POP_MILLIONS.get(state, 3.2)))
                pred = fc.project_forward(y_anchor, steps=max(gap, 1), delta_0=d0)
                low, high = fc.interval_for(pred, horizon=max(gap, 1), is_major=False)
                return {
                    "state": state,
                    "area": "Total",
                    "year": year,
                    "pred_imr": round(pred, 2),
                    "lower_90": round(low, 2),
                    "upper_90": round(high, 2),
                    "risk_tier": assign_risk_tier(pred),
                    "mode_used": "Unified Dynamic SRS-B3 (Manipur)",
                    "nfhs_round_used": rd,
                    "official_srs_imr": round(float(official_srs), 2) if pd.notna(official_srs) else np.nan,
                    "is_major_state": is_major,
                }

            if gap == 1:
                lag_feats = _compute_causal_lag_features(prior_yrs, prior_vals, year)
                dyn_row = {**lag_feats}
                for c in FUSION_NFHS_FEATURES:
                    dyn_row[c] = float(prof_df[c].iloc[0]) if c in prof_df.columns and pd.notna(prof_df[c].iloc[0]) else np.nan
                X_dyn = pd.DataFrame([dyn_row])[self.dynamic_feature_names]

                mdl = self.dynamic_h1_oot_2024 if (year == 2024 and self.dynamic_h1_oot_2024 is not None) else self.dynamic_h1_refiner
                pred = float(np.clip(mdl.predict(X_dyn)[0], 0.5, None))
                q_sq_key = "h1_major_sqrt" if is_major else "h1_all_sqrt"
                if q_sq_key in self.conformal_q90:
                    low, high = _sqrt_conformal_interval(pred, float(self.conformal_q90[q_sq_key]))
                else:
                    q90 = float(self.conformal_q90.get("h1_major" if is_major else "h1_all", 2.0))
                    low, high = max(pred - q90, 0.5), pred + q90
                return {
                    "state": state,
                    "area": "Total",
                    "year": year,
                    "pred_imr": round(pred, 2),
                    "lower_90": round(low, 2),
                    "upper_90": round(high, 2),
                    "risk_tier": assign_risk_tier(pred),
                    "mode_used": "Unified Dynamic (h=1, NFHS+SRS)",
                    "nfhs_round_used": rd,
                    "official_srs_imr": round(float(official_srs), 2) if pd.notna(official_srs) else np.nan,
                    "is_major_state": is_major,
                }
            if gap == 2:
                lag_feats = _compute_causal_lag_features(prior_yrs, prior_vals, year)
                dyn_row = {**lag_feats}
                for c in FUSION_NFHS_FEATURES:
                    dyn_row[c] = float(prof_df[c].iloc[0]) if c in prof_df.columns and pd.notna(prof_df[c].iloc[0]) else np.nan
                X_dyn = pd.DataFrame([dyn_row])[self.dynamic_feature_names]

                mdl_dir = self.dynamic_h2_oot_2024 if (year == 2024 and self.dynamic_h2_oot_2024 is not None) else self.dynamic_h2_refiner
                pred_dir = float(np.clip(mdl_dir.predict(X_dyn)[0], 0.5, None))

                # v4.0 Hybrid Recursive h=1 -> h=1 Rollout blended with Direct h=2 (improves All-34 & removes 2025->2026 kinks)
                w_rec = float(getattr(self, "h2_recursive_weight", 0.0))
                mdl_h1 = self.dynamic_h1_oot_2022 if (year == 2024 and getattr(self, "dynamic_h1_oot_2022", None) is not None) else self.dynamic_h1_refiner
                if w_rec > 0.0 and mdl_h1 is not None:
                    mid_yr = year - 1
                    prof_mid, _ = self._get_state_profile_df(state, mid_yr, area="Total")
                    lag_m1 = _compute_causal_lag_features(prior_yrs, prior_vals, mid_yr)
                    row_m1 = {**lag_m1}
                    for c in FUSION_NFHS_FEATURES:
                        row_m1[c] = float(prof_mid[c].iloc[0]) if c in prof_mid.columns and pd.notna(prof_mid[c].iloc[0]) else np.nan
                    y_mid = float(np.clip(mdl_h1.predict(pd.DataFrame([row_m1])[self.dynamic_feature_names])[0], 0.5, None))
                    lag_m2 = _compute_causal_lag_features(prior_yrs + [mid_yr], prior_vals + [y_mid], year)
                    row_m2 = {**lag_m2}
                    for c in FUSION_NFHS_FEATURES:
                        row_m2[c] = float(prof_df[c].iloc[0]) if c in prof_df.columns and pd.notna(prof_df[c].iloc[0]) else np.nan
                    pred_rec = float(np.clip(mdl_h1.predict(pd.DataFrame([row_m2])[self.dynamic_feature_names])[0], 0.5, None))
                    pred = float(np.clip(w_rec * pred_rec + (1.0 - w_rec) * pred_dir, 0.5, None))
                    mode_lbl = "Unified Dynamic Hybrid (h=2 Recursive+Direct, NFHS+SRS)"
                else:
                    pred = pred_dir
                    mode_lbl = "Unified Dynamic (h=2, NFHS+SRS)"

                q_sq_key = "h2_major_sqrt" if is_major else "h2_all_sqrt"
                if q_sq_key in self.conformal_q90:
                    low, high = _sqrt_conformal_interval(pred, float(self.conformal_q90[q_sq_key]))
                else:
                    q90 = float(self.conformal_q90.get("h2_major" if is_major else "h2_all", 3.5))
                    low, high = max(pred - q90, 0.5), pred + q90
                return {
                    "state": state,
                    "area": "Total",
                    "year": year,
                    "pred_imr": round(pred, 2),
                    "lower_90": round(low, 2),
                    "upper_90": round(high, 2),
                    "risk_tier": assign_risk_tier(pred),
                    "mode_used": mode_lbl,
                    "nfhs_round_used": rd,
                    "official_srs_imr": round(float(official_srs), 2) if pd.notna(official_srs) else np.nan,
                    "is_major_state": is_major,
                }

        # Ladakh (no SRS panel) for 2015-2026 -> Structural Core + gentle B3 convergence after 2024
        if year >= NFHS4_START_YEAR and len(prior_yrs) == 0:
            pts, lows, highs = self._predict_struct_with_pi(prof_df)
            pred = float(pts[0])
            if year > 2024 and fc is not None:
                pred = fc.project_forward(pred, steps=year - 2024, delta_0=0.0)
                low, high = fc.interval_for(pred, horizon=year - 2024, is_major=False)
            else:
                low, high = float(lows[0]), float(highs[0])
            return {
                "state": state,
                "area": "Total",
                "year": year,
                "pred_imr": round(pred, 2),
                "lower_90": round(max(low, 0.5), 2),
                "upper_90": round(high, 2),
                "risk_tier": assign_risk_tier(pred),
                "mode_used": "Unified Structural Core (0-Lag NFHS)",
                "nfhs_round_used": rd,
                "official_srs_imr": np.nan,
                "is_major_state": is_major,
            }

        # ------------------------------------------------------------------
        # REGIME C: DEEP HISTORICAL ERA (1971 - 2014)
        # Strictly causal UN IGME B3 forward step from prior SRS history (or backcast if pre-reporting)
        # ------------------------------------------------------------------
        if len(prior_yrs) >= 1 and fc is not None:
            last_yr = prior_yrs[-1]
            pop_m = float(STATE_POP_MILLIONS.get(state, 1.0))
            y_anchor = _smooth_anchor_at_t0(hist_map, last_yr, floor=fc.floor, pop_m=pop_m)
            d0 = fc.estimate_state_delta(hist_map, last_yr, pop_m)
            gap = year - last_yr
            pred = fc.project_forward(y_anchor, steps=gap, delta_0=d0)
            low, high = fc.interval_for(pred, horizon=gap, is_major=is_major)
            return {
                "state": state,
                "area": "Total",
                "year": year,
                "pred_imr": round(pred, 2),
                "lower_90": round(low, 2),
                "upper_90": round(high, 2),
                "risk_tier": assign_risk_tier(pred),
                "mode_used": "Unified Historical Causal (SRS + UN IGME B3)",
                "nfhs_round_used": rd,
                "official_srs_imr": round(float(official_srs), 2) if pd.notna(official_srs) else np.nan,
                "is_major_state": is_major,
            }

        # Initial observation year (e.g., 1971) or pre-reporting historical backcast
        if pd.notna(official_srs):
            pred = float(official_srs)
            low, high = fc.interval_for(pred, horizon=1, is_major=is_major)
            return {
                "state": state,
                "area": "Total",
                "year": year,
                "pred_imr": round(pred, 2),
                "lower_90": round(low, 2),
                "upper_90": round(high, 2),
                "risk_tier": assign_risk_tier(pred),
                "mode_used": "Unified Historical SRS Anchor",
                "nfhs_round_used": rd,
                "official_srs_imr": round(pred, 2),
                "is_major_state": is_major,
            }

        # State had not yet been separately tracked by SRS in `year` -> smooth UN IGME B3 backcast
        future_yrs = sorted(hy for hy in hist_map if hy > year and pd.notna(hist_map[hy]))
        if future_yrs:
            first_yr = future_yrs[0]
            anchor_val = float(hist_map[first_yr])
            steps_back = first_yr - year
        else:
            # Ladakh fallback: anchor to 2015 structural estimate
            pts, _, _ = self._predict_struct_with_pi(prof_df)
            anchor_val = float(pts[0])
            steps_back = max(2015 - year, 1)
        pred = fc.project_backward(anchor_val, steps=steps_back)
        low, high = fc.interval_for(pred, horizon=min(steps_back, 25), is_major=False)
        return {
            "state": state,
            "area": "Total",
            "year": year,
            "pred_imr": round(pred, 2),
            "lower_90": round(low, 2),
            "upper_90": round(high, 2),
            "risk_tier": assign_risk_tier(pred),
            "mode_used": "Unified Historical Backcast (UN IGME B3)",
            "nfhs_round_used": rd,
            "official_srs_imr": np.nan,
            "is_major_state": is_major,
        }

    def _predict_state_stratum(self, state: str, year: int, area: str) -> dict[str, Any]:
        """Predict canonical IMR for any (state, year, area) across 1971-2050 with memoized fast lookup."""
        cache = getattr(self, "_stratum_cache", None)
        if cache is None:
            self._stratum_cache = {}
            cache = self._stratum_cache
        key = (state, int(year), area)
        if key in cache:
            return dict(cache[key])
        res = self._compute_state_stratum(state, year, area)
        cache[key] = dict(res)
        return res

    def _compute_state_stratum(self, state: str, year: int, area: str) -> dict[str, Any]:
        """Uncached canonical IMR computation for (state, year, area)."""
        if state == "India":
            # Deep historical 1971-2014: use All-India's own official 54-year RGI SRS causal series
            if year < NFHS4_START_YEAR and area == "Total":
                ind_hist = self.srs_history.get("India", {})
                official_srs = ind_hist.get(year, np.nan)
                fc = self.demographic_forecaster
                prior_yrs = sorted(hy for hy in ind_hist if hy < year and pd.notna(ind_hist[hy]))
                if prior_yrs and fc is not None:
                    last_yr = prior_yrs[-1]
                    y0 = _smooth_anchor_at_t0(ind_hist, last_yr, floor=fc.floor)
                    d0 = fc.estimate_state_delta(ind_hist, last_yr, pop_m=1400.0)
                    pred = fc.project_forward(y0, steps=year - last_yr, delta_0=d0)
                    low, high = fc.interval_for(pred, horizon=max(year - last_yr, 1), is_major=True)
                    mode = "Unified Historical National Causal (RGI SRS + UN IGME B3)"
                else:
                    pred = float(official_srs)
                    low, high = fc.interval_for(pred, horizon=1, is_major=True)
                    mode = "Unified Historical National SRS Anchor (1971)"
                return {
                    "state": "India",
                    "area": "Total",
                    "year": year,
                    "pred_imr": round(pred, 2),
                    "lower_90": round(low, 2),
                    "upper_90": round(high, 2),
                    "risk_tier": assign_risk_tier(pred),
                    "mode_used": mode,
                    "nfhs_round_used": "NFHS-3" if year >= 2005 else "Pre-NFHS-3",
                    "official_srs_imr": round(float(official_srs), 2) if pd.notna(official_srs) else np.nan,
                    "is_major_state": True,
                }

            # Modern & Forecast Era (2015-2050) + Rural/Urban: bottom-up live-birth-weighted aggregation across all 36 States/UTs
            preds, lows, highs, weights = [], [], [], []
            for st in ALL_INDIA_STATES_36:
                res = self._predict_state_stratum(st, year, area)
                prof_df, _ = self._get_state_profile_df(st, min(year, 2024), area="Total")
                tfr_col = "Total fertility rate (children per woman)"
                tfr = float(prof_df[tfr_col].iloc[0]) if tfr_col in prof_df.columns and pd.notna(prof_df[tfr_col].iloc[0]) else 2.0
                w = float(STATE_POP_MILLIONS.get(st, 1.0)) * max(tfr, 1.0)
                preds.append(res["pred_imr"])
                lows.append(res["lower_90"])
                highs.append(res["upper_90"])
                weights.append(w)
            w_arr = np.asarray(weights, dtype=float)
            p_ind = float(np.average(preds, weights=w_arr))
            l_ind = float(np.average(lows, weights=w_arr))
            h_ind = float(np.average(highs, weights=w_arr))
            ind_srs = self.srs_history.get("India", {}).get(year, np.nan) if area == "Total" else np.nan
            rd = "NFHS-6" if year >= 2023 else ("NFHS-5" if year >= 2019 else "NFHS-4")
            return {
                "state": "India",
                "area": area,
                "year": year,
                "pred_imr": round(p_ind, 2),
                "lower_90": round(max(l_ind, 0.5), 2),
                "upper_90": round(h_ind, 2),
                "risk_tier": assign_risk_tier(p_ind),
                "mode_used": "Unified Bottom-Up National Aggregation (36 States)",
                "nfhs_round_used": rd,
                "official_srs_imr": round(float(ind_srs), 2) if pd.notna(ind_srs) else np.nan,
                "is_major_state": True,
            }

        tot_res = self._predict_state_total_core(state, year)
        if area == "Total":
            return tot_res

        # Multiplicative Rural/Urban reconciliation via unified structural core
        prof_tot, rd = self._get_state_profile_df(state, min(year, 2024), area="Total")
        prof_area, _ = self._get_state_profile_df(state, min(year, 2024), area=area)
        s_tot = float(np.clip(self.structural_state_core.predict(prof_tot[self.state_feature_names])[0], 1.0, None))
        s_area = float(np.clip(self.structural_state_core.predict(prof_area[self.state_feature_names])[0], 0.5, None))
        raw_ratio = float(np.clip(s_area / s_tot, 0.50, 1.65))
        # Rural-urban gap converges modestly toward 1.0 over 2025-2050 as rural infrastructure catches up
        if year > 2024:
            conv = np.exp(-0.02 * (year - 2024))
            ratio = 1.0 + (raw_ratio - 1.0) * conv
        else:
            ratio = raw_ratio

        pred_a = max(tot_res["pred_imr"] * ratio, 0.5)
        half_low = max(tot_res["pred_imr"] - tot_res["lower_90"], 0.6) * max(ratio, 0.75)
        half_high = max(tot_res["upper_90"] - tot_res["pred_imr"], 0.6) * max(ratio, 0.75)
        return {
            "state": state,
            "area": area,
            "year": year,
            "pred_imr": round(pred_a, 2),
            "lower_90": round(max(pred_a - half_low, 0.5), 2),
            "upper_90": round(pred_a + half_high, 2),
            "risk_tier": assign_risk_tier(pred_a),
            "mode_used": f"{tot_res['mode_used']} + {area} Reconciliation",
            "nfhs_round_used": rd,
            "official_srs_imr": np.nan,
            "is_major_state": tot_res["is_major_state"],
        }

    # --- Public Unified Query API ---

    def predict_region(
        self,
        state: str | None = None,
        year: int = 2024,
        area: str = "Total",
        district: str | None = None,
    ) -> dict[str, Any]:
        """Predict canonical IMR for any Indian State/UT, Area, or District for any year in [1971, 2050]."""
        yr = self._validate_year(year)
        ar = self._resolve_area(area)

        if district is not None:
            if self.district_n6_df is None:
                raise RuntimeError("District profiles are not attached to this UnifiedIMRModel.")
            d_clean = str(district).strip().lower()
            df_d = self.district_n6_df
            matches = df_d[df_d["district"].str.lower() == d_clean]
            if matches.empty:
                matches = df_d[df_d["district"].str.lower().str.contains(d_clean, na=False)]
            if state is not None:
                st_res = self._resolve_state(state)
                matches = matches[matches["state"] == st_res]
            if matches.empty:
                raise ValueError(f"District '{district}' not found" + (f" in state '{state}'." if state else "."))
            if len(matches) > 1:
                opts = ", ".join(f"{r['district']} ({r['state']})" for _, r in matches.head(5).iterrows())
                raise ValueError(f"Ambiguous district '{district}'. Specify --state. Matches: {opts}")

            row = matches.iloc[0]
            st_name = str(row["state"])
            dist_name = str(row["district"])
            parent = self._predict_state_stratum(st_name, yr, "Total")
            use_n5 = (yr <= 2022) and ((st_name, dist_name) in self.district_n5_ratios)
            ratio_map = self.district_n5_ratios if use_n5 else self.district_n6_ratios
            raw_ratio = float(ratio_map.get((st_name, dist_name), 1.0))
            # Mild sub-state convergence toward parent state mean over long horizons (2025-2050)
            ratio = 1.0 + (raw_ratio - 1.0) * np.exp(-0.015 * max(yr - 2024, 0))

            pred_d = max(parent["pred_imr"] * ratio, 0.5)
            q_parent = max(parent["upper_90"] - parent["pred_imr"], 0.8)
            q_dist_extra = float(self.conformal_q90.get("dist_ecological", 2.5)) * min(pred_d / 20.0, 1.2)
            half_w = float(np.sqrt(q_parent**2 + (0.65 * q_dist_extra) ** 2))
            rel = _assign_reliability(float(row["small_sample_flag_ratio"]), int(row["missing_feature_count"]))
            return {
                "state": st_name,
                "district": dist_name,
                "area": "Total",
                "year": yr,
                "pred_imr": round(pred_d, 2),
                "lower_90": round(max(pred_d - half_w, 0.5), 2),
                "upper_90": round(pred_d + half_w, 2),
                "parent_state_imr": parent["pred_imr"],
                "ecological_ratio": round(ratio, 3),
                "risk_tier": assign_risk_tier(pred_d),
                "data_reliability": rel,
                "top_risk_driver": self.district_top_drivers.get((st_name, dist_name), "N/A"),
                "mode_used": "Unified District Reconciled (Parent State × Ecological Ratio)",
                "nfhs_round_used": "NFHS-5" if use_n5 else "NFHS-6",
                "official_srs_imr": np.nan,
            }

        if state is None:
            raise ValueError("Specify at least 'state' (or 'district') for predict_region().")
        st_name = self._resolve_state(state)
        return self._predict_state_stratum(st_name, yr, ar)

    def predict_state_trajectory(
        self,
        state: str,
        years: list[int] | range = range(NFHS4_START_YEAR, MAX_SUPPORTED_YEAR + 1),
        area: str = "Total",
    ) -> pd.DataFrame:
        """Predict canonical IMR trajectory for one State/UT (or India) across any years in [1971, 2050]."""
        st_name = self._resolve_state(state)
        ar = self._resolve_area(area)
        rows = [self._predict_state_stratum(st_name, self._validate_year(y), ar) for y in years]
        return pd.DataFrame(rows)

    def predict_all_states(
        self,
        years: list[int] | range = range(NFHS4_START_YEAR, MAX_SUPPORTED_YEAR + 1),
        areas: tuple[str, ...] = ("Total",),
        include_india: bool = True,
    ) -> pd.DataFrame:
        """Predict unified canonical IMR across all 36 States/UTs (+ India) for any years in [1971, 2050]."""
        states = (["India"] if include_india else []) + list(ALL_INDIA_STATES_36)
        rows: list[dict[str, Any]] = []
        for yr in years:
            y_int = self._validate_year(yr)
            for ar in areas:
                a_norm = self._resolve_area(ar)
                for st in states:
                    rows.append(self._predict_state_stratum(st, y_int, a_norm))
        return pd.DataFrame(rows)

    def predict_all_districts(self, year: int = 2024) -> pd.DataFrame:
        """Predict unified, parent-state-reconciled IMR for all 714 Indian districts at any year in [1971, 2050]."""
        yr = self._validate_year(year)
        if self.district_n6_df is None:
            raise RuntimeError("District profiles are not attached to this UnifiedIMRModel.")

        parent_map = {st: self._predict_state_stratum(st, yr, "Total") for st in ALL_INDIA_STATES_36}
        parent_2020_map = {st: self._predict_state_stratum(st, 2020, "Total") for st in ALL_INDIA_STATES_36}
        q_dist_base = float(self.conformal_q90.get("dist_ecological", 2.5))
        conv = float(np.exp(-0.015 * max(yr - 2024, 0)))

        d6 = self.district_n6_df
        d5 = self.district_n5_df
        n5_valid_map: dict[tuple[str, str], bool] = {}
        if d5 is not None:
            for _, r5 in d5.iterrows():
                ok = (not bool(r5["boundary_change_single_round"])) and (int(r5["missing_feature_count"]) <= 6)
                n5_valid_map[(str(r5["state"]), str(r5["district"]))] = ok

        key_dist_cols = [
            "ANC: 4+ visits (%)",
            "Institutional births (%)",
            "Children under 5 stunted (%)",
            "Children under 5 underweight (%)",
            "Women (15-49) with 10+ years schooling (%)",
            "Women 20-24 married before age 18 (%)",
            "Child received measles/MCV 1st dose (%)",
        ]

        rows: list[dict[str, Any]] = []
        for _, r in d6.iterrows():
            st = str(r["state"])
            dist = str(r["district"])
            par = parent_map[st]
            use_n5 = (yr <= 2022) and n5_valid_map.get((st, dist), False) and ((st, dist) in self.district_n5_ratios)
            raw_ratio = float(self.district_n5_ratios[(st, dist)] if use_n5 else self.district_n6_ratios.get((st, dist), 1.0))
            ratio = 1.0 + (raw_ratio - 1.0) * conv

            pred_d = max(par["pred_imr"] * ratio, 0.5)
            q_par = max(par["upper_90"] - par["pred_imr"], 0.8)
            q_dist_extra = q_dist_base * min(pred_d / 20.0, 1.2)
            half_w = float(np.sqrt(q_par**2 + (0.65 * q_dist_extra) ** 2))

            if n5_valid_map.get((st, dist), False) and (st, dist) in self.district_n5_ratios:
                est_2020 = round(max(parent_2020_map[st]["pred_imr"] * float(self.district_n5_ratios[(st, dist)]), 0.5), 2)
                est_chg = round(pred_d - est_2020, 2)
            else:
                est_2020 = np.nan
                est_chg = np.nan

            item: dict[str, Any] = {
                "state": st,
                "district": dist,
                "year": yr,
                "parent_state_imr": par["pred_imr"],
                "unified_est_imr": round(pred_d, 2),
                "imr_lower90": round(max(pred_d - half_w, 0.5), 2),
                "imr_upper90": round(pred_d + half_w, 2),
                "ecological_ratio": round(ratio, 3),
                "est_imr_2020": est_2020,
                "est_imr_change_vs_2020": est_chg,
                "risk_tier": assign_risk_tier(pred_d),
                "data_reliability": _assign_reliability(float(r["small_sample_flag_ratio"]), int(r["missing_feature_count"])),
                "small_sample_flag_ratio": round(float(r["small_sample_flag_ratio"]), 3),
                "boundary_change_single_round": bool(r["boundary_change_single_round"]),
                "missing_feature_count": int(r["missing_feature_count"]),
                "top_risk_driver": self.district_top_drivers.get((st, dist), "N/A"),
                "secondary_risk_driver": getattr(self, "district_secondary_drivers", {}).get((st, dist), "N/A"),
            }
            for c in key_dist_cols:
                if c in d6.columns:
                    item[c] = round(float(r[c]), 1) if pd.notna(r[c]) else np.nan
            rows.append(item)

        return pd.DataFrame(rows).sort_values("unified_est_imr", ascending=False).reset_index(drop=True)

    def _estimate_annual_births_thousands(self, state: str, year: int = 2024) -> float:
        """Estimate annual live births (in thousands) for a State/UT or India using population & TFR."""
        if state == "India":
            return float(sum(self._estimate_annual_births_thousands(st, year) for st in ALL_INDIA_STATES_36))
        pop_m = float(STATE_POP_MILLIONS.get(state, 1.0))
        prof_df, _ = self._get_state_profile_df(state, min(year, 2024), area="Total")
        tfr_col = "Total fertility rate (children per woman)"
        tfr = float(prof_df[tfr_col].iloc[0]) if tfr_col in prof_df.columns and pd.notna(prof_df[tfr_col].iloc[0]) else 2.0
        # Calibrated crude birth rate proxy (~8.0 * TFR births per 1,000 pop -> matches India's ~23M births/yr)
        # Mild fertility decline over 2025-2050
        tfr_adj = max(1.4, tfr * float(np.exp(-0.008 * max(year - 2024, 0))))
        cbr_per_1k = float(np.clip(8.0 * tfr_adj, 9.0, 28.0))
        return float(pop_m * cbr_per_1k)

    def predict_scenarios(
        self,
        state: str,
        years: list[int] | range = range(2024, MAX_SUPPORTED_YEAR + 1),
        area: str = "Total",
    ) -> pd.DataFrame:
        """Project 3 unified trajectories (Baseline, Accelerated SDG 3.2, Conservative) across years in [1971, 2050].

        Guarantees strict ordering `accelerated_sdg_imr <= baseline_imr <= conservative_imr` for all years >= 2025.
        """
        st_name = self._resolve_state(state)
        ar = self._resolve_area(area)
        yr_list = [self._validate_year(y) for y in years]
        fc = self.demographic_forecaster

        if st_name == "India":
            # Bottom-up birth-weighted aggregation across all 36 States/UTs for perfect consistency
            state_frames = [self.predict_scenarios(st, yr_list, area=ar) for st in ALL_INDIA_STATES_36]
            weights = np.asarray(
                [self._estimate_annual_births_thousands(st, 2024) for st in ALL_INDIA_STATES_36],
                dtype=float,
            )
            rows: list[dict[str, Any]] = []
            for idx, yr in enumerate(yr_list):
                base_r = self._predict_state_stratum("India", yr, ar)
                b_vals = [float(sf.iloc[idx]["baseline_imr"]) for sf in state_frames]
                a_vals = [float(sf.iloc[idx]["accelerated_sdg_imr"]) for sf in state_frames]
                c_vals = [float(sf.iloc[idx]["conservative_imr"]) for sf in state_frames]
                b_imr = float(base_r["pred_imr"])
                a_imr = min(float(np.average(a_vals, weights=weights)), b_imr)
                c_imr = max(float(np.average(c_vals, weights=weights)), b_imr)
                rows.append(
                    {
                        "state": "India",
                        "area": ar,
                        "year": yr,
                        "baseline_imr": round(b_imr, 2),
                        "accelerated_sdg_imr": round(a_imr, 2),
                        "conservative_imr": round(c_imr, 2),
                        "baseline_lower90": round(float(base_r["lower_90"]), 2),
                        "baseline_upper90": round(float(base_r["upper_90"]), 2),
                        "official_srs_imr": base_r["official_srs_imr"],
                    }
                )
            return pd.DataFrame(rows)

        acc_shift = float(SCENARIO_PROFILES["accelerated_sdg"]["arr_shift"])
        con_shift = float(SCENARIO_PROFILES["conservative"]["arr_shift"])
        anchor_2024_tot = float(self._predict_state_stratum(st_name, 2024, "Total")["pred_imr"])
        d0 = fc.state_deltas.get(st_name, 0.0) if fc is not None else 0.0
        nudge = fc.nfhs_nudges.get(st_name, 0.0) if fc is not None else 0.0

        rows = []
        for yr in yr_list:
            base_r = self._predict_state_stratum(st_name, yr, ar)
            b_imr = float(base_r["pred_imr"])
            if yr <= 2024 or fc is None:
                a_imr = b_imr
                c_imr = b_imr
            else:
                steps = yr - 2024
                # Apply multiplicative scenario ratio relative to B3 baseline so 2025-2026 dynamic anchor stays seamless
                b_b3 = fc.project_forward(anchor_2024_tot, steps=steps, delta_0=d0, nfhs_nudge=nudge, scenario_arr_shift=0.0)
                a_b3 = fc.project_forward(anchor_2024_tot, steps=steps, delta_0=d0, nfhs_nudge=nudge, scenario_arr_shift=acc_shift)
                c_b3 = fc.project_forward(anchor_2024_tot, steps=steps, delta_0=d0, nfhs_nudge=nudge, scenario_arr_shift=con_shift)
                ratio_a = min(max(a_b3 / max(b_b3, 0.5), 0.35), 1.0)
                ratio_c = max(min(c_b3 / max(b_b3, 0.5), 1.85), 1.0)
                a_imr = max(fc.floor, min(b_imr * ratio_a, b_imr))
                c_imr = max(b_imr * ratio_c, b_imr)
            rows.append(
                {
                    "state": st_name,
                    "area": ar,
                    "year": yr,
                    "baseline_imr": round(b_imr, 2),
                    "accelerated_sdg_imr": round(a_imr, 2),
                    "conservative_imr": round(c_imr, 2),
                    "baseline_lower90": round(float(base_r["lower_90"]), 2),
                    "baseline_upper90": round(float(base_r["upper_90"]), 2),
                    "official_srs_imr": base_r["official_srs_imr"],
                }
            )
        return pd.DataFrame(rows)

    def predict_all_scenarios(
        self,
        years: list[int] | range = range(2024, MAX_SUPPORTED_YEAR + 1),
        include_india: bool = True,
    ) -> pd.DataFrame:
        """Predict 3-scenario (Baseline, Accelerated SDG 3.2, Conservative) IMR trajectories for India + 36 States/UTs."""
        states = (["India"] if include_india else []) + list(ALL_INDIA_STATES_36)
        frames = [self.predict_scenarios(st, years=years, area="Total") for st in states]
        return pd.concat(frames, ignore_index=True)

    def compute_sdg_milestones(self, include_india: bool = True) -> pd.DataFrame:
        """Compute exact projected year each State/UT (+ India) reaches IMR <= 20, <= 15, and <= 12 (UN SDG 3.2)."""
        yrs = list(range(2024, MAX_SUPPORTED_YEAR + 1))
        states = (["India"] if include_india else []) + list(ALL_INDIA_STATES_36)
        rows: list[dict[str, Any]] = []
        for st in states:
            sc = self.predict_scenarios(st, years=yrs, area="Total")
            row_24 = sc[sc["year"] == 2024].iloc[0]
            row_30 = sc[sc["year"] == 2030].iloc[0]
            row_50 = sc[sc["year"] == 2050].iloc[0]

            def _first_year_below(col: str, thr: float) -> str:
                hit = sc[sc[col] <= thr]
                if hit.empty:
                    return ">2050"
                yr_hit = int(hit.iloc[0]["year"])
                return "Achieved (<=2024)" if yr_hit == 2024 else str(yr_hit)

            def _first_year_int(col: str, thr: float) -> int | None:
                hit = sc[sc[col] <= thr]
                return int(hit.iloc[0]["year"]) if not hit.empty else None

            b12 = _first_year_int("baseline_imr", 12.0)
            a12 = _first_year_int("accelerated_sdg_imr", 12.0)
            yrs_saved = (b12 - a12) if (b12 is not None and a12 is not None) else (2051 - a12 if a12 is not None else 0)

            item: dict[str, Any] = {
                "state": st,
                "imr_2024": float(row_24["baseline_imr"]),
                "imr_2030_baseline": float(row_30["baseline_imr"]),
                "imr_2030_accelerated": float(row_30["accelerated_sdg_imr"]),
                "imr_2050_baseline": float(row_50["baseline_imr"]),
                "imr_2050_accelerated": float(row_50["accelerated_sdg_imr"]),
                "imr_2050_conservative": float(row_50["conservative_imr"]),
            }
            for thr in SDG_MILESTONE_THRESHOLDS:
                t_int = int(thr)
                item[f"year_le_{t_int}_baseline"] = _first_year_below("baseline_imr", thr)
                item[f"year_le_{t_int}_accelerated"] = _first_year_below("accelerated_sdg_imr", thr)
            item["years_accelerated_to_sdg12"] = int(max(yrs_saved, 0))
            rows.append(item)
        return pd.DataFrame(rows).sort_values("imr_2024", ascending=False).reset_index(drop=True)

    def get_policy_preset_overrides(
        self,
        state: str,
        preset_name: str,
        year: int = 2024,
        area: str = "Total",
    ) -> dict[str, float]:
        """Resolve a named public-health policy package into clipped feature overrides for a State/UT."""
        if preset_name not in POLICY_PRESETS:
            raise ValueError(f"Unknown policy preset '{preset_name}'. Available: {list(POLICY_PRESETS.keys())}")
        st_name = self._resolve_state(state)
        ar = self._resolve_area(area)
        yr = self._validate_year(year)
        base_df, _ = self._get_state_profile_df(st_name, min(yr, 2024), ar)
        ref_meds = self.X_ref_state.median() if self.X_ref_state is not None else pd.Series(dtype=float)

        lever_bounds = {str(lv["feature"]): (float(lv["min"]), float(lv["max"])) for lv in POLICY_LEVERS}
        preset = POLICY_PRESETS[preset_name]
        overrides: dict[str, float] = {}

        if "reference_state" in preset:
            ref_st = self._resolve_state(str(preset["reference_state"]))
            ref_df, _ = self._get_state_profile_df(ref_st, min(yr, 2024), "Total")
            for lv in POLICY_LEVERS:
                f = str(lv["feature"])
                b_val = float(base_df[f].iloc[0]) if f in base_df.columns and pd.notna(base_df[f].iloc[0]) else float(ref_meds.get(f, 50.0))
                r_val = float(ref_df[f].iloc[0]) if f in ref_df.columns and pd.notna(ref_df[f].iloc[0]) else b_val
                lo, hi = lever_bounds[f]
                direction = float(POLICY_LEVER_DIRECTIONS[f])
                # Only move in the improving direction toward the reference benchmark (never worsen a stronger indicator)
                if (direction < 0 and r_val > b_val) or (direction > 0 and r_val < b_val):
                    overrides[f] = round(float(np.clip(r_val, lo, hi)), 2)
        elif "targets" in preset:
            for f, tgt in dict(preset["targets"]).items():  # type: ignore[arg-type]
                b_val = float(base_df[f].iloc[0]) if f in base_df.columns and pd.notna(base_df[f].iloc[0]) else float(ref_meds.get(f, 50.0))
                lo, hi = lever_bounds[f]
                direction = float(POLICY_LEVER_DIRECTIONS[f])
                if (direction < 0 and float(tgt) > b_val) or (direction > 0 and float(tgt) < b_val):
                    overrides[f] = round(float(np.clip(float(tgt), lo, hi)), 2)
        elif "deltas" in preset:
            for f, dv in dict(preset["deltas"]).items():  # type: ignore[arg-type]
                b_val = float(base_df[f].iloc[0]) if f in base_df.columns and pd.notna(base_df[f].iloc[0]) else float(ref_meds.get(f, 50.0))
                lo, hi = lever_bounds[f]
                overrides[f] = round(float(np.clip(b_val + float(dv), lo, hi)), 2)
        return overrides

    def simulate_policy(
        self,
        state: str,
        overrides: dict[str, float],
        year: int = 2024,
        area: str = "Total",
        compute_shapley: bool = True,
        n_samples: int = 40,
    ) -> dict[str, Any]:
        """Simulate targeted health/nutrition/education policy interventions anchored to the unified baseline IMR.

        Uses the embedded 100% epidemiologically monotone MonotonePolicyEngine over the 12 official policy
        levers (guaranteed zero sign-flips and exact analytical additive attribution).
        """
        yr = self._validate_year(year)
        st_name = self._resolve_state(state)
        ar = self._resolve_area(area)

        base_res = self._predict_state_stratum(st_name, yr, ar)
        base_imr = float(base_res["pred_imr"])
        base_df, rd = self._get_state_profile_df(st_name, min(yr, 2024), ar)
        ref_meds = self.X_ref_state.median() if self.X_ref_state is not None else pd.Series(dtype=float)

        # Separate official monotone policy levers from any extra arbitrary features
        lever_set = set(self.policy_engine.feature_names) if self.policy_engine is not None else set()
        lever_overrides = {k: float(v) for k, v in overrides.items() if k in lever_set}
        extra_overrides = {k: float(v) for k, v in overrides.items() if k not in lever_set}

        base_vals = {
            f: (
                float(base_df[f].iloc[0])
                if f in base_df.columns and pd.notna(base_df[f].iloc[0])
                else float(ref_meds.get(f, 0.0))
            )
            for f in lever_set
        }

        diff_contribs: dict[str, float] = {}
        if self.policy_engine is not None and not extra_overrides:
            # Pure 100% monotone analytical engine (fast, zero Monte Carlo noise, exact additivity)
            sim_imr, eff_delta, diff_contribs = self.policy_engine.simulate(
                base_imr=base_imr,
                base_values=base_vals,
                overrides=lever_overrides,
                horizon_scale=1.0,
            )
        else:
            # Hybrid fallback if caller supplies custom non-lever features (or legacy model without policy_engine)
            mon_delta = 0.0
            if self.policy_engine is not None and lever_overrides:
                _, mon_delta, diff_contribs = self.policy_engine.simulate(
                    base_imr=base_imr,
                    base_values=base_vals,
                    overrides=lever_overrides,
                    horizon_scale=1.0,
                )
            extra_delta = 0.0
            if extra_overrides or self.policy_engine is None:
                apply_map = extra_overrides if self.policy_engine is not None else overrides
                sim_df = base_df.copy()
                for feat, val in apply_map.items():
                    sim_df[feat] = float(val)
                sim_df = add_engineered_features(sim_df, include_tfr=True)
                for df_curr in (base_df, sim_df):
                    for c in self.state_feature_names:
                        if c not in df_curr.columns or pd.isna(df_curr[c].iloc[0]):
                            df_curr[c] = float(ref_meds.get(c, 0.0))
                f_base = float(np.clip(self.structural_state_core.predict(base_df[self.state_feature_names])[0], 0.5, None))
                f_sim = float(np.clip(self.structural_state_core.predict(sim_df[self.state_feature_names])[0], 0.5, None))
                scale_factor = min(base_imr / max(f_base, 1.0), 1.2) if yr > 2026 else 1.0
                extra_delta = (f_sim - f_base) * scale_factor
                if compute_shapley and self.X_ref_state is not None and abs(extra_delta) > 1e-6:
                    _, _, bc = compute_local_attributions(
                        self.structural_state_core, self.X_ref_state, base_df[self.state_feature_names], self.state_feature_names, n_samples=n_samples, seed=42
                    )
                    _, _, sc = compute_local_attributions(
                        self.structural_state_core, self.X_ref_state, sim_df[self.state_feature_names], self.state_feature_names, n_samples=n_samples, seed=42
                    )
                    for k in apply_map:
                        if k in sc and abs(sc[k] - bc[k]) > 1e-4:
                            diff_contribs[k] = round((sc[k] - bc[k]) * scale_factor, 4)

            sim_imr = float(max(base_imr + mon_delta + extra_delta, 1.5))
            eff_delta = sim_imr - base_imr

        half_low = max(base_imr - float(base_res["lower_90"]), 0.6)
        half_high = max(float(base_res["upper_90"]) - base_imr, 0.6)
        sim_low = max(sim_imr - half_low, 0.5)
        sim_high = sim_imr + half_high

        ann_births_k = self._estimate_annual_births_thousands(st_name, yr)
        est_annual_lives = max(base_imr - sim_imr, 0.0) * ann_births_k  # per 1,000 * thousands = exact lives

        return {
            "state": st_name,
            "area": ar,
            "year": yr,
            "nfhs_round_used": rd,
            "baseline_imr": round(base_imr, 2),
            "baseline_lower90": round(float(base_res["lower_90"]), 2),
            "baseline_upper90": round(float(base_res["upper_90"]), 2),
            "simulated_imr": round(sim_imr, 2),
            "simulated_lower90": round(sim_low, 2),
            "simulated_upper90": round(sim_high, 2),
            "delta_imr": round(eff_delta, 2),
            "lives_saved_per_100k": round(max(base_imr - sim_imr, 0.0) * 100.0, 0),
            "estimated_annual_lives_saved": int(round(est_annual_lives)),
            "attributions": diff_contribs,
            "monotone_engine_used": self.policy_engine is not None and not extra_overrides,
        }

    def project_policy_trajectory(
        self,
        state: str,
        overrides: dict[str, float],
        start_year: int = 2024,
        end_year: int = MAX_SUPPORTED_YEAR,
        area: str = "Total",
        ramp_years: int = 5,
    ) -> pd.DataFrame:
        """Project Baseline vs Policy-Intervention IMR across start_year..end_year & cumulative infant lives saved."""
        st_name = self._resolve_state(state)
        ar = self._resolve_area(area)
        y0 = self._validate_year(start_year)
        y1 = self._validate_year(end_year)
        if y1 < y0:
            raise ValueError("end_year must be >= start_year.")

        sim_0 = self.simulate_policy(st_name, overrides, year=y0, area=ar, compute_shapley=False)
        rel_factor = float(sim_0["simulated_imr"]) / max(float(sim_0["baseline_imr"]), 0.5)
        floor_v = self.demographic_forecaster.floor if self.demographic_forecaster is not None else 1.8

        rows: list[dict[str, Any]] = []
        cum_lives = 0.0
        for yr in range(y0, y1 + 1):
            base_r = self._predict_state_stratum(st_name, yr, ar)
            b_imr = float(base_r["pred_imr"])
            # Smooth policy implementation phase-in over `ramp_years` (1.0 immediately if ramp_years == 0)
            phase = 1.0 if ramp_years <= 0 else min(float(yr - y0 + 1) / float(ramp_years), 1.0)
            # Excess-IMR proportional reduction respects biomedical floor naturally at low future IMRs
            eff_ratio = 1.0 + (rel_factor - 1.0) * phase
            p_imr = max(floor_v, floor_v + (b_imr - floor_v) * eff_ratio)
            if rel_factor <= 1.0:
                p_imr = min(p_imr, b_imr)
            else:
                p_imr = max(p_imr, b_imr)
            births_k = self._estimate_annual_births_thousands(st_name, yr)
            annual_lives = max(b_imr - p_imr, 0.0) * births_k
            cum_lives += annual_lives
            rows.append(
                {
                    "state": st_name,
                    "area": ar,
                    "year": yr,
                    "baseline_imr": round(b_imr, 2),
                    "policy_imr": round(p_imr, 2),
                    "delta_imr": round(p_imr - b_imr, 2),
                    "annual_lives_saved": int(round(annual_lives)),
                    "cumulative_lives_saved": int(round(cum_lives)),
                }
            )
        return pd.DataFrame(rows)

    def simulate_district_policy(
        self,
        state: str,
        district: str,
        overrides: dict[str, float],
        year: int = 2024,
    ) -> dict[str, Any]:
        """Simulate targeted 100% monotone policy interventions for ANY of India's 714 districts."""
        yr = self._validate_year(year)
        base_d = self.predict_region(state=state, district=district, year=yr)
        st_name = str(base_d["state"])
        dist_name = str(base_d["district"])
        base_imr = float(base_d["pred_imr"])
        if self.district_n6_df is None or self.policy_engine is None:
            raise RuntimeError("District profiles and policy_engine are required for simulate_district_policy().")

        d_row = self.district_n6_df[
            (self.district_n6_df["state"] == st_name) & (self.district_n6_df["district"] == dist_name)
        ].iloc[0]
        base_vals: dict[str, float] = {}
        for feat in self.policy_engine.feature_names:
            if feat in d_row.index and pd.notna(d_row[feat]):
                base_vals[feat] = float(d_row[feat])
            else:
                base_vals[feat] = float(self.policy_engine.means[feat])

        sim_imr, eff_delta, contribs = self.policy_engine.simulate(
            base_imr=base_imr,
            base_values=base_vals,
            overrides=overrides,
            horizon_scale=1.0,
        )
        half_low = max(base_imr - float(base_d["lower_90"]), 0.8)
        half_high = max(float(base_d["upper_90"]) - base_imr, 0.8)
        return {
            "state": st_name,
            "district": dist_name,
            "year": yr,
            "baseline_imr": round(base_imr, 2),
            "baseline_lower90": round(float(base_d["lower_90"]), 2),
            "baseline_upper90": round(float(base_d["upper_90"]), 2),
            "simulated_imr": round(sim_imr, 2),
            "simulated_lower90": round(max(sim_imr - half_low, 0.5), 2),
            "simulated_upper90": round(sim_imr + half_high, 2),
            "delta_imr": round(eff_delta, 2),
            "lives_saved_per_100k": round(max(base_imr - sim_imr, 0.0) * 100.0, 0),
            "attributions": contribs,
            "monotone_engine_used": True,
        }

    def project_district_policy_trajectory(
        self,
        state: str,
        district: str,
        overrides: dict[str, float],
        start_year: int = 2024,
        end_year: int = MAX_SUPPORTED_YEAR,
        ramp_years: int = 5,
    ) -> pd.DataFrame:
        """Project Baseline vs Policy-Intervention IMR across start_year..end_year for any of India's 714 districts."""
        y0 = self._validate_year(start_year)
        y1 = self._validate_year(end_year)
        if y1 < y0:
            raise ValueError("end_year must be >= start_year.")
        sim_0 = self.simulate_district_policy(state=state, district=district, overrides=overrides, year=y0)
        st_name = str(sim_0["state"])
        dist_name = str(sim_0["district"])
        rel_factor = float(sim_0["simulated_imr"]) / max(float(sim_0["baseline_imr"]), 0.5)
        floor_v = self.demographic_forecaster.floor if self.demographic_forecaster is not None else 1.8

        rows: list[dict[str, Any]] = []
        for yr in range(y0, y1 + 1):
            base_d = self.predict_region(state=st_name, district=dist_name, year=yr)
            b_imr = float(base_d["pred_imr"])
            phase = 1.0 if ramp_years <= 0 else min(float(yr - y0 + 1) / float(ramp_years), 1.0)
            eff_ratio = 1.0 + (rel_factor - 1.0) * phase
            p_imr = max(floor_v, floor_v + (b_imr - floor_v) * eff_ratio)
            p_imr = min(p_imr, b_imr) if rel_factor <= 1.0 else max(p_imr, b_imr)
            rows.append(
                {
                    "state": st_name,
                    "district": dist_name,
                    "year": yr,
                    "baseline_imr": round(b_imr, 2),
                    "policy_imr": round(p_imr, 2),
                    "delta_imr": round(p_imr - b_imr, 2),
                    "lives_saved_per_100k": round(max(b_imr - p_imr, 0.0) * 100.0, 0),
                }
            )
        return pd.DataFrame(rows)

    def recommend_top_interventions(
        self,
        state: str,
        district: str | None = None,
        year: int = 2024,
        area: str = "Total",
        step_pp: float = 10.0,
        top_k: int = 5,
    ) -> pd.DataFrame:
        """Rank the highest-leverage actionable public-health interventions for any State/UT or District.

        Evaluates each of the 12 clinically monotone levers under a standardized realistic improvement
        (default +10 percentage points for protective levers, -10 pp for risk levers, -0.4 children for TFR,
        clipped to feasible bounds) and ranks levers by guaranteed IMR reduction and lives saved.
        """
        yr = self._validate_year(year)
        if self.policy_engine is None:
            raise RuntimeError("Monotone policy_engine is required for recommend_top_interventions().")

        if district is not None:
            base_d = self.predict_region(state=state, district=district, year=yr)
            st_name = str(base_d["state"])
            dist_name = str(base_d["district"])
            if self.district_n6_df is None:
                raise RuntimeError("District profiles are required for district intervention recommendations.")
            d_row = self.district_n6_df[
                (self.district_n6_df["state"] == st_name) & (self.district_n6_df["district"] == dist_name)
            ].iloc[0]
            rows: list[dict[str, Any]] = []
            for lv in POLICY_LEVERS:
                feat = str(lv["feature"])
                if feat not in d_row.index or pd.isna(d_row[feat]):
                    continue
                cur = float(d_row[feat])
                lo, hi = float(lv["min"]), float(lv["max"])
                direction = float(POLICY_LEVER_DIRECTIONS[feat])
                step = 0.4 if "fertility" in feat.lower() else float(step_pp)
                target = float(np.clip(cur - direction * step, lo, hi))
                if abs(target - cur) < 0.05:
                    continue
                sim = self.simulate_district_policy(st_name, dist_name, overrides={feat: target}, year=yr)
                rows.append(
                    {
                        "state": st_name,
                        "district": dist_name,
                        "year": yr,
                        "domain": str(lv["domain"]),
                        "lever": str(lv["label"]),
                        "feature": feat,
                        "current_value": round(cur, 1),
                        "target_value": round(target, 1),
                        "delta_imr": round(float(sim["delta_imr"]), 2),
                        "lives_saved_per_100k": int(round(float(sim["lives_saved_per_100k"]))),
                    }
                )
            return pd.DataFrame(rows).sort_values("delta_imr", ascending=True).head(top_k).reset_index(drop=True)

        st_name = self._resolve_state(state)
        ar = self._resolve_area(area)
        base_df, _ = self._get_state_profile_df(st_name, min(yr, 2024), ar)
        ref_meds = self.X_ref_state.median() if self.X_ref_state is not None else pd.Series(dtype=float)
        rows = []
        for lv in POLICY_LEVERS:
            feat = str(lv["feature"])
            raw_v = base_df[feat].iloc[0] if feat in base_df.columns else np.nan
            cur = float(raw_v) if pd.notna(raw_v) else float(ref_meds.get(feat, self.policy_engine.means.get(feat, 50.0)))
            lo, hi = float(lv["min"]), float(lv["max"])
            direction = float(POLICY_LEVER_DIRECTIONS[feat])
            step = 0.4 if "fertility" in feat.lower() else float(step_pp)
            target = float(np.clip(cur - direction * step, lo, hi))
            if abs(target - cur) < 0.05:
                continue
            sim = self.simulate_policy(st_name, overrides={feat: target}, year=yr, area=ar, compute_shapley=False)
            rows.append(
                {
                    "state": st_name,
                    "area": ar,
                    "year": yr,
                    "domain": str(lv["domain"]),
                    "lever": str(lv["label"]),
                    "feature": feat,
                    "current_value": round(cur, 1),
                    "target_value": round(target, 1),
                    "delta_imr": round(float(sim["delta_imr"]), 2),
                    "lives_saved_per_100k": int(round(float(sim["lives_saved_per_100k"]))),
                    "est_annual_lives_saved": int(sim["estimated_annual_lives_saved"]),
                }
            )
        return pd.DataFrame(rows).sort_values("delta_imr", ascending=True).head(top_k).reset_index(drop=True)

    def compute_rural_urban_equity(
        self,
        years: tuple[int, ...] = (2015, 2024, 2035, 2050),
        include_india: bool = True,
    ) -> pd.DataFrame:
        """Compute Rural vs Urban IMR equity disparities across India & all 36 States/UTs (2015-2050)."""
        states = (["India"] if include_india else []) + list(ALL_INDIA_STATES_36)
        rows: list[dict[str, Any]] = []
        for st in states:
            item: dict[str, Any] = {"state": st}
            for yr in years:
                rur = float(self._predict_state_stratum(st, yr, "Rural")["pred_imr"])
                urb = float(self._predict_state_stratum(st, yr, "Urban")["pred_imr"])
                item[f"rural_{yr}"] = round(rur, 2)
                item[f"urban_{yr}"] = round(urb, 2)
                item[f"gap_r_minus_u_{yr}"] = round(rur - urb, 2)
                item[f"ratio_r_to_u_{yr}"] = round(rur / max(urb, 0.5), 2)
            if 2024 in years and 2050 in years:
                g24 = float(item["gap_r_minus_u_2024"])
                g50 = float(item["gap_r_minus_u_2050"])
                item["gap_reduction_2024_to_2050"] = round(g24 - g50, 2)
            rows.append(item)
        sort_col = "gap_r_minus_u_2024" if 2024 in years else f"gap_r_minus_u_{years[0]}"
        return pd.DataFrame(rows).sort_values(sort_col, ascending=False).reset_index(drop=True)

    def generate_state_policy_brief(self, state: str) -> str:
        """Generate a ready-to-share Markdown Executive Health Policy Brief for any State/UT or All-India."""
        st_name = self._resolve_state(state)
        r15 = self._predict_state_stratum(st_name, 2015, "Total")
        r24 = self._predict_state_stratum(st_name, 2024, "Total")
        r30 = self._predict_state_stratum(st_name, 2030, "Total")
        r50 = self._predict_state_stratum(st_name, 2050, "Total")
        rur24 = self._predict_state_stratum(st_name, 2024, "Rural")["pred_imr"]
        urb24 = self._predict_state_stratum(st_name, 2024, "Urban")["pred_imr"]

        sc_df = self.predict_scenarios(st_name, years=range(2024, MAX_SUPPORTED_YEAR + 1), area="Total")
        sc50 = sc_df[sc_df["year"] == 2050].iloc[0]
        sdg_row = self.compute_sdg_milestones(include_india=(st_name == "India"))
        sdg_r = sdg_row[sdg_row["state"] == st_name].iloc[0]

        nhm_ov = self.get_policy_preset_overrides(st_name, "NHM Maternal Care Boost", year=2024)
        nhm_sim = self.simulate_policy(st_name, nhm_ov, year=2024, compute_shapley=False)
        nhm_traj = self.project_policy_trajectory(st_name, nhm_ov, start_year=2024, end_year=2050)
        nhm_cum = int(nhm_traj["cumulative_lives_saved"].iloc[-1])

        ker_ov = self.get_policy_preset_overrides(st_name, "Kerala Convergence Package", year=2024)
        ker_sim = self.simulate_policy(st_name, ker_ov, year=2024, compute_shapley=False)
        ker_traj = self.project_policy_trajectory(st_name, ker_ov, start_year=2024, end_year=2050)
        ker_cum = int(ker_traj["cumulative_lives_saved"].iloc[-1])

        lines = [
            f"# Executive Child Survival & IMR Policy Brief: {st_name}",
            f"*Generated by Unified Indian IMR Platform v5.0 (`unified_imr_model.joblib`, Canonical RGI SRS Scale)*",
            "",
            "## 1. Historical Progress & Long-Horizon Outlook (2015–2050)",
            f"- **2015 (NFHS-4 Start):** `{r15['pred_imr']:.1f}` per 1,000 live births",
            f"- **2024 Unified Estimate:** **`{r24['pred_imr']:.1f}`** (90% PI: `{r24['lower_90']:.1f}–{r24['upper_90']:.1f}`, Risk Tier: **{r24['risk_tier']}**)"
            + (f" · Official SRS 2024: `{r24['official_srs_imr']:.1f}`" if pd.notna(r24.get("official_srs_imr")) else ""),
            f"- **2024 Rural vs. Urban Equity Gap:** Rural `{rur24:.1f}` vs. Urban `{urb24:.1f}` (**`{rur24 - urb24:+.1f}`** pts disparity)",
            f"- **2030 Projection:** Baseline `{r30['pred_imr']:.1f}` · Accelerated SDG 3.2 `{float(sc_df[sc_df['year']==2030]['accelerated_sdg_imr'].iloc[0]):.1f}`",
            f"- **2050 Projection:** Baseline **`{r50['pred_imr']:.1f}`** (90% PI: `{r50['lower_90']:.1f}–{r50['upper_90']:.1f}`) · Accelerated SDG **`{float(sc50['accelerated_sdg_imr']):.1f}`** · Conservative **`{float(sc50['conservative_imr']):.1f}`**",
            "",
            "## 2. UN SDG 3.2 Target Countdown (IMR ≤ 12)",
            f"- **Projected Year Reaching IMR ≤ 20:** Baseline `{sdg_r['year_le_20_baseline']}` → Accelerated `{sdg_r['year_le_20_accelerated']}`",
            f"- **Projected Year Reaching IMR ≤ 15:** Baseline `{sdg_r['year_le_15_baseline']}` → Accelerated `{sdg_r['year_le_15_accelerated']}`",
            f"- **Projected Year Reaching IMR ≤ 12 (UN SDG 3.2):** Baseline **`{sdg_r['year_le_12_baseline']}`** → Accelerated **`{sdg_r['year_le_12_accelerated']}`** (**{int(sdg_r['years_accelerated_to_sdg12'])} years faster**)",
            "",
            "## 3. High-Impact Policy Package Simulation (2024–2050)",
            f"- **NHM Maternal Care Boost:** Lowers 2024 IMR `{nhm_sim['baseline_imr']:.1f} → {nhm_sim['simulated_imr']:.1f}` (`{nhm_sim['delta_imr']:+.2f}` pts) · Est. **`{nhm_cum:,}`** cumulative infant lives saved (2024–2050).",
            f"- **Kerala Convergence Package:** Lowers 2024 IMR `{ker_sim['baseline_imr']:.1f} → {ker_sim['simulated_imr']:.1f}` (`{ker_sim['delta_imr']:+.2f}` pts) · Est. **`{ker_cum:,}`** cumulative infant lives saved (2024–2050).",
        ]

        if self.policy_engine is not None:
            rec_df = self.recommend_top_interventions(st_name, year=2024, step_pp=10.0, top_k=3)
            if not rec_df.empty:
                lines.append("")
                lines.append("## 4. Top 3 Highest-Leverage Individual Interventions (+10pp / -0.4 TFR Step)")
                for _, rr in rec_df.iterrows():
                    lines.append(
                        f"- **{rr['lever']} ({rr['domain']}):** `{rr['current_value']:.1f} → {rr['target_value']:.1f}` "
                        f"reduces IMR by **`{rr['delta_imr']:+.2f}`** pts (~`{int(rr['est_annual_lives_saved']):,}` annual infant lives saved)"
                    )

        if st_name != "India" and self.district_n6_df is not None:
            d_all = self.predict_all_districts(year=2024)
            sub_d = d_all[d_all["state"] == st_name].sort_values("unified_est_imr", ascending=False).head(5)
            if not sub_d.empty:
                lines.append("")
                lines.append(f"## 5. Top {len(sub_d)} Priority High-Risk Districts in {st_name} (2024)")
                for _, dr in sub_d.iterrows():
                    sec_str = f", Secondary: *{dr['secondary_risk_driver']}*" if dr.get("secondary_risk_driver") not in (None, "N/A") else ""
                    lines.append(
                        f"- **{dr['district']}:** IMR `{dr['unified_est_imr']:.1f}` (90% PI: `{dr['imr_lower90']:.1f}–{dr['imr_upper90']:.1f}`, "
                        f"Tier: {dr['risk_tier']}, Top Actionable Driver: *{dr['top_risk_driver']}*{sec_str})"
                    )
        return "\n".join(lines) + "\n"

    def predict_dataframe(
        self,
        df: pd.DataFrame,
        year: int | None = 2024,
        use_state_history: bool = False,
    ) -> pd.DataFrame:
        """Predict canonical IMR for any tabular health DataFrame (known Indian regions or completely unseen CSVs)."""
        work = df.copy().reset_index(drop=True)
        if "area" not in work.columns:
            work["area"] = "Total"

        present_ratio = sum(1 for c in STATE_BASE_FEATURES if c in work.columns) / max(len(STATE_BASE_FEATURES), 1)
        use_state_core = present_ratio >= 0.55 and (
            "Total fertility rate (children per woman)" in work.columns or present_ratio >= 0.70
        )

        if use_state_core:
            feat_df = add_engineered_features(work, include_tfr=True)
            for c in self.state_feature_names:
                if c not in feat_df.columns:
                    feat_df[c] = np.nan
            pts, lows, highs = self._predict_struct_with_pi(feat_df)
            mode_label = "Unified Structural Core (State Schema, 0-Lag)"
        else:
            feat_df = add_engineered_features(work, include_tfr=False)
            for c in self.district_feature_names:
                if c not in feat_df.columns:
                    feat_df[c] = np.nan
            X_d = feat_df[self.district_feature_names]
            pts = np.clip(self.structural_district_core.predict(X_d), 0.5, None)
            qd = float(self.conformal_q90.get("struct_district", 4.5))
            lows = np.clip(pts - qd, 0.5, None)
            highs = pts + qd
            mode_label = "Unified Structural Core (Compact/District Schema, 0-Lag)"

        modes = [mode_label] * len(work)

        if use_state_history and year is not None and MIN_SUPPORTED_YEAR <= int(year) <= MAX_SUPPORTED_YEAR and "state" in work.columns:
            yr = int(year)
            for idx, r in work.iterrows():
                try:
                    st = self._resolve_state(str(r["state"]))
                    ar = self._resolve_area(str(r.get("area", "Total")))
                    dist = str(r["district"]) if "district" in work.columns and pd.notna(r["district"]) else None
                    res = self.predict_region(state=st, year=yr, area=ar, district=dist)
                    pts[idx] = res["pred_imr"]
                    lows[idx] = res["lower_90"]
                    highs[idx] = res["upper_90"]
                    modes[idx] = res["mode_used"]
                except ValueError:
                    continue

        id_cols = [c for c in ("state", "district", "region", "round", "area", "year") if c in work.columns]
        out = work[id_cols].copy()
        out["pred_imr"] = np.round(pts, 2)
        out["imr_lower90"] = np.round(lows, 2)
        out["imr_upper90"] = np.round(highs, 2)
        out["risk_tier"] = [assign_risk_tier(float(v)) for v in pts]
        out["mode_used"] = modes
        return out

    def fit(self, X: pd.DataFrame, y: np.ndarray, sample_weight: np.ndarray | None = None) -> "UnifiedIMRModel":
        if self.structural_state_core is None:
            self.structural_state_core = _build_structural_candidates()["Unified_Structural_Ensemble"]
        _fit_with_weight(self.structural_state_core, X[self.state_feature_names], y, sample_weight=sample_weight)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if all(c in X.columns for c in self.state_feature_names):
            return np.clip(self.structural_state_core.predict(X[self.state_feature_names]), 0.5, None)
        return np.clip(self.structural_district_core.predict(X[self.district_feature_names]), 0.5, None)


def _eval_h1_causal_cv(
    h1_df: pd.DataFrame,
    cols: list[str],
    est: Any | None,
    cv_years: tuple[int, ...] = (2021, 2022, 2023),
) -> dict[str, float]:
    yt_list, yp_list, pw_list = [], [], []
    for vy in cv_years:
        tr = h1_df[h1_df["year"] < vy]
        va = h1_df[(h1_df["year"] == vy) & (h1_df["is_major_22"])]
        if est is None:
            yp = np.clip(va["imr_lag1"].to_numpy(dtype=float), 0.0, None)
        else:
            sw = tr["births_w"].to_numpy(dtype=float)
            sw /= np.mean(sw)
            fitted = _fit_fusion_est(est, tr[cols], tr["target_imr"].to_numpy(dtype=float), sw)
            yp = np.clip(fitted.predict(va[cols]), 0.0, None)
        yt_list.append(va["target_imr"].to_numpy(dtype=float))
        yp_list.append(yp)
        pw_list.append(va["pop_m"].to_numpy(dtype=float))
    m = _compute_fusion_eval_metrics(np.concatenate(yt_list), np.concatenate(yp_list), np.concatenate(pw_list))
    return {
        "cv_unwt_wape_pct": m["unwt_wape_acc_pct"],
        "cv_unwt_r2_pct": m["unwt_r2_pct"],
        "cv_unwt_mae": m["unwt_mae"],
        "causal_cv_score": round(0.5 * m["unwt_wape_acc_pct"] + 0.5 * m["unwt_r2_pct"], 2),
    }


def _eval_h2_causal_cv(
    h2_df: pd.DataFrame,
    cols: list[str],
    est: Any | None,
    cv_years: tuple[int, ...] = (2021, 2022, 2023),
) -> dict[str, float]:
    yt_list, yp_list, pw_list = [], [], []
    for vy in cv_years:
        tr = h2_df[h2_df["year"] <= vy - 2] if vy >= 2022 else h2_df[h2_df["year"] < vy]
        va = h2_df[(h2_df["year"] == vy) & (h2_df["is_major_22"])]
        if est is None:
            yp = np.clip(va["imr_lag1"].to_numpy(dtype=float), 0.0, None)
        else:
            sw = tr["births_w"].to_numpy(dtype=float)
            sw /= np.mean(sw)
            m_f = clone(est)
            _fit_with_weight(m_f, tr[cols], tr["target_imr"].to_numpy(dtype=float), sample_weight=sw)
            yp = np.clip(m_f.predict(va[cols]), 0.0, None)
        yt_list.append(va["target_imr"].to_numpy(dtype=float))
        yp_list.append(yp)
        pw_list.append(va["pop_m"].to_numpy(dtype=float))
    m = _compute_fusion_eval_metrics(np.concatenate(yt_list), np.concatenate(yp_list), np.concatenate(pw_list))
    return {
        "cv_unwt_wape_pct": m["unwt_wape_acc_pct"],
        "cv_unwt_r2_pct": m["unwt_r2_pct"],
        "cv_unwt_mae": m["unwt_mae"],
        "causal_cv_score": round(0.5 * m["unwt_wape_acc_pct"] + 0.5 * m["unwt_r2_pct"], 2),
    }


def _compute_canonical_permutation_importance(
    base_est: Any,
    struct_df: pd.DataFrame,
    feature_names: list[str],
    n_splits: int = 5,
    n_repeats: int = 6,
    random_state: int = 42,
) -> pd.DataFrame:
    tot_df = struct_df[struct_df["area"] == "Total"].copy().reset_index(drop=True)
    X = tot_df[feature_names]
    y = tot_df["canonical_imr"].to_numpy(dtype=float)
    groups = tot_df["state"].to_numpy()
    sw_all = _struct_sample_weights(tot_df)
    gkf = GroupKFold(n_splits=n_splits)

    fold_imps = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for f_idx, (tr_i, va_i) in enumerate(gkf.split(X, y, groups=groups)):
            m = clone(base_est)
            sw_f = sw_all[tr_i] / np.mean(sw_all[tr_i])
            _fit_with_weight(m, X.iloc[tr_i], y[tr_i], sample_weight=sw_f)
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
        _fit_with_weight(ridge_dir, X, y, sample_weight=sw_all)
        coefs = ridge_dir.pipe_.named_steps["regressor"].coef_

    imp_mat = np.vstack(fold_imps)
    return (
        pd.DataFrame(
            {
                "feature": feature_names,
                "rmse_importance_mean": np.round(np.mean(imp_mat, axis=0), 4),
                "rmse_importance_std": np.round(np.std(imp_mat, axis=0), 4),
                "log_std_coef": np.round(coefs, 4),
                "direction": np.where(coefs > 0, "Risk (+IMR)", "Protective (-IMR)"),
            }
        )
        .sort_values("rmse_importance_mean", ascending=False)
        .reset_index(drop=True)
    )


def _compute_partial_dependence(
    model: Any,
    X_ref: pd.DataFrame,
    top_features: list[str],
    grid_resolution: int = 25,
) -> dict[str, dict[str, list[float]]]:
    curves: dict[str, dict[str, list[float]]] = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for feat in top_features:
            if feat in {"is_rural", "is_urban"}:
                continue
            pd_res = partial_dependence(
                model,
                X_ref,
                features=[feat],
                grid_resolution=grid_resolution,
                kind="average",
            )
            curves[feat] = {
                "grid": [round(float(v), 3) for v in pd_res["grid_values"][0]],
                "average_imr": [round(float(v), 3) for v in pd_res["average"][0]],
            }
    return curves


def train_unified_imr_model(
    panel_df: pd.DataFrame,
    district_n6: pd.DataFrame,
    district_n5: pd.DataFrame,
    srs_panel_path: Path = SRS_PANEL_CSV,
    srs_hist_path: Path = SRS_HISTORICAL_CSV,
    srs_ref_path: Path = SRS_REFERENCE_CSV,
    owid_igme_path: Path = OWID_IGME_CSV,
    save_models: bool = True,
    random_state: int = 42,
) -> dict[str, Any]:
    """Train, strictly out-of-time validate (h=1..25yr), calibrate, and export ONE UnifiedIMRModel (1971-2050)."""
    panels = build_unified_training_panels(panel_df, srs_panel_path=srs_panel_path, save_outputs=save_models)
    struct_df = panels["structural_panel_df"]
    h1_df = panels["h1_panel_df"]
    h2_df = panels["h2_panel_df"]

    fcols = list(FUSION_CORE_FEATURES)
    ar2_cols = ["imr_lag1", "imr_lag2", "imr_vel", "imr_log_lag1"]

    # =========================================================================
    # 1. DYNAMIC h=1 REFINER (Strictly Causal <=2023 CV -> Untouched 2024 Test)
    # =========================================================================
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

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yp_n = np.clip(te1["imr_lag1"].to_numpy(dtype=float), 0.0, None)
        h1_rows.append({"model": "Naive_Persistence", **_eval_h1_causal_cv(h1_df, ["imr_lag1"], None), **_compute_fusion_eval_metrics(y_te1, yp_n, pw_te1)})

        ar2 = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("m", HuberRegressor(alpha=3.0, epsilon=1.25, max_iter=3000))])
        ar2.fit(tr1[ar2_cols], y_tr1, m__sample_weight=sw_tr1)
        yp_a = np.clip(ar2.predict(te1[ar2_cols]), 0.0, None)
        h1_rows.append({"model": "LagOnly_AR2", **_eval_h1_causal_cv(h1_df, ar2_cols, ar2), **_compute_fusion_eval_metrics(y_te1, yp_a, pw_te1)})

        h1_cands = build_fusion_candidates(random_state=random_state)
        h1_cands["Unified_H1_Ensemble"] = ClippedBlender(
            estimators=[
                ("ridge_k16", SelectKBestTargetModel(Ridge(alpha=5.0), k=16, target_transform="linear")),
                (
                    "huber_k16",
                    SelectKBestTargetModel(HuberRegressor(alpha=3.0, epsilon=1.25, max_iter=3000), k=16, target_transform="linear"),
                ),
                ("bayes_k16", SelectKBestTargetModel(BayesianRidge(), k=16, target_transform="linear")),
            ],
            weights=[0.45, 0.35, 0.20],
        )
        for mname, est in h1_cands.items():
            cv_m = _eval_h1_causal_cv(h1_df, fcols, est)
            fitted = _fit_fusion_est(est, tr1[fcols], y_tr1, sw_tr1)
            yp = np.clip(fitted.predict(te1[fcols]), 0.0, None)
            h1_oot_models[mname] = fitted
            h1_oot_preds[mname] = yp
            h1_rows.append({"model": mname, **cv_m, **_compute_fusion_eval_metrics(y_te1, yp, pw_te1)})

    h1_comp_df = pd.DataFrame(h1_rows).sort_values(["causal_cv_score", "unwt_wape_acc_pct"], ascending=False).reset_index(drop=True)
    h1_ml_comp = h1_comp_df[~h1_comp_df["model"].isin(["Naive_Persistence", "LagOnly_AR2"])].reset_index(drop=True)
    top_h1_cv = float(h1_ml_comp.iloc[0]["causal_cv_score"])
    h1_ens_rows = h1_ml_comp[h1_ml_comp["model"] == "Unified_H1_Ensemble"]
    if not h1_ens_rows.empty and float(h1_ens_rows.iloc[0]["causal_cv_score"]) >= top_h1_cv - 0.5:
        h1_win_name = "Unified_H1_Ensemble"
    else:
        h1_win_name = str(h1_ml_comp.iloc[0]["model"])
    h1_win_est = h1_cands[h1_win_name]
    h1_oot_2024_model = h1_oot_models[h1_win_name]
    h1_win_row_dict = h1_ml_comp[h1_ml_comp["model"] == h1_win_name].iloc[0].to_dict()

    logo = LeaveOneGroupOut()
    y_h1_full = h1_df["target_imr"].to_numpy(dtype=float)
    sw_h1_full = h1_df["births_w"].to_numpy(dtype=float)
    sw_h1_full /= np.mean(sw_h1_full)
    pw_h1_full = h1_df["pop_m"].to_numpy(dtype=float)
    m22_h1 = h1_df["is_major_22"].to_numpy(dtype=bool)
    oof_h1 = np.zeros(len(h1_df), dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for tr_i, va_i in logo.split(h1_df[fcols], y_h1_full, h1_df["state"].to_numpy()):
            mf = _fit_fusion_est(h1_win_est, h1_df[fcols].iloc[tr_i], y_h1_full[tr_i], sw_h1_full[tr_i])
            oof_h1[va_i] = np.clip(mf.predict(h1_df[fcols].iloc[va_i]), 0.0, None)
        h1_final_model = _fit_fusion_est(h1_win_est, h1_df[fcols], y_h1_full, sw_h1_full)

    q90_h1_major = compute_conformal_quantile(np.abs(y_h1_full[m22_h1] - oof_h1[m22_h1]), alpha=0.10)
    q90_h1_all = compute_conformal_quantile(np.abs(y_h1_full - oof_h1), alpha=0.10)
    q90_h1_major_sqrt = compute_conformal_quantile(
        np.abs(np.sqrt(np.clip(y_h1_full[m22_h1], 0.5, None)) - np.sqrt(np.clip(oof_h1[m22_h1], 0.5, None))), alpha=0.10
    )
    q90_h1_all_sqrt = compute_conformal_quantile(
        np.abs(np.sqrt(np.clip(y_h1_full, 0.5, None)) - np.sqrt(np.clip(oof_h1, 0.5, None))), alpha=0.10
    )
    h1_loso_major = _compute_fusion_eval_metrics(y_h1_full[m22_h1], oof_h1[m22_h1], pw_h1_full[m22_h1])
    h1_loso_all = _compute_fusion_eval_metrics(y_h1_full, oof_h1, pw_h1_full)

    # Strictly <= 2022 h=1 model for leak-free 2-step recursive rollout on untouched 2024!
    tr1_22 = h1_df[h1_df["year"] <= 2022].copy().reset_index(drop=True)
    sw_tr1_22 = tr1_22["births_w"].to_numpy(dtype=float)
    sw_tr1_22 /= np.mean(sw_tr1_22)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        h1_oot_2022_model = _fit_fusion_est(h1_win_est, tr1_22[fcols], tr1_22["target_imr"].to_numpy(dtype=float), sw_tr1_22)

    # =========================================================================
    # 2. DYNAMIC h=2 REFINER (Strictly Causal <=2022 Train -> Untouched 2024 Test)
    #    Includes v4.0 Hybrid Recursive h=1 -> h=1 + Direct h=2 Ensemble!
    # =========================================================================
    srs_panel_for_rec = pd.read_csv(srs_panel_path)
    srs_panel_for_rec["state"] = srs_panel_for_rec["state"].map(canonicalize_state_name)
    srs_idx_rec = srs_panel_for_rec.set_index("state")
    tot_nf_rec = panel_df[(panel_df["area"] == "Total") & (panel_df["state"] != "India")].copy()
    nf_rec_map = {rd: tot_nf_rec[tot_nf_rec["round"] == rd].set_index("state") for rd in ("NFHS-4", "NFHS-5", "NFHS-6")}

    def _recursive_h2_rollout(h1_mdl: Any, target_df: pd.DataFrame) -> np.ndarray:
        out_p: list[float] = []
        for _, row_t in target_df.iterrows():
            st_r = str(row_t["state"])
            yr_r = int(row_t["year"])
            sr = srs_idx_rec.loc[st_r]
            h_yrs = [hy for hy in range(2015, yr_r - 1) if f"y{hy}" in sr.index and pd.notna(sr[f"y{hy}"])]
            h_vals = [float(sr[f"y{hy}"]) for hy in h_yrs]
            nf1 = nf_rec_map["NFHS-6" if (yr_r - 1) >= 2023 else ("NFHS-5" if (yr_r - 1) >= 2019 else "NFHS-4")]
            row1 = {**_compute_causal_lag_features(h_yrs, h_vals, yr_r - 1)}
            for c in FUSION_NFHS_FEATURES:
                row1[c] = float(nf1.loc[st_r, c]) if st_r in nf1.index and c in nf1.columns and pd.notna(nf1.loc[st_r, c]) else np.nan
            y_mid = float(np.clip(h1_mdl.predict(pd.DataFrame([row1])[fcols])[0], 0.5, None))
            nf2 = nf_rec_map["NFHS-6" if yr_r >= 2023 else ("NFHS-5" if yr_r >= 2019 else "NFHS-4")]
            row2 = {**_compute_causal_lag_features(h_yrs + [yr_r - 1], h_vals + [y_mid], yr_r)}
            for c in FUSION_NFHS_FEATURES:
                row2[c] = float(nf2.loc[st_r, c]) if st_r in nf2.index and c in nf2.columns and pd.notna(nf2.loc[st_r, c]) else np.nan
            out_p.append(float(np.clip(h1_mdl.predict(pd.DataFrame([row2])[fcols])[0], 0.5, None)))
        return np.asarray(out_p, dtype=float)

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
    h2_rec_weight = 0.65

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yp_n2 = np.clip(te2["imr_lag1"].to_numpy(dtype=float), 0.0, None)
        m2_maj_n = _compute_fusion_eval_metrics(y_te2[m22_te2], yp_n2[m22_te2], pw_te2[m22_te2])
        m2_all_n = _compute_fusion_eval_metrics(y_te2, yp_n2, pw_te2)
        h2_rows.append(
            {
                "model": "Naive_2Yr_Persistence",
                **_eval_h2_causal_cv(h2_df, ["imr_lag1"], None),
                **m2_maj_n,
                "all34_unwt_r2_pct": m2_all_n["unwt_r2_pct"],
                "all34_unwt_wape_pct": m2_all_n["unwt_wape_acc_pct"],
                "all34_popwt_r2_pct": m2_all_n["popwt_r2_pct"],
            }
        )

        h2_cands = _build_h2_candidates(random_state=random_state)
        for mname, est in h2_cands.items():
            cv_m = _eval_h2_causal_cv(h2_df, fcols, est)
            fitted = clone(est)
            _fit_with_weight(fitted, tr2[fcols], y_tr2, sample_weight=sw_tr2)
            yp = np.clip(fitted.predict(te2[fcols]), 0.0, None)
            h2_oot_models[mname] = fitted
            h2_oot_preds[mname] = yp
            m2_maj = _compute_fusion_eval_metrics(y_te2[m22_te2], yp[m22_te2], pw_te2[m22_te2])
            m2_all = _compute_fusion_eval_metrics(y_te2, yp, pw_te2)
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

        # Evaluate Unified_H2_Hybrid_Recursive (60% Recursive h=1 + 40% Direct Unified_H2_Ensemble) strictly causally!
        cv_yt_hyb, cv_yp_hyb, cv_pw_hyb = [], [], []
        for vy in (2021, 2022, 2023):
            tr_a = h1_df[h1_df["year"] <= vy - 2] if vy >= 2022 else h1_df[h1_df["year"] < vy]
            tr_b = h2_df[h2_df["year"] <= vy - 2] if vy >= 2022 else h2_df[h2_df["year"] < vy]
            va_b = h2_df[(h2_df["year"] == vy) & (h2_df["is_major_22"])]
            sw_a = tr_a["births_w"].to_numpy(dtype=float); sw_a /= np.mean(sw_a)
            sw_b = tr_b["births_w"].to_numpy(dtype=float); sw_b /= np.mean(sw_b)
            m_a = _fit_fusion_est(h1_win_est, tr_a[fcols], tr_a["target_imr"].to_numpy(dtype=float), sw_a)
            m_b = clone(h2_cands["Unified_H2_Ensemble"])
            _fit_with_weight(m_b, tr_b[fcols], tr_b["target_imr"].to_numpy(dtype=float), sample_weight=sw_b)
            p_r = _recursive_h2_rollout(m_a, va_b)
            p_d = np.clip(m_b.predict(va_b[fcols]), 0.5, None)
            cv_yt_hyb.append(va_b["target_imr"].to_numpy(dtype=float))
            cv_yp_hyb.append(h2_rec_weight * p_r + (1.0 - h2_rec_weight) * p_d)
            cv_pw_hyb.append(va_b["pop_m"].to_numpy(dtype=float))
        m_cv_hyb = _compute_fusion_eval_metrics(np.concatenate(cv_yt_hyb), np.concatenate(cv_yp_hyb), np.concatenate(cv_pw_hyb))
        cv_hyb_dict = {
            "cv_unwt_wape_pct": m_cv_hyb["unwt_wape_acc_pct"],
            "cv_unwt_r2_pct": m_cv_hyb["unwt_r2_pct"],
            "cv_unwt_mae": m_cv_hyb["unwt_mae"],
            "causal_cv_score": round(0.5 * m_cv_hyb["unwt_wape_acc_pct"] + 0.5 * m_cv_hyb["unwt_r2_pct"], 2),
        }
        yp2_rec_24 = _recursive_h2_rollout(h1_oot_2022_model, te2)
        yp2_hyb_24 = h2_rec_weight * yp2_rec_24 + (1.0 - h2_rec_weight) * h2_oot_preds["Unified_H2_Ensemble"]
        h2_oot_preds["Unified_H2_Hybrid_Recursive"] = yp2_hyb_24
        m2_maj_hyb = _compute_fusion_eval_metrics(y_te2[m22_te2], yp2_hyb_24[m22_te2], pw_te2[m22_te2])
        m2_all_hyb = _compute_fusion_eval_metrics(y_te2, yp2_hyb_24, pw_te2)
        h2_rows.append(
            {
                "model": "Unified_H2_Hybrid_Recursive",
                **cv_hyb_dict,
                **m2_maj_hyb,
                "all34_unwt_r2_pct": m2_all_hyb["unwt_r2_pct"],
                "all34_unwt_wape_pct": m2_all_hyb["unwt_wape_acc_pct"],
                "all34_popwt_r2_pct": m2_all_hyb["popwt_r2_pct"],
            }
        )

    h2_comp_df = pd.DataFrame(h2_rows).sort_values(["causal_cv_score", "unwt_wape_acc_pct"], ascending=False).reset_index(drop=True)
    h2_ml_comp = h2_comp_df[h2_comp_df["model"] != "Naive_2Yr_Persistence"].reset_index(drop=True)
    top_h2_cv = float(h2_ml_comp.iloc[0]["causal_cv_score"])
    h2_hyb_rows = h2_ml_comp[h2_ml_comp["model"] == "Unified_H2_Hybrid_Recursive"]
    if not h2_hyb_rows.empty and float(h2_hyb_rows.iloc[0]["causal_cv_score"]) >= top_h2_cv - 1.0:
        h2_win_name = "Unified_H2_Hybrid_Recursive"
        h2_base_name = "Unified_H2_Ensemble"
    else:
        h2_win_name = str(h2_ml_comp.iloc[0]["model"])
        h2_base_name = h2_win_name if h2_win_name in h2_cands else "Unified_H2_Ensemble"
        h2_rec_weight = 0.0
    h2_win_est = h2_cands[h2_base_name]
    h2_oot_2024_model = h2_oot_models[h2_base_name]
    h2_win_row_dict = h2_ml_comp[h2_ml_comp["model"] == h2_win_name].iloc[0].to_dict()

    y_h2_full = h2_df["target_imr"].to_numpy(dtype=float)
    sw_h2_full = h2_df["births_w"].to_numpy(dtype=float)
    sw_h2_full /= np.mean(sw_h2_full)
    m22_h2 = h2_df["is_major_22"].to_numpy(dtype=bool)
    oof_h2 = np.zeros(len(h2_df), dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for tr_i, va_i in logo.split(h2_df[fcols], y_h2_full, h2_df["state"].to_numpy()):
            mf = clone(h2_win_est)
            _fit_with_weight(mf, h2_df[fcols].iloc[tr_i], y_h2_full[tr_i], sample_weight=sw_h2_full[tr_i])
            p_d_va = np.clip(mf.predict(h2_df[fcols].iloc[va_i]), 0.5, None)
            if h2_rec_weight > 0.0:
                held_st = set(h2_df["state"].iloc[va_i].unique())
                m1_tr = ~h1_df["state"].isin(held_st)
                sw1_f = h1_df.loc[m1_tr, "births_w"].to_numpy(dtype=float); sw1_f /= np.mean(sw1_f)
                m1_l = _fit_fusion_est(h1_win_est, h1_df.loc[m1_tr, fcols], h1_df.loc[m1_tr, "target_imr"].to_numpy(dtype=float), sw1_f)
                p_r_va = _recursive_h2_rollout(m1_l, h2_df.iloc[va_i])
                oof_h2[va_i] = h2_rec_weight * p_r_va + (1.0 - h2_rec_weight) * p_d_va
            else:
                oof_h2[va_i] = p_d_va
        h2_final_model = clone(h2_win_est)
        _fit_with_weight(h2_final_model, h2_df[fcols], y_h2_full, sample_weight=sw_h2_full)

    q90_h2_major = compute_conformal_quantile(np.abs(y_h2_full[m22_h2] - oof_h2[m22_h2]), alpha=0.10)
    q90_h2_all = compute_conformal_quantile(np.abs(y_h2_full - oof_h2), alpha=0.10)
    q90_h2_major_sqrt = compute_conformal_quantile(
        np.abs(np.sqrt(np.clip(y_h2_full[m22_h2], 0.5, None)) - np.sqrt(np.clip(oof_h2[m22_h2], 0.5, None))), alpha=0.10
    )
    q90_h2_all_sqrt = compute_conformal_quantile(
        np.abs(np.sqrt(np.clip(y_h2_full, 0.5, None)) - np.sqrt(np.clip(oof_h2, 0.5, None))), alpha=0.10
    )

    yp1_24 = h1_oot_preds[h1_win_name]
    lo1_24, hi1_24 = zip(*[_sqrt_conformal_interval(float(v), q90_h1_major_sqrt) for v in yp1_24])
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
    lo2_s, hi2_s = zip(*[_sqrt_conformal_interval(float(v), q90_h2_all_sqrt) for v in yp2_small])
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
    oot_2024_all34_metrics = _compute_fusion_eval_metrics(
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
        *[
            _sqrt_conformal_interval(float(v), q90_h2_major_sqrt if is_m else q90_h2_all_sqrt)
            for v, is_m in zip(yp2_all, m22_te2)
        ]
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

    # =========================================================================
    # 3. ZERO-LAG STRUCTURAL STATE CORE (Canonical Scale, Total + Rural + Urban)
    # =========================================================================
    s_feats = list(STATE_MODEL_FEATURES)
    struct_tot = struct_df[struct_df["area"] == "Total"].copy().reset_index(drop=True)
    tr_s = struct_df[struct_df["year"] <= 2022].copy().reset_index(drop=True)
    te_s = struct_tot[struct_tot["year"] == 2024].copy().reset_index(drop=True)
    sw_tr_s = _struct_sample_weights(tr_s)
    y_tr_s = tr_s["canonical_imr"].to_numpy(dtype=float)
    y_te_s = te_s["canonical_imr"].to_numpy(dtype=float)
    pw_te_s = te_s["pop_m"].to_numpy(dtype=float)
    m22_te_s = te_s["is_major_22"].to_numpy(dtype=bool)

    struct_cands = _build_structural_candidates(random_state=random_state)
    gkf = GroupKFold(n_splits=5)
    struct_rows: list[dict[str, Any]] = []
    struct_oof_res: dict[str, np.ndarray] = {}

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for mname, est in struct_cands.items():
            oof_tr = np.zeros(len(tr_s), dtype=float)
            for tr_i, va_i in gkf.split(tr_s[s_feats], y_tr_s, groups=tr_s["state"].to_numpy()):
                mf = clone(est)
                sw_f = sw_tr_s[tr_i] / np.mean(sw_tr_s[tr_i])
                _fit_with_weight(mf, tr_s[s_feats].iloc[tr_i], y_tr_s[tr_i], sample_weight=sw_f)
                oof_tr[va_i] = np.clip(mf.predict(tr_s[s_feats].iloc[va_i]), 0.5, None)
            tot_mask_tr = (tr_s["area"] == "Total").to_numpy()
            gkf_m = _compute_fusion_eval_metrics(
                y_tr_s[tot_mask_tr], oof_tr[tot_mask_tr], tr_s.loc[tot_mask_tr, "pop_m"].to_numpy(dtype=float)
            )
            struct_oof_res[mname] = np.abs(y_tr_s[tot_mask_tr] - oof_tr[tot_mask_tr])

            m_oot = clone(est)
            _fit_with_weight(m_oot, tr_s[s_feats], y_tr_s, sample_weight=sw_tr_s)
            yp_s = np.clip(m_oot.predict(te_s[s_feats]), 0.5, None)
            m34_s = _compute_fusion_eval_metrics(y_te_s, yp_s, pw_te_s)
            m22_s = _compute_fusion_eval_metrics(y_te_s[m22_te_s], yp_s[m22_te_s], pw_te_s[m22_te_s])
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

    struct_comp_df = (
        pd.DataFrame(struct_rows)
        .sort_values(["gkf_selection_score", "gkf_pre2023_unwt_r2_pct"], ascending=False)
        .reset_index(drop=True)
    )
    top_gkf_score = float(struct_comp_df.iloc[0]["gkf_selection_score"])
    ens_row = struct_comp_df[struct_comp_df["model"] == "Unified_Structural_Ensemble"].iloc[0]
    struct_win_name = "Unified_Structural_Ensemble" if float(ens_row["gkf_selection_score"]) >= top_gkf_score - 1.5 else str(struct_comp_df.iloc[0]["model"])
    struct_win_est = struct_cands[struct_win_name]

    sw_s_full = _struct_sample_weights(struct_df)
    y_s_full = struct_df["canonical_imr"].to_numpy(dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        struct_final_model = clone(struct_win_est)
        _fit_with_weight(struct_final_model, struct_df[s_feats], y_s_full, sample_weight=sw_s_full)

    q90_struct_state = compute_conformal_quantile(struct_oof_res[struct_win_name], alpha=0.10)
    struct_boot = _fit_boot_structural(
        struct_win_est, struct_df[s_feats], y_s_full, struct_df["state"].to_numpy(), sw_s_full, n_boot=25, seed=random_state
    )

    # =========================================================================
    # 4. ZERO-LAG DISTRICT STRUCTURAL CORE (42 matched features, canonical scale)
    # =========================================================================
    d_feats = list(DISTRICT_MODEL_FEATURES)
    struct_tot_d = add_engineered_features(struct_tot, include_tfr=False)
    tr_sd = struct_tot_d[struct_tot_d["year"] <= 2022].copy().reset_index(drop=True)
    te_sd = struct_tot_d[struct_tot_d["year"] == 2024].copy().reset_index(drop=True)
    sw_tr_sd = _struct_sample_weights(tr_sd)
    sw_full_sd = _struct_sample_weights(struct_tot_d)

    dist_est_proto = _build_district_ensemble(random_state=random_state)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dist_oot = clone(dist_est_proto)
        _fit_with_weight(dist_oot, tr_sd[d_feats], tr_sd["canonical_imr"].to_numpy(dtype=float), sample_weight=sw_tr_sd)
        yp_d24 = np.clip(dist_oot.predict(te_sd[d_feats]), 0.5, None)
        dist_oot_all34 = _compute_fusion_eval_metrics(te_sd["canonical_imr"].to_numpy(), yp_d24, te_sd["pop_m"].to_numpy())
        m22_d = te_sd["is_major_22"].to_numpy(dtype=bool)
        dist_oot_maj22 = _compute_fusion_eval_metrics(
            te_sd.loc[m22_d, "canonical_imr"].to_numpy(), yp_d24[m22_d], te_sd.loc[m22_d, "pop_m"].to_numpy()
        )

        oof_d = np.zeros(len(struct_tot_d), dtype=float)
        y_d_full = struct_tot_d["canonical_imr"].to_numpy(dtype=float)
        for tr_i, va_i in gkf.split(struct_tot_d[d_feats], y_d_full, groups=struct_tot_d["state"].to_numpy()):
            mf = clone(dist_est_proto)
            sw_f = sw_full_sd[tr_i] / np.mean(sw_full_sd[tr_i])
            _fit_with_weight(mf, struct_tot_d[d_feats].iloc[tr_i], y_d_full[tr_i], sample_weight=sw_f)
            oof_d[va_i] = np.clip(mf.predict(struct_tot_d[d_feats].iloc[va_i]), 0.5, None)

        dist_final_model = clone(dist_est_proto)
        _fit_with_weight(dist_final_model, struct_tot_d[d_feats], y_d_full, sample_weight=sw_full_sd)

    q90_struct_dist = compute_conformal_quantile(np.abs(y_d_full - oof_d), alpha=0.10)

    # =========================================================================
    # 5. GLOBAL EXPLAINABILITY (Canonical OOF Permutation Importance + 1D PD)
    # =========================================================================
    importance_df = _compute_canonical_permutation_importance(
        struct_win_est, struct_df, s_feats, n_splits=5, n_repeats=6, random_state=random_state
    )
    top_pd_feats = [f for f in importance_df["feature"].head(10).tolist() if f not in {"is_rural", "is_urban"}][:8]
    X_ref_state = struct_tot[s_feats].copy()
    pd_curves = _compute_partial_dependence(struct_final_model, X_ref_state, top_pd_feats)

    # =========================================================================
    # 6. LOAD 54-YEAR OFFICIAL RGI SRS HISTORY (1971-2024) & UN IGME B3 ENGINE
    # =========================================================================
    srs_hist_df = pd.read_csv(srs_hist_path)
    srs_hist_df["state"] = srs_hist_df["state"].map(canonicalize_state_name)
    srs_15_df = pd.read_csv(srs_panel_path)
    srs_15_df["state"] = srs_15_df["state"].map(canonicalize_state_name)
    major_22_states = set(srs_15_df.loc[srs_15_df["y2023"].notna(), "state"])

    srs_history: dict[str, dict[int, float]] = {}
    for _, r in srs_hist_df.iterrows():
        st = str(r["state"])
        srs_history[st] = {
            yr: float(r[f"y{yr}"])
            for yr in range(1971, 2025)
            if f"y{yr}" in r.index and pd.notna(r[f"y{yr}"])
        }

    # Ensure India & Manipur 2024 reference entries exist
    srs_ref = pd.read_csv(srs_ref_path)
    srs_ref["state"] = srs_ref["state"].map(canonicalize_state_name)
    for _, r in srs_ref.iterrows():
        st = str(r["state"])
        if st in {"Manipur", "India"} and pd.notna(r["srs_reference_imr"]):
            srs_history.setdefault(st, {})[2024] = float(r["srs_reference_imr"])

    # Strictly leak-free 5-to-25-year long-horizon backtests (validating through 2050!)
    countries_df = _load_owid_global_peers(owid_igme_path)
    long_horizon_eval = _evaluate_long_horizon_backtests(
        srs_history=srs_history,
        major_22_states=major_22_states,
        countries_df=countries_df,
        panel_df=panel_df,
        floor=1.8,
        india_weight=0.12,
        nfhs_readiness_coef=0.015,
    )

    # Fit production 2024 UN IGME B3 + India demographic forecaster + multi-year Theil-Sen EB deltas + weighted NFHS-6 readiness
    prod_demo_fc = _fit_igme_forecaster_strict(
        countries_df,
        max_year=2024,
        srs_history=srs_history,
        major_22_states=major_22_states,
        floor=1.8,
        india_weight=0.12,
    )
    prod_demo_fc.horizon_q90_log_excess = long_horizon_eval["horizon_q90_log_excess"]

    state_profiles: dict[tuple[str, str, str], dict[str, float]] = {}
    for _, r in panel_df.iterrows():
        rd = str(r["round"])
        if rd not in {"NFHS-3", "NFHS-4", "NFHS-5", "NFHS-6"}:
            continue
        st = str(r["state"])
        ar = str(r["area"])
        prof = {c: (float(r[c]) if pd.notna(r[c]) else np.nan) for c in STATE_BASE_FEATURES if c in panel_df.columns}
        state_profiles[(st, rd, ar)] = prof

    readiness_2024 = _build_causal_nfhs_readiness_residuals(panel_df, srs_history, max_year=2024, floor=1.8)
    state_deltas: dict[str, float] = {}
    nfhs_nudges: dict[str, float] = {}
    for st in ALL_INDIA_STATES_36:
        hmap = srs_history.get(st, {})
        state_deltas[st] = prod_demo_fc.estimate_state_delta(hmap, max_year=2024, pop_m=float(STATE_POP_MILLIONS.get(st, 1.0)))
        # Strictly validated weighted NFHS-6 health-readiness residual nudge (identical formula to 5-25yr backtests)
        nfhs_nudges[st] = float(np.clip(readiness_2024.get(st, 0.0) * 0.015, -0.020, 0.020))
    prod_demo_fc.state_deltas = state_deltas
    prod_demo_fc.nfhs_nudges = nfhs_nudges

    # Fit LOSO-CV auto-tuned 100% Epidemiologically Monotone Policy Elasticity Engine over the 12 official policy levers
    policy_engine = MonotonePolicyEngine.fit_from_canonical_panel(struct_df, ridge_lambda=None, min_weight=0.020, floor=1.8)

    # =========================================================================
    # 7. PRECOMPUTED PARENT-STATE-RECONCILED 714-DISTRICT RATIOS & CLINICAL RISK DRIVERS
    # =========================================================================
    def _compute_district_ratios(d_df: pd.DataFrame) -> dict[tuple[str, str], float]:
        raw_scores = np.clip(dist_final_model.predict(d_df[d_feats]), 1.0, None)
        tmp = pd.DataFrame({"state": d_df["state"], "district": d_df["district"], "raw": raw_scores})
        ratios: dict[tuple[str, str], float] = {}
        for st, grp in tmp.groupby("state"):
            st_mean = max(float(grp["raw"].mean()), 1.0)
            clipped = np.clip(grp["raw"].to_numpy(dtype=float) / st_mean, 0.45, 2.00)
            normed = clipped / max(float(np.mean(clipped)), 1e-6)
            for dist_name, rv in zip(grp["district"].tolist(), normed.tolist()):
                ratios[(str(st), str(dist_name))] = float(rv)
        return ratios

    dist_n6_ratios = _compute_district_ratios(district_n6)
    dist_n5_ratios = _compute_district_ratios(district_n5)

    X_ref_dist = struct_tot_d[d_feats].copy()
    # v5.0 Clinically Validated Actionable District Risk Drivers via MonotonePolicyEngine (eliminates confounded proxies!)
    clinical_dist_levers = [f for f in policy_engine.feature_names if f in district_n6.columns]
    dist_top_drivers: dict[tuple[str, str], str] = {}
    dist_secondary_drivers: dict[tuple[str, str], str] = {}
    for _, row in district_n6.iterrows():
        scored: list[tuple[float, str]] = []
        for feat in clinical_dist_levers:
            val = row[feat]
            if pd.isna(val):
                continue
            z = (float(val) - float(policy_engine.means[feat])) / float(policy_engine.stds[feat])
            sc = z * float(policy_engine.directions[feat]) * float(policy_engine.weights_std[feat])
            scored.append((sc, feat))
        scored.sort(reverse=True)
        dist_top_drivers[(str(row["state"]), str(row["district"]))] = scored[0][1] if scored else "N/A"
        dist_secondary_drivers[(str(row["state"]), str(row["district"]))] = scored[1][1] if len(scored) >= 2 else "N/A"

    # Assemble ONE single UnifiedIMRModel covering 1971 - 2050
    unified_model = UnifiedIMRModel(
        structural_state_core=struct_final_model,
        structural_district_core=dist_final_model,
        dynamic_h1_refiner=h1_final_model,
        dynamic_h2_refiner=h2_final_model,
        dynamic_h1_oot_2024=h1_oot_2024_model,
        dynamic_h1_oot_2022=h1_oot_2022_model,
        dynamic_h2_oot_2024=h2_oot_2024_model,
        h2_recursive_weight=h2_rec_weight,
        demographic_forecaster=prod_demo_fc,
        policy_engine=policy_engine,
        structural_bootstrap=struct_boot,
        state_feature_names=s_feats,
        district_feature_names=d_feats,
        dynamic_feature_names=fcols,
        X_ref_state=X_ref_state,
        X_ref_district=X_ref_dist,
        state_profiles=state_profiles,
        srs_history=srs_history,
        major_22_states=major_22_states,
        district_n6_df=district_n6.copy(),
        district_n5_df=district_n5.copy(),
        district_n6_ratios=dist_n6_ratios,
        district_n5_ratios=dist_n5_ratios,
        district_top_drivers=dist_top_drivers,
        district_secondary_drivers=dist_secondary_drivers,
        conformal_q90={
            "h1_major": float(q90_h1_major),
            "h1_all": float(q90_h1_all),
            "h1_major_sqrt": float(q90_h1_major_sqrt),
            "h1_all_sqrt": float(q90_h1_all_sqrt),
            "h2_major": float(q90_h2_major),
            "h2_all": float(q90_h2_all),
            "h2_major_sqrt": float(q90_h2_major_sqrt),
            "h2_all_sqrt": float(q90_h2_all_sqrt),
            "struct_state": float(q90_struct_state),
            "struct_district": float(q90_struct_dist),
            "dist_ecological": float(min(q90_struct_dist * 0.55, 3.0)),
        },
        model_metadata={
            "model_version": "6.0.0",
            "canonical_scale": "India Official Annual SRS-Harmonized IMR (per 1,000 live births)",
            "supported_years": [MIN_SUPPORTED_YEAR, MAX_SUPPORTED_YEAR],
            "nfhs4_start_year": NFHS4_START_YEAR,
            "h1_winner": h1_win_name,
            "h2_winner": h2_win_name,
            "long_horizon_engine": "UN_IGME_B3_LevelAdaptive_RegionalPeers_TheilSen_WeightedNFHS_v6",
            "policy_engine": "LOSOCV_AnscombeSqrt_Monotone_Ridge_12Levers_v6",
            "structural_state_winner": struct_win_name,
            "structural_district_winner": "Unified_District_Ensemble_SVR_v6",
            "conformal_pi_mode": "Heteroscedastic_Sqrt_Conformal_NearTerm_LogExcess_LongHorizon",
            "n_states_covered": len(ALL_INDIA_STATES_36),
            "n_districts_covered": int(len(district_n6)),
        },
    )

    if save_models:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        for stale in (
            "fusion_imr_model.joblib",
            "state_imr_model.joblib",
            "state_imr_nfhs4_temporal_model.joblib",
            "state_u5mr_model.joblib",
            "district_imr_model.joblib",
        ):
            stale_path = MODELS_DIR / stale
            if stale_path.exists():
                stale_path.unlink()
        unified_model._stratum_cache = {}
        joblib.dump(unified_model, UNIFIED_MODEL_PATH, compress=3)

    return {
        "unified_model": unified_model,
        "h1_comparison_df": h1_comp_df,
        "h2_comparison_df": h2_comp_df,
        "structural_comparison_df": struct_comp_df,
        "backtest_2024_all34_df": backtest_2024_all34,
        "backtest_2024_h2_df": backtest_2024_h2_df,
        "long_horizon_eval": long_horizon_eval,
        "policy_engine_metrics": policy_engine.fit_metrics,
        "h1_winner_name": h1_win_name,
        "h2_winner_name": h2_win_name,
        "struct_winner_name": struct_win_name,
        "h1_oot_2024_major22": h1_win_row_dict,
        "h1_loso_major22": h1_loso_major,
        "h1_loso_all34": h1_loso_all,
        "h2_oot_2024_major22": h2_win_row_dict,
        "oot_2024_all34_combined": oot_2024_all34_metrics,
        "oot_2024_major22_pi_coverage_90": round(oot_2024_major22_pi_cov, 4),
        "oot_2024_all34_pi_coverage_90": round(oot_2024_all34_pi_cov, 4),
        "oot_2024_h2_major22_pi_coverage_90": round(oot_2024_h2_pi_cov_maj, 4),
        "struct_oot_2024_row": struct_comp_df[struct_comp_df["model"] == struct_win_name].iloc[0].to_dict(),
        "dist_oot_2024_all34": dist_oot_all34,
        "dist_oot_2024_maj22": dist_oot_maj22,
        "importance_df": importance_df,
        "partial_dependence": pd_curves,
        "structural_panel_df": struct_df,
    }


def load_unified_model(path: Path = UNIFIED_MODEL_PATH) -> UnifiedIMRModel:
    """Load the serialized UnifiedIMRModel from disk."""
    return joblib.load(path)
