"""Single Unified Indian IMR Model (2015-2026) fusing NFHS-4/5/6 health indicators with SRS vital registration."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.impute import SimpleImputer
from sklearn.inspection import partial_dependence, permutation_importance
from sklearn.linear_model import BayesianRidge, ElasticNet, HuberRegressor, QuantileRegressor, Ridge
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from imr_predictor.config import (
    ALL_INDIA_STATES_36,
    DISTRICT_BASE_FEATURES,
    DISTRICT_MODEL_FEATURES,
    FUSION_CORE_FEATURES,
    FUSION_NFHS_FEATURES,
    MAX_SUPPORTED_YEAR,
    MIN_SUPPORTED_YEAR,
    MODELS_DIR,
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
    WeightedFusionEnsemble,
    WeightedTargetModel,
    _compute_fusion_eval_metrics,
    _fit_fusion_est,
    _fit_with_weight,
    _regression_metrics,
    build_fusion_candidates,
    compute_conformal_quantile,
    compute_local_attributions,
)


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


def _struct_sample_weights(df: pd.DataFrame) -> np.ndarray:
    """Population-log weights reducing tiny-UT variance while preserving cross-state diversity."""
    w = df["state"].map(lambda s: np.log1p(float(STATE_POP_MILLIONS.get(s, 1.0))) + 0.5).to_numpy(dtype=float)
    return w / np.mean(w)


def _build_structural_candidates(random_state: int = 42) -> dict[str, Any]:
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
    struct_ens = ClippedBlender(
        estimators=[
            ("r60_sq", clone(r60_sq)),
            ("en_sq", clone(en_sq)),
            ("r60_lg", clone(r60_lg)),
            ("hub_sq", clone(hub_sq)),
        ],
        weights=[0.25, 0.35, 0.20, 0.20],
    )
    return {
        "Unified_Structural_Ensemble": struct_ens,
        "ElasticNet_Sqrt": en_sq,
        "Ridge60_Sqrt": r60_sq,
        "Ridge80_Sqrt": r80_sq,
        "Ridge60_Log": r60_lg,
        "Huber_Sqrt": hub_sq,
        "BayesianRidge_Sqrt": bayes_sq,
    }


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
            m = clone(est)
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
    """ONE single unified IMR predictor for all of India (36 States/UTs, 714 Districts, Total/Rural/Urban, 2015-2026).

    All predictions—across states, districts, urban/rural strata, years before 2027, policy simulations,
    and custom external health CSVs—operate on ONE canonical scale: India's official annual SRS-harmonized IMR
    (infant deaths per 1,000 live births).
    """

    _estimator_type = "regressor"

    def __init__(
        self,
        structural_state_core: Any = None,
        structural_district_core: Any = None,
        dynamic_h1_refiner: Any = None,
        dynamic_h2_refiner: Any = None,
        dynamic_h1_oot_2024: Any = None,
        dynamic_h2_oot_2024: Any = None,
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
        conformal_q90: dict[str, float] | None = None,
        model_metadata: dict[str, Any] | None = None,
    ):
        self.structural_state_core = structural_state_core
        self.structural_district_core = structural_district_core
        self.dynamic_h1_refiner = dynamic_h1_refiner
        self.dynamic_h2_refiner = dynamic_h2_refiner
        self.dynamic_h1_oot_2024 = dynamic_h1_oot_2024
        self.dynamic_h2_oot_2024 = dynamic_h2_oot_2024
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
        self.conformal_q90 = conformal_q90 or {}
        self.model_metadata = model_metadata or {}

        self._state_lookup_ci: dict[str, str] = {}
        for s in ALL_INDIA_STATES_36 + ["India"]:
            self._state_lookup_ci[s.lower()] = s

    # --- Internal Helpers ---

    def _validate_year(self, year: int) -> int:
        yr = int(year)
        if yr < MIN_SUPPORTED_YEAR or yr > MAX_SUPPORTED_YEAR:
            raise ValueError(
                f"Year {yr} is outside the verified unified model range "
                f"[{MIN_SUPPORTED_YEAR}, {MAX_SUPPORTED_YEAR}] (strictly before 2027)."
            )
        return yr

    def _resolve_state(self, state: str) -> str:
        raw = canonicalize_state_name(str(state).strip())
        if raw in self._state_lookup_ci.values():
            return raw
        low = raw.lower()
        if low in self._state_lookup_ci:
            return self._state_lookup_ci[low]
        # Substring fallback if unambiguous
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
        """Pick causally aligned NFHS round for (state, year), falling back cleanly for Manipur/Ladakh."""
        if year >= 2023:
            order = ("NFHS-6", "NFHS-5", "NFHS-4")
        elif year >= 2019:
            order = ("NFHS-5", "NFHS-6", "NFHS-4")
        else:
            order = ("NFHS-4", "NFHS-5", "NFHS-6")
        for rd in order:
            if (state, rd, area) in self.state_profiles:
                return rd
        for rd in order:
            if (state, rd, "Total") in self.state_profiles:
                return rd
        # Ladakh 2015-2018 fallback to Jammu and Kashmir NFHS-4 if needed
        if state == "Ladakh":
            return "NFHS-5"
        raise KeyError(f"No NFHS profile found for state={state}, year={year}, area={area}")

    def _get_state_profile_df(self, state: str, year: int, area: str = "Total") -> tuple[pd.DataFrame, str]:
        rd = self._nfhs_round_for_year(state, year, area)
        prof = self.state_profiles.get((state, rd, area))
        if prof is None:
            prof = self.state_profiles[(state, rd, "Total")]
        row = dict(prof)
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
        """Predict canonical Total IMR for a single State/UT (excluding India) at any year in [2015, 2026]."""
        prof_df, rd = self._get_state_profile_df(state, year, area="Total")
        hist_map = self.srs_history.get(state, {})
        official_srs = hist_map.get(year, np.nan)
        is_major = state in self.major_22_states

        # Strictly pre-target SRS observations (hy < year, hy <= 2024)
        prior_yrs = sorted(hy for hy in hist_map if hy < year and hy <= 2024 and pd.notna(hist_map[hy]))
        prior_vals = [float(hist_map[hy]) for hy in prior_yrs]

        # Special handling for Manipur (not in NFHS-6, official SRS 2023-24 = 2.0)
        if state == "Manipur":
            s_pt, _, _ = self._predict_struct_with_pi(prof_df)
            q_m = float(self.conformal_q90.get("h2_all", 4.5))
            if year >= 2023:
                # Anchor smoothly to official SRS 2023-24 (2.0) with gentle post-2024 stabilization
                base_24 = float(hist_map.get(2024, 2.0))
                pred = max(base_24 * (0.97 ** max(year - 2024, 0)), 1.5)
                mode = "Unified SRS-Anchored (Manipur)"
                low = max(pred - min(q_m, pred * 0.7), 0.5)
                high = pred + q_m
            else:
                # Historical pre-2023 structural estimate scaled gently toward Manipur's low-mortality SRS baseline
                pred = float(np.clip(s_pt[0] * 0.35 + 2.0 * 0.65, 2.0, 25.0))
                mode = "Unified Structural-Anchored (Manipur)"
                low = max(pred - q_m, 0.5)
                high = pred + q_m
            return {
                "state": state,
                "area": "Total",
                "year": year,
                "pred_imr": round(float(pred), 2),
                "lower_90": round(float(low), 2),
                "upper_90": round(float(high), 2),
                "risk_tier": assign_risk_tier(float(pred)),
                "mode_used": mode,
                "nfhs_round_used": rd,
                "official_srs_imr": round(float(official_srs), 2) if pd.notna(official_srs) else np.nan,
                "is_major_state": is_major,
            }

        # Standard 34 SRS states with strictly pre-target lags -> Dynamic h=1 or h=2 Refiner
        if len(prior_yrs) >= 1:
            gap = year - prior_yrs[-1]
            if gap == 1:
                lag_feats = _compute_causal_lag_features(prior_yrs, prior_vals, year)
                dyn_row = {**lag_feats}
                for c in FUSION_NFHS_FEATURES:
                    dyn_row[c] = float(prof_df[c].iloc[0]) if c in prof_df.columns and pd.notna(prof_df[c].iloc[0]) else np.nan
                X_dyn = pd.DataFrame([dyn_row])[self.dynamic_feature_names]

                # For 2024 specifically, use the strictly <=2023 OOT model so 2024 has zero label peeking!
                mdl = self.dynamic_h1_oot_2024 if (year == 2024 and self.dynamic_h1_oot_2024 is not None) else self.dynamic_h1_refiner
                pred = float(np.clip(mdl.predict(X_dyn)[0], 0.5, None))
                q90 = float(self.conformal_q90.get("h1_major" if is_major else "h1_all", 2.0))
                mode = "Unified Dynamic (h=1, NFHS+SRS)"
                return {
                    "state": state,
                    "area": "Total",
                    "year": year,
                    "pred_imr": round(pred, 2),
                    "lower_90": round(max(pred - q90, 0.0), 2),
                    "upper_90": round(pred + q90, 2),
                    "risk_tier": assign_risk_tier(pred),
                    "mode_used": mode,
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

                mdl = self.dynamic_h2_oot_2024 if (year == 2024 and self.dynamic_h2_oot_2024 is not None) else self.dynamic_h2_refiner
                pred = float(np.clip(mdl.predict(X_dyn)[0], 0.5, None))
                q90 = float(self.conformal_q90.get("h2_major" if is_major else "h2_all", 3.2))
                mode = "Unified Dynamic (h=2, NFHS+SRS)"
                return {
                    "state": state,
                    "area": "Total",
                    "year": year,
                    "pred_imr": round(pred, 2),
                    "lower_90": round(max(pred - q90, 0.0), 2),
                    "upper_90": round(pred + q90, 2),
                    "risk_tier": assign_risk_tier(pred),
                    "mode_used": mode,
                    "nfhs_round_used": rd,
                    "official_srs_imr": round(float(official_srs), 2) if pd.notna(official_srs) else np.nan,
                    "is_major_state": is_major,
                }

        # Zero-lag fallback (e.g., year == 2015 or Ladakh with no SRS panel) -> Structural Core on exact same scale!
        pts, lows, highs = self._predict_struct_with_pi(prof_df)
        pred = float(pts[0])
        low = float(lows[0])
        high = float(highs[0])
        # Apply gentle demographic improvement for post-2024 Ladakh only (consistent with India ~3%/yr trend)
        if state == "Ladakh" and year > 2024:
            factor = 0.965 ** (year - 2024)
            pred *= factor
            low = max(pred - (pts[0] - lows[0]), 0.0)
            high = pred + (highs[0] - pts[0])
        return {
            "state": state,
            "area": "Total",
            "year": year,
            "pred_imr": round(pred, 2),
            "lower_90": round(low, 2),
            "upper_90": round(high, 2),
            "risk_tier": assign_risk_tier(pred),
            "mode_used": "Unified Structural Core (0-Lag NFHS)",
            "nfhs_round_used": rd,
            "official_srs_imr": round(float(official_srs), 2) if pd.notna(official_srs) else np.nan,
            "is_major_state": is_major,
        }

    def _predict_state_stratum(self, state: str, year: int, area: str) -> dict[str, Any]:
        """Predict canonical IMR for any (state, year, area) including All-India bottom-up aggregation."""
        if state == "India":
            # Hierarchical bottom-up live-birth-weighted aggregation across all 36 States/UTs
            preds, lows, highs, weights = [], [], [], []
            for st in ALL_INDIA_STATES_36:
                res = self._predict_state_stratum(st, year, area)
                prof_df, _ = self._get_state_profile_df(st, year, area="Total")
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
                "lower_90": round(max(l_ind, 0.0), 2),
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

        # Reconcile Rural/Urban multiplicatively using the unified structural core
        prof_tot, rd = self._get_state_profile_df(state, year, area="Total")
        prof_area, _ = self._get_state_profile_df(state, year, area=area)
        s_tot = float(np.clip(self.structural_state_core.predict(prof_tot[self.state_feature_names])[0], 1.0, None))
        s_area = float(np.clip(self.structural_state_core.predict(prof_area[self.state_feature_names])[0], 0.5, None))
        ratio = float(np.clip(s_area / s_tot, 0.50, 1.65))

        pred_a = max(tot_res["pred_imr"] * ratio, 0.5)
        half_low = max(tot_res["pred_imr"] - tot_res["lower_90"], 0.8) * max(ratio, 0.75)
        half_high = max(tot_res["upper_90"] - tot_res["pred_imr"], 0.8) * max(ratio, 0.75)
        return {
            "state": state,
            "area": area,
            "year": year,
            "pred_imr": round(pred_a, 2),
            "lower_90": round(max(pred_a - half_low, 0.0), 2),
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
        """Predict canonical IMR for any Indian State/UT, Area, or District for any year in [2015, 2026]."""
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
            ratio = float(ratio_map.get((st_name, dist_name), 1.0))

            pred_d = max(parent["pred_imr"] * ratio, 0.5)
            q_parent = max(parent["upper_90"] - parent["pred_imr"], 1.0)
            q_dist_extra = float(self.conformal_q90.get("dist_ecological", 2.5))
            half_w = float(np.sqrt(q_parent**2 + (0.65 * q_dist_extra) ** 2))
            rel = _assign_reliability(float(row["small_sample_flag_ratio"]), int(row["missing_feature_count"]))
            return {
                "state": st_name,
                "district": dist_name,
                "area": "Total",
                "year": yr,
                "pred_imr": round(pred_d, 2),
                "lower_90": round(max(pred_d - half_w, 0.0), 2),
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
        years: list[int] | range = range(MIN_SUPPORTED_YEAR, MAX_SUPPORTED_YEAR + 1),
        area: str = "Total",
    ) -> pd.DataFrame:
        """Predict canonical IMR trajectory for one State/UT (or India) across selected years (< 2027)."""
        st_name = self._resolve_state(state)
        ar = self._resolve_area(area)
        rows = [self._predict_state_stratum(st_name, self._validate_year(y), ar) for y in years]
        return pd.DataFrame(rows)

    def predict_all_states(
        self,
        years: list[int] | range = range(MIN_SUPPORTED_YEAR, MAX_SUPPORTED_YEAR + 1),
        areas: tuple[str, ...] = ("Total",),
        include_india: bool = True,
    ) -> pd.DataFrame:
        """Predict unified canonical IMR across all 36 States/UTs (+ India) for any years in [2015, 2026]."""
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
        """Predict unified, parent-state-reconciled IMR for all 714 Indian districts at any year in [2015, 2026]."""
        yr = self._validate_year(year)
        if self.district_n6_df is None:
            raise RuntimeError("District profiles are not attached to this UnifiedIMRModel.")

        # Precompute parent state predictions for all states once
        parent_map = {st: self._predict_state_stratum(st, yr, "Total") for st in ALL_INDIA_STATES_36}
        parent_2020_map = {st: self._predict_state_stratum(st, 2020, "Total") for st in ALL_INDIA_STATES_36}
        q_dist_extra = float(self.conformal_q90.get("dist_ecological", 2.5))

        rows: list[dict[str, Any]] = []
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

        for _, r in d6.iterrows():
            st = str(r["state"])
            dist = str(r["district"])
            par = parent_map[st]
            use_n5 = (yr <= 2022) and n5_valid_map.get((st, dist), False) and ((st, dist) in self.district_n5_ratios)
            ratio = float(self.district_n5_ratios[(st, dist)] if use_n5 else self.district_n6_ratios.get((st, dist), 1.0))

            pred_d = max(par["pred_imr"] * ratio, 0.5)
            q_par = max(par["upper_90"] - par["pred_imr"], 1.0)
            half_w = float(np.sqrt(q_par**2 + (0.65 * q_dist_extra) ** 2))

            # 2020 (NFHS-5) unified canonical baseline for longitudinal district comparison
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
                "imr_lower90": round(max(pred_d - half_w, 0.0), 2),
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
            }
            for c in key_dist_cols:
                if c in d6.columns:
                    item[c] = round(float(r[c]), 1) if pd.notna(r[c]) else np.nan
            rows.append(item)

        return pd.DataFrame(rows).sort_values("unified_est_imr", ascending=False).reset_index(drop=True)

    def simulate_policy(
        self,
        state: str,
        overrides: dict[str, float],
        year: int = 2024,
        area: str = "Total",
        compute_shapley: bool = True,
        n_samples: int = 40,
    ) -> dict[str, Any]:
        """Simulate targeted health/nutrition/education policy interventions anchored to the unified baseline IMR."""
        yr = self._validate_year(year)
        st_name = self._resolve_state(state)
        ar = self._resolve_area(area)

        base_res = self._predict_state_stratum(st_name, yr, ar)
        base_df, rd = self._get_state_profile_df(st_name, yr, ar)

        # Fill missing baseline features from structural reference medians before simulating
        ref_meds = self.X_ref_state.median() if self.X_ref_state is not None else pd.Series(dtype=float)
        sim_df = base_df.copy()
        for feat, val in overrides.items():
            sim_df[feat] = float(val)
        sim_df = add_engineered_features(sim_df, include_tfr=True)

        for df_curr in (base_df, sim_df):
            for c in self.state_feature_names:
                if c not in df_curr.columns or pd.isna(df_curr[c].iloc[0]):
                    df_curr[c] = float(ref_meds.get(c, 0.0))

        base_X = base_df[self.state_feature_names]
        sim_X = sim_df[self.state_feature_names]

        f_base = float(np.clip(self.structural_state_core.predict(base_X)[0], 0.5, None))
        f_sim = float(np.clip(self.structural_state_core.predict(sim_X)[0], 0.5, None))
        delta_imr = f_sim - f_base

        base_imr = float(base_res["pred_imr"])
        sim_imr = float(max(base_imr + delta_imr, 0.5))
        half_low = max(base_imr - float(base_res["lower_90"]), 0.8)
        half_high = max(float(base_res["upper_90"]) - base_imr, 0.8)
        sim_low = max(sim_imr - half_low, 0.0)
        sim_high = sim_imr + half_high

        diff_contribs: dict[str, float] = {}
        if compute_shapley and self.X_ref_state is not None and abs(delta_imr) > 1e-6:
            _, _, bc = compute_local_attributions(
                self.structural_state_core, self.X_ref_state, base_X, self.state_feature_names, n_samples=n_samples, seed=42
            )
            _, _, sc = compute_local_attributions(
                self.structural_state_core, self.X_ref_state, sim_X, self.state_feature_names, n_samples=n_samples, seed=42
            )
            exclude = {"is_rural", "is_urban"}
            raw_diff = {k: sc[k] - bc[k] for k in self.state_feature_names if k not in exclude and abs(sc[k] - bc[k]) > 1e-4}
            # Exact additivity renormalization onto delta_imr so waterfall closes cleanly
            s_raw = sum(raw_diff.values())
            abs_sum = sum(abs(v) for v in raw_diff.values())
            if abs_sum > 1e-9:
                diff_contribs = {
                    k: round(v + (delta_imr - s_raw) * (abs(v) / abs_sum), 4) for k, v in raw_diff.items()
                }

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
            "delta_imr": round(sim_imr - base_imr, 2),
            "lives_saved_per_100k": round(max(base_imr - sim_imr, 0.0) * 100.0, 0),
            "attributions": diff_contribs,
        }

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

        # Determine whether full state structural core or district-compatible structural core fits schema better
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
            lows = np.clip(pts - qd, 0.0, None)
            highs = pts + qd
            mode_label = "Unified Structural Core (Compact/District Schema, 0-Lag)"

        modes = [mode_label] * len(work)

        # Optionally upgrade known Indian State/UT rows with causal pre-target SRS history when requested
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
        """Sklearn compatibility hook for the structural core."""
        if self.structural_state_core is None:
            self.structural_state_core = _build_structural_candidates()["Unified_Structural_Ensemble"]
        _fit_with_weight(self.structural_state_core, X[self.state_feature_names], y, sample_weight=sample_weight)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Standard sklearn predict() interface routing through the canonical structural core."""
        if all(c in X.columns for c in self.state_feature_names):
            return np.clip(self.structural_state_core.predict(X[self.state_feature_names]), 0.5, None)
        return np.clip(self.structural_district_core.predict(X[self.district_feature_names]), 0.5, None)


def _eval_h1_causal_cv(
    h1_df: pd.DataFrame,
    cols: list[str],
    est: Any | None,
    cv_years: tuple[int, ...] = (2021, 2022, 2023),
) -> dict[str, float]:
    """Strictly causal expanding-window rolling CV (< 2024) on Major-22 for h=1."""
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
    """Strictly causal rolling CV (< 2024) on Major-22 for h=2 (training labels strictly <= vy - 2 when possible)."""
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
    """Compute OOF permutation importance on canonical SRS-harmonized IMR across State GroupKFold."""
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
    srs_ref_path: Path = SRS_REFERENCE_CSV,
    save_models: bool = True,
    random_state: int = 42,
) -> dict[str, Any]:
    """Train, strictly out-of-time validate, calibrate, and export the ONE UnifiedIMRModel."""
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
        # Baseline 1: Naive Persistence
        yp_n = np.clip(te1["imr_lag1"].to_numpy(dtype=float), 0.0, None)
        h1_rows.append({"model": "Naive_Persistence", **_eval_h1_causal_cv(h1_df, ["imr_lag1"], None), **_compute_fusion_eval_metrics(y_te1, yp_n, pw_te1)})

        # Baseline 2: Lag-Only AR(2)
        ar2 = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("m", HuberRegressor(alpha=3.0, epsilon=1.25, max_iter=3000))])
        ar2.fit(tr1[ar2_cols], y_tr1, m__sample_weight=sw_tr1)
        yp_a = np.clip(ar2.predict(te1[ar2_cols]), 0.0, None)
        h1_rows.append({"model": "LagOnly_AR2", **_eval_h1_causal_cv(h1_df, ar2_cols, ar2), **_compute_fusion_eval_metrics(y_te1, yp_a, pw_te1)})

        h1_cands = build_fusion_candidates(random_state=random_state)
        for mname, est in h1_cands.items():
            cv_m = _eval_h1_causal_cv(h1_df, fcols, est)
            fitted = _fit_fusion_est(est, tr1[fcols], y_tr1, sw_tr1)
            yp = np.clip(fitted.predict(te1[fcols]), 0.0, None)
            h1_oot_models[mname] = fitted
            h1_oot_preds[mname] = yp
            h1_rows.append({"model": mname, **cv_m, **_compute_fusion_eval_metrics(y_te1, yp, pw_te1)})

    h1_comp_df = pd.DataFrame(h1_rows).sort_values(["causal_cv_score", "unwt_wape_acc_pct"], ascending=False).reset_index(drop=True)
    h1_ml_comp = h1_comp_df[~h1_comp_df["model"].isin(["Naive_Persistence", "LagOnly_AR2"])].reset_index(drop=True)
    h1_win_name = str(h1_ml_comp.iloc[0]["model"])
    h1_win_est = h1_cands[h1_win_name]
    h1_oot_2024_model = h1_oot_models[h1_win_name]

    # LOSO CV on full 2018-2024 h=1 panel for conformal PI calibration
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
    h1_loso_major = _compute_fusion_eval_metrics(y_h1_full[m22_h1], oof_h1[m22_h1], pw_h1_full[m22_h1])
    h1_loso_all = _compute_fusion_eval_metrics(y_h1_full, oof_h1, pw_h1_full)

    # =========================================================================
    # 2. DYNAMIC h=2 REFINER (Strictly Causal <=2022 Train -> Untouched 2024 Test)
    # =========================================================================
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

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # Baseline: 2-year Naive Persistence (y_{t-2})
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

    h2_comp_df = pd.DataFrame(h2_rows).sort_values(["causal_cv_score", "unwt_wape_acc_pct"], ascending=False).reset_index(drop=True)
    h2_ml_comp = h2_comp_df[h2_comp_df["model"] != "Naive_2Yr_Persistence"].reset_index(drop=True)
    top_h2_cv = float(h2_ml_comp.iloc[0]["causal_cv_score"])
    h2_ens_rows = h2_ml_comp[h2_ml_comp["model"] == "Unified_H2_Ensemble"]
    if not h2_ens_rows.empty and float(h2_ens_rows.iloc[0]["causal_cv_score"]) >= top_h2_cv - 1.0:
        h2_win_name = "Unified_H2_Ensemble"
    else:
        h2_win_name = str(h2_ml_comp.iloc[0]["model"])
    h2_win_est = h2_cands[h2_win_name]
    h2_oot_2024_model = h2_oot_models[h2_win_name]
    h2_win_row_dict = h2_ml_comp[h2_ml_comp["model"] == h2_win_name].iloc[0].to_dict()

    # LOSO CV on full 2019-2024 h=2 panel for conformal PI calibration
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
            oof_h2[va_i] = np.clip(mf.predict(h2_df[fcols].iloc[va_i]), 0.0, None)
        h2_final_model = clone(h2_win_est)
        _fit_with_weight(h2_final_model, h2_df[fcols], y_h2_full, sample_weight=sw_h2_full)

    q90_h2_major = compute_conformal_quantile(np.abs(y_h2_full[m22_h2] - oof_h2[m22_h2]), alpha=0.10)
    q90_h2_all = compute_conformal_quantile(np.abs(y_h2_full - oof_h2), alpha=0.10)

    # Combined ALL-34 Strictly Out-of-Time 2024 Backtest (h=1 for Major-22 + h=2 for Smaller-12)
    yp1_24 = h1_oot_preds[h1_win_name]
    bt1 = pd.DataFrame(
        {
            "state": te1["state"],
            "is_major_state": True,
            "horizon_used": 1,
            "prior_srs_imr": te1["imr_lag1"],
            "actual_2024_imr": y_te1,
            "pred_2024_imr": np.round(yp1_24, 2),
            "lower_90": np.round(np.clip(yp1_24 - q90_h1_major, 0.0, None), 2),
            "upper_90": np.round(yp1_24 + q90_h1_major, 2),
            "residual": np.round(yp1_24 - y_te1, 2),
            "abs_error": np.round(np.abs(yp1_24 - y_te1), 2),
            "pop_m": pw_te1,
        }
    )
    small_mask2 = ~m22_te2
    yp2_small = h2_oot_preds[h2_win_name][small_mask2]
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
            "lower_90": np.round(np.clip(yp2_small - q90_h2_all, 0.0, None), 2),
            "upper_90": np.round(yp2_small + q90_h2_all, 2),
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

    # Full h=2 2024 backtest table (all 34 states via h=2, directly validating 2026!)
    yp2_all = h2_oot_preds[h2_win_name]
    q90_vec2 = np.where(m22_te2, q90_h2_major, q90_h2_all)
    backtest_2024_h2_df = pd.DataFrame(
        {
            "state": te2["state"],
            "is_major_state": m22_te2,
            "srs_2022": te2["imr_lag1"],
            "actual_2024_imr": y_te2,
            "pred_2024_h2_imr": np.round(yp2_all, 2),
            "lower_90": np.round(np.clip(yp2_all - q90_vec2, 0.0, None), 2),
            "upper_90": np.round(yp2_all + q90_vec2, 2),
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
            # 5-fold GroupKFold on pre-2023 canonical panel (zero peeking at 2024!)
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

            # Strictly out-of-time Train <= 2022 -> Test Unseen 2024 (Zero Lags!)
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
                    "gkf_selection_score": round(0.5 * gkf_m["unwt_wape_acc_pct"] + 0.5 * gkf_m["unwt_r2_pct"], 2),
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
    # Use Unified_Structural_Ensemble if within 1.5 pts of top pre-2023 GKF score for smoother policy response
    top_gkf_score = float(struct_comp_df.iloc[0]["gkf_selection_score"])
    ens_row = struct_comp_df[struct_comp_df["model"] == "Unified_Structural_Ensemble"].iloc[0]
    if float(ens_row["gkf_selection_score"]) >= top_gkf_score - 1.5:
        struct_win_name = "Unified_Structural_Ensemble"
    else:
        struct_win_name = str(struct_comp_df.iloc[0]["model"])
    struct_win_est = struct_cands[struct_win_name]

    # Refit winning structural state core on full canonical 2015-2024 Total+RU panel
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

    dist_est_proto = WeightedTargetModel(
        ElasticNet(alpha=0.08, l1_ratio=0.35, max_iter=3500, random_state=random_state),
        target_transform="sqrt",
    )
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

        # GroupKFold OOF for district structural conformal quantile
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
    # 6. BUILD BUILT-IN KNOWLEDGE TABLES & PRECOMPUTED DISTRICT RATIOS
    # =========================================================================
    state_profiles: dict[tuple[str, str, str], dict[str, float]] = {}
    for _, r in panel_df.iterrows():
        rd = str(r["round"])
        if rd not in {"NFHS-4", "NFHS-5", "NFHS-6"}:
            continue
        st = str(r["state"])
        ar = str(r["area"])
        prof = {c: (float(r[c]) if pd.notna(r[c]) else np.nan) for c in STATE_BASE_FEATURES if c in panel_df.columns}
        state_profiles[(st, rd, ar)] = prof

    srs_df = pd.read_csv(srs_panel_path)
    srs_df["state"] = srs_df["state"].map(canonicalize_state_name)
    srs_ref = pd.read_csv(srs_ref_path)
    srs_ref["state"] = srs_ref["state"].map(canonicalize_state_name)

    srs_history: dict[str, dict[int, float]] = {}
    major_22_states: set[str] = set()
    for _, r in srs_df.iterrows():
        st = str(r["state"])
        if pd.notna(r.get("y2023")):
            major_22_states.add(st)
        srs_history[st] = {yr: float(r[f"y{yr}"]) for yr in range(2015, 2025) if f"y{yr}" in r.index and pd.notna(r[f"y{yr}"])}
    # Add Manipur & India 2024 SRS references
    for _, r in srs_ref.iterrows():
        st = str(r["state"])
        if st in {"Manipur", "India"} and pd.notna(r["srs_reference_imr"]):
            srs_history.setdefault(st, {})[2024] = float(r["srs_reference_imr"])

    # Compute exact parent-state-normalized ecological ratios for all 714 districts (NFHS-6 and NFHS-5)
    def _compute_district_ratios(d_df: pd.DataFrame) -> dict[tuple[str, str], float]:
        raw_scores = np.clip(dist_final_model.predict(d_df[d_feats]), 1.0, None)
        tmp = pd.DataFrame({"state": d_df["state"], "district": d_df["district"], "raw": raw_scores})
        ratios: dict[tuple[str, str], float] = {}
        for st, grp in tmp.groupby("state"):
            st_mean = max(float(grp["raw"].mean()), 1.0)
            clipped = np.clip(grp["raw"].to_numpy(dtype=float) / st_mean, 0.45, 2.00)
            # Re-normalize so arithmetic mean of districts in state == 1.000 exactly!
            normed = clipped / max(float(np.mean(clipped)), 1e-6)
            for dist_name, rv in zip(grp["district"].tolist(), normed.tolist()):
                ratios[(str(st), str(dist_name))] = float(rv)
        return ratios

    dist_n6_ratios = _compute_district_ratios(district_n6)
    dist_n5_ratios = _compute_district_ratios(district_n5)

    # Precompute top risk driver per district using canonical log elasticity
    X_ref_dist = struct_tot_d[d_feats].copy()
    ref_means_d = X_ref_dist[DISTRICT_BASE_FEATURES].mean()
    ref_stds_d = X_ref_dist[DISTRICT_BASE_FEATURES].std().replace(0.0, 1.0)
    elast_map = dict(zip(importance_df["feature"], importance_df["log_std_coef"]))
    dist_top_drivers: dict[tuple[str, str], str] = {}
    for _, row in district_n6.iterrows():
        best_feat = "N/A"
        best_score = -np.inf
        for feat in DISTRICT_BASE_FEATURES:
            val = row[feat]
            if pd.isna(val):
                continue
            z = (float(val) - float(ref_means_d[feat])) / float(ref_stds_d[feat])
            sc = z * float(elast_map.get(feat, 0.0))
            if sc > best_score:
                best_score = sc
                best_feat = feat
        dist_top_drivers[(str(row["state"]), str(row["district"]))] = best_feat

    # Assemble ONE single UnifiedIMRModel object
    unified_model = UnifiedIMRModel(
        structural_state_core=struct_final_model,
        structural_district_core=dist_final_model,
        dynamic_h1_refiner=h1_final_model,
        dynamic_h2_refiner=h2_final_model,
        dynamic_h1_oot_2024=h1_oot_2024_model,
        dynamic_h2_oot_2024=h2_oot_2024_model,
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
        conformal_q90={
            "h1_major": float(q90_h1_major),
            "h1_all": float(q90_h1_all),
            "h2_major": float(q90_h2_major),
            "h2_all": float(q90_h2_all),
            "struct_state": float(q90_struct_state),
            "struct_district": float(q90_struct_dist),
            "dist_ecological": float(min(q90_struct_dist * 0.55, 3.0)),
        },
        model_metadata={
            "canonical_scale": "India Official Annual SRS-Harmonized IMR (per 1,000 live births)",
            "supported_years": [MIN_SUPPORTED_YEAR, MAX_SUPPORTED_YEAR],
            "h1_winner": h1_win_name,
            "h2_winner": h2_win_name,
            "structural_state_winner": struct_win_name,
            "structural_district_winner": "ElasticNet_Sqrt",
            "n_states_covered": len(ALL_INDIA_STATES_36),
            "n_districts_covered": int(len(district_n6)),
        },
    )

    if save_models:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        # Clean legacy separate model artifacts so ONLY ONE unified model exists in outputs/models/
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
        joblib.dump(unified_model, UNIFIED_MODEL_PATH)

    return {
        "unified_model": unified_model,
        "h1_comparison_df": h1_comp_df,
        "h2_comparison_df": h2_comp_df,
        "structural_comparison_df": struct_comp_df,
        "backtest_2024_all34_df": backtest_2024_all34,
        "backtest_2024_h2_df": backtest_2024_h2_df,
        "h1_winner_name": h1_win_name,
        "h2_winner_name": h2_win_name,
        "struct_winner_name": struct_win_name,
        "h1_oot_2024_major22": h1_ml_comp.iloc[0].to_dict(),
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
    }


def load_unified_model(path: Path = UNIFIED_MODEL_PATH) -> UnifiedIMRModel:
    """Load the serialized UnifiedIMRModel from disk."""
    return joblib.load(path)
