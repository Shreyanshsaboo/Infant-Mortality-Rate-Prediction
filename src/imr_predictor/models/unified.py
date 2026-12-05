"""Unified Indian Child Mortality Platform Facade (v7.0) with Coherent NMR/IMR/U5MR & Decoupled Bundle IO."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin

from imr_predictor.config import (
    ALL_INDIA_STATES_36,
    DISTRICT_MODEL_FEATURES,
    FUSION_CORE_FEATURES,
    FUSION_NFHS_FEATURES,
    IMR_MILESTONE_THRESHOLDS,
    MAX_SUPPORTED_YEAR,
    MIN_SUPPORTED_YEAR,
    MODEL_VERSION,
    NFHS4_START_YEAR,
    POLICY_LEVER_DIRECTIONS,
    POLICY_LEVERS,
    POLICY_PRESETS,
    SCENARIO_PROFILES,
    SDG32_NMR_TARGET,
    SDG32_U5MR_TARGET,
    STATE_CLEAN_BASE_FEATURES,
    STATE_MODEL_FEATURES,
    UNIFIED_BUNDLE_DIR,
    assign_risk_tier,
    canonicalize_state_name,
    project_state_annual_births_thousands,
    project_state_population_millions,
)
from imr_predictor.data_pipeline import (
    _compute_causal_lag_features,
    add_engineered_features,
    contemporaneous_nfhs_round,
    latest_released_nfhs_round,
)
from imr_predictor.modeling import (
    compute_local_attributions,
    fit_with_weight,
    sqrt_conformal_interval,
)
from imr_predictor.models.demographic import (
    CoherentMortalitySchedule,
    HierarchicalStateSpaceB3,
    smooth_anchor_at_t0,
    smooth_srs_state_space,
)
from imr_predictor.models.policy import MonotonePolicyEngine
from imr_predictor.models.structural import build_structural_candidates
from imr_predictor.reporting.policy_brief import (
    generate_state_policy_brief_markdown,
    generate_state_policy_brief_pdf_bytes,
)


def _assign_reliability(small_sample_ratio: float, missing_count: int) -> str:
    if small_sample_ratio <= 0.10 and missing_count <= 2:
        return "High"
    if small_sample_ratio <= 0.25 and missing_count <= 6:
        return "Moderate"
    return "Low (Small-Sample / Imputed)"


def _json_sanitize(obj: Any) -> Any:
    """Recursively convert numpy/pandas/Path objects into pure JSON-safe values."""
    if isinstance(obj, dict):
        return {str(k): _json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_json_sanitize(v) for v in obj]
    if isinstance(obj, pd.DataFrame):
        return obj.to_dict(orient="records")
    if isinstance(obj, pd.Series):
        return obj.to_dict()
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return None if (math.isnan(val) or math.isinf(val)) else val
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return [_json_sanitize(v) for v in obj.tolist()]
    if isinstance(obj, Path):
        return str(obj)
    return obj


class UnifiedIMRModel(BaseEstimator, RegressorMixin):
    """Single Unified Coherent Mortality Platform (v7.0) for India (1971-2050, 36 States/UTs + 714 Districts).

    Integrates five harmonized, strictly leak-free engines:
      1. Strictly Causal Near-Term Refiners (h=1, h=2) using only released NFHS rounds & OOS conformal PIs.
      2. Hierarchical State-Space UN IGME B3 Demographic Forecaster (1971-2050) eliminating small-state
         sampling spikes and high-IMR peer bias, with equicorrelated Monte Carlo national PIs.
      3. Coherent Multi-Outcome Age-Schedule Engine guaranteeing 0 < NMR < IMR < U5MR everywhere so
         true UN SDG Target 3.2 (NMR <= 12 & U5MR <= 25) is tracked accurately alongside IMR.
      4. Clean Zero-Lag State & District Ecological Cores with Fay-Herriot shrinkage, Census 2011
         population-weighted raking, empirical convergence rates, and AHS 284-district validation.
      5. Confounder-Controlled, Regime-Specific Anscombe Sqrt Monotone Policy Engine with B=200
         state-cluster bootstrap 90% CIs and NHM Budget/Effort Allocation Optimizer.
    """

    def __init__(
        self,
        structural_state_core: Any = None,
        structural_district_core: Any = None,
        dynamic_h1_refiner: Any = None,
        dynamic_h2_refiner: Any = None,
        dynamic_h1_oot_2024: Any = None,
        dynamic_h1_oot_2022: Any = None,
        dynamic_h2_oot_2024: Any = None,
        h2_recursive_weight: float = 0.0,
        structural_state_boot: list[Any] | None = None,
        demographic_forecaster: HierarchicalStateSpaceB3 | None = None,
        coherent_schedule: CoherentMortalitySchedule | None = None,
        policy_engine: MonotonePolicyEngine | None = None,
        state_feature_names: list[str] | None = None,
        district_feature_names: list[str] | None = None,
        dynamic_feature_names: list[str] | None = None,
        conformal_q90: dict[str, float] | None = None,
        srs_history: dict[str, dict[int, float]] | None = None,
        major_22_states: set[str] | None = None,
        state_profiles_df: pd.DataFrame | None = None,
        district_n6_df: pd.DataFrame | None = None,
        district_n5_df: pd.DataFrame | None = None,
        district_pop_df: pd.DataFrame | None = None,
        district_n6_ratios: dict[tuple[str, str], float] | None = None,
        district_n5_ratios: dict[tuple[str, str], float] | None = None,
        district_shrinkage_factors: dict[tuple[str, str], float] | None = None,
        district_top_drivers: dict[tuple[str, str], str] | None = None,
        district_secondary_drivers: dict[tuple[str, str], str] | None = None,
        district_convergence_rate: float = 0.010,
        rural_urban_convergence_rate: float = 0.015,
        X_ref_state: pd.DataFrame | None = None,
        X_ref_district: pd.DataFrame | None = None,
        feature_importance_df: pd.DataFrame | None = None,
        partial_dependence: dict[str, dict[str, list[float]]] | None = None,
        training_summary: dict[str, Any] | None = None,
        version: str = MODEL_VERSION,
    ):
        self.structural_state_core = structural_state_core
        self.structural_district_core = structural_district_core
        self.dynamic_h1_refiner = dynamic_h1_refiner
        self.dynamic_h2_refiner = dynamic_h2_refiner
        self.dynamic_h1_oot_2024 = dynamic_h1_oot_2024
        self.dynamic_h1_oot_2022 = dynamic_h1_oot_2022
        self.dynamic_h2_oot_2024 = dynamic_h2_oot_2024
        self.h2_recursive_weight = float(h2_recursive_weight)
        self.structural_state_boot = structural_state_boot or []
        self.demographic_forecaster = demographic_forecaster
        self.coherent_schedule = coherent_schedule
        self.policy_engine = policy_engine
        self.state_feature_names = state_feature_names or list(STATE_MODEL_FEATURES)
        self.district_feature_names = district_feature_names or list(DISTRICT_MODEL_FEATURES)
        self.dynamic_feature_names = dynamic_feature_names or list(FUSION_CORE_FEATURES)
        self.conformal_q90 = conformal_q90 or {}
        self.srs_history = srs_history or {}
        self.major_22_states = set(major_22_states or set())
        self.state_profiles_df = state_profiles_df
        self.district_n6_df = district_n6_df
        self.district_n5_df = district_n5_df
        self.district_pop_df = district_pop_df
        self.district_n6_ratios = district_n6_ratios or {}
        self.district_n5_ratios = district_n5_ratios or {}
        self.district_shrinkage_factors = district_shrinkage_factors or {}
        self.district_top_drivers = district_top_drivers or {}
        self.district_secondary_drivers = district_secondary_drivers or {}
        self.district_convergence_rate = float(district_convergence_rate)
        self.rural_urban_convergence_rate = float(rural_urban_convergence_rate)
        self.X_ref_state = X_ref_state
        self.X_ref_district = X_ref_district
        self.feature_importance_df = feature_importance_df
        self.partial_dependence = partial_dependence or {}
        self.training_summary = training_summary or {}
        self.version = str(version)
        self._stratum_cache: dict[tuple[str, int, str], dict[str, Any]] = {}
        self._smoothed_srs_cache: dict[str, dict[int, float]] = {}

    # ------------------------------------------------------------------
    # Internal Resolution & Coherent Enrichment Helpers
    # ------------------------------------------------------------------

    def _validate_year(self, year: int) -> int:
        yr = int(year)
        if yr < MIN_SUPPORTED_YEAR or yr > MAX_SUPPORTED_YEAR:
            raise ValueError(
                f"Year {yr} is outside the supported horizon [{MIN_SUPPORTED_YEAR}, {MAX_SUPPORTED_YEAR}]."
            )
        return yr

    def _resolve_state(self, state: str) -> str:
        s_clean = str(state).strip()
        if s_clean.lower() in {"india", "all-india", "all india", "national"}:
            return "India"
        canon = canonicalize_state_name(s_clean)
        if canon in ALL_INDIA_STATES_36:
            return canon
        lower_map = {st.lower(): st for st in ALL_INDIA_STATES_36}
        if canon.lower() in lower_map:
            return lower_map[canon.lower()]
        raise ValueError(f"Unknown Indian State/UT: '{state}'.")

    def _resolve_area(self, area: str) -> str:
        a = str(area).strip().title()
        if a not in {"Total", "Rural", "Urban"}:
            raise ValueError(f"Invalid area '{area}'. Expected one of: Total, Rural, Urban.")
        return a

    def _nfhs_round_for_year(
        self,
        state: str,
        year: int,
        area: str = "Total",
        strict_causal: bool = False,
        origin_year: int | None = None,
    ) -> str:
        if strict_causal:
            eff_origin = int(origin_year) if origin_year is not None else int(year) - 1
            preferred = latest_released_nfhs_round(eff_origin)
        else:
            preferred = contemporaneous_nfhs_round(year)

        if self.state_profiles_df is None:
            return preferred
        sub = self.state_profiles_df[
            (self.state_profiles_df["state"] == state) & (self.state_profiles_df["area"] == area)
        ]
        avail = set(sub["round"].tolist())
        if preferred in avail:
            return preferred
        # Fall back strictly to earlier rounds when strict_causal=True
        order = ["NFHS-6", "NFHS-5", "NFHS-4", "NFHS-3"]
        start_idx = order.index(preferred) if preferred in order else 0
        for cand in order[start_idx:]:
            if cand in avail:
                return cand
        for cand in order:
            if cand in avail:
                return cand
        return preferred

    def _get_state_profile_df(
        self,
        state: str,
        year: int,
        area: str = "Total",
        strict_causal: bool = False,
        origin_year: int | None = None,
    ) -> tuple[pd.DataFrame, str]:
        if self.state_profiles_df is None:
            raise RuntimeError("UnifiedIMRModel is missing embedded state_profiles_df.")
        rd = self._nfhs_round_for_year(
            state, year, area=area, strict_causal=strict_causal, origin_year=origin_year
        )
        sub = self.state_profiles_df[
            (self.state_profiles_df["state"] == state)
            & (self.state_profiles_df["round"] == rd)
            & (self.state_profiles_df["area"] == area)
        ]
        if sub.empty and area != "Total":
            sub = self.state_profiles_df[
                (self.state_profiles_df["state"] == state)
                & (self.state_profiles_df["round"] == rd)
                & (self.state_profiles_df["area"] == "Total")
            ]
        if sub.empty:
            sub = self.state_profiles_df[self.state_profiles_df["state"] == state].tail(1)
        if sub.empty:
            raise ValueError(f"No NFHS profile found for state '{state}' (year={year}, area={area}).")
        row_df = sub.iloc[[0]].copy().reset_index(drop=True)
        row_df["is_rural"] = 1.0 if area == "Rural" else 0.0
        row_df["is_urban"] = 1.0 if area == "Urban" else 0.0
        return row_df, rd

    def _get_smoothed_srs_series(self, state: str) -> dict[int, float]:
        """Causal birth-weighted Huber state-space latent SRS series strictly <= 2024."""
        cache = getattr(self, "_smoothed_srs_cache", None)
        if cache is None:
            self._smoothed_srs_cache = {}
            cache = self._smoothed_srs_cache
        if state in cache:
            return cache[state]
        hmap = self.srs_history.get(state, {})
        fc = self.demographic_forecaster
        floor = fc.floor if fc is not None else 1.8
        arr_fn = fc.expected_arr if fc is not None else None
        sm = smooth_srs_state_space(hmap, state=state, max_year=2024, floor=floor, expected_arr_fn=arr_fn)
        cache[state] = sm
        return sm

    def _enrich_coherent(self, rec: dict[str, Any]) -> dict[str, Any]:
        """Attach coherent NMR (0-28d), PNMR (1-11m), and U5MR (0-5y) guaranteeing 0 < NMR < IMR < U5MR."""
        if self.coherent_schedule is None:
            return rec
        st = str(rec.get("state", "India"))
        yr = int(rec.get("year", 2024))
        imr = float(rec["pred_imr"])
        lo = float(rec["lower_90"]) if "lower_90" in rec and pd.notna(rec["lower_90"]) else None
        hi = float(rec["upper_90"]) if "upper_90" in rec and pd.notna(rec["upper_90"]) else None
        dec = self.coherent_schedule.decompose(imr, state=st, year=yr, lower_90=lo, upper_90=hi)
        rec.update(dec)
        return rec

    def _predict_struct_with_pi(self, X_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        X_in = X_df[self.state_feature_names]
        pts = np.clip(self.structural_state_core.predict(X_in), 0.5, None)
        q_conf = float(self.conformal_q90.get("struct_state", 4.0))
        if self.structural_state_boot:
            b_preds = np.vstack([np.clip(m.predict(X_in), 0.5, None) for m in self.structural_state_boot])
            b_low = np.percentile(b_preds, 5.0, axis=0)
            b_high = np.percentile(b_preds, 95.0, axis=0)
            hl = np.maximum(pts - b_low, q_conf)
            hh = np.maximum(b_high - pts, q_conf)
        else:
            hl = np.full_like(pts, q_conf)
            hh = np.full_like(pts, q_conf)
        return pts, np.clip(pts - hl, 0.5, None), pts + hh

    # ------------------------------------------------------------------
    # Core Unified State-Space & Causal Forecasting Engine (1971-2050)
    # ------------------------------------------------------------------

    def _predict_state_total_core(self, state: str, year: int) -> dict[str, Any]:
        """Predict canonical Total IMR (+ coherent NMR/U5MR) for one State/UT across 1971-2050."""
        hist_map = self.srs_history.get(state, {})
        official_srs = hist_map.get(year, np.nan)
        is_major = state in self.major_22_states
        fc = self.demographic_forecaster
        floor = fc.floor if fc is not None else 1.8

        # ------------------------------------------------------------------
        # REGIME A: LONG-HORIZON FORECAST (2027 - 2050)
        # Smoothly integrated from the state-space 2026 anchor via B3 + NFHS-6
        # ------------------------------------------------------------------
        if year >= 2027 and fc is not None:
            anchor_2026 = self._predict_state_stratum(state, 2026, "Total")
            y_2026 = float(anchor_2026["pred_imr"])
            steps_from_2026 = year - 2026
            h_from_2024 = year - 2024
            delta_0 = fc.state_deltas.get(state, 0.0)
            nudge = fc.nfhs_nudges.get(state, 0.0)
            pred = fc.project_forward(y_2026, steps=steps_from_2026, delta_0=delta_0, nfhs_nudge=nudge)
            low, high = fc.interval_for(pred, horizon=h_from_2024, is_major=is_major)
            return self._enrich_coherent(
                {
                    "state": state,
                    "area": "Total",
                    "year": year,
                    "pred_imr": round(pred, 2),
                    "lower_90": round(low, 2),
                    "upper_90": round(high, 2),
                    "risk_tier": assign_risk_tier(pred),
                    "mode_used": f"Unified Long-Horizon (State-Space B3 + NFHS-6, h={h_from_2024}yr)",
                    "nfhs_round_used": self._nfhs_round_for_year(state, year, area="Total"),
                    "official_srs_imr": np.nan,
                    "is_major_state": is_major,
                }
            )

        # ------------------------------------------------------------------
        # REGIME B1: FORWARD NEAR-TERM FORECAST (2025 - 2026)
        # Uses birth-weighted Huber state-space latent series (zero small-state hacks,
        # zero Kerala 2024->2025 upward spike!) blended cleanly with NFHS-6 h=1/h=2 refiners.
        # ------------------------------------------------------------------
        if year in (2025, 2026) and hist_map and fc is not None:
            sm_map = self._get_smoothed_srs_series(state)
            sm_yrs = sorted(y for y in sm_map if y <= 2024)
            sm_vals = [float(sm_map[y]) for y in sm_yrs]
            prof_df, rd = self._get_state_profile_df(state, year, area="Total", strict_causal=True, origin_year=2025)

            births_24_k = project_state_annual_births_thousands(state, 2024)
            # Smooth birth-reliability weight: large states (~2500k births) -> ~0.92 dynamic ML; tiny UTs (~30k) -> ~0.15
            rel_w = float(births_24_k / (births_24_k + 220.0)) if is_major else float(births_24_k / (births_24_k + 600.0))
            delta_0 = fc.state_deltas.get(state, 0.0)
            nudge = fc.nfhs_nudges.get(state, 0.0)

            y24_latent = float(sm_map[sm_yrs[-1]])
            if sm_yrs[-1] < 2024:
                y24_latent = fc.project_forward(y24_latent, steps=2024 - sm_yrs[-1], delta_0=delta_0, nfhs_nudge=nudge)
            # Anchor continuity: if 2024 OOT estimate exists and is close, ensure 2025 does not artificially kink upward
            p24_rec = self._predict_state_stratum(state, 2024, "Total")
            y24_anchor = 0.60 * y24_latent + 0.40 * float(p24_rec["pred_imr"])

            if year == 2025:
                b3_25 = fc.project_forward(y24_anchor, steps=1, delta_0=delta_0, nfhs_nudge=nudge)
                if len(sm_yrs) >= 2 and self.dynamic_h1_refiner is not None:
                    lag_feats = _compute_causal_lag_features(sm_yrs[-6:], sm_vals[-6:], 2025)
                    dyn_row = {**lag_feats}
                    for c in FUSION_NFHS_FEATURES:
                        dyn_row[c] = float(prof_df[c].iloc[0]) if c in prof_df.columns and pd.notna(prof_df[c].iloc[0]) else np.nan
                    h1_pred = float(np.clip(self.dynamic_h1_refiner.predict(pd.DataFrame([dyn_row])[self.dynamic_feature_names])[0], 0.5, None))
                    # Smooth birth-weighted combination of state-space B3 and h=1 dynamic refiner
                    pred = rel_w * h1_pred + (1.0 - rel_w) * b3_25
                else:
                    pred = b3_25
                # Prevent artificial upward jump over 2024 caused solely by SRS observation jitter
                if float(p24_rec["pred_imr"]) <= 20.0:
                    pred = min(pred, float(p24_rec["pred_imr"]) * 0.985)
                q_sq_key = "h1_major_sqrt" if is_major else "h1_all_sqrt"
                if q_sq_key in self.conformal_q90:
                    low, high = sqrt_conformal_interval(pred, float(self.conformal_q90[q_sq_key]))
                else:
                    low, high = fc.interval_for(pred, horizon=1, is_major=is_major)
                mode_lbl = "Unified State-Space + Dynamic (h=1, NFHS-6 + SRS)"
            else:
                p25_rec = self._predict_state_stratum(state, 2025, "Total")
                b3_26 = fc.project_forward(float(p25_rec["pred_imr"]), steps=1, delta_0=delta_0, nfhs_nudge=nudge)
                if len(sm_yrs) >= 2 and self.dynamic_h2_refiner is not None:
                    lag_feats = _compute_causal_lag_features(sm_yrs[-6:], sm_vals[-6:], 2026)
                    dyn_row = {**lag_feats}
                    for c in FUSION_NFHS_FEATURES:
                        dyn_row[c] = float(prof_df[c].iloc[0]) if c in prof_df.columns and pd.notna(prof_df[c].iloc[0]) else np.nan
                    h2_pred = float(np.clip(self.dynamic_h2_refiner.predict(pd.DataFrame([dyn_row])[self.dynamic_feature_names])[0], 0.5, None))
                    pred = (0.55 * rel_w) * h2_pred + (1.0 - 0.55 * rel_w) * b3_26
                else:
                    pred = b3_26
                if float(p25_rec["pred_imr"]) <= 20.0:
                    pred = min(pred, float(p25_rec["pred_imr"]) * 0.985)
                q_sq_key = "h2_major_sqrt" if is_major else "h2_all_sqrt"
                if q_sq_key in self.conformal_q90:
                    low, high = sqrt_conformal_interval(pred, float(self.conformal_q90[q_sq_key]))
                else:
                    low, high = fc.interval_for(pred, horizon=2, is_major=is_major)
                mode_lbl = "Unified State-Space + Dynamic (h=2, NFHS-6 + SRS)"

            return self._enrich_coherent(
                {
                    "state": state,
                    "area": "Total",
                    "year": year,
                    "pred_imr": round(float(pred), 2),
                    "lower_90": round(float(low), 2),
                    "upper_90": round(float(high), 2),
                    "risk_tier": assign_risk_tier(float(pred)),
                    "mode_used": mode_lbl,
                    "nfhs_round_used": rd,
                    "official_srs_imr": np.nan,
                    "is_major_state": is_major,
                }
            )

        # ------------------------------------------------------------------
        # REGIME B2: MODERN STRICTLY CAUSAL ERA (2015 - 2024)
        # Strictly zero look-ahead: only NFHS rounds released <= origin_year!
        # ------------------------------------------------------------------
        prior_yrs = sorted(hy for hy in hist_map if hy < year and hy <= 2024 and pd.notna(hist_map[hy]))
        prior_vals = [float(hist_map[hy]) for hy in prior_yrs]

        if year >= NFHS4_START_YEAR and len(prior_yrs) >= 1:
            gap = year - prior_yrs[-1]
            origin_yr = prior_yrs[-1]
            prof_df, rd = self._get_state_profile_df(
                state, year, area="Total", strict_causal=True, origin_year=origin_yr
            )

            if gap == 1 and len(prior_yrs) >= 2 and self.dynamic_h1_refiner is not None:
                lag_feats = _compute_causal_lag_features(prior_yrs, prior_vals, year)
                dyn_row = {**lag_feats}
                for c in FUSION_NFHS_FEATURES:
                    dyn_row[c] = float(prof_df[c].iloc[0]) if c in prof_df.columns and pd.notna(prof_df[c].iloc[0]) else np.nan
                X_dyn = pd.DataFrame([dyn_row])[self.dynamic_feature_names]
                mdl = self.dynamic_h1_oot_2024 if (year == 2024 and self.dynamic_h1_oot_2024 is not None) else self.dynamic_h1_refiner
                pred = float(np.clip(mdl.predict(X_dyn)[0], 0.5, None))
                q_sq_key = "h1_major_sqrt" if is_major else "h1_all_sqrt"
                if q_sq_key in self.conformal_q90:
                    low, high = sqrt_conformal_interval(pred, float(self.conformal_q90[q_sq_key]))
                else:
                    q90 = float(self.conformal_q90.get("h1_major" if is_major else "h1_all", 2.0))
                    low, high = max(pred - q90, 0.5), pred + q90
                return self._enrich_coherent(
                    {
                        "state": state,
                        "area": "Total",
                        "year": year,
                        "pred_imr": round(pred, 2),
                        "lower_90": round(low, 2),
                        "upper_90": round(high, 2),
                        "risk_tier": assign_risk_tier(pred),
                        "mode_used": "Unified Dynamic (h=1, Strict Causal NFHS+SRS)",
                        "nfhs_round_used": rd,
                        "official_srs_imr": round(float(official_srs), 2) if pd.notna(official_srs) else np.nan,
                        "is_major_state": is_major,
                    }
                )

            if gap == 2 and len(prior_yrs) >= 2 and self.dynamic_h2_refiner is not None:
                lag_feats = _compute_causal_lag_features(prior_yrs, prior_vals, year)
                dyn_row = {**lag_feats}
                for c in FUSION_NFHS_FEATURES:
                    dyn_row[c] = float(prof_df[c].iloc[0]) if c in prof_df.columns and pd.notna(prof_df[c].iloc[0]) else np.nan
                X_dyn = pd.DataFrame([dyn_row])[self.dynamic_feature_names]

                mdl_dir = self.dynamic_h2_oot_2024 if (year == 2024 and self.dynamic_h2_oot_2024 is not None) else self.dynamic_h2_refiner
                pred_dir = float(np.clip(mdl_dir.predict(X_dyn)[0], 0.5, None))

                w_rec = float(getattr(self, "h2_recursive_weight", 0.0))
                mdl_h1 = self.dynamic_h1_oot_2022 if (year == 2024 and self.dynamic_h1_oot_2022 is not None) else self.dynamic_h1_refiner
                if w_rec > 0.0 and mdl_h1 is not None:
                    mid_yr = year - 1
                    lag_m1 = _compute_causal_lag_features(prior_yrs, prior_vals, mid_yr)
                    row_m1 = {**lag_m1}
                    for c in FUSION_NFHS_FEATURES:
                        row_m1[c] = float(prof_df[c].iloc[0]) if c in prof_df.columns and pd.notna(prof_df[c].iloc[0]) else np.nan
                    y_mid = float(np.clip(mdl_h1.predict(pd.DataFrame([row_m1])[self.dynamic_feature_names])[0], 0.5, None))
                    lag_m2 = _compute_causal_lag_features(prior_yrs + [mid_yr], prior_vals + [y_mid], year)
                    row_m2 = {**lag_m2}
                    for c in FUSION_NFHS_FEATURES:
                        row_m2[c] = row_m1[c]
                    pred_rec = float(np.clip(mdl_h1.predict(pd.DataFrame([row_m2])[self.dynamic_feature_names])[0], 0.5, None))
                    pred = float(np.clip(w_rec * pred_rec + (1.0 - w_rec) * pred_dir, 0.5, None))
                    mode_lbl = "Unified Dynamic Hybrid (h=2 Strict Causal Recursive+Direct)"
                else:
                    pred = pred_dir
                    mode_lbl = "Unified Dynamic (h=2, Strict Causal NFHS+SRS)"

                q_sq_key = "h2_major_sqrt" if is_major else "h2_all_sqrt"
                if q_sq_key in self.conformal_q90:
                    low, high = sqrt_conformal_interval(pred, float(self.conformal_q90[q_sq_key]))
                else:
                    q90 = float(self.conformal_q90.get("h2_major" if is_major else "h2_all", 3.5))
                    low, high = max(pred - q90, 0.5), pred + q90
                return self._enrich_coherent(
                    {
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
                )

        # Zero-SRS UTs (e.g., Ladakh) for 2015-2026 -> Zero-lag Structural Core + gentle B3 forward step
        prof_now, rd_now = self._get_state_profile_df(state, min(year, 2024), area="Total")
        if year >= NFHS4_START_YEAR and len(prior_yrs) == 0:
            pts, lows, highs = self._predict_struct_with_pi(prof_now)
            pred = float(pts[0])
            if year > 2024 and fc is not None:
                pred = fc.project_forward(pred, steps=year - 2024, delta_0=0.0)
                low, high = fc.interval_for(pred, horizon=year - 2024, is_major=False)
            else:
                low, high = float(lows[0]), float(highs[0])
            return self._enrich_coherent(
                {
                    "state": state,
                    "area": "Total",
                    "year": year,
                    "pred_imr": round(pred, 2),
                    "lower_90": round(max(low, 0.5), 2),
                    "upper_90": round(high, 2),
                    "risk_tier": assign_risk_tier(pred),
                    "mode_used": "Unified Structural Nowcasting Core (0-Lag NFHS)",
                    "nfhs_round_used": rd_now,
                    "official_srs_imr": np.nan,
                    "is_major_state": is_major,
                }
            )

        # ------------------------------------------------------------------
        # REGIME C: DEEP HISTORICAL ERA (1971 - 2014) OR MULTI-YEAR SRS GAP
        # ------------------------------------------------------------------
        if len(prior_yrs) >= 1 and fc is not None:
            last_yr = prior_yrs[-1]
            pop_m = project_state_population_millions(state, last_yr)
            y_anchor = smooth_anchor_at_t0(
                hist_map, last_yr, floor=floor, pop_m=pop_m, state=state, expected_arr_fn=fc.expected_arr
            )
            y_anchor_f = float(y_anchor) if y_anchor is not None else float(hist_map[last_yr])
            d0 = fc.estimate_state_delta(hist_map, last_yr, pop_m, state=state)
            gap = year - last_yr
            pred = fc.project_forward(y_anchor_f, steps=gap, delta_0=d0)
            low, high = fc.interval_for(pred, horizon=gap, is_major=is_major)
            return self._enrich_coherent(
                {
                    "state": state,
                    "area": "Total",
                    "year": year,
                    "pred_imr": round(pred, 2),
                    "lower_90": round(low, 2),
                    "upper_90": round(high, 2),
                    "risk_tier": assign_risk_tier(pred),
                    "mode_used": "Unified Historical Causal (State-Space SRS + B3)",
                    "nfhs_round_used": rd_now,
                    "official_srs_imr": round(float(official_srs), 2) if pd.notna(official_srs) else np.nan,
                    "is_major_state": is_major,
                }
            )

        if pd.notna(official_srs) and fc is not None:
            pred = float(official_srs)
            low, high = fc.interval_for(pred, horizon=1, is_major=is_major)
            return self._enrich_coherent(
                {
                    "state": state,
                    "area": "Total",
                    "year": year,
                    "pred_imr": round(pred, 2),
                    "lower_90": round(low, 2),
                    "upper_90": round(high, 2),
                    "risk_tier": assign_risk_tier(pred),
                    "mode_used": "Unified Historical SRS Anchor",
                    "nfhs_round_used": rd_now,
                    "official_srs_imr": round(pred, 2),
                    "is_major_state": is_major,
                }
            )

        # Pre-reporting historical backcast
        future_yrs = sorted(hy for hy in hist_map if hy > year and pd.notna(hist_map[hy]))
        if future_yrs:
            first_yr = future_yrs[0]
            anchor_val = float(hist_map[first_yr])
            steps_back = first_yr - year
        else:
            pts, _, _ = self._predict_struct_with_pi(prof_now)
            anchor_val = float(pts[0])
            steps_back = max(2015 - year, 1)
        if fc is None:
            raise RuntimeError("Demographic forecaster is required for historical backcasting.")
        pred = fc.project_backward(anchor_val, steps=steps_back)
        low, high = fc.interval_for(pred, horizon=min(steps_back, 25), is_major=False)
        return self._enrich_coherent(
            {
                "state": state,
                "area": "Total",
                "year": year,
                "pred_imr": round(pred, 2),
                "lower_90": round(low, 2),
                "upper_90": round(high, 2),
                "risk_tier": assign_risk_tier(pred),
                "mode_used": "Unified Historical Backcast (State-Space B3)",
                "nfhs_round_used": rd_now,
                "official_srs_imr": np.nan,
                "is_major_state": is_major,
            }
        )

    def _predict_state_stratum(self, state: str, year: int, area: str) -> dict[str, Any]:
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
        if state == "India":
            fc = self.demographic_forecaster
            if year < NFHS4_START_YEAR and area == "Total":
                ind_hist = self.srs_history.get("India", {})
                official_srs = ind_hist.get(year, np.nan)
                prior_yrs = sorted(hy for hy in ind_hist if hy < year and pd.notna(ind_hist[hy]))
                if prior_yrs and fc is not None:
                    last_yr = prior_yrs[-1]
                    y0 = smooth_anchor_at_t0(
                        ind_hist, last_yr, floor=fc.floor, pop_m=1400.0, state="India", expected_arr_fn=fc.expected_arr
                    )
                    y0_f = float(y0) if y0 is not None else float(ind_hist[last_yr])
                    d0 = fc.estimate_state_delta(ind_hist, last_yr, pop_m=1400.0, state="India")
                    pred = fc.project_forward(y0_f, steps=year - last_yr, delta_0=d0)
                    low, high = fc.interval_for(pred, horizon=max(year - last_yr, 1), is_major=True)
                    mode = "Unified Historical National Causal (RGI SRS + State-Space B3)"
                else:
                    pred = float(official_srs)
                    if fc is not None:
                        low, high = fc.interval_for(pred, horizon=1, is_major=True)
                    else:
                        low, high = max(pred - 1.5, 0.5), pred + 1.5
                    mode = "Unified Historical National SRS Anchor (1971)"
                return self._enrich_coherent(
                    {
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
                )

            # Modern & Forecast Era (2015-2050): dynamic time-varying live-birth weights + equicorrelated Monte Carlo PI!
            preds, lows, highs, weights = [], [], [], []
            for st in ALL_INDIA_STATES_36:
                res = self._predict_state_stratum(st, year, area)
                w = project_state_annual_births_thousands(st, year)
                preds.append(float(res["pred_imr"]))
                lows.append(float(res["lower_90"]))
                highs.append(float(res["upper_90"]))
                weights.append(w)
            w_arr = np.asarray(weights, dtype=float)
            p_ind = float(np.average(preds, weights=w_arr))
            if fc is not None:
                l_ind, h_ind = fc.correlated_national_interval(
                    preds, lows, highs, w_arr, n_draws=1200, seed=42 + int(year)
                )
            else:
                l_ind = float(np.average(lows, weights=w_arr))
                h_ind = float(np.average(highs, weights=w_arr))
            ind_srs = self.srs_history.get("India", {}).get(year, np.nan) if area == "Total" else np.nan
            rd = contemporaneous_nfhs_round(year)
            return self._enrich_coherent(
                {
                    "state": "India",
                    "area": area,
                    "year": year,
                    "pred_imr": round(p_ind, 2),
                    "lower_90": round(max(l_ind, 0.5), 2),
                    "upper_90": round(h_ind, 2),
                    "risk_tier": assign_risk_tier(p_ind),
                    "mode_used": "Unified Bottom-Up National Aggregation (Dynamic Birth Weights + Correlated PI)",
                    "nfhs_round_used": rd,
                    "official_srs_imr": round(float(ind_srs), 2) if pd.notna(ind_srs) else np.nan,
                    "is_major_state": True,
                }
            )

        tot_res = self._predict_state_total_core(state, year)
        if area == "Total":
            return tot_res

        # Multiplicative Rural/Urban reconciliation using empirical convergence rate
        prof_tot, rd = self._get_state_profile_df(state, min(year, 2024), area="Total")
        prof_area, _ = self._get_state_profile_df(state, min(year, 2024), area=area)
        s_tot = float(np.clip(self.structural_state_core.predict(prof_tot[self.state_feature_names])[0], 1.0, None))
        s_area = float(np.clip(self.structural_state_core.predict(prof_area[self.state_feature_names])[0], 0.5, None))
        raw_ratio = float(np.clip(s_area / s_tot, 0.50, 1.65))
        if year > 2024:
            conv = float(np.exp(-self.rural_urban_convergence_rate * (year - 2024)))
            ratio = 1.0 + (raw_ratio - 1.0) * conv
        else:
            ratio = raw_ratio

        pred_a = max(float(tot_res["pred_imr"]) * ratio, 0.5)
        half_low = max(float(tot_res["pred_imr"]) - float(tot_res["lower_90"]), 0.6) * max(ratio, 0.75)
        half_high = max(float(tot_res["upper_90"]) - float(tot_res["pred_imr"]), 0.6) * max(ratio, 0.75)
        return self._enrich_coherent(
            {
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
        )

    # ------------------------------------------------------------------
    # Public Unified Query API
    # ------------------------------------------------------------------

    def predict_region(
        self,
        state: str | None = None,
        year: int = 2024,
        area: str = "Total",
        district: str | None = None,
        convergence_rate_override: float | None = None,
    ) -> dict[str, Any]:
        """Predict coherent NMR/IMR/U5MR for any State/UT, Area, or District for any year in [1971, 2050]."""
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
            kappa = self.district_convergence_rate if convergence_rate_override is None else float(convergence_rate_override)
            ratio = 1.0 + (raw_ratio - 1.0) * float(np.exp(-kappa * max(yr - 2024, 0)))

            pred_d = max(float(parent["pred_imr"]) * ratio, 0.5)
            q_parent = max(float(parent["upper_90"]) - float(parent["pred_imr"]), 0.8)
            q_dist_extra = float(self.conformal_q90.get("dist_ecological", 2.5)) * min(pred_d / 20.0, 1.2)
            half_w = float(np.sqrt(q_parent**2 + (0.65 * q_dist_extra) ** 2))
            rel = _assign_reliability(float(row["small_sample_flag_ratio"]), int(row["missing_feature_count"]))
            shrink_b = float(self.district_shrinkage_factors.get((st_name, dist_name), 1.0))
            rec = {
                "state": st_name,
                "district": dist_name,
                "area": "Total",
                "year": yr,
                "pred_imr": round(pred_d, 2),
                "lower_90": round(max(pred_d - half_w, 0.5), 2),
                "upper_90": round(pred_d + half_w, 2),
                "parent_state_imr": parent["pred_imr"],
                "ecological_ratio": round(ratio, 3),
                "fay_herriot_shrinkage_weight": round(shrink_b, 3),
                "risk_tier": assign_risk_tier(pred_d),
                "data_reliability": rel,
                "top_risk_driver": self.district_top_drivers.get((st_name, dist_name), "N/A"),
                "secondary_risk_driver": self.district_secondary_drivers.get((st_name, dist_name), "N/A"),
                "mode_used": "Unified District Fay-Herriot Reconciled (Pop-Weighted Parent State x Ratio)",
                "nfhs_round_used": "NFHS-5" if use_n5 else "NFHS-6",
                "official_srs_imr": np.nan,
            }
            return self._enrich_coherent(rec)

        if state is None:
            raise ValueError("Specify at least 'state' (or 'district') for predict_region().")
        st_name = self._resolve_state(state)
        return self._predict_state_stratum(st_name, yr, ar)

    def predict_state_trajectory(
        self,
        state: str,
        years: Sequence[int] = range(NFHS4_START_YEAR, MAX_SUPPORTED_YEAR + 1),
        area: str = "Total",
    ) -> pd.DataFrame:
        st_name = self._resolve_state(state)
        ar = self._resolve_area(area)
        rows = [self._predict_state_stratum(st_name, self._validate_year(y), ar) for y in years]
        return pd.DataFrame(rows)

    def predict_all_states(
        self,
        years: Sequence[int] = range(NFHS4_START_YEAR, MAX_SUPPORTED_YEAR + 1),
        areas: tuple[str, ...] = ("Total",),
        include_india: bool = True,
    ) -> pd.DataFrame:
        states = (["India"] if include_india else []) + list(ALL_INDIA_STATES_36)
        rows: list[dict[str, Any]] = []
        for yr in years:
            y_int = self._validate_year(yr)
            for ar in areas:
                a_norm = self._resolve_area(ar)
                for st in states:
                    rows.append(self._predict_state_stratum(st, y_int, a_norm))
        return pd.DataFrame(rows)

    def predict_all_districts(
        self,
        year: int = 2024,
        convergence_rate_override: float | None = None,
    ) -> pd.DataFrame:
        """Predict coherent NMR/IMR/U5MR for all 714 districts with Fay-Herriot shrinkage & pop-weighted raking."""
        yr = self._validate_year(year)
        if self.district_n6_df is None:
            raise RuntimeError("District profiles are not attached to this UnifiedIMRModel.")

        parent_map = {st: self._predict_state_stratum(st, yr, "Total") for st in ALL_INDIA_STATES_36}
        parent_2020_map = {st: self._predict_state_stratum(st, 2020, "Total") for st in ALL_INDIA_STATES_36}
        q_dist_base = float(self.conformal_q90.get("dist_ecological", 2.5))
        kappa = self.district_convergence_rate if convergence_rate_override is None else float(convergence_rate_override)
        conv = float(np.exp(-kappa * max(yr - 2024, 0)))

        d6 = self.district_n6_df
        d5 = self.district_n5_df
        n5_valid_map: dict[tuple[str, str], bool] = {}
        if d5 is not None:
            for _, r5 in d5.iterrows():
                ok = (not bool(r5["boundary_change_single_round"])) and (int(r5["missing_feature_count"]) <= 6)
                n5_valid_map[(str(r5["state"]), str(r5["district"]))] = ok

        pop_lookup: dict[tuple[str, str], float] = {}
        if self.district_pop_df is not None and not self.district_pop_df.empty:
            for _, pr in self.district_pop_df.iterrows():
                pop_lookup[(str(pr["state"]), str(pr["district"]))] = float(pr["est_pop_2024"])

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

            pred_d = max(float(par["pred_imr"]) * ratio, 0.5)
            q_par = max(float(par["upper_90"]) - float(par["pred_imr"]), 0.8)
            q_dist_extra = q_dist_base * min(pred_d / 20.0, 1.2)
            half_w = float(np.sqrt(q_par**2 + (0.65 * q_dist_extra) ** 2))
            lo_d = max(pred_d - half_w, 0.5)
            hi_d = pred_d + half_w

            dec = (
                self.coherent_schedule.decompose(pred_d, state=st, year=yr, lower_90=lo_d, upper_90=hi_d)
                if self.coherent_schedule is not None
                else {"pred_nmr": np.nan, "pred_pnmr": np.nan, "pred_u5mr": np.nan, "neonatal_share_pct": np.nan}
            )

            if n5_valid_map.get((st, dist), False) and (st, dist) in self.district_n5_ratios:
                est_2020 = round(max(float(parent_2020_map[st]["pred_imr"]) * float(self.district_n5_ratios[(st, dist)]), 0.5), 2)
                est_chg = round(pred_d - est_2020, 2)
            else:
                est_2020 = np.nan
                est_chg = np.nan

            item: dict[str, Any] = {
                "state": st,
                "district": dist,
                "year": yr,
                "est_pop_2024": int(round(pop_lookup.get((st, dist), 1_000_000.0))),
                "parent_state_imr": par["pred_imr"],
                "unified_est_imr": round(pred_d, 2),
                "imr_lower90": round(lo_d, 2),
                "imr_upper90": round(hi_d, 2),
                "est_nmr": dec["pred_nmr"],
                "est_pnmr": dec["pred_pnmr"],
                "est_u5mr": dec["pred_u5mr"],
                "neonatal_share_pct": dec["neonatal_share_pct"],
                "ecological_ratio": round(ratio, 3),
                "fay_herriot_shrinkage_weight": round(float(self.district_shrinkage_factors.get((st, dist), 1.0)), 3),
                "est_imr_2020": est_2020,
                "est_imr_change_vs_2020": est_chg,
                "risk_tier": assign_risk_tier(pred_d),
                "data_reliability": _assign_reliability(float(r["small_sample_flag_ratio"]), int(r["missing_feature_count"])),
                "small_sample_flag_ratio": round(float(r["small_sample_flag_ratio"]), 3),
                "boundary_change_single_round": bool(r["boundary_change_single_round"]),
                "missing_feature_count": int(r["missing_feature_count"]),
                "top_risk_driver": self.district_top_drivers.get((st, dist), "N/A"),
                "secondary_risk_driver": self.district_secondary_drivers.get((st, dist), "N/A"),
            }
            for c in key_dist_cols:
                if c in d6.columns:
                    item[c] = round(float(r[c]), 1) if pd.notna(r[c]) else np.nan
            rows.append(item)

        return pd.DataFrame(rows).sort_values("unified_est_imr", ascending=False).reset_index(drop=True)

    def _estimate_annual_births_thousands(self, state: str, year: int = 2024) -> float:
        """Unified dynamic annual live births (thousands) consistent across forecasting, policy & analytics."""
        return project_state_annual_births_thousands(state, int(year))

    # ------------------------------------------------------------------
    # Scenarios & Official UN SDG 3.2 Milestones (NMR <= 12 & U5MR <= 25)
    # ------------------------------------------------------------------

    def predict_scenarios(
        self,
        state: str,
        years: Sequence[int] = range(2024, MAX_SUPPORTED_YEAR + 1),
        area: str = "Total",
    ) -> pd.DataFrame:
        """Generate 3-scenario (Baseline, Accelerated SDG 3.2, Conservative) coherent NMR/IMR/U5MR forecasts."""
        st_name = self._resolve_state(state)
        ar = self._resolve_area(area)
        fc = self.demographic_forecaster
        if fc is None:
            raise RuntimeError("Demographic forecaster is required for predict_scenarios().")

        yr_list = [self._validate_year(y) for y in years]
        acc_shift = float(SCENARIO_PROFILES["accelerated_sdg"]["arr_shift"])
        cons_shift = float(SCENARIO_PROFILES["conservative"]["arr_shift"])

        if st_name == "India":
            per_state = {st: self.predict_scenarios(st, years=yr_list, area=ar) for st in ALL_INDIA_STATES_36}
            rows: list[dict[str, Any]] = []
            for idx_y, yr in enumerate(yr_list):
                w_arr = np.asarray(
                    [project_state_annual_births_thousands(st, yr) for st in ALL_INDIA_STATES_36],
                    dtype=float,
                )
                b_vals = [float(per_state[st].iloc[idx_y]["baseline_imr"]) for st in ALL_INDIA_STATES_36]
                a_vals = [float(per_state[st].iloc[idx_y]["accelerated_sdg_imr"]) for st in ALL_INDIA_STATES_36]
                c_vals = [float(per_state[st].iloc[idx_y]["conservative_imr"]) for st in ALL_INDIA_STATES_36]
                l_vals = [float(per_state[st].iloc[idx_y]["baseline_lower90"]) for st in ALL_INDIA_STATES_36]
                h_vals = [float(per_state[st].iloc[idx_y]["baseline_upper90"]) for st in ALL_INDIA_STATES_36]

                b_i = float(np.average(b_vals, weights=w_arr))
                a_i = float(np.average(a_vals, weights=w_arr))
                c_i = float(np.average(c_vals, weights=w_arr))
                l_i, h_i = fc.correlated_national_interval(b_vals, l_vals, h_vals, w_arr, n_draws=800, seed=100 + yr)

                dec_b = self.coherent_schedule.decompose(b_i, "India", yr) if self.coherent_schedule else {}
                dec_a = self.coherent_schedule.decompose(a_i, "India", yr) if self.coherent_schedule else {}
                dec_c = self.coherent_schedule.decompose(c_i, "India", yr) if self.coherent_schedule else {}
                rows.append(
                    {
                        "state": "India",
                        "area": ar,
                        "year": yr,
                        "baseline_imr": round(b_i, 2),
                        "baseline_lower90": round(l_i, 2),
                        "baseline_upper90": round(h_i, 2),
                        "accelerated_sdg_imr": round(a_i, 2),
                        "conservative_imr": round(c_i, 2),
                        "baseline_nmr": dec_b.get("pred_nmr", np.nan),
                        "accelerated_sdg_nmr": dec_a.get("pred_nmr", np.nan),
                        "conservative_nmr": dec_c.get("pred_nmr", np.nan),
                        "baseline_u5mr": dec_b.get("pred_u5mr", np.nan),
                        "accelerated_sdg_u5mr": dec_a.get("pred_u5mr", np.nan),
                        "conservative_u5mr": dec_c.get("pred_u5mr", np.nan),
                    }
                )
            return pd.DataFrame(rows)

        base_24 = self._predict_state_stratum(st_name, 2024, ar)
        y_base_24 = float(base_24["pred_imr"])
        delta_0 = fc.state_deltas.get(st_name, 0.0)
        nudge = fc.nfhs_nudges.get(st_name, 0.0)

        rows = []
        for yr in yr_list:
            b_rec = self._predict_state_stratum(st_name, yr, ar)
            b_imr = float(b_rec["pred_imr"])
            if yr <= 2024:
                a_imr = b_imr
                c_imr = b_imr
            else:
                steps = yr - 2024
                b_ref = fc.project_forward(y_base_24, steps=steps, delta_0=delta_0, nfhs_nudge=nudge, scenario_arr_shift=0.0)
                a_ref = fc.project_forward(y_base_24, steps=steps, delta_0=delta_0, nfhs_nudge=nudge, scenario_arr_shift=acc_shift)
                c_ref = fc.project_forward(y_base_24, steps=steps, delta_0=delta_0, nfhs_nudge=nudge, scenario_arr_shift=cons_shift)
                a_imr = max(fc.floor, min(b_imr * (a_ref / max(b_ref, 0.5)), b_imr))
                c_imr = max(b_imr * (c_ref / max(b_ref, 0.5)), b_imr)

            dec_b = self.coherent_schedule.decompose(b_imr, st_name, yr) if self.coherent_schedule else {}
            dec_a = self.coherent_schedule.decompose(a_imr, st_name, yr) if self.coherent_schedule else {}
            dec_c = self.coherent_schedule.decompose(c_imr, st_name, yr) if self.coherent_schedule else {}
            rows.append(
                {
                    "state": st_name,
                    "area": ar,
                    "year": yr,
                    "baseline_imr": round(b_imr, 2),
                    "baseline_lower90": round(float(b_rec["lower_90"]), 2),
                    "baseline_upper90": round(float(b_rec["upper_90"]), 2),
                    "accelerated_sdg_imr": round(a_imr, 2),
                    "conservative_imr": round(c_imr, 2),
                    "baseline_nmr": dec_b.get("pred_nmr", np.nan),
                    "accelerated_sdg_nmr": dec_a.get("pred_nmr", np.nan),
                    "conservative_nmr": dec_c.get("pred_nmr", np.nan),
                    "baseline_u5mr": dec_b.get("pred_u5mr", np.nan),
                    "accelerated_sdg_u5mr": dec_a.get("pred_u5mr", np.nan),
                    "conservative_u5mr": dec_c.get("pred_u5mr", np.nan),
                }
            )
        return pd.DataFrame(rows)

    def predict_all_scenarios(
        self,
        years: list[int] | range = range(2024, MAX_SUPPORTED_YEAR + 1),
        include_india: bool = True,
    ) -> pd.DataFrame:
        states = (["India"] if include_india else []) + list(ALL_INDIA_STATES_36)
        frames = [self.predict_scenarios(st, years=years, area="Total") for st in states]
        return pd.concat(frames, ignore_index=True)

    def compute_sdg_milestones(self, include_india: bool = True) -> pd.DataFrame:
        """Compute official UN SDG Target 3.2 attainment years (NMR <= 12 & U5MR <= 25) plus IMR benchmarks."""
        states = (["India"] if include_india else []) + list(ALL_INDIA_STATES_36)
        rows: list[dict[str, Any]] = []
        for st in states:
            sc = self.predict_scenarios(st, years=range(2024, MAX_SUPPORTED_YEAR + 1), area="Total")
            r24 = sc[sc["year"] == 2024].iloc[0]
            r30 = sc[sc["year"] == 2030].iloc[0]
            r50 = sc[sc["year"] == 2050].iloc[0]

            def _first_year_below(col: str, thr: float) -> str:
                hit = sc[sc[col] <= thr]
                if hit.empty:
                    return f">{MAX_SUPPORTED_YEAR}"
                yr = int(hit["year"].iloc[0])
                return "Achieved (<=2024)" if yr <= 2024 else str(yr)

            def _first_year_int(col: str, thr: float) -> int | None:
                hit = sc[sc[col] <= thr]
                return None if hit.empty else int(hit["year"].iloc[0])

            item: dict[str, Any] = {
                "state": st,
                "imr_2024": round(float(r24["baseline_imr"]), 2),
                "nmr_2024": round(float(r24["baseline_nmr"]), 2),
                "u5mr_2024": round(float(r24["baseline_u5mr"]), 2),
                "imr_2030_baseline": round(float(r30["baseline_imr"]), 2),
                "nmr_2030_baseline": round(float(r30["baseline_nmr"]), 2),
                "u5mr_2030_baseline": round(float(r30["baseline_u5mr"]), 2),
                "imr_2030_accelerated": round(float(r30["accelerated_sdg_imr"]), 2),
                "imr_2050_baseline": round(float(r50["baseline_imr"]), 2),
                "nmr_2050_baseline": round(float(r50["baseline_nmr"]), 2),
                "u5mr_2050_baseline": round(float(r50["baseline_u5mr"]), 2),
                "imr_2050_accelerated": round(float(r50["accelerated_sdg_imr"]), 2),
                "imr_2050_conservative": round(float(r50["conservative_imr"]), 2),
                # Official UN SDG Target 3.2: NMR <= 12 & U5MR <= 25
                "year_nmr_le_12_baseline": _first_year_below("baseline_nmr", SDG32_NMR_TARGET),
                "year_nmr_le_12_accelerated": _first_year_below("accelerated_sdg_nmr", SDG32_NMR_TARGET),
                "year_u5mr_le_25_baseline": _first_year_below("baseline_u5mr", SDG32_U5MR_TARGET),
                "year_u5mr_le_25_accelerated": _first_year_below("accelerated_sdg_u5mr", SDG32_U5MR_TARGET),
            }
            bn = _first_year_int("baseline_nmr", SDG32_NMR_TARGET)
            an = _first_year_int("accelerated_sdg_nmr", SDG32_NMR_TARGET)
            item["years_accelerated_to_sdg32_nmr"] = int(max((bn or (MAX_SUPPORTED_YEAR + 5)) - (an or (MAX_SUPPORTED_YEAR + 5)), 0))
            bu = _first_year_int("baseline_u5mr", SDG32_U5MR_TARGET)
            au = _first_year_int("accelerated_sdg_u5mr", SDG32_U5MR_TARGET)
            item["years_accelerated_to_sdg32_u5mr"] = int(max((bu or (MAX_SUPPORTED_YEAR + 5)) - (au or (MAX_SUPPORTED_YEAR + 5)), 0))

            # Advanced National IMR Convergence Milestones (distinct from official UN SDG 3.2)
            for thr in IMR_MILESTONE_THRESHOLDS:
                t_int = int(thr)
                item[f"year_le_{t_int}_baseline"] = _first_year_below("baseline_imr", thr)
                item[f"year_le_{t_int}_accelerated"] = _first_year_below("accelerated_sdg_imr", thr)
            b12 = _first_year_int("baseline_imr", 12.0)
            a12 = _first_year_int("accelerated_sdg_imr", 12.0)
            item["years_accelerated_to_imr12"] = int(max((b12 or (MAX_SUPPORTED_YEAR + 5)) - (a12 or (MAX_SUPPORTED_YEAR + 5)), 0))
            rows.append(item)
        return pd.DataFrame(rows).sort_values("imr_2024", ascending=False).reset_index(drop=True)

    # ------------------------------------------------------------------
    # Policy Presets, Bootstrap-CI Simulation, Trajectories & Budget Optimizer
    # ------------------------------------------------------------------

    def get_policy_preset_overrides(
        self,
        state: str,
        preset_name: str,
        year: int = 2024,
        area: str = "Total",
    ) -> dict[str, float]:
        if preset_name not in POLICY_PRESETS:
            raise ValueError(f"Unknown policy preset '{preset_name}'. Available: {list(POLICY_PRESETS.keys())}")
        st_name = self._resolve_state(state)
        ar = self._resolve_area(area)
        yr = self._validate_year(year)
        base_df, _ = self._get_state_profile_df(st_name, min(yr, 2024), ar)
        ref_meds = self.X_ref_state.median() if self.X_ref_state is not None else pd.Series(dtype=float)
        base_map = {
            str(lv["feature"]): (
                float(base_df[str(lv["feature"])].iloc[0])
                if str(lv["feature"]) in base_df.columns and pd.notna(base_df[str(lv["feature"])].iloc[0])
                else float(ref_meds.get(str(lv["feature"]), 50.0))
            )
            for lv in POLICY_LEVERS
        }
        return self._resolve_preset_from_base_map(base_map, preset_name, year=yr)

    def get_district_policy_preset_overrides(
        self,
        state: str,
        district: str,
        preset_name: str,
        year: int = 2024,
    ) -> dict[str, float]:
        """Resolve a named policy package directly for any of India's 714 districts (centralized, zero UI duplication)."""
        if preset_name not in POLICY_PRESETS:
            raise ValueError(f"Unknown policy preset '{preset_name}'. Available: {list(POLICY_PRESETS.keys())}")
        base_d = self.predict_region(state=state, district=district, year=year)
        st_name = str(base_d["state"])
        dist_name = str(base_d["district"])
        if self.district_n6_df is None:
            raise RuntimeError("District profiles are not attached to this UnifiedIMRModel.")
        d_row = self.district_n6_df[
            (self.district_n6_df["state"] == st_name) & (self.district_n6_df["district"] == dist_name)
        ].iloc[0]
        base_map: dict[str, float] = {}
        for lv in POLICY_LEVERS:
            f = str(lv["feature"])
            if f in d_row.index and pd.notna(d_row[f]):
                base_map[f] = float(d_row[f])
            elif self.policy_engine is not None and f in self.policy_engine.means:
                base_map[f] = float(self.policy_engine.means[f])
        # Keep only features present in district data for district simulation
        avail = {f for f in base_map if f in d_row.index and pd.notna(d_row[f])}
        resolved = self._resolve_preset_from_base_map(base_map, preset_name, year=year)
        return {k: v for k, v in resolved.items() if k in avail}

    def _resolve_preset_from_base_map(
        self,
        base_map: dict[str, float],
        preset_name: str,
        year: int = 2024,
    ) -> dict[str, float]:
        lever_bounds = {str(lv["feature"]): (float(lv["min"]), float(lv["max"])) for lv in POLICY_LEVERS}
        preset = POLICY_PRESETS[preset_name]
        overrides: dict[str, float] = {}
        if "reference_state" in preset:
            ref_st = self._resolve_state(str(preset["reference_state"]))
            ref_df, _ = self._get_state_profile_df(ref_st, min(year, 2024), "Total")
            for lv in POLICY_LEVERS:
                f = str(lv["feature"])
                b_val = float(base_map.get(f, 50.0))
                r_val = float(ref_df[f].iloc[0]) if f in ref_df.columns and pd.notna(ref_df[f].iloc[0]) else b_val
                lo, hi = lever_bounds[f]
                direction = float(POLICY_LEVER_DIRECTIONS[f])
                if (direction < 0 and r_val > b_val) or (direction > 0 and r_val < b_val):
                    overrides[f] = round(float(np.clip(r_val, lo, hi)), 2)
        elif "targets" in preset:
            for f, tgt in dict(preset["targets"]).items():
                b_val = float(base_map.get(f, 50.0))
                lo, hi = lever_bounds[f]
                direction = float(POLICY_LEVER_DIRECTIONS[f])
                if (direction < 0 and float(tgt) > b_val) or (direction > 0 and float(tgt) < b_val):
                    overrides[f] = round(float(np.clip(float(tgt), lo, hi)), 2)
        elif "deltas" in preset:
            for f, dv in dict(preset["deltas"]).items():
                b_val = float(base_map.get(f, 50.0))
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
        """Simulate targeted interventions with confounder adjustment, bootstrap 90% CIs, NMR/U5MR & TFR accounting."""
        yr = self._validate_year(year)
        st_name = self._resolve_state(state)
        ar = self._resolve_area(area)

        base_res = self._predict_state_stratum(st_name, yr, ar)
        base_imr = float(base_res["pred_imr"])
        base_df, rd = self._get_state_profile_df(st_name, min(yr, 2024), ar)
        ref_meds = self.X_ref_state.median() if self.X_ref_state is not None else pd.Series(dtype=float)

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
        ci_dict = {"delta_lower90": 0.0, "delta_upper90": 0.0, "delta_se": 0.0}
        if self.policy_engine is not None and not extra_overrides:
            sim_imr, eff_delta, diff_contribs, ci_dict = self.policy_engine.simulate(
                base_imr=base_imr,
                base_values=base_vals,
                overrides=lever_overrides,
                horizon_scale=1.0,
            )
        else:
            mon_delta = 0.0
            if self.policy_engine is not None and lever_overrides:
                _, mon_delta, diff_contribs, ci_dict = self.policy_engine.simulate(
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

        # Propagate both baseline forecast PI and policy-elasticity bootstrap 90% CI in quadrature
        base_half_lo = max(base_imr - float(base_res["lower_90"]), 0.6)
        base_half_hi = max(float(base_res["upper_90"]) - base_imr, 0.6)
        pol_half_lo = max(eff_delta - float(ci_dict["delta_lower90"]), 0.0)
        pol_half_hi = max(float(ci_dict["delta_upper90"]) - eff_delta, 0.0)
        sim_low = max(sim_imr - float(np.sqrt(base_half_lo**2 + pol_half_lo**2)), 0.5)
        sim_high = sim_imr + float(np.sqrt(base_half_hi**2 + pol_half_hi**2))

        ann_births_k = self._estimate_annual_births_thousands(st_name, yr)
        # Rate-only infant lives saved (holding birth cohort constant)
        est_annual_lives = max(base_imr - sim_imr, 0.0) * ann_births_k
        lives_lo = max(-float(ci_dict["delta_upper90"]), 0.0) * ann_births_k
        lives_hi = max(-float(ci_dict["delta_lower90"]), 0.0) * ann_births_k

        # TFR birth-denominator accounting when TFR is modified
        tfr_feat = "Total fertility rate (children per woman)"
        sim_births_k = ann_births_k
        if tfr_feat in overrides and tfr_feat in base_vals and base_vals[tfr_feat] > 0.5:
            tfr_ratio = float(np.clip(float(overrides[tfr_feat]) / float(base_vals[tfr_feat]), 0.55, 1.45))
            sim_births_k = ann_births_k * tfr_ratio
        total_deaths_averted_incl_tfr = max(base_imr * ann_births_k - sim_imr * sim_births_k, 0.0)

        dec_base = self.coherent_schedule.decompose(base_imr, st_name, yr) if self.coherent_schedule else {}
        dec_sim = self.coherent_schedule.decompose(sim_imr, st_name, yr) if self.coherent_schedule else {}

        return {
            "state": st_name,
            "area": ar,
            "year": yr,
            "nfhs_round_used": rd,
            "baseline_imr": round(base_imr, 2),
            "baseline_lower90": round(float(base_res["lower_90"]), 2),
            "baseline_upper90": round(float(base_res["upper_90"]), 2),
            "baseline_nmr": dec_base.get("pred_nmr", np.nan),
            "baseline_u5mr": dec_base.get("pred_u5mr", np.nan),
            "simulated_imr": round(sim_imr, 2),
            "simulated_lower90": round(sim_low, 2),
            "simulated_upper90": round(sim_high, 2),
            "simulated_nmr": dec_sim.get("pred_nmr", np.nan),
            "simulated_u5mr": dec_sim.get("pred_u5mr", np.nan),
            "delta_imr": round(eff_delta, 2),
            "delta_imr_lower90": round(float(ci_dict["delta_lower90"]), 2),
            "delta_imr_upper90": round(float(ci_dict["delta_upper90"]), 2),
            "delta_imr_se": round(float(ci_dict["delta_se"]), 3),
            "delta_nmr": round(float(dec_sim.get("pred_nmr", 0.0)) - float(dec_base.get("pred_nmr", 0.0)), 2) if dec_base else np.nan,
            "delta_u5mr": round(float(dec_sim.get("pred_u5mr", 0.0)) - float(dec_base.get("pred_u5mr", 0.0)), 2) if dec_base else np.nan,
            "lives_saved_per_100k": round(max(base_imr - sim_imr, 0.0) * 100.0, 0),
            "estimated_annual_lives_saved": int(round(est_annual_lives)),
            "estimated_annual_lives_saved_lower90": int(round(lives_lo)),
            "estimated_annual_lives_saved_upper90": int(round(lives_hi)),
            "deaths_averted_rate_effect": int(round(est_annual_lives)),
            "deaths_averted_total_incl_tfr_births": int(round(total_deaths_averted_incl_tfr)),
            "birth_volume_change_thousands": round(sim_births_k - ann_births_k, 1),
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
        """Project Baseline vs Policy IMR with bootstrap 90% CI bands & cumulative lives saved."""
        st_name = self._resolve_state(state)
        ar = self._resolve_area(area)
        y0 = self._validate_year(start_year)
        y1 = self._validate_year(end_year)
        if y1 < y0:
            raise ValueError("end_year must be >= start_year.")

        sim_0 = self.simulate_policy(st_name, overrides, year=y0, area=ar, compute_shapley=False)
        b0 = max(float(sim_0["baseline_imr"]), 0.5)
        rel_pt = float(sim_0["simulated_imr"]) / b0
        rel_lo = max(b0 + float(sim_0["delta_imr_lower90"]), 0.5) / b0
        rel_hi = max(b0 + float(sim_0["delta_imr_upper90"]), 0.5) / b0
        floor_v = self.demographic_forecaster.floor if self.demographic_forecaster is not None else 1.8

        rows: list[dict[str, Any]] = []
        cum_lives = 0.0
        cum_lo = 0.0
        cum_hi = 0.0
        for yr in range(y0, y1 + 1):
            base_r = self._predict_state_stratum(st_name, yr, ar)
            b_imr = float(base_r["pred_imr"])
            phase = 1.0 if ramp_years <= 0 else min(float(yr - y0 + 1) / float(ramp_years), 1.0)

            def _apply_rel(rf: float) -> float:
                eff_r = 1.0 + (rf - 1.0) * phase
                p = max(floor_v, floor_v + (b_imr - floor_v) * eff_r)
                return min(p, b_imr) if rf <= 1.0 else max(p, b_imr)

            p_imr = _apply_rel(rel_pt)
            p_lo = min(_apply_rel(rel_lo), p_imr)
            p_hi = max(_apply_rel(rel_hi), p_imr)

            births_k = self._estimate_annual_births_thousands(st_name, yr)
            ann_lives = max(b_imr - p_imr, 0.0) * births_k
            ann_lo = max(b_imr - p_hi, 0.0) * births_k
            ann_hi = max(b_imr - p_lo, 0.0) * births_k
            cum_lives += ann_lives
            cum_lo += ann_lo
            cum_hi += ann_hi
            rows.append(
                {
                    "state": st_name,
                    "area": ar,
                    "year": yr,
                    "baseline_imr": round(b_imr, 2),
                    "policy_imr": round(p_imr, 2),
                    "policy_imr_lower90": round(p_lo, 2),
                    "policy_imr_upper90": round(p_hi, 2),
                    "delta_imr": round(p_imr - b_imr, 2),
                    "annual_lives_saved": int(round(ann_lives)),
                    "cumulative_lives_saved": int(round(cum_lives)),
                    "cumulative_lives_saved_lower90": int(round(cum_lo)),
                    "cumulative_lives_saved_upper90": int(round(cum_hi)),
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
        """Simulate targeted monotone policy interventions with bootstrap 90% CIs for ANY of India's 714 districts."""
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
        base_vals: dict[str, float] = {
            feat: (
                float(d_row[feat])
                if feat in d_row.index and pd.notna(d_row[feat])
                else float(self.policy_engine.means[feat])
            )
            for feat in self.policy_engine.feature_names
        }

        sim_imr, eff_delta, contribs, ci_dict = self.policy_engine.simulate(
            base_imr=base_imr,
            base_values=base_vals,
            overrides=overrides,
            horizon_scale=1.0,
        )
        half_low = max(base_imr - float(base_d["lower_90"]), 0.8)
        half_high = max(float(base_d["upper_90"]) - base_imr, 0.8)
        pol_lo = max(eff_delta - float(ci_dict["delta_lower90"]), 0.0)
        pol_hi = max(float(ci_dict["delta_upper90"]) - eff_delta, 0.0)

        dec_b = self.coherent_schedule.decompose(base_imr, st_name, yr) if self.coherent_schedule else {}
        dec_s = self.coherent_schedule.decompose(sim_imr, st_name, yr) if self.coherent_schedule else {}

        return {
            "state": st_name,
            "district": dist_name,
            "year": yr,
            "baseline_imr": round(base_imr, 2),
            "baseline_lower90": round(float(base_d["lower_90"]), 2),
            "baseline_upper90": round(float(base_d["upper_90"]), 2),
            "baseline_nmr": dec_b.get("pred_nmr", np.nan),
            "baseline_u5mr": dec_b.get("pred_u5mr", np.nan),
            "simulated_imr": round(sim_imr, 2),
            "simulated_lower90": round(max(sim_imr - float(np.sqrt(half_low**2 + pol_lo**2)), 0.5), 2),
            "simulated_upper90": round(sim_imr + float(np.sqrt(half_high**2 + pol_hi**2)), 2),
            "simulated_nmr": dec_s.get("pred_nmr", np.nan),
            "simulated_u5mr": dec_s.get("pred_u5mr", np.nan),
            "delta_imr": round(eff_delta, 2),
            "delta_imr_lower90": round(float(ci_dict["delta_lower90"]), 2),
            "delta_imr_upper90": round(float(ci_dict["delta_upper90"]), 2),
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
        y0 = self._validate_year(start_year)
        y1 = self._validate_year(end_year)
        if y1 < y0:
            raise ValueError("end_year must be >= start_year.")
        sim_0 = self.simulate_district_policy(state=state, district=district, overrides=overrides, year=y0)
        st_name = str(sim_0["state"])
        dist_name = str(sim_0["district"])
        b0 = max(float(sim_0["baseline_imr"]), 0.5)
        rel_pt = float(sim_0["simulated_imr"]) / b0
        rel_lo = max(b0 + float(sim_0["delta_imr_lower90"]), 0.5) / b0
        rel_hi = max(b0 + float(sim_0["delta_imr_upper90"]), 0.5) / b0
        floor_v = self.demographic_forecaster.floor if self.demographic_forecaster is not None else 1.8

        rows: list[dict[str, Any]] = []
        for yr in range(y0, y1 + 1):
            base_d = self.predict_region(state=st_name, district=dist_name, year=yr)
            b_imr = float(base_d["pred_imr"])
            phase = 1.0 if ramp_years <= 0 else min(float(yr - y0 + 1) / float(ramp_years), 1.0)

            def _apply_rel(rf: float) -> float:
                eff_r = 1.0 + (rf - 1.0) * phase
                p = max(floor_v, floor_v + (b_imr - floor_v) * eff_r)
                return min(p, b_imr) if rf <= 1.0 else max(p, b_imr)

            p_imr = _apply_rel(rel_pt)
            p_lo = min(_apply_rel(rel_lo), p_imr)
            p_hi = max(_apply_rel(rel_hi), p_imr)
            rows.append(
                {
                    "state": st_name,
                    "district": dist_name,
                    "year": yr,
                    "baseline_imr": round(b_imr, 2),
                    "policy_imr": round(p_imr, 2),
                    "policy_imr_lower90": round(p_lo, 2),
                    "policy_imr_upper90": round(p_hi, 2),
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
        """Rank the highest-leverage actionable public-health interventions with 90% CIs."""
        yr = self._validate_year(year)
        if self.policy_engine is None:
            raise RuntimeError("Monotone policy_engine is required for recommend_top_interventions().")

        if district is not None:
            base_d = self.predict_region(state=state, district=district, year=yr)
            st_name = str(base_d["state"])
            dist_name = str(base_d["district"])
            if self.district_n6_df is None:
                raise RuntimeError("District profiles are required for district recommendations.")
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
                        "delta_imr_lower90": round(float(sim["delta_imr_lower90"]), 2),
                        "delta_imr_upper90": round(float(sim["delta_imr_upper90"]), 2),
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
                    "delta_imr_lower90": round(float(sim["delta_imr_lower90"]), 2),
                    "delta_imr_upper90": round(float(sim["delta_imr_upper90"]), 2),
                    "lives_saved_per_100k": int(round(float(sim["lives_saved_per_100k"]))),
                    "est_annual_lives_saved": int(sim["estimated_annual_lives_saved"]),
                }
            )
        return pd.DataFrame(rows).sort_values("delta_imr", ascending=True).head(top_k).reset_index(drop=True)

    def optimize_budget_allocation(
        self,
        state: str,
        budget_inr_crore: float = 250.0,
        year: int = 2024,
        area: str = "Total",
    ) -> dict[str, Any]:
        """Allocate an illustrative NHM rupee budget across feasible levers to maximize infant lives saved."""
        if self.policy_engine is None:
            raise RuntimeError("Monotone policy_engine is required for optimize_budget_allocation().")
        yr = self._validate_year(year)
        st_name = self._resolve_state(state)
        ar = self._resolve_area(area)
        base_res = self._predict_state_stratum(st_name, yr, ar)
        base_df, _ = self._get_state_profile_df(st_name, min(yr, 2024), ar)
        ref_meds = self.X_ref_state.median() if self.X_ref_state is not None else pd.Series(dtype=float)
        base_vals = {
            f: (
                float(base_df[f].iloc[0])
                if f in base_df.columns and pd.notna(base_df[f].iloc[0])
                else float(ref_meds.get(f, self.policy_engine.means[f]))
            )
            for f in self.policy_engine.feature_names
        }
        births_k = self._estimate_annual_births_thousands(st_name, yr)
        plan = self.policy_engine.optimize_budget_allocation(
            base_imr=float(base_res["pred_imr"]),
            base_values=base_vals,
            annual_births_thousands=births_k,
            budget_inr_crore=budget_inr_crore,
        )
        plan["state"] = st_name
        plan["area"] = ar
        plan["year"] = yr
        return plan

    def compute_rural_urban_equity(
        self,
        years: tuple[int, ...] = (2015, 2024, 2035, 2050),
        include_india: bool = True,
    ) -> pd.DataFrame:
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
        return generate_state_policy_brief_markdown(self, state)

    def generate_state_policy_brief_pdf(self, state: str) -> bytes:
        return generate_state_policy_brief_pdf_bytes(self, state)

    # ------------------------------------------------------------------
    # Arbitrary CSV Scoring with OOD & Missingness Diagnostics (Workstream 10)
    # ------------------------------------------------------------------

    def predict_dataframe(
        self,
        df: pd.DataFrame,
        year: int | None = 2024,
        use_state_history: bool = False,
    ) -> pd.DataFrame:
        """Predict coherent NMR/IMR/U5MR for arbitrary tabular CSVs with OOD & missingness warnings."""
        work = df.copy().reset_index(drop=True)
        if "area" not in work.columns:
            work["area"] = "Total"

        present_ratio = sum(1 for c in STATE_CLEAN_BASE_FEATURES if c in work.columns) / max(
            len(STATE_CLEAN_BASE_FEATURES), 1
        )
        use_state_core = present_ratio >= 0.50 and (
            "Total fertility rate (children per woman)" in work.columns or present_ratio >= 0.65
        )

        if use_state_core:
            feat_df = add_engineered_features(work, include_tfr=True)
            req_cols = list(self.state_feature_names)
            ref_df = self.X_ref_state
            for c in req_cols:
                if c not in feat_df.columns:
                    feat_df[c] = np.nan
            pts, lows, highs = self._predict_struct_with_pi(feat_df)
            mode_label = "Unified Structural Nowcasting Core (State Schema, 0-Lag)"
        else:
            feat_df = add_engineered_features(work, include_tfr=False)
            req_cols = list(self.district_feature_names)
            ref_df = self.X_ref_district
            for c in req_cols:
                if c not in feat_df.columns:
                    feat_df[c] = np.nan
            X_d = feat_df[req_cols]
            pts = np.clip(self.structural_district_core.predict(X_d), 0.5, None)
            qd = float(self.conformal_q90.get("struct_district", 4.5))
            lows = np.clip(pts - qd, 0.5, None)
            highs = pts + qd
            mode_label = "Unified Structural Nowcasting Core (Compact/District Schema, 0-Lag)"

        # Per-row missingness & out-of-distribution (OOD) diagnostics against NFHS training support
        non_strata = [c for c in req_cols if c not in {"is_rural", "is_urban"}]
        missing_pct = feat_df[non_strata].isna().mean(axis=1).to_numpy(dtype=float) * 100.0
        ood_counts = np.zeros(len(feat_df), dtype=int)
        if ref_df is not None and not ref_df.empty:
            for c in non_strata:
                if c in ref_df.columns and c in feat_df.columns:
                    r_lo = float(ref_df[c].quantile(0.01))
                    r_hi = float(ref_df[c].quantile(0.99))
                    span = max(r_hi - r_lo, 1.0)
                    vals = pd.to_numeric(feat_df[c], errors="coerce").to_numpy(dtype=float)
                    ood_counts += ((~np.isnan(vals)) & ((vals < r_lo - 0.15 * span) | (vals > r_hi + 0.15 * span))).astype(int)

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
        if self.coherent_schedule is not None:
            decs = [
                self.coherent_schedule.decompose(float(p), state="India", year=int(year or 2024))
                for p in pts
            ]
            out["pred_nmr"] = [d["pred_nmr"] for d in decs]
            out["pred_u5mr"] = [d["pred_u5mr"] for d in decs]
        out["risk_tier"] = [assign_risk_tier(float(v)) for v in pts]
        out["missing_feature_pct"] = np.round(missing_pct, 1)
        out["ood_feature_count"] = ood_counts
        out["quality_warning"] = [
            "High Imputation (>30% missing)"
            if mp > 30.0
            else ("OOD Feature Values" if oc >= 3 else "OK")
            for mp, oc in zip(missing_pct, ood_counts)
        ]
        out["mode_used"] = modes
        return out

    def fit(self, X: pd.DataFrame, y: np.ndarray, sample_weight: np.ndarray | None = None) -> "UnifiedIMRModel":
        if self.structural_state_core is None:
            self.structural_state_core = build_structural_candidates()["Unified_Structural_Ensemble"]
        fit_with_weight(self.structural_state_core, X[self.state_feature_names], y, sample_weight=sample_weight)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if all(c in X.columns for c in self.state_feature_names):
            return np.clip(self.structural_state_core.predict(X[self.state_feature_names]), 0.5, None)
        return np.clip(self.structural_district_core.predict(X[self.district_feature_names]), 0.5, None)

    # ------------------------------------------------------------------
    # Decoupled Versioned Artifact Bundle Serialization (Workstream 9)
    # ------------------------------------------------------------------

    def save(self, bundle_dir: Path = UNIFIED_BUNDLE_DIR) -> Path:
        """Save model as a decoupled, versioned directory bundle (manifest.json + Parquet + estimators/)."""
        bdir = Path(bundle_dir)
        tables_dir = bdir / "tables"
        est_dir = bdir / "estimators"
        tables_dir.mkdir(parents=True, exist_ok=True)
        est_dir.mkdir(parents=True, exist_ok=True)

        # Save Parquet reference tables
        table_map = {
            "state_profiles": self.state_profiles_df,
            "district_n6": self.district_n6_df,
            "district_n5": self.district_n5_df,
            "district_population": self.district_pop_df,
            "X_ref_state": self.X_ref_state,
            "X_ref_district": self.X_ref_district,
            "feature_importance": self.feature_importance_df,
        }
        saved_tables: list[str] = []
        for tname, tdf in table_map.items():
            if tdf is not None:
                tdf.to_parquet(tables_dir / f"{tname}.parquet", index=False)
                saved_tables.append(tname)

        # Save individual sklearn sub-estimators cleanly
        est_map = {
            "structural_state_core": self.structural_state_core,
            "structural_district_core": self.structural_district_core,
            "dynamic_h1_refiner": self.dynamic_h1_refiner,
            "dynamic_h2_refiner": self.dynamic_h2_refiner,
            "dynamic_h1_oot_2024": self.dynamic_h1_oot_2024,
            "dynamic_h1_oot_2022": self.dynamic_h1_oot_2022,
            "dynamic_h2_oot_2024": self.dynamic_h2_oot_2024,
            "structural_state_boot": self.structural_state_boot,
        }
        saved_ests: list[str] = []
        for ename, eobj in est_map.items():
            if eobj is not None:
                joblib.dump(eobj, est_dir / f"{ename}.joblib", compress=3)
                saved_ests.append(ename)

        def _pack_tuple_dict(d: dict[tuple[str, str], Any]) -> dict[str, Any]:
            return {f"{k[0]}|||{k[1]}": v for k, v in d.items()}

        manifest = {
            "bundle_schema_version": "7.0",
            "model_version": self.version,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "saved_tables": saved_tables,
            "saved_estimators": saved_ests,
            "h2_recursive_weight": self.h2_recursive_weight,
            "district_convergence_rate": self.district_convergence_rate,
            "rural_urban_convergence_rate": self.rural_urban_convergence_rate,
            "state_feature_names": self.state_feature_names,
            "district_feature_names": self.district_feature_names,
            "dynamic_feature_names": self.dynamic_feature_names,
            "conformal_q90": self.conformal_q90,
            "major_22_states": sorted(self.major_22_states),
            "srs_history": {st: {str(yr): float(v) for yr, v in ym.items()} for st, ym in self.srs_history.items()},
            "district_n6_ratios": _pack_tuple_dict(self.district_n6_ratios),
            "district_n5_ratios": _pack_tuple_dict(self.district_n5_ratios),
            "district_shrinkage_factors": _pack_tuple_dict(self.district_shrinkage_factors),
            "district_top_drivers": _pack_tuple_dict(self.district_top_drivers),
            "district_secondary_drivers": _pack_tuple_dict(self.district_secondary_drivers),
            "demographic_forecaster": self.demographic_forecaster.to_dict() if self.demographic_forecaster else None,
            "coherent_schedule": self.coherent_schedule.to_dict() if self.coherent_schedule else None,
            "policy_engine": self.policy_engine.to_dict() if self.policy_engine else None,
            "partial_dependence": self.partial_dependence,
            "training_summary": self.training_summary,
        }
        (bdir / "manifest.json").write_text(json.dumps(_json_sanitize(manifest), indent=2), encoding="utf-8")
        return bdir

    @classmethod
    def load(cls, bundle_dir: Path = UNIFIED_BUNDLE_DIR) -> "UnifiedIMRModel":
        """Load a decoupled v7.0 directory bundle cleanly without pickled class-path fragility."""
        bdir = Path(bundle_dir)
        manifest_path = bdir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(
                f"Unified v7.0 model bundle not found at {bdir}. Run `PYTHONPATH=src python3 scripts/run_pipeline.py` first."
            )
        m = json.loads(manifest_path.read_text(encoding="utf-8"))
        tables_dir = bdir / "tables"
        est_dir = bdir / "estimators"

        def _read_tbl(name: str) -> pd.DataFrame | None:
            p = tables_dir / f"{name}.parquet"
            return pd.read_parquet(p) if p.exists() else None

        def _read_est(name: str) -> Any:
            p = est_dir / f"{name}.joblib"
            return joblib.load(p) if p.exists() else None

        def _unpack_tuple_dict(d: dict[str, Any], cast_fn: Any) -> dict[tuple[str, str], Any]:
            out: dict[tuple[str, str], Any] = {}
            for k, v in (d or {}).items():
                parts = k.split("|||", 1)
                if len(parts) == 2:
                    out[(parts[0], parts[1])] = cast_fn(v)
            return out

        srs_hist = {
            st: {int(yr): float(v) for yr, v in ym.items()}
            for st, ym in m.get("srs_history", {}).items()
        }
        fc_data = m.get("demographic_forecaster")
        cs_data = m.get("coherent_schedule")
        pe_data = m.get("policy_engine")

        return cls(
            structural_state_core=_read_est("structural_state_core"),
            structural_district_core=_read_est("structural_district_core"),
            dynamic_h1_refiner=_read_est("dynamic_h1_refiner"),
            dynamic_h2_refiner=_read_est("dynamic_h2_refiner"),
            dynamic_h1_oot_2024=_read_est("dynamic_h1_oot_2024"),
            dynamic_h1_oot_2022=_read_est("dynamic_h1_oot_2022"),
            dynamic_h2_oot_2024=_read_est("dynamic_h2_oot_2024"),
            h2_recursive_weight=float(m.get("h2_recursive_weight", 0.0)),
            structural_state_boot=_read_est("structural_state_boot") or [],
            demographic_forecaster=HierarchicalStateSpaceB3.from_dict(fc_data) if fc_data else None,
            coherent_schedule=CoherentMortalitySchedule.from_dict(cs_data) if cs_data else None,
            policy_engine=MonotonePolicyEngine.from_dict(pe_data) if pe_data else None,
            state_feature_names=list(m.get("state_feature_names", STATE_MODEL_FEATURES)),
            district_feature_names=list(m.get("district_feature_names", DISTRICT_MODEL_FEATURES)),
            dynamic_feature_names=list(m.get("dynamic_feature_names", FUSION_CORE_FEATURES)),
            conformal_q90={str(k): float(v) for k, v in m.get("conformal_q90", {}).items()},
            srs_history=srs_hist,
            major_22_states=set(m.get("major_22_states", [])),
            state_profiles_df=_read_tbl("state_profiles"),
            district_n6_df=_read_tbl("district_n6"),
            district_n5_df=_read_tbl("district_n5"),
            district_pop_df=_read_tbl("district_population"),
            district_n6_ratios=_unpack_tuple_dict(m.get("district_n6_ratios", {}), float),
            district_n5_ratios=_unpack_tuple_dict(m.get("district_n5_ratios", {}), float),
            district_shrinkage_factors=_unpack_tuple_dict(m.get("district_shrinkage_factors", {}), float),
            district_top_drivers=_unpack_tuple_dict(m.get("district_top_drivers", {}), str),
            district_secondary_drivers=_unpack_tuple_dict(m.get("district_secondary_drivers", {}), str),
            district_convergence_rate=float(m.get("district_convergence_rate", 0.010)),
            rural_urban_convergence_rate=float(m.get("rural_urban_convergence_rate", 0.015)),
            X_ref_state=_read_tbl("X_ref_state"),
            X_ref_district=_read_tbl("X_ref_district"),
            feature_importance_df=_read_tbl("feature_importance"),
            partial_dependence=dict(m.get("partial_dependence", {})),
            training_summary=dict(m.get("training_summary", {})),
            version=str(m.get("model_version", MODEL_VERSION)),
        )


def load_unified_model(path: Path = UNIFIED_BUNDLE_DIR) -> UnifiedIMRModel:
    """Load the saved Unified Indian Child Mortality Platform v7.0 artifact bundle."""
    return UnifiedIMRModel.load(Path(path))
