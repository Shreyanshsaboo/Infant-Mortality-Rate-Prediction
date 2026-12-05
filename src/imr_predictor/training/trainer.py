"""Master training orchestration for the Unified Indian Child Mortality Platform (v7.0)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from imr_predictor.config import (
    ALL_INDIA_STATES_36,
    CONFOUNDED_PROXY_FEATURES,
    DISTRICT_MODEL_FEATURES,
    FUSION_CORE_FEATURES,
    MODEL_VERSION,
    MODELS_DIR,
    OWID_IGME_CSV,
    POLICY_LEVER_DIRECTIONS,
    POLICY_LEVERS,
    SRS_HISTORICAL_CSV,
    SRS_PANEL_CSV,
    STATE_MODEL_FEATURES,
    STATE_POP_MILLIONS,
    UNIFIED_BUNDLE_DIR,
    canonicalize_state_name,
)
from imr_predictor.data_pipeline import (
    build_ahs_district_benchmark,
    build_district_population_table,
    build_unified_training_panels,
)
from imr_predictor.models.demographic import (
    CoherentMortalitySchedule,
    build_causal_nfhs_readiness_residuals,
    fit_igme_forecaster_strict,
    load_owid_global_peers,
)
from imr_predictor.models.policy import MonotonePolicyEngine
from imr_predictor.models.short_term import train_and_validate_short_term
from imr_predictor.models.structural import (
    compute_fay_herriot_district_ratios,
    estimate_empirical_convergence_rates,
    train_and_validate_structural,
    validate_districts_on_ahs,
)
from imr_predictor.models.unified import UnifiedIMRModel
from imr_predictor.schemas import validate_srs_historical, validate_srs_panel
from imr_predictor.training.backtest import (
    evaluate_long_horizon_backtests,
    run_uniform_peer_b3_ablation,
)


def _compute_district_actionable_drivers(
    district_n6: pd.DataFrame,
    policy_engine: MonotonePolicyEngine,
) -> tuple[dict[tuple[str, str], str], dict[tuple[str, str], str]]:
    """Rank top-2 actionable risk drivers per district strictly from clean, epidemiologically signed levers."""
    lever_meta = {str(lv["feature"]): str(lv["label"]) for lv in POLICY_LEVERS}
    top_drivers: dict[tuple[str, str], str] = {}
    sec_drivers: dict[tuple[str, str], str] = {}
    avail_levers = [
        f
        for f in policy_engine.feature_names
        if f in district_n6.columns and f not in CONFOUNDED_PROXY_FEATURES
    ]

    for _, r in district_n6.iterrows():
        st = str(r["state"])
        dist = str(r["district"])
        scored: list[tuple[float, str]] = []
        for f in avail_levers:
            val = r[f]
            if pd.isna(val):
                continue
            z = (float(val) - policy_engine.means[f]) / max(policy_engine.stds[f], 1e-6)
            # Positive risk burden = z * direction * weight (> 0 means worse than national median)
            risk_contrib = z * float(POLICY_LEVER_DIRECTIONS[f]) * float(policy_engine.weights_std[f])
            if risk_contrib > 0.01:
                scored.append((risk_contrib, lever_meta.get(f, f)))
        scored.sort(key=lambda t: t[0], reverse=True)
        top_drivers[(st, dist)] = scored[0][1] if len(scored) >= 1 else "Near-Benchmark Maternal & Child Profile"
        sec_drivers[(st, dist)] = scored[1][1] if len(scored) >= 2 else "N/A"
    return top_drivers, sec_drivers


def train_unified_imr_model(
    state_panel_df: pd.DataFrame,
    district_n6: pd.DataFrame,
    district_n5: pd.DataFrame,
    srs_panel_path: Path = SRS_PANEL_CSV,
    srs_historical_path: Path = SRS_HISTORICAL_CSV,
    owid_igme_path: Path = OWID_IGME_CSV,
    save_path: Path = UNIFIED_BUNDLE_DIR,
    random_state: int = 42,
) -> tuple[UnifiedIMRModel, dict[str, Any]]:
    """Train, strictly causally validate, calibrate, and export the v7.0 Unified Child Mortality Platform."""
    srs_panel_df = pd.read_csv(srs_panel_path)
    validate_srs_panel(srs_panel_df)
    srs_panel_df["state"] = srs_panel_df["state"].map(canonicalize_state_name)

    srs_hist_df = pd.read_csv(srs_historical_path)
    validate_srs_historical(srs_hist_df)
    srs_hist_df["state"] = srs_hist_df["state"].map(canonicalize_state_name)

    # Merge full 1971-2024 official RGI SRS history dictionary (wide y1971..y2024 format)
    srs_history: dict[str, dict[int, float]] = {}
    for _, row in srs_hist_df.iterrows():
        st = str(row["state"])
        for col in srs_hist_df.columns:
            if col.startswith("y") and col[1:].isdigit() and pd.notna(row[col]):
                srs_history.setdefault(st, {})[int(col[1:])] = float(row[col])
    for _, row in srs_panel_df.iterrows():
        st = str(row["state"])
        for yr in range(2015, 2025):
            col = f"y{yr}"
            if col in row.index and pd.notna(row[col]):
                srs_history.setdefault(st, {})[yr] = float(row[col])

    major_22_states = set(srs_panel_df.loc[srs_panel_df["y2023"].notna(), "state"].tolist())

    # 1. Build strictly causal forecasting + contemporaneous structural + unique state-wave panels
    panels = build_unified_training_panels(state_panel_df, srs_panel_path=srs_panel_path, save_outputs=True)
    struct_df = panels["structural_panel_df"]
    unique_wave_df = panels["unique_wave_panel_df"]
    h1_df = panels["h1_panel_df"]
    h2_df = panels["h2_panel_df"]

    # 2. Strictly causal near-term refiners (h=1, h=2) with zero CV overrides & pre-2024 OOS conformal PIs
    st_res = train_and_validate_short_term(
        h1_df=h1_df,
        h2_df=h2_df,
        panel_df=state_panel_df,
        srs_panel_df=srs_panel_df,
        random_state=random_state,
    )

    # 3. Clean zero-lag structural State & District cores (pruned proxies, GroupKFold CV)
    str_res = train_and_validate_structural(struct_df=struct_df, random_state=random_state)

    # 4. Coherent Multi-Outcome Age-Schedule Engine (0 < NMR < IMR < U5MR)
    coherent_schedule = CoherentMortalitySchedule.fit_from_sources(state_panel_df=state_panel_df, max_year=2024)

    # 5. Strictly leak-free long-horizon B3 tuning (pre-cutoff <=2019), OOS conformal calibration & dynamic ablation
    countries_df = load_owid_global_peers(owid_igme_path)
    lh_res = evaluate_long_horizon_backtests(
        srs_history=srs_history,
        major_22_states=major_22_states,
        countries_df=countries_df,
        panel_df=state_panel_df,
        floor=1.8,
    )
    uniform_peer_ablation = run_uniform_peer_b3_ablation(
        srs_history=srs_history,
        major_22_states=major_22_states,
        countries_df=countries_df,
        panel_df=state_panel_df,
        floor=1.8,
    )

    b3_cfg = lh_res["selected_b3_hyperparameters"]
    fc_prod = fit_igme_forecaster_strict(
        countries_df=countries_df,
        max_year=2024,
        srs_history=srs_history,
        major_22_states=major_22_states,
        floor=1.8,
        india_weight=float(b3_cfg["india_weight"]),
        eb_shrink=float(b3_cfg["eb_shrink"]),
        sa_high_imr_boost=float(b3_cfg["sa_high_imr_boost"]),
        sa_imr_midpoint=float(b3_cfg["sa_imr_midpoint"]),
        nfhs_readiness_coef=float(b3_cfg["nfhs_readiness_coef"]),
    )
    fc_prod.horizon_q90_log_excess = dict(lh_res["horizon_q90_log_excess"])
    fc_prod.cross_state_corr = float(lh_res["cross_state_residual_corr"])

    for st in ALL_INDIA_STATES_36 + ["India"]:
        hmap = srs_history.get(st, {})
        pop_m = 1400.0 if st == "India" else float(STATE_POP_MILLIONS.get(st, 1.0))
        fc_prod.state_deltas[st] = fc_prod.estimate_state_delta(hmap, max_year=2024, pop_m=pop_m, state=st)

    nfhs6_resids = build_causal_nfhs_readiness_residuals(state_panel_df, srs_history, max_year=2025, floor=fc_prod.floor)
    nfhs_coef = float(b3_cfg["nfhs_readiness_coef"])
    fc_prod.nfhs_nudges = {
        st: round(float(np.clip(z * nfhs_coef, -0.020, 0.020)), 5) for st, z in nfhs6_resids.items()
    }

    # 6. Confounder-Controlled Regime-Specific Anscombe Sqrt Monotone Policy Engine (B=200 bootstrap)
    policy_engine = MonotonePolicyEngine.fit_from_canonical_panel(
        struct_df=struct_df,
        state_panel_df=state_panel_df,
        n_boot=200,
        seed=random_state,
    )

    # 7. Census 2011 district populations + Fay-Herriot shrinkage + population-weighted raking + empirical convergence
    district_pop_df = build_district_population_table(district_n6)
    district_pop_map = {
        (str(r["state"]), str(r["district"])): float(r["est_pop_2024"])
        for _, r in district_pop_df.iterrows()
    }
    dist_n6_ratios, dist_shrink_factors = compute_fay_herriot_district_ratios(
        str_res["dist_final_model"], district_n6, list(DISTRICT_MODEL_FEATURES), district_pop_map=district_pop_map
    )
    dist_n5_ratios, _ = compute_fay_herriot_district_ratios(
        str_res["dist_final_model"], district_n5, list(DISTRICT_MODEL_FEATURES), district_pop_map=district_pop_map
    )
    conv_info = estimate_empirical_convergence_rates(
        dist_n5_ratios=dist_n5_ratios,
        dist_n6_ratios=dist_n6_ratios,
        district_n5=district_n5,
        state_panel_df=state_panel_df,
        struct_model=str_res["struct_final_model"],
        state_feats=list(STATE_MODEL_FEATURES),
    )

    top_drivers, sec_drivers = _compute_district_actionable_drivers(district_n6, policy_engine)

    conformal_q90 = {
        **st_res["conformal_q90_short"],
        "struct_state": float(str_res["q90_struct_state"]),
        "struct_district": float(str_res["q90_struct_dist"]),
        "dist_ecological": round(float(str_res["q90_struct_dist"]) * 0.60, 3),
    }

    training_summary = {
        "model_version": MODEL_VERSION,
        "selected_h1_model": st_res["h1_winner_name"],
        "selected_h2_model": st_res["h2_winner_name"],
        "selected_h2_base_model": st_res["h2_base_name"],
        "h2_recursive_weight": st_res["h2_recursive_weight"],
        "selected_structural_model": str_res["struct_winner_name"],
        "selected_b3_hyperparameters": b3_cfg,
        "cross_state_residual_corr": lh_res["cross_state_residual_corr"],
        "h1_oot_2024_major22": st_res["h1_oot_2024_major22"],
        "h2_oot_2024_major22": st_res["h2_oot_2024_major22"],
        "oot_2024_all34_combined": st_res["oot_2024_all34_combined"],
        "oot_2024_major22_pi_coverage_90": st_res["oot_2024_major22_pi_coverage_90"],
        "oot_2024_all34_pi_coverage_90": st_res["oot_2024_all34_pi_coverage_90"],
        "oot_2024_h2_major22_pi_coverage_90": st_res["oot_2024_h2_major22_pi_coverage_90"],
        "structural_oot_2024_state": str_res["struct_oot_2024_row"],
        "proxy_feature_audit": str_res["proxy_feature_audit"],
        "district_oot_2024_all34": str_res["dist_oot_2024_all34"],
        "district_oot_2024_maj22": str_res["dist_oot_2024_maj22"],
        "coherent_schedule_validation": coherent_schedule.validation_metrics,
        "policy_engine_fit": policy_engine.fit_metrics,
        "empirical_convergence_rates": conv_info,
        "uniform_peer_b3_ablation": uniform_peer_ablation,
        "horizon_q90_log_excess": lh_res["horizon_q90_log_excess"],
        "conformal_q90": conformal_q90,
        "n_unique_state_wave_rows": int(len(unique_wave_df)),
        "district_population_matches": {
            "exact": int((district_pop_df["match_method"] == "exact").sum()),
            "fuzzy": int((district_pop_df["match_method"] == "fuzzy").sum()),
            "imputed": int((district_pop_df["match_method"] == "state_median_imputed").sum()),
        },
    }

    unified_model = UnifiedIMRModel(
        structural_state_core=str_res["struct_final_model"],
        structural_district_core=str_res["dist_final_model"],
        dynamic_h1_refiner=st_res["h1_final_model"],
        dynamic_h2_refiner=st_res["h2_final_model"],
        dynamic_h1_oot_2024=st_res["h1_oot_2024_model"],
        dynamic_h1_oot_2022=st_res["h1_oot_2022_model"],
        dynamic_h2_oot_2024=st_res["h2_oot_2024_model"],
        h2_recursive_weight=float(st_res["h2_recursive_weight"]),
        structural_state_boot=str_res["struct_boot"],
        demographic_forecaster=fc_prod,
        coherent_schedule=coherent_schedule,
        policy_engine=policy_engine,
        state_feature_names=list(STATE_MODEL_FEATURES),
        district_feature_names=list(DISTRICT_MODEL_FEATURES),
        dynamic_feature_names=list(FUSION_CORE_FEATURES),
        conformal_q90=conformal_q90,
        srs_history=srs_history,
        major_22_states=major_22_states,
        state_profiles_df=state_panel_df.copy(),
        district_n6_df=district_n6.copy(),
        district_n5_df=district_n5.copy(),
        district_pop_df=district_pop_df.copy(),
        district_n6_ratios=dist_n6_ratios,
        district_n5_ratios=dist_n5_ratios,
        district_shrinkage_factors=dist_shrink_factors,
        district_top_drivers=top_drivers,
        district_secondary_drivers=sec_drivers,
        district_convergence_rate=float(conv_info["district_convergence_rate_empirical"]),
        rural_urban_convergence_rate=float(conv_info["rural_urban_convergence_rate_empirical"]),
        X_ref_state=str_res["X_ref_state"],
        X_ref_district=str_res["X_ref_district"],
        feature_importance_df=str_res["importance_df"],
        partial_dependence=str_res["partial_dependence"],
        training_summary=training_summary,
        version=MODEL_VERSION,
    )

    # 8. External Ground-Truth District Validation on Official AHS 2012-13 (284 EAG+Assam districts)
    ahs_df = build_ahs_district_benchmark(district_n6=district_n6)
    dist_2024_df = unified_model.predict_all_districts(year=2024).rename(
        columns={"unified_est_imr": "est_imr_2024", "est_nmr": "est_nmr_2024", "est_u5mr": "est_u5mr_2024"}
    )
    ahs_validation = validate_districts_on_ahs(
        ahs_df=ahs_df,
        state_panel_df=state_panel_df,
        district_n6_est_df=dist_2024_df,
        srs_history=srs_history,
    )
    unified_model.training_summary["ahs_district_validation"] = ahs_validation

    # 9. Save decoupled v7.0 directory bundle and clean up legacy monolithic pickle if present
    if save_path is not None:
        unified_model.save(save_path)
        legacy_pkl = MODELS_DIR / "unified_imr_model.joblib"
        if legacy_pkl.exists():
            legacy_pkl.unlink()

    artifacts: dict[str, Any] = {
        "h1_comparison_df": st_res["h1_comparison_df"],
        "h2_comparison_df": st_res["h2_comparison_df"],
        "structural_comparison_df": str_res["structural_comparison_df"],
        "backtest_2024_all34_df": st_res["backtest_2024_all34_df"],
        "backtest_2024_h2_df": st_res["backtest_2024_h2_df"],
        "oot_2024_long_horizon_df": lh_res["oot_2024_long_horizon_df"],
        "rolling_state_long_horizon_df": lh_res["rolling_state_long_horizon_df"],
        "rolling_india_54yr_df": lh_res["rolling_india_54yr_df"],
        "diagnostics_audit_df": lh_res["diagnostics_audit_df"],
        "backtest_25yr_1999_to_2024_df": lh_res["backtest_25yr_1999_to_2024_df"],
        "backtest_20yr_2004_to_2024_df": lh_res["backtest_20yr_2004_to_2024_df"],
        "backtest_nfhs4_2015_to_2024_df": lh_res["backtest_nfhs4_2015_to_2024_df"],
        "feature_importance_df": str_res["importance_df"],
        "unique_wave_panel_df": unique_wave_df,
        "structural_panel_df": struct_df,
        "ahs_validation": ahs_validation,
        "training_summary": unified_model.training_summary,
    }
    return unified_model, artifacts
