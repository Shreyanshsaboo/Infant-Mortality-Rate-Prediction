"""Interactive 5-Tab Streamlit & Plotly Dashboard for the Unified Indian Child Mortality Platform (v7.0)."""

from __future__ import annotations

import difflib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
for _p in (str(SRC_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from imr_predictor.config import (  # noqa: E402
    ALL_INDIA_STATES_36,
    MAX_SUPPORTED_YEAR,
    METRICS_DIR,
    MIN_SUPPORTED_YEAR,
    MODEL_VERSION,
    NFHS4_START_YEAR,
    POLICY_LEVERS,
    POLICY_PRESETS,
    PREDICTIONS_DIR,
    RAW_DISTRICT_GEOJSON,
    RAW_GEOJSON,
    SDG32_NMR_TARGET,
    SDG32_U5MR_TARGET,
    UNIFIED_BUNDLE_DIR,
    canonicalize_state_name,
)
from imr_predictor.data_pipeline import normalize_district_key, reshape_long_to_wide  # noqa: E402
from imr_predictor.models.unified import UnifiedIMRModel, load_unified_model  # noqa: E402

st.set_page_config(
    page_title=f"Unified Indian Child Mortality Platform v{MODEL_VERSION} (1971-2050)",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data
def load_dashboard_data() -> dict[str, Any]:
    traj_df = pd.read_csv(PREDICTIONS_DIR / "unified_state_imr_1971_2050.csv")
    state_summary = pd.read_csv(PREDICTIONS_DIR / "nfhs6_state_imr_predictions.csv")
    district_preds = pd.read_csv(PREDICTIONS_DIR / "nfhs6_district_imr_estimates.csv")
    scenarios_df = pd.read_csv(PREDICTIONS_DIR / "unified_scenarios_2024_2050.csv")
    sdg_df = pd.read_csv(PREDICTIONS_DIR / "sdg_target_milestones.csv")
    equity_df = pd.read_csv(PREDICTIONS_DIR / "rural_urban_equity_gap.csv")
    h1_comp = pd.read_csv(METRICS_DIR / "unified_h1_model_comparison.csv")
    h2_comp = pd.read_csv(METRICS_DIR / "unified_h2_model_comparison.csv")
    struct_comp = pd.read_csv(METRICS_DIR / "unified_structural_comparison.csv")
    bt_all34 = pd.read_csv(METRICS_DIR / "unified_2024_backtest_all34.csv")
    lh_oot = pd.read_csv(METRICS_DIR / "unified_long_horizon_2024_backtest.csv")
    lh_roll_st = pd.read_csv(METRICS_DIR / "unified_rolling_54yr_state_backtest.csv")
    lh_roll_ind = pd.read_csv(METRICS_DIR / "unified_rolling_54yr_india_backtest.csv")
    diag_audit = pd.read_csv(METRICS_DIR / "unified_diagnostics_audit.csv")
    bt_25yr = pd.read_csv(METRICS_DIR / "unified_backtest_25yr_1999_to_2024.csv")
    bt_20yr = pd.read_csv(METRICS_DIR / "unified_backtest_20yr_2004_to_2024.csv")
    imp_df = pd.read_csv(METRICS_DIR / "feature_importance.csv")
    pd_curves = json.loads((METRICS_DIR / "partial_dependence.json").read_text(encoding="utf-8"))
    report = json.loads((METRICS_DIR / "evaluation_report.json").read_text(encoding="utf-8"))
    research_path = METRICS_DIR / "research_paper_tables.json"
    research_tables = json.loads(research_path.read_text(encoding="utf-8")) if research_path.exists() else {}
    geojson = json.loads(RAW_GEOJSON.read_text(encoding="utf-8"))
    return {
        "traj_df": traj_df,
        "state_summary": state_summary,
        "district_preds": district_preds,
        "scenarios_df": scenarios_df,
        "sdg_df": sdg_df,
        "equity_df": equity_df,
        "h1_comp": h1_comp,
        "h2_comp": h2_comp,
        "struct_comp": struct_comp,
        "bt_all34": bt_all34,
        "lh_oot": lh_oot,
        "lh_roll_st": lh_roll_st,
        "lh_roll_ind": lh_roll_ind,
        "diag_audit": diag_audit,
        "bt_25yr": bt_25yr,
        "bt_20yr": bt_20yr,
        "imp_df": imp_df,
        "pd_curves": pd_curves,
        "report": report,
        "research_tables": research_tables,
        "geojson": geojson,
    }


@st.cache_data
def load_district_geojson_with_ids(district_keys: tuple[tuple[str, str], ...]) -> tuple[dict[str, Any] | None, dict[tuple[str, str], str]]:
    """Load official LGD 783-district GeoJSON and build a state-scoped crosswalk to 714 NFHS-6 districts."""
    if not RAW_DISTRICT_GEOJSON.exists():
        return None, {}
    gj = json.loads(RAW_DISTRICT_GEOJSON.read_text(encoding="utf-8"))

    by_state_key: dict[tuple[str, str], str] = {}
    state_keys_pool: dict[str, list[str]] = {}
    for idx, feat in enumerate(gj.get("features", [])):
        props = feat.get("properties", {})
        st_c = canonicalize_state_name(str(props.get("state_name", "")))
        dk = normalize_district_key(str(props.get("district_name", "")))
        fid = f"d_{idx}"
        props["geo_uid"] = fid
        props["state_canon"] = st_c
        by_state_key[(st_c, dk)] = fid
        state_keys_pool.setdefault(st_c, []).append(dk)

    crosswalk: dict[tuple[str, str], str] = {}
    for st_n, dist in district_keys:
        dk = normalize_district_key(dist)
        if (st_n, dk) in by_state_key:
            crosswalk[(st_n, dist)] = by_state_key[(st_n, dk)]
        else:
            cands = state_keys_pool.get(st_n, [])
            hit = difflib.get_close_matches(dk, cands, n=1, cutoff=0.72)
            if hit:
                crosswalk[(st_n, dist)] = by_state_key[(st_n, hit[0])]
    return gj, crosswalk


@st.cache_resource
def get_unified_model() -> UnifiedIMRModel:
    return load_unified_model(UNIFIED_BUNDLE_DIR)


def _prepare_uploaded_dataframe(raw: pd.DataFrame) -> pd.DataFrame:
    """Normalize an uploaded wide or long health CSV via centralized pipeline helper."""
    is_long = (
        ("indicator" in raw.columns or "harmonized_indicator" in raw.columns)
        and any(c in raw.columns for c in ("value", "value_raw", "nfhs6_value"))
    )
    if is_long:
        return reshape_long_to_wide(raw, round_filter=None, area_filter="all")
    df = raw.copy()
    if "state" in df.columns:
        df["state"] = df["state"].map(canonicalize_state_name)
    return df.reset_index(drop=True)


def render_overview_tab(data: dict[str, Any], model: UnifiedIMRModel) -> None:
    traj_df: pd.DataFrame = data["traj_df"]
    state_summary: pd.DataFrame = data["state_summary"]
    scenarios_df: pd.DataFrame = data["scenarios_df"]
    sdg_df: pd.DataFrame = data["sdg_df"]
    equity_df: pd.DataFrame = data["equity_df"]
    report: dict[str, Any] = data["report"]
    geojson: dict[str, Any] = data["geojson"]

    ind = report["india_unified_summary"]
    h1_m = report["validation_h1_unseen_2024_major22"]["winner_metrics"]
    lh_25 = report["validation_long_horizon_to_2050"]["headline_25yr_1999_to_2024_states"]
    lh_ind25 = report["validation_long_horizon_to_2050"]["headline_25yr_india_54yr_rolling"]
    ind_sdg = report.get("sdg_milestones_india", {})

    # Top Coherent National KPI Row
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric(
        "All-India 2024 Coherent IMR",
        f"{ind['india_pred_2024_imr']:.1f}",
        delta=f"SRS 2024: {ind['india_official_srs_2024']:.0f} | 90% PI: {ind['india_2024_lower90']:.1f}-{ind['india_2024_upper90']:.1f}",
        delta_color="off",
    )
    c2.metric(
        "All-India 2024 NMR & U5MR",
        f"{ind['india_pred_2024_nmr']:.1f} / {ind['india_pred_2024_u5mr']:.1f}",
        delta="Coherent 0 < NMR < IMR < U5MR",
        delta_color="off",
    )
    c3.metric(
        "UN SDG 3.2 (NMR <= 12)",
        f"{ind_sdg.get('year_nmr_le_12_baseline', 'N/A')}",
        delta=f"Accelerated: {ind_sdg.get('year_nmr_le_12_accelerated', 'N/A')}",
        delta_color="off",
    )
    c4.metric(
        "UN SDG 3.2 (U5MR <= 25)",
        f"{ind_sdg.get('year_u5mr_le_25_baseline', 'N/A')}",
        delta=f"Accelerated: {ind_sdg.get('year_u5mr_le_25_accelerated', 'N/A')}",
        delta_color="off",
    )
    c5.metric(
        "Strict Causal Accuracy (1yr -> 25yr)",
        f"{h1_m['unwt_wape_acc_pct']:.1f}% -> {lh_25['maj_unwt_wape_pct']:.1f}%",
        delta=f"1yr R2={h1_m['unwt_r2_pct']:.1f}% | India 25yr R2={lh_ind25['r2_pct']:.1f}%",
        delta_color="off",
    )

    st.success(
        f"**Unified Child Mortality Platform v{MODEL_VERSION} (`outputs/models/unified_v7`, Coherent NMR <= IMR <= U5MR, 1971-2050):** "
        f"Strictly zero-look-ahead forecasting (NFHS-5 only for 2024 backtest; zero CV overrides): "
        f"1-Yr Major-22 **R2 = {h1_m['unwt_r2_pct']:.2f}%** (`PopWt R2 = {h1_m['popwt_r2_pct']:.2f}%`, `MAE = {h1_m['unwt_mae']:.2f}`) | "
        f"25-Yr (`1999->2024`) **WAPE = {lh_25['maj_unwt_wape_pct']:.2f}%** | "
        f"All-India 54-Yr Rolling 25-Yr **WAPE = {lh_ind25['wape_acc_pct']:.2f}% / R2 = {lh_ind25['r2_pct']:.2f}%**."
    )

    # Interactive Live Query Card + Coherent Multi-Outcome / 3-Scenario Overlay
    st.subheader("Instant Coherent Mortality Query & UN SDG 3.2 Outlook (Any State/UT, 1971-2050)")
    q1, q2, q3, q4, q5 = st.columns([1.2, 1.0, 0.7, 1.1, 1.0])
    with q1:
        q_state = st.selectbox(
            "Select State / UT (or All-India)",
            ["India"] + list(ALL_INDIA_STATES_36),
            index=(["India"] + list(ALL_INDIA_STATES_36)).index("Uttar Pradesh"),
            key="q_state",
        )
    with q2:
        q_year = st.slider(
            "Select Year (1971-2050)",
            min_value=MIN_SUPPORTED_YEAR,
            max_value=MAX_SUPPORTED_YEAR,
            value=2035,
            step=1,
            key="q_year",
        )
    with q3:
        q_area = st.selectbox("Area", ["Total", "Rural", "Urban"], index=0, key="q_area")
    with q4:
        window_choice = st.selectbox(
            "Trend Window",
            ["Full 80 Years (1971-2050)", "NFHS-4 to 2050 (2015-2050)", "2000-2050 (25yr Back + 26yr Fwd)"],
            index=1,
            key="q_window",
        )
    with q5:
        chart_mode = st.selectbox(
            "Chart Overlay",
            ["Coherent NMR / IMR / U5MR", "3-Scenario IMR Fan"],
            index=0,
            key="chart_mode",
        )

    res = model.predict_region(state=q_state, year=q_year, area=q_area)
    win_start = NFHS4_START_YEAR if window_choice.startswith("NFHS-4") else (2000 if window_choice.startswith("2000") else MIN_SUPPORTED_YEAR)

    if q_area == "Total":
        state_traj = traj_df[(traj_df["state"] == q_state) & (traj_df["area"] == "Total") & (traj_df["year"] >= win_start)].sort_values("year")
        sc_sub = scenarios_df[scenarios_df["state"] == q_state].sort_values("year")
    else:
        state_traj = model.predict_state_trajectory(q_state, years=range(win_start, MAX_SUPPORTED_YEAR + 1), area=q_area)
        sc_sub = model.predict_scenarios(q_state, years=range(2024, MAX_SUPPORTED_YEAR + 1), area=q_area)

    m_col, chart_col = st.columns([0.95, 1.65])
    with m_col:
        st.metric(
            f"{q_state} ({q_area}): {q_year} IMR",
            f"{res['pred_imr']:.2f} per 1,000",
            delta=f"90% PI: {res['lower_90']:.1f} to {res['upper_90']:.1f}",
            delta_color="off",
        )
        st.metric(
            f"{q_year} Coherent NMR / U5MR",
            f"{res['pred_nmr']:.2f} / {res['pred_u5mr']:.2f}",
            delta=f"Neonatal Share: {res['neonatal_share_pct']:.1f}% | PNMR: {res['pred_pnmr']:.2f}",
            delta_color="off",
        )
        sdg_hit = sdg_df[sdg_df["state"] == q_state]
        sdg_line = ""
        if not sdg_hit.empty and q_area == "Total":
            sr0 = sdg_hit.iloc[0]
            sdg_line = (
                f"**UN SDG 3.2 NMR <= 12:** {sr0['year_nmr_le_12_baseline']} (Accel: **{sr0['year_nmr_le_12_accelerated']}**)  \n"
                f"**UN SDG 3.2 U5MR <= 25:** {sr0['year_u5mr_le_25_baseline']} (Accel: **{sr0['year_u5mr_le_25_accelerated']}**)  \n"
            )
        st.caption(
            f"**Risk Tier:** {res['risk_tier']}  \n"
            f"{sdg_line}"
            f"**NFHS Profile:** {res['nfhs_round_used']}  \n"
            f"**Engine:** {res['mode_used']}"
        )
        b_col1, b_col2 = st.columns(2)
        brief_md = model.generate_state_policy_brief(q_state)
        with b_col1:
            st.download_button(
                "Policy Brief (.md)",
                data=brief_md.encode("utf-8"),
                file_name=f"policy_brief_{q_state.lower().replace(' ', '_')}.md",
                mime="text/markdown",
                key=f"dl_brief_md_{q_state}",
            )
        with b_col2:
            brief_pdf = model.generate_state_policy_brief_pdf(q_state)
            st.download_button(
                "Policy Brief (.pdf)",
                data=brief_pdf,
                file_name=f"policy_brief_{q_state.lower().replace(' ', '_')}.pdf",
                mime="application/pdf",
                key=f"dl_brief_pdf_{q_state}",
            )

    with chart_col:
        hist_part = state_traj[state_traj["year"] <= 2024]
        fc_part = state_traj[state_traj["year"] >= 2024]

        fig_tr = go.Figure()
        if chart_mode == "Coherent NMR / IMR / U5MR" and "pred_nmr" in state_traj.columns:
            fig_tr.add_trace(
                go.Scatter(
                    x=list(fc_part["year"]) + list(fc_part["year"])[::-1],
                    y=list(fc_part["upper_90"]) + list(fc_part["lower_90"])[::-1],
                    fill="toself",
                    fillcolor="rgba(13, 110, 253, 0.12)",
                    line=dict(color="rgba(255,255,255,0)"),
                    name="IMR 90% PI",
                )
            )
            fig_tr.add_trace(go.Scatter(x=state_traj["year"], y=state_traj["pred_u5mr"], mode="lines", name="Under-5 Mortality (U5MR)", line=dict(color="#dc3545", width=2.2)))
            fig_tr.add_trace(go.Scatter(x=state_traj["year"], y=state_traj["pred_imr"], mode="lines", name="Infant Mortality (IMR)", line=dict(color="#0d6efd", width=2.8)))
            fig_tr.add_trace(go.Scatter(x=state_traj["year"], y=state_traj["pred_nmr"], mode="lines", name="Neonatal Mortality (NMR)", line=dict(color="#198754", width=2.2)))
            fig_tr.add_hline(y=SDG32_U5MR_TARGET, line_dash="dot", line_color="#dc3545", annotation_text="UN SDG 3.2 U5MR <= 25")
            fig_tr.add_hline(y=SDG32_NMR_TARGET, line_dash="dot", line_color="#198754", annotation_text="UN SDG 3.2 NMR <= 12")
        else:
            fig_tr.add_trace(
                go.Scatter(
                    x=list(fc_part["year"]) + list(fc_part["year"])[::-1],
                    y=list(fc_part["upper_90"]) + list(fc_part["lower_90"])[::-1],
                    fill="toself",
                    fillcolor="rgba(13, 110, 253, 0.13)",
                    line=dict(color="rgba(255,255,255,0)"),
                    name="90% Forecast Interval",
                )
            )
            if not hist_part.empty:
                fig_tr.add_trace(go.Scatter(x=hist_part["year"], y=hist_part["pred_imr"], mode="lines", name="Causal Model History", line=dict(color="#495057", width=2.4)))
            fig_tr.add_trace(go.Scatter(x=fc_part["year"], y=fc_part["pred_imr"], mode="lines", name="Baseline Forecast (2025-2050)", line=dict(color="#0d6efd", width=3.0)))
            if not sc_sub.empty:
                fig_tr.add_trace(go.Scatter(x=sc_sub["year"], y=sc_sub["accelerated_sdg_imr"], mode="lines", name="Accelerated SDG 3.2", line=dict(color="#198754", width=2.2, dash="dash")))
                fig_tr.add_trace(go.Scatter(x=sc_sub["year"], y=sc_sub["conservative_imr"], mode="lines", name="Conservative", line=dict(color="#fd7e14", width=2.0, dash="dot")))

        srs_pts = state_traj[state_traj["official_srs_imr"].notna()]
        if not srs_pts.empty:
            fig_tr.add_trace(go.Scatter(x=srs_pts["year"], y=srs_pts["official_srs_imr"], mode="markers", name="Official RGI SRS IMR", marker=dict(color="#212529", size=5.5, symbol="diamond")))
        fig_tr.add_vline(x=2024, line_dash="dot", line_color="#0d6efd", annotation_text="2024")
        fig_tr.add_vline(x=q_year, line_dash="dash", line_color="#198754", annotation_text=f"{q_year}")
        fig_tr.update_layout(
            title=f"{q_state} ({q_area}) Coherent Child Mortality Trajectory ({win_start}-2050)",
            xaxis_title="Year",
            yaxis_title="Deaths per 1,000 live births",
            height=390,
            margin=dict(l=10, r=10, t=42, b=20),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_tr, use_container_width=True)

    # Multi-State Side-by-Side Comparison
    with st.expander("Compare Multiple States Side-by-Side (1971-2050)", expanded=False):
        cmp_col1, cmp_col2 = st.columns([2.2, 1.0])
        with cmp_col1:
            cmp_states = st.multiselect(
                "Choose 2-6 States/UTs to Compare",
                ["India"] + list(ALL_INDIA_STATES_36),
                default=["India", "Uttar Pradesh", "Bihar", "Maharashtra", "Kerala"],
                key="cmp_states",
            )
        with cmp_col2:
            cmp_start = st.slider("Start Year", 1971, 2024, 2000, step=1, key="cmp_start")
        if cmp_states:
            cmp_df = traj_df[(traj_df["state"].isin(cmp_states)) & (traj_df["area"] == "Total") & (traj_df["year"] >= cmp_start)].sort_values(["state", "year"])
            fig_cmp = px.line(cmp_df, x="year", y="pred_imr", color="state", labels={"pred_imr": "Unified IMR (per 1,000)", "year": "Year", "state": "Region"}, title=f"Multi-State IMR Convergence ({cmp_start}-2050)")
            fig_cmp.add_vline(x=2024, line_dash="dot", line_color="#0d6efd")
            fig_cmp.update_layout(height=360, margin=dict(l=10, r=10, t=35, b=20))
            st.plotly_chart(fig_cmp, use_container_width=True)

    # Rural vs Urban Equity Gap Tracker
    with st.expander("Rural vs. Urban Child-Survival Equity Gap Tracker (2015 -> 2024 -> 2050)", expanded=False):
        ind_eq = report.get("rural_urban_equity_india", {})
        if ind_eq:
            eq1, eq2, eq3, eq4 = st.columns(4)
            eq1.metric("India 2015 Rural - Urban Gap", f"{ind_eq['gap_r_minus_u_2015']:+.2f}", delta=f"Rural {ind_eq['rural_2015']:.1f} vs Urban {ind_eq['urban_2015']:.1f}", delta_color="off")
            eq2.metric("India 2024 Rural - Urban Gap", f"{ind_eq['gap_r_minus_u_2024']:+.2f}", delta=f"Rural {ind_eq['rural_2024']:.1f} vs Urban {ind_eq['urban_2024']:.1f}", delta_color="off")
            eq3.metric("India 2050 Forecast Gap", f"{ind_eq['gap_r_minus_u_2050']:+.2f}", delta=f"Rural {ind_eq['rural_2050']:.1f} vs Urban {ind_eq['urban_2050']:.1f}", delta_color="off")
            eq4.metric("Gap Narrowed (2024 -> 2050)", f"-{ind_eq['gap_reduction_2024_to_2050']:.2f} pts", delta=f"Ratio {ind_eq['ratio_r_to_u_2024']:.2f}x -> {ind_eq['ratio_r_to_u_2050']:.2f}x", delta_color="off")
        st.dataframe(equity_df, use_container_width=True, hide_index=True)

    st.divider()

    # Interactive State Choropleth & 35-Year Rankings
    mc1, mc2, mc3 = st.columns([1.0, 1.0, 1.0])
    with mc1:
        preset_years = [2050, 2045, 2040, 2035, 2030, 2026, 2025, 2024, 2020, 2015, 2010, 2000, 1991, 1981, 1971]
        map_year = st.selectbox("State Map Year (1971-2050)", preset_years, index=preset_years.index(2024), key="map_yr")
    with mc2:
        map_area = st.selectbox("Area Stratum", ["Total", "Rural", "Urban"], index=0, key="map_area")
    with mc3:
        metric_options = {
            "Infant Mortality (IMR)": "pred_imr",
            "Neonatal Mortality (NMR)": "pred_nmr",
            "Under-5 Mortality (U5MR)": "pred_u5mr",
        }
        map_metric_label = st.selectbox("Mortality Indicator", list(metric_options.keys()), index=0, key="map_metric")
        map_metric = metric_options[map_metric_label]

    sub_cached = traj_df[(traj_df["year"] == map_year) & (traj_df["area"] == map_area) & (traj_df["state"] != "India")].copy()
    map_df = sub_cached if len(sub_cached) == 36 else model.predict_all_states(years=[map_year], areas=(map_area,), include_india=False)

    col_map, col_rank = st.columns([1.1, 1.0])
    with col_map:
        st.subheader(f"All 36 States/UTs Map: {map_year} ({map_area})")
        fig_map = px.choropleth(
            map_df,
            geojson=geojson,
            locations="state",
            featureidkey="properties.state",
            color=map_metric,
            color_continuous_scale="YlOrRd",
            hover_name="state",
            hover_data={"pred_nmr": ":.2f", "pred_imr": ":.2f", "pred_u5mr": ":.2f", "lower_90": ":.1f", "upper_90": ":.1f", "risk_tier": True},
        )
        fig_map.update_geos(fitbounds="locations", visible=False)
        fig_map.update_layout(margin=dict(l=0, r=0, t=10, b=0), height=540)
        st.plotly_chart(fig_map, use_container_width=True)

    with col_rank:
        st.subheader(f"35-Year IMR Shift: 2015 -> 2024 -> 2050 ({map_area})")
        sub_sum = state_summary[(state_summary["area"] == map_area) & (state_summary["state"] != "India")].sort_values("pred_2024_imr", ascending=True)
        fig_rk = go.Figure()
        fig_rk.add_trace(go.Scatter(x=sub_sum["pred_2015_imr"], y=sub_sum["state"], mode="markers", name="2015 (NFHS-4)", marker=dict(color="#6c757d", size=7, symbol="triangle-up")))
        fig_rk.add_trace(go.Scatter(x=sub_sum["pred_2024_imr"], y=sub_sum["state"], mode="markers", name="2024 (NFHS-6)", marker=dict(color="#0d6efd", size=8)))
        fig_rk.add_trace(go.Scatter(x=sub_sum["pred_2050_imr"], y=sub_sum["state"], mode="markers", name="2050 Forecast", marker=dict(color="#198754", size=8, symbol="square")))
        fig_rk.update_layout(xaxis_title="Canonical IMR (per 1,000 live births)", yaxis=dict(tickfont=dict(size=9.5)), height=550, margin=dict(l=10, r=10, t=15, b=30), legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
        st.plotly_chart(fig_rk, use_container_width=True)

    # True UN SDG Target 3.2 Countdown Table
    st.subheader("Official UN SDG Target 3.2 Countdown (NMR <= 12 & U5MR <= 25) + National IMR Benchmarks")
    st.dataframe(sdg_df, use_container_width=True, hide_index=True)

    dl1, dl2 = st.columns(2)
    with dl1:
        st.download_button("Download Full 80-Year Coherent Trajectories CSV", data=traj_df.to_csv(index=False).encode("utf-8"), file_name="unified_state_imr_1971_2050.csv", mime="text/csv")
    with dl2:
        st.download_button("Download UN SDG 3.2 Milestones CSV", data=sdg_df.to_csv(index=False).encode("utf-8"), file_name="sdg_target_milestones.csv", mime="text/csv")


def render_district_tab(data: dict[str, Any]) -> None:
    ddf: pd.DataFrame = data["district_preds"]
    ahs = data["report"].get("validation_ahs_284_districts", {})

    st.subheader("714-District Fay-Herriot Risk Explorer & Interactive District Map (2024-2050)")
    if ahs.get("available"):
        rec_a = ahs["state_reconciled_transfer_284_districts"]
        conc_a = ahs["cross_decade_concordance_2012_vs_2024"]
        st.info(
            f"**External Ground-Truth District Validation (Official AHS 2012-13, n={ahs['n_ahs_districts']} EAG+Assam Districts):** "
            f"State-reconciled out-of-domain transfer achieves **WAPE = {rec_a['unwt_wape_acc_pct']:.1f}%**, "
            f"**Spearman rho = {rec_a['spearman_rho_pct']:.1f}%** (mean within-state rho = **{ahs['mean_within_state_spearman_rho']:.2f}**), "
            f"and 12-year cross-decade spatial concordance with NFHS-6 2024 estimates **r = {conc_a.get('imr_2012_vs_2024_pearson_r', 0.0):.3f}** (p < 0.0001)."
        )

    f0, f1, f2, f3, f4 = st.columns([0.8, 1.2, 1.0, 1.0, 1.0])
    with f0:
        yr_col_map = {2024: "est_imr_2024", 2025: "est_imr_2025", 2026: "est_imr_2026", 2030: "est_imr_2030", 2040: "est_imr_2040", 2050: "est_imr_2050"}
        sel_yr = st.selectbox("Year", [2024, 2025, 2026, 2030, 2040, 2050], index=0, key="dist_yr")
        imr_col = yr_col_map[sel_yr]
    with f1:
        states = ["All States/UTs"] + sorted(ddf["state"].unique().tolist())
        sel_state = st.selectbox("Filter by State/UT", states, index=0, key="dist_state")
    with f2:
        tiers = ["Critical (>=35)", "High (25-35)", "Moderate (15-25)", "Low (<15)"]
        sel_tiers = st.multiselect("2024 Risk Tier", tiers, default=tiers, key="dist_tier")
    with f3:
        rels = sorted(ddf["data_reliability"].dropna().unique().tolist())
        sel_rels = st.multiselect("Data Reliability", rels, default=rels, key="dist_rel")
    with f4:
        search_q = st.text_input("Search District Name", "", key="dist_search")

    filtered = ddf[ddf["risk_tier"].isin(sel_tiers) & ddf["data_reliability"].isin(sel_rels)].copy()
    if sel_state != "All States/UTs":
        filtered = filtered[filtered["state"] == sel_state]
    if search_q.strip():
        filtered = filtered[filtered["district"].str.contains(search_q.strip(), case=False, na=False)]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Filtered Districts", f"{len(filtered)}")
    k2.metric(f"Median District IMR ({sel_yr})", f"{filtered[imr_col].median():.1f}" if len(filtered) else "N/A")
    k3.metric("2024 Median NMR / U5MR", f"{filtered['est_nmr_2024'].median():.1f} / {filtered['est_u5mr_2024'].median():.1f}" if len(filtered) and "est_nmr_2024" in filtered.columns else "N/A")
    k4.metric("Median 2024 -> 2050 Change", f"{filtered['change_2024_to_2050'].median():+.1f}" if len(filtered) else "N/A")

    # Interactive 714-District Choropleth Map (using official LGD India Districts GeoJSON)
    show_dist_map = st.checkbox("Render Interactive 714-District India Choropleth Map", value=True, key="show_dmap")
    if show_dist_map and len(filtered) > 0:
        dist_keys = tuple(zip(ddf["state"].astype(str), ddf["district"].astype(str)))
        dist_gj, crosswalk = load_district_geojson_with_ids(dist_keys)
        if dist_gj is not None:
            map_f = filtered.copy()
            map_f["geo_uid"] = [crosswalk.get((str(s), str(d)), "") for s, d in zip(map_f["state"], map_f["district"])]
            map_f = map_f[map_f["geo_uid"] != ""]
            if not map_f.empty:
                fig_dm = px.choropleth(
                    map_f,
                    geojson=dist_gj,
                    locations="geo_uid",
                    featureidkey="properties.geo_uid",
                    color=imr_col,
                    color_continuous_scale="YlOrRd",
                    hover_name="district",
                    hover_data={
                        "geo_uid": False,
                        "state": True,
                        imr_col: ":.2f",
                        "est_nmr_2024": ":.1f",
                        "est_u5mr_2024": ":.1f",
                        "fay_herriot_shrinkage_weight": ":.2f",
                        "top_risk_driver": True,
                        "data_reliability": True,
                    },
                    title=f"India District-Level Child Mortality Map ({sel_yr} Unified IMR, {len(map_f)} Mapped Polygons)",
                )
                fig_dm.update_geos(fitbounds="locations", visible=False)
                fig_dm.update_traces(marker_line_width=0.25, marker_line_color="#666666")
                fig_dm.update_layout(height=540, margin=dict(l=0, r=0, t=36, b=0))
                st.plotly_chart(fig_dm, use_container_width=True)

    c_left, c_right = st.columns(2)
    with c_left:
        st.markdown(f"**2024 vs {sel_yr} Unified District IMR**")
        fig_sc = px.scatter(
            filtered,
            x="est_imr_2024",
            y="est_imr_2050" if sel_yr == 2024 else imr_col,
            color="risk_tier",
            color_discrete_map={"Low (<15)": "#198754", "Moderate (15-25)": "#ffc107", "High (25-35)": "#fd7e14", "Critical (>=35)": "#dc3545"},
            hover_name="district",
            hover_data=["state", "parent_state_2024_imr", "fay_herriot_shrinkage_weight", "top_risk_driver", "data_reliability"],
        )
        max_axis = max(filtered["est_imr_2024"].max(), filtered[imr_col].max()) * 1.05 if len(filtered) else 50
        fig_sc.add_shape(type="line", x0=0, y0=0, x1=max_axis, y1=max_axis, line=dict(dash="dash", color="gray"))
        fig_sc.update_layout(height=420, margin=dict(l=10, r=10, t=20, b=20))
        st.plotly_chart(fig_sc, use_container_width=True)

    with c_right:
        st.markdown(f"**Top 20 Priority Districts ({sel_yr} Unified IMR)**")
        top20 = filtered.sort_values(imr_col, ascending=False).head(20).iloc[::-1]
        if not top20.empty:
            top20 = top20.copy()
            top20["label"] = top20["district"] + " (" + top20["state"] + ")"
            fig_top = px.bar(
                top20,
                x=imr_col,
                y="label",
                orientation="h",
                color="risk_tier",
                color_discrete_map={"Low (<15)": "#198754", "Moderate (15-25)": "#ffc107", "High (25-35)": "#fd7e14", "Critical (>=35)": "#dc3545"},
                hover_data=["est_nmr_2024", "est_u5mr_2024", "fay_herriot_shrinkage_weight", "top_risk_driver"],
            )
            fig_top.update_layout(height=420, margin=dict(l=10, r=10, t=20, b=20), showlegend=False)
            st.plotly_chart(fig_top, use_container_width=True)

    st.dataframe(filtered, use_container_width=True, hide_index=True)
    st.download_button("Download Reconciled 714-District CSV", data=filtered.to_csv(index=False).encode("utf-8"), file_name="nfhs6_district_imr_estimates_v7.csv", mime="text/csv")


def render_simulator_tab(data: dict[str, Any], model: UnifiedIMRModel) -> None:
    st.subheader("Confounder-Adjusted Monotone Policy Simulator & Budget Optimizer (Bootstrap 90% CIs)")
    st.markdown(
        "Powered by our **Confounder-Controlled, Regime-Specific Anscombe Sqrt Monotone Policy Engine (B=200 state-cluster bootstrap)** "
        "adjusting for improved sanitation, clean fuel, and birth registration. Estimates reflect structural associations with explicit 90% uncertainty bands."
    )

    sim_scope = st.radio(
        "Geography Scope",
        ["State / UT (36 States + India)", "Individual District (714 Districts)"],
        horizontal=True,
        key="sim_scope",
    )

    if sim_scope.startswith("Individual District") and model.district_n6_df is not None:
        ddf = data["district_preds"]
        d1, d2, d3, d4 = st.columns([1.1, 1.2, 0.7, 1.3])
        with d1:
            dist_states = sorted(ddf["state"].unique().tolist())
            sim_state = st.selectbox("Select State / UT", dist_states, index=dist_states.index("Uttar Pradesh") if "Uttar Pradesh" in dist_states else 0, key="sim_dist_state")
        with d2:
            st_dists = sorted(ddf[ddf["state"] == sim_state]["district"].unique().tolist())
            sim_dist = st.selectbox("Select District", st_dists, index=st_dists.index("Lucknow") if "Lucknow" in st_dists else 0, key="sim_dist_name")
        with d3:
            sim_year = st.selectbox("Target Year", [2024, 2025, 2026, 2030, 2040, 2050], index=0, key="sim_dist_year")
        with d4:
            sel_preset = st.selectbox("One-Click Policy Package", ["Custom Sliders (No Preset)"] + list(POLICY_PRESETS.keys()), index=0, key="sim_dist_preset")

        d_row = model.district_n6_df[(model.district_n6_df["state"] == sim_state) & (model.district_n6_df["district"] == sim_dist)].iloc[0]
        means = model.policy_engine.means if model.policy_engine is not None else {}

        preset_overrides: dict[str, float] = {}
        if sel_preset != "Custom Sliders (No Preset)":
            st.info(f"**{sel_preset}:** {POLICY_PRESETS[sel_preset]['description']}")
            preset_overrides = model.get_district_policy_preset_overrides(sim_state, sim_dist, sel_preset, year=sim_year)

        st.markdown(f"#### Adjust NFHS-6 Policy Levers for **{sim_dist} ({sim_state})**")
        overrides: dict[str, float] = {}
        cols = st.columns(2)
        for d_idx, dom in enumerate(["Maternal Care", "Immunization", "Child Nutrition", "Socio-Demographic"]):
            with cols[d_idx % 2]:
                st.markdown(f"**{dom}**")
                for lever in [lv for lv in POLICY_LEVERS if lv["domain"] == dom]:
                    feat = str(lever["feature"])
                    raw_val = d_row[feat] if feat in d_row.index else np.nan
                    cur_val = float(np.clip(float(raw_val) if pd.notna(raw_val) else float(means.get(feat, 50.0)), float(lever["min"]), float(lever["max"])))
                    default_val = float(np.clip(preset_overrides.get(feat, cur_val), float(lever["min"]), float(lever["max"])))
                    sim_val = st.slider(
                        f"{lever['label']} (baseline: {cur_val:.1f} {lever['unit']})",
                        min_value=float(lever["min"]),
                        max_value=float(lever["max"]),
                        value=default_val,
                        step=float(lever["step"]),
                        key=f"dslider_{sim_state}_{sim_dist}_{sim_year}_{sel_preset}_{feat}",
                    )
                    if abs(sim_val - cur_val) > 1e-6:
                        overrides[feat] = sim_val

        d_sim = model.simulate_district_policy(sim_state, sim_dist, overrides=overrides, year=sim_year)
        d_traj = model.project_district_policy_trajectory(sim_state, sim_dist, overrides=overrides, start_year=sim_year, end_year=MAX_SUPPORTED_YEAR, ramp_years=5)
        st.divider()
        m1, m2, m3, m4 = st.columns(4)
        m1.metric(f"{sim_dist} Baseline {sim_year} IMR", f"{d_sim['baseline_imr']:.2f}", delta=f"NMR {d_sim['baseline_nmr']:.1f} | U5MR {d_sim['baseline_u5mr']:.1f}", delta_color="off")
        m2.metric("Post-Policy District IMR", f"{d_sim['simulated_imr']:.2f}", delta=f"{d_sim['delta_imr']:+.2f} (90% CI: {d_sim['delta_imr_lower90']:+.2f} to {d_sim['delta_imr_upper90']:+.2f})", delta_color="inverse")
        m3.metric("Post-Policy NMR / U5MR", f"{d_sim['simulated_nmr']:.1f} / {d_sim['simulated_u5mr']:.1f}")
        m4.metric("Lives Saved / 100k Births", f"{d_sim['lives_saved_per_100k']:,.0f}")

        contribs = {k: v for k, v in d_sim["attributions"].items() if abs(v) > 0.01}
        if contribs:
            dc1, dc2 = st.columns(2)
            with dc1:
                sorted_diff = sorted(contribs.items(), key=lambda kv: abs(kv[1]), reverse=True)[:10]
                fig_dwf = go.Figure(go.Waterfall(orientation="v", measure=["relative"] * len(sorted_diff) + ["total"], x=[k for k, _ in sorted_diff] + ["Net IMR Change"], y=[v for _, v in sorted_diff] + [sum(v for _, v in sorted_diff)], decreasing=dict(marker=dict(color="#198754")), increasing=dict(marker=dict(color="#dc3545")), totals=dict(marker=dict(color="#0d6efd"))))
                fig_dwf.update_layout(title="Additive District Policy Attribution Waterfall", yaxis_title="Delta IMR", height=390)
                st.plotly_chart(fig_dwf, use_container_width=True)
            with dc2:
                fig_dpt = go.Figure()
                fig_dpt.add_trace(go.Scatter(x=list(d_traj["year"]) + list(d_traj["year"])[::-1], y=list(d_traj["policy_imr_upper90"]) + list(d_traj["policy_imr_lower90"])[::-1], fill="toself", fillcolor="rgba(25,135,84,0.16)", line=dict(color="rgba(255,255,255,0)"), name="Policy 90% Bootstrap CI"))
                fig_dpt.add_trace(go.Scatter(x=d_traj["year"], y=d_traj["baseline_imr"], mode="lines", name="District Baseline", line=dict(color="#6c757d", width=2.3, dash="dash")))
                fig_dpt.add_trace(go.Scatter(x=d_traj["year"], y=d_traj["policy_imr"], mode="lines", name="With Policy", line=dict(color="#198754", width=3.0)))
                fig_dpt.update_layout(title=f"{sim_dist} Policy Impact Trajectory ({sim_year}-2050)", xaxis_title="Year", yaxis_title="District IMR", height=390)
                st.plotly_chart(fig_dpt, use_container_width=True)
        return

    # State / National Policy Simulator
    s1, s2, s3, s4 = st.columns([1.2, 0.8, 0.8, 1.4])
    with s1:
        all_states = ["India"] + list(ALL_INDIA_STATES_36)
        sim_state = st.selectbox("Select State / UT", all_states, index=all_states.index("Uttar Pradesh"), key="sim_state")
    with s2:
        sim_area = st.selectbox("Area", ["Total", "Rural", "Urban"], index=0, key="sim_area")
    with s3:
        sim_year = st.selectbox("Start Year", [2024, 2025, 2026, 2030, 2035, 2040], index=0, key="sim_year")
    with s4:
        sel_preset = st.selectbox("One-Click Policy Package", ["Custom Sliders (No Preset)"] + list(POLICY_PRESETS.keys()), index=0, key="sim_preset")

    preset_overrides = {}
    if sel_preset != "Custom Sliders (No Preset)":
        st.info(f"**{sel_preset}:** {POLICY_PRESETS[sel_preset]['description']}")
        preset_overrides = model.get_policy_preset_overrides(sim_state, sel_preset, year=sim_year, area=sim_area)

    base_df, _ = model._get_state_profile_df(sim_state, min(sim_year, 2024), sim_area)
    ref_meds = model.X_ref_state.median()

    st.markdown("#### Adjust NFHS-6 Policy Levers")
    overrides = {}
    cols = st.columns(2)
    for d_idx, dom in enumerate(["Maternal Care", "Immunization", "Child Nutrition", "Socio-Demographic"]):
        with cols[d_idx % 2]:
            st.markdown(f"**{dom}**")
            for lever in [lv for lv in POLICY_LEVERS if lv["domain"] == dom]:
                feat = str(lever["feature"])
                raw_val = base_df[feat].iloc[0] if feat in base_df.columns else np.nan
                cur_val = float(np.clip(float(raw_val) if pd.notna(raw_val) else float(ref_meds.get(feat, 50.0)), float(lever["min"]), float(lever["max"])))
                default_val = float(np.clip(preset_overrides.get(feat, cur_val), float(lever["min"]), float(lever["max"])))
                sim_val = st.slider(
                    f"{lever['label']} (baseline: {cur_val:.1f} {lever['unit']})",
                    min_value=float(lever["min"]),
                    max_value=float(lever["max"]),
                    value=default_val,
                    step=float(lever["step"]),
                    key=f"slider_{sim_state}_{sim_area}_{sim_year}_{sel_preset}_{feat}",
                )
                if abs(sim_val - cur_val) > 1e-6:
                    overrides[feat] = sim_val

    sim_res = model.simulate_policy(sim_state, overrides=overrides, year=sim_year, area=sim_area, compute_shapley=True)
    pol_traj = model.project_policy_trajectory(sim_state, overrides=overrides, start_year=sim_year, end_year=MAX_SUPPORTED_YEAR, area=sim_area, ramp_years=5)
    cum_lives = int(pol_traj["cumulative_lives_saved"].iloc[-1])
    cum_lo = int(pol_traj["cumulative_lives_saved_lower90"].iloc[-1])
    cum_hi = int(pol_traj["cumulative_lives_saved_upper90"].iloc[-1])

    st.divider()
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric(f"Baseline {sim_year} IMR", f"{sim_res['baseline_imr']:.2f}", delta=f"NMR {sim_res['baseline_nmr']:.1f} | U5MR {sim_res['baseline_u5mr']:.1f}", delta_color="off")
    m2.metric("Post-Policy IMR", f"{sim_res['simulated_imr']:.2f}", delta=f"{sim_res['delta_imr']:+.2f} (90% CI: {sim_res['delta_imr_lower90']:+.2f} to {sim_res['delta_imr_upper90']:+.2f})", delta_color="inverse")
    m3.metric("Post-Policy NMR / U5MR", f"{sim_res['simulated_nmr']:.1f} / {sim_res['simulated_u5mr']:.1f}", delta=f"NMR {sim_res['delta_nmr']:+.2f} | U5MR {sim_res['delta_u5mr']:+.2f}", delta_color="off")
    m4.metric("Annual Lives Saved (Rate)", f"{sim_res['estimated_annual_lives_saved']:,}", delta=f"90% CI: {sim_res['estimated_annual_lives_saved_lower90']:,}-{sim_res['estimated_annual_lives_saved_upper90']:,}", delta_color="off")
    m5.metric(f"Cumulative ({sim_year}-2050)", f"{cum_lives:,}", delta=f"90% CI: {cum_lo:,}-{cum_hi:,}", delta_color="off")

    contribs = {k: v for k, v in sim_res["attributions"].items() if abs(v) > 0.01}
    if contribs:
        wc1, wc2 = st.columns(2)
        with wc1:
            sorted_diff = sorted(contribs.items(), key=lambda kv: abs(kv[1]), reverse=True)[:10]
            fig_wf = go.Figure(go.Waterfall(orientation="v", measure=["relative"] * len(sorted_diff) + ["total"], x=[k for k, _ in sorted_diff] + ["Net IMR Change"], y=[v for _, v in sorted_diff] + [sum(v for _, v in sorted_diff)], decreasing=dict(marker=dict(color="#198754")), increasing=dict(marker=dict(color="#dc3545")), totals=dict(marker=dict(color="#0d6efd"))))
            fig_wf.update_layout(title="Exact Additive Policy Attribution Waterfall", yaxis_title="Change in IMR", height=390)
            st.plotly_chart(fig_wf, use_container_width=True)
        with wc2:
            fig_pt = go.Figure()
            fig_pt.add_trace(go.Scatter(x=list(pol_traj["year"]) + list(pol_traj["year"])[::-1], y=list(pol_traj["policy_imr_upper90"]) + list(pol_traj["policy_imr_lower90"])[::-1], fill="toself", fillcolor="rgba(25,135,84,0.16)", line=dict(color="rgba(255,255,255,0)"), name="Policy 90% Bootstrap CI"))
            fig_pt.add_trace(go.Scatter(x=pol_traj["year"], y=pol_traj["baseline_imr"], mode="lines", name="Baseline Trajectory", line=dict(color="#6c757d", width=2.3, dash="dash")))
            fig_pt.add_trace(go.Scatter(x=pol_traj["year"], y=pol_traj["policy_imr"], mode="lines", name="With Policy Intervention", line=dict(color="#198754", width=3.0)))
            fig_pt.update_layout(title=f"Policy Impact Trajectory with 90% CI ({sim_year}-2050)", xaxis_title="Year", yaxis_title="IMR (per 1,000 live births)", height=390)
            st.plotly_chart(fig_pt, use_container_width=True)
    else:
        st.info("Choose a **One-Click Policy Package** or move any slider above to compute bootstrap-CI policy trajectories.")

    # NHM Budget / Effort Allocation Optimizer (Workstream 6 & 10)
    with st.expander(f"Illustrative NHM Budget Allocation Optimizer for {sim_state}", expanded=False):
        budget_cr = st.slider("Annual Incremental NHM Budget (INR Crore)", min_value=25.0, max_value=2500.0, value=250.0, step=25.0, key="opt_budget_cr")
        opt_plan = model.optimize_budget_allocation(sim_state, budget_inr_crore=budget_cr, year=sim_year, area=sim_area)
        o1, o2, o3, o4 = st.columns(4)
        o1.metric("Allocated / Budget", f"INR {opt_plan['spent_inr_crore']:.1f} / {opt_plan['budget_inr_crore']:.0f} Cr")
        o2.metric("Optimized IMR", f"{opt_plan['optimized_imr']:.2f}", delta=f"{opt_plan['delta_imr']:+.2f} (90% CI: {opt_plan['delta_imr_ci90'][0]:+.2f} to {opt_plan['delta_imr_ci90'][1]:+.2f})", delta_color="inverse")
        o3.metric("Est. Annual Lives Saved", f"{opt_plan['est_annual_lives_saved']:,}", delta=f"90% CI: {opt_plan['est_annual_lives_saved_ci90'][0]:,}-{opt_plan['est_annual_lives_saved_ci90'][1]:,}", delta_color="off")
        o4.metric("Illustrative Cost / Life", f"INR {opt_plan['cost_per_life_saved_inr']:,}" if opt_plan.get("cost_per_life_saved_inr") else "N/A")
        if opt_plan["allocations"]:
            st.dataframe(pd.DataFrame(opt_plan["allocations"]), use_container_width=True, hide_index=True)
        st.caption(opt_plan["cost_note"])

    with st.expander(f"Top 5 Highest-Leverage Individual Interventions for {sim_state} (+10pp / -0.4 TFR Step)", expanded=False):
        s_rec = model.recommend_top_interventions(sim_state, year=sim_year, area=sim_area, step_pp=10.0, top_k=5)
        st.dataframe(s_rec[["domain", "lever", "current_value", "target_value", "delta_imr", "delta_imr_lower90", "delta_imr_upper90", "est_annual_lives_saved"]], use_container_width=True, hide_index=True)


def render_validation_tab(data: dict[str, Any]) -> None:
    report: dict[str, Any] = data["report"]
    ov = report["unified_model_overview"]
    h1_m = report["validation_h1_unseen_2024_major22"]["winner_metrics"]
    h2_m = report["validation_h2_unseen_2024"]["winner_metrics"]
    lh_25 = report["validation_long_horizon_to_2050"]["headline_25yr_1999_to_2024_states"]
    lh_9 = report["validation_long_horizon_to_2050"]["headline_9yr_nfhs4_2015_to_2024_states"]
    lh_ind25 = report["validation_long_horizon_to_2050"]["headline_25yr_india_54yr_rolling"]

    st.subheader(f"Strictly Causal Validation, OOS Conformal Calibration & Clustered Panel Analytics (v{MODEL_VERSION})")
    v1, v2, v3, v4, v5 = st.columns(5)
    v1.metric("1-Yr Strict Causal (NFHS-5)", f"R2 {h1_m['unwt_r2_pct']:.2f}%", delta=f"WAPE {h1_m['unwt_wape_acc_pct']:.2f}% | MAE {h1_m['unwt_mae']:.2f}", delta_color="off")
    v2.metric("2-Yr Strict Causal (NFHS-5)", f"R2 {h2_m['unwt_r2_pct']:.2f}%", delta=f"WAPE {h2_m['unwt_wape_acc_pct']:.2f}%", delta_color="off")
    v3.metric("9-Yr NFHS-4 (2015->24)", f"WAPE {lh_9['maj_unwt_wape_pct']:.1f}%", delta=f"R2 {lh_9['maj_unwt_r2_pct']:.1f}% | PopR2 {lh_9['maj_popwt_r2_pct']:.1f}%", delta_color="off")
    v4.metric("25-Yr State (1999->24)", f"WAPE {lh_25['maj_unwt_wape_pct']:.1f}%", delta=f"R2 {lh_25['maj_unwt_r2_pct']:.1f}% | MAE {lh_25['maj_unwt_mae']:.2f}", delta_color="off")
    v5.metric("25-Yr India 54-Yr Roll", f"WAPE {lh_ind25['wape_acc_pct']:.1f}%", delta=f"R2 {lh_ind25['r2_pct']:.1f}% | n=25", delta_color="off")

    c_l, c_r = st.columns(2)
    with c_l:
        lh_df = data["lh_oot"].copy()
        fig_h = go.Figure()
        fig_h.add_trace(go.Scatter(x=lh_df["horizon_years"], y=lh_df["maj_unwt_wape_pct"], mode="lines+markers", name="State Unweighted WAPE (%)", line=dict(color="#0d6efd", width=2.6)))
        fig_h.add_trace(go.Scatter(x=lh_df["horizon_years"], y=lh_df["maj_popwt_wape_pct"], mode="lines+markers", name="State Pop-Weighted WAPE (%)", line=dict(color="#6f42c1", width=2.4)))
        fig_h.add_trace(go.Scatter(x=lh_df["horizon_years"], y=lh_df["naive_baseline_wape_pct"], mode="lines+markers", name="Naive Persistence (%)", line=dict(color="#6c757d", dash="dot")))
        fig_h.add_hline(y=75.0, line_dash="dash", line_color="#dc3545", annotation_text="75% Target")
        fig_h.update_layout(title="Out-of-Time Accuracy Across Horizons (5-25 Yr)", xaxis_title="Forecast Horizon (Years)", yaxis_title="WAPE Accuracy (%)", height=370)
        st.plotly_chart(fig_h, use_container_width=True)

    with c_r:
        bt25 = data["bt_25yr"]
        fig_25 = px.scatter(bt25, x="actual_2024_imr", y="pred_2024_from_1999", hover_name="state", hover_data=["srs_1999", "residual"], title="25-Year Out-of-Time Backtest (Trained <= 1999 -> 2024)")
        m25 = max(bt25["actual_2024_imr"].max(), bt25["pred_2024_from_1999"].max()) * 1.12
        fig_25.add_shape(type="line", x0=0, y0=0, x1=m25, y1=m25, line=dict(dash="dash", color="#dc3545"))
        fig_25.update_layout(height=370)
        st.plotly_chart(fig_25, use_container_width=True)

    st.markdown("**Strictly Out-of-Sample Expanding Temporal Conformal Calibration & Bias Audit (54-Yr Rolling)**")
    st.dataframe(data["diag_audit"], use_container_width=True, hide_index=True)

    col_imp, col_pd = st.columns(2)
    with col_imp:
        st.markdown("**Global OOF Permutation Importance (Clean Non-Proxy Features, Top 15)**")
        top15 = data["imp_df"].head(15).iloc[::-1]
        fig_imp = px.bar(top15, x="rmse_importance_mean", y="feature", color="direction", color_discrete_map={"Risk (+IMR)": "#dc3545", "Protective (-IMR)": "#198754"}, orientation="h")
        fig_imp.update_layout(height=450, margin=dict(l=10, r=10, t=10, b=20))
        st.plotly_chart(fig_imp, use_container_width=True)

    with col_pd:
        st.markdown("**1D Partial Dependence Explorer (Clean Structural Core)**")
        pd_curves = data["pd_curves"]
        if pd_curves:
            pd_feat = st.selectbox("Select Predictor", list(pd_curves.keys()), index=0)
            curve = pd_curves[pd_feat]
            fig_pd = px.line(x=curve["grid"], y=curve["average_imr"], markers=True, labels={"x": pd_feat, "y": "Marginal Canonical IMR"})
            fig_pd.update_layout(height=410)
            st.plotly_chart(fig_pd, use_container_width=True)

    research = data.get("research_tables", {})
    if research:
        with st.expander("Research Analytics: Dynamic Ablations, Wild Cluster Bootstrap Regimes, Convergence Sensitivity & Moran's I", expanded=True):
            st.markdown("**1. Dynamic Component Ablation Study (Zero Hardcoded Numbers)**")
            st.dataframe(pd.DataFrame(research.get("component_ablation_study", [])), use_container_width=True, hide_index=True)

            st.markdown("**2. Unique State-Wave Panel & Obstetric Transition Regime Shift (Wild Cluster Bootstrap + BH-FDR q-values)**")
            mech_df = pd.DataFrame(research.get("mechanisms_and_regimes_table", []))
            if not mech_df.empty:
                st.dataframe(
                    mech_df[["indicator", "domain", "n_unique_state_waves", "pooled_wave_r", "within_state_fd_2015_2024_r", "fd_fdr_q", "high_imr_regime_r", "low_imr_regime_r", "wild_cluster_boot_p", "regime_shift_fdr_q"]],
                    use_container_width=True,
                    hide_index=True,
                )

            rc1, rc2 = st.columns(2)
            with rc1:
                st.markdown("**3. 714-District Inequality & 2050 Convergence Sensitivity Band**")
                st.dataframe(pd.DataFrame(research.get("district_inequality_sensitivity_2050", [])), use_container_width=True, hide_index=True)
            with rc2:
                st.markdown("**4. Birth-Weighted National Counterfactual Policy Packages (Bootstrap 90% CIs)**")
                pkg_df = pd.DataFrame(research.get("national_counterfactual_packages", []))
                if not pkg_df.empty:
                    st.dataframe(pkg_df[["policy_package", "baseline_india_imr_2024", "simulated_india_imr_2024", "est_annual_infant_lives_saved", "est_annual_lives_saved_lower90", "est_annual_lives_saved_upper90"]], use_container_width=True, hide_index=True)

    st.caption(
        f"Artifact Bundle: `{ov['artifact_path']}` (v{ov['model_version']}) | "
        f"Strict Causality: {ov['strict_forecasting_alignment']} | "
        f"Cross-State Error Correlation rho = {ov['cross_state_residual_corr']} | "
        f"Max District Pop-Weighted Reconcile Gap = {ov['district_parent_state_max_popwt_gap']:.4f}"
    )


def render_csv_upload_tab(model: UnifiedIMRModel) -> None:
    st.subheader("Upload Custom Health Survey CSV & Predict Coherent NMR / IMR / U5MR")
    st.markdown(
        "Upload **any wide or long-format health survey CSV**. The platform checks feature coverage and out-of-distribution (OOD) ranges "
        "against NFHS training support, lets you map custom column names, and outputs coherent NMR/IMR/U5MR with 90% prediction intervals."
    )

    sample_df = pd.DataFrame(
        [
            {"region": "Healthy Model District", "ANC: 4+ visits (%)": 88.0, "ANC visit in first trimester (%)": 86.0, "Institutional births (%)": 98.0, "Mother took IFA 100+ days (%)": 72.0, "PNC for mother within 2 days (%)": 91.0, "Child received BCG (%)": 98.0, "Child received measles/MCV 1st dose (%)": 94.0, "Children under 5 stunted (%)": 20.0, "Children under 5 underweight (%)": 18.0, "Women (15-49) with 10+ years schooling (%)": 76.0, "Women 20-24 married before age 18 (%)": 7.0, "Total fertility rate (children per woman)": 1.7},
            {"region": "Moderate Rural Block", "ANC: 4+ visits (%)": 58.0, "ANC visit in first trimester (%)": 64.0, "Institutional births (%)": 86.0, "Mother took IFA 100+ days (%)": 40.0, "PNC for mother within 2 days (%)": 76.0, "Child received BCG (%)": 93.0, "Child received measles/MCV 1st dose (%)": 85.0, "Children under 5 stunted (%)": 35.0, "Children under 5 underweight (%)": 31.0, "Women (15-49) with 10+ years schooling (%)": 44.0, "Women 20-24 married before age 18 (%)": 22.0, "Total fertility rate (children per woman)": 2.3},
            {"region": "High-Priority Aspirational Block", "ANC: 4+ visits (%)": 32.0, "ANC visit in first trimester (%)": 46.0, "Institutional births (%)": 70.0, "Mother took IFA 100+ days (%)": 19.0, "PNC for mother within 2 days (%)": 60.0, "Child received BCG (%)": 85.0, "Child received measles/MCV 1st dose (%)": 74.0, "Children under 5 stunted (%)": 46.0, "Children under 5 underweight (%)": 43.0, "Women (15-49) with 10+ years schooling (%)": 25.0, "Women 20-24 married before age 18 (%)": 38.0, "Total fertility rate (children per woman)": 3.1},
        ]
    )

    u1, u2, u3 = st.columns([1.4, 0.8, 0.9])
    with u1:
        uploaded = st.file_uploader("Upload CSV File (Wide or Long Format)", type=["csv"], key="csv_upload")
    with u2:
        csv_year = st.number_input("Target Year", min_value=1971, max_value=2050, value=2024, step=1, key="csv_yr")
    with u3:
        use_hist = st.checkbox("Fuse Known Indian State SRS History", value=False, key="csv_hist")

    st.download_button("Download Sample Template CSV", data=sample_df.to_csv(index=False).encode("utf-8"), file_name="sample_imr_input_template.csv", mime="text/csv")

    if uploaded is not None:
        raw_df = pd.read_csv(uploaded)
        st.success(f"Loaded uploaded CSV: **{len(raw_df)} rows x {len(raw_df.columns)} columns**.")
        prep_df = _prepare_uploaded_dataframe(raw_df)

        # Optional Interactive Column Mapper for non-standard CSV schemas
        with st.expander("Map Custom CSV Column Names to Canonical Indicators (Optional)", expanded=False):
            avail_cols = ["(Not Mapped)"] + list(prep_df.columns)
            rename_map: dict[str, str] = {}
            for lv in POLICY_LEVERS[:6]:
                canon = str(lv["feature"])
                if canon not in prep_df.columns:
                    picked = st.selectbox(f"Map column for '{canon}'", avail_cols, index=0, key=f"map_{canon}")
                    if picked != "(Not Mapped)":
                        rename_map[picked] = canon
            if rename_map:
                prep_df = prep_df.rename(columns=rename_map)
    else:
        st.caption("Showing live preview predictions on the **3-region sample template** below:")
        prep_df = sample_df.copy()

    preds_out = model.predict_dataframe(prep_df, year=int(csv_year), use_state_history=bool(use_hist))

    # Explicit Missingness & OOD Diagnostics Banner (Workstream 10)
    high_imp = int((preds_out["missing_feature_pct"] > 30.0).sum())
    ood_rows = int((preds_out["ood_feature_count"] >= 3).sum())
    if high_imp > 0 or ood_rows > 0:
        st.warning(
            f"**Data Quality Diagnostic:** {high_imp}/{len(preds_out)} rows have >30% missing indicators (median-imputed) "
            f"and {ood_rows}/{len(preds_out)} rows have >=3 out-of-distribution (OOD) feature values relative to NFHS training bounds. "
            f"Interpret intervals cautiously or map additional columns above."
        )

    st.dataframe(preds_out, use_container_width=True, hide_index=True)

    label_col = next((c for c in ("district", "region", "state") if c in preds_out.columns), None)
    plot_df = preds_out.head(25).copy()
    plot_df["_label"] = plot_df[label_col].astype(str) if label_col else [f"Row {i+1}" for i in range(len(plot_df))]
    fig_up = go.Figure()
    fig_up.add_trace(
        go.Bar(
            x=plot_df["_label"],
            y=plot_df["pred_imr"],
            error_y=dict(type="data", symmetric=False, array=np.maximum(plot_df["imr_upper90"] - plot_df["pred_imr"], 0.0), arrayminus=np.maximum(plot_df["pred_imr"] - plot_df["imr_lower90"], 0.0)),
            marker_color="#0d6efd",
            name="Predicted IMR",
        )
    )
    fig_up.update_layout(title="Predicted Canonical IMR with 90% Prediction Intervals", yaxis_title="IMR (per 1,000 live births)", height=360)
    st.plotly_chart(fig_up, use_container_width=True)

    st.download_button("Download Predictions CSV", data=preds_out.to_csv(index=False).encode("utf-8"), file_name="predicted_coherent_mortality.csv", mime="text/csv")


def main() -> None:
    st.title(f"Unified Indian Child Mortality Platform v{MODEL_VERSION} (1971-2050)")
    st.caption(
        "Coherent NMR / IMR / U5MR | Official UN SDG Target 3.2 (NMR <= 12, U5MR <= 25) | "
        "Strictly Causal State-Space B3 | Fay-Herriot 714-District Map | Bootstrap-CI Policy & Budget Optimizer"
    )

    data = load_dashboard_data()
    model = get_unified_model()

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "India Explorer & SDG 3.2 (1971-2050)",
            "714-District Map & Risk Explorer",
            "Policy Simulator & Budget Optimizer",
            "Causal Validation & Panel Analytics",
            "Upload Custom CSV & Predict",
        ]
    )

    with tab1:
        render_overview_tab(data, model)
    with tab2:
        render_district_tab(data)
    with tab3:
        render_simulator_tab(data, model)
    with tab4:
        render_validation_tab(data)
    with tab5:
        render_csv_upload_tab(model)


if __name__ == "__main__":
    main()
