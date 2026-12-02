"""Interactive Streamlit & Plotly Dashboard for the Single Unified Indian IMR Predictor (2015-2026)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from imr_predictor.config import (  # noqa: E402
    ALL_INDIA_STATES_36,
    MAX_SUPPORTED_YEAR,
    METRICS_DIR,
    MIN_SUPPORTED_YEAR,
    POLICY_LEVERS,
    PREDICTIONS_DIR,
    RAW_GEOJSON,
    UNIFIED_MODEL_PATH,
)
from imr_predictor.unified_model import UnifiedIMRModel, load_unified_model  # noqa: E402

st.set_page_config(
    page_title="Unified Indian IMR Predictor (2015–2026)",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data
def load_dashboard_data() -> dict:
    traj_df = pd.read_csv(PREDICTIONS_DIR / "unified_state_imr_2015_2026.csv")
    state_summary = pd.read_csv(PREDICTIONS_DIR / "nfhs6_state_imr_predictions.csv")
    district_preds = pd.read_csv(PREDICTIONS_DIR / "nfhs6_district_imr_estimates.csv")
    h1_comp = pd.read_csv(METRICS_DIR / "unified_h1_model_comparison.csv")
    h2_comp = pd.read_csv(METRICS_DIR / "unified_h2_model_comparison.csv")
    struct_comp = pd.read_csv(METRICS_DIR / "unified_structural_comparison.csv")
    bt_all34 = pd.read_csv(METRICS_DIR / "unified_2024_backtest_all34.csv")
    bt_h2 = pd.read_csv(METRICS_DIR / "unified_2024_h2_backtest_all34.csv")
    imp_df = pd.read_csv(METRICS_DIR / "feature_importance.csv")
    pd_curves = json.loads((METRICS_DIR / "partial_dependence.json").read_text(encoding="utf-8"))
    report = json.loads((METRICS_DIR / "evaluation_report.json").read_text(encoding="utf-8"))
    geojson = json.loads(RAW_GEOJSON.read_text(encoding="utf-8"))
    return {
        "traj_df": traj_df,
        "state_summary": state_summary,
        "district_preds": district_preds,
        "h1_comp": h1_comp,
        "h2_comp": h2_comp,
        "struct_comp": struct_comp,
        "bt_all34": bt_all34,
        "bt_h2": bt_h2,
        "imp_df": imp_df,
        "pd_curves": pd_curves,
        "report": report,
        "geojson": geojson,
    }


@st.cache_resource
def get_unified_model() -> UnifiedIMRModel:
    return load_unified_model(UNIFIED_MODEL_PATH)


def render_overview_tab(data: dict, model: UnifiedIMRModel) -> None:
    traj_df: pd.DataFrame = data["traj_df"]
    state_summary: pd.DataFrame = data["state_summary"]
    report: dict = data["report"]
    geojson: dict = data["geojson"]

    ind = report["india_unified_summary"]
    h1_m = report["validation_h1_unseen_2024_major22"]["winner_metrics"]
    all34_m = report["validation_unified_unseen_2024_all34"]["metrics"]
    h2_m = report["validation_h2_unseen_2024"]["winner_metrics"]
    st_m = report["validation_h0_structural_zero_lag"]["state_core_metrics"]

    # Top National KPI Row
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric(
        "All-India 2024 Unified IMR",
        f"{ind['india_pred_2024_imr']:.1f}",
        delta=f"Official SRS 2024: {ind['india_official_srs_2024']:.0f}",
        delta_color="off",
    )
    c2.metric(
        "All-India 2025 Forecast",
        f"{ind['india_pred_2025_imr']:.1f}",
        delta=f"{ind['india_pred_2025_imr'] - ind['india_pred_2024_imr']:+.1f} vs 2024",
        delta_color="inverse",
    )
    c3.metric(
        "All-India 2026 Forecast",
        f"{ind['india_pred_2026_imr']:.1f}",
        delta=f"{ind['india_pred_2026_imr'] - ind['india_pred_2024_imr']:+.1f} vs 2024",
        delta_color="inverse",
    )
    c4.metric(
        "1-Yr Unseen 2024 Accuracy",
        f"R² {h1_m['unwt_r2_pct']:.1f}%",
        delta=f"WAPE {h1_m['unwt_wape_acc_pct']:.1f}% · MAE {h1_m['unwt_mae']:.2f}",
        delta_color="off",
    )
    c5.metric(
        "2-Yr Unseen 2024 Accuracy",
        f"R² {h2_m['unwt_r2_pct']:.1f}%",
        delta=f"Validates 2026 · WAPE {h2_m['unwt_wape_acc_pct']:.1f}%",
        delta_color="off",
    )

    st.success(
        f"**ONE Unified Model (`unified_imr_model.joblib`, Canonical Annual SRS-Harmonized IMR Scale, 2015–2026):** "
        f"Unseen 2024 Major-22 **R² = {h1_m['unwt_r2_pct']:.2f}%** (`WAPE = {h1_m['unwt_wape_acc_pct']:.2f}%`, `PopWt R² = {h1_m['popwt_r2_pct']:.2f}%`) · "
        f"All-34 States Combined **R² = {all34_m['unwt_r2_pct']:.2f}%** (`PopWt R² = {all34_m['popwt_r2_pct']:.2f}%`) · "
        f"2-Year Horizon (2026) **R² = {h2_m['unwt_r2_pct']:.2f}%** · "
        f"Zero-Lag Unseen Regions **PopWt R² = {st_m['oot2024_maj22_popwt_r2_pct']:.2f}%** · "
        f"Zero scale gap across all 36 States/UTs & 714 reconciled Districts."
    )

    # Interactive Live Query Card: ANY State/UT + ANY Year (2015-2026) + Area
    st.subheader("Instant Unified IMR Query — Any Indian State/UT & Any Year Before 2027 (2015–2026)")
    q1, q2, q3 = st.columns([1.4, 1.0, 1.0])
    with q1:
        q_state = st.selectbox(
            "Select State / UT (or All-India)",
            ["India"] + list(ALL_INDIA_STATES_36),
            index=(["India"] + list(ALL_INDIA_STATES_36)).index("Uttar Pradesh"),
            key="q_state",
        )
    with q2:
        q_year = st.slider(
            "Select Year (< 2027)",
            min_value=MIN_SUPPORTED_YEAR,
            max_value=MAX_SUPPORTED_YEAR,
            value=2024,
            step=1,
            key="q_year",
        )
    with q3:
        q_area = st.selectbox("Area Stratum", ["Total", "Rural", "Urban"], index=0, key="q_area")

    res = model.predict_region(state=q_state, year=q_year, area=q_area)
    state_traj = model.predict_state_trajectory(q_state, years=range(MIN_SUPPORTED_YEAR, MAX_SUPPORTED_YEAR + 1), area=q_area)

    m_col, chart_col = st.columns([0.9, 1.5])
    with m_col:
        st.metric(
            f"{q_state} ({q_area}) — {q_year} Unified IMR",
            f"{res['pred_imr']:.2f} per 1,000 live births",
            delta=f"90% PI: {res['lower_90']:.1f} – {res['upper_90']:.1f}",
            delta_color="off",
        )
        if pd.notna(res.get("official_srs_imr")):
            diff = res["pred_imr"] - float(res["official_srs_imr"])
            st.metric(
                f"Official RGI SRS {q_year} Actual",
                f"{float(res['official_srs_imr']):.1f}",
                delta=f"Model Error: {diff:+.2f} IMR pts",
                delta_color="off",
            )
        st.caption(
            f"**Risk Tier:** {res['risk_tier']}  \n"
            f"**NFHS Health Profile Used:** {res['nfhs_round_used']}  \n"
            f"**Unified Engine Regime:** {res['mode_used']}"
        )

    with chart_col:
        fig_tr = go.Figure()
        fig_tr.add_trace(
            go.Scatter(
                x=list(state_traj["year"]) + list(state_traj["year"])[::-1],
                y=list(state_traj["upper_90"]) + list(state_traj["lower_90"])[::-1],
                fill="toself",
                fillcolor="rgba(13, 110, 253, 0.14)",
                line=dict(color="rgba(255,255,255,0)"),
                name="90% Prediction Interval",
            )
        )
        fig_tr.add_trace(
            go.Scatter(
                x=state_traj["year"],
                y=state_traj["pred_imr"],
                mode="lines+markers",
                name="Unified Model Prediction (2015–2026)",
                line=dict(color="#0d6efd", width=2.8),
                marker=dict(size=7),
            )
        )
        srs_pts = state_traj[state_traj["official_srs_imr"].notna()]
        if not srs_pts.empty:
            fig_tr.add_trace(
                go.Scatter(
                    x=srs_pts["year"],
                    y=srs_pts["official_srs_imr"],
                    mode="markers",
                    name="Official RGI SRS Actual",
                    marker=dict(color="#dc3545", size=9, symbol="diamond"),
                )
            )
        fig_tr.add_vline(x=q_year, line_dash="dash", line_color="#198754", annotation_text=f"Selected: {q_year}")
        fig_tr.update_layout(
            title=f"{q_state} ({q_area}) Unified IMR Trajectory (2015–2026)",
            xaxis_title="Year",
            yaxis_title="IMR (deaths per 1,000 live births)",
            height=330,
            margin=dict(l=10, r=10, t=35, b=20),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_tr, use_container_width=True)

    st.divider()

    # Interactive India Map & State Ranking for any chosen year
    mc1, mc2 = st.columns([1.0, 1.0])
    with mc1:
        map_year = st.selectbox("Choropleth & Ranking Year", list(range(MAX_SUPPORTED_YEAR, MIN_SUPPORTED_YEAR - 1, -1)), index=2, key="map_yr")
    with mc2:
        map_area = st.selectbox("Choropleth Area Stratum", ["Total", "Rural", "Urban"], index=0, key="map_area")

    if map_area == "Total" or map_year >= 2024:
        map_df = traj_df[(traj_df["year"] == map_year) & (traj_df["area"] == map_area) & (traj_df["state"] != "India")].copy()
    else:
        map_df = model.predict_all_states(years=[map_year], areas=(map_area,), include_india=False)

    col_map, col_rank = st.columns([1.1, 1.0])
    with col_map:
        st.subheader(f"All 36 States/UTs Map — {map_year} Unified IMR ({map_area})")
        fig_map = px.choropleth(
            map_df,
            geojson=geojson,
            locations="state",
            featureidkey="properties.state",
            color="pred_imr",
            color_continuous_scale="YlOrRd",
            hover_name="state",
            hover_data={
                "pred_imr": ":.2f",
                "lower_90": ":.1f",
                "upper_90": ":.1f",
                "official_srs_imr": ":.1f",
                "risk_tier": True,
            },
            labels={"pred_imr": f"Unified IMR ({map_year})"},
        )
        fig_map.update_geos(fitbounds="locations", visible=False)
        fig_map.update_layout(margin=dict(l=0, r=0, t=10, b=0), height=540)
        st.plotly_chart(fig_map, use_container_width=True)

    with col_rank:
        st.subheader(f"Unified State/UT Rankings — 2024 vs 2026 ({map_area})")
        sub_sum = state_summary[(state_summary["area"] == map_area) & (state_summary["state"] != "India")].sort_values(
            "pred_2024_imr", ascending=True
        )
        fig_rk = go.Figure()
        fig_rk.add_trace(
            go.Scatter(
                x=sub_sum["pred_2024_imr"],
                y=sub_sum["state"],
                mode="markers",
                name="2024 Unified IMR (90% PI)",
                marker=dict(color="#0d6efd", size=8),
                error_x=dict(
                    type="data",
                    symmetric=False,
                    array=np.maximum(sub_sum["upper90_2024"] - sub_sum["pred_2024_imr"], 0.0),
                    arrayminus=np.maximum(sub_sum["pred_2024_imr"] - sub_sum["lower90_2024"], 0.0),
                    color="#9ec5fe",
                    thickness=1.6,
                ),
            )
        )
        fig_rk.add_trace(
            go.Scatter(
                x=sub_sum["pred_2026_imr"],
                y=sub_sum["state"],
                mode="markers",
                name="2026 Unified Forecast",
                marker=dict(color="#198754", size=7, symbol="square"),
            )
        )
        fig_rk.update_layout(
            xaxis_title="Canonical IMR (per 1,000 live births)",
            yaxis=dict(tickfont=dict(size=9.5)),
            height=550,
            margin=dict(l=10, r=10, t=15, b=30),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_rk, use_container_width=True)

    st.subheader(f"Unified State/UT Table — 2024, 2025 & 2026 ({map_area})")
    show_cols = [
        "state",
        "official_srs_2024",
        "pred_2024_imr",
        "lower90_2024",
        "upper90_2024",
        "pred_2025_imr",
        "pred_2026_imr",
        "change_2024_to_2026",
        "risk_tier_2024",
        "top_risk_driver_1",
        "top_protective_driver",
    ]
    tbl = state_summary[state_summary["area"] == map_area][show_cols].sort_values("pred_2024_imr", ascending=False)
    st.dataframe(tbl, use_container_width=True, hide_index=True)
    st.download_button(
        "Download Unified State Predictions CSV (2015–2026)",
        data=traj_df.to_csv(index=False).encode("utf-8"),
        file_name="unified_state_imr_2015_2026.csv",
        mime="text/csv",
    )


def render_district_tab(data: dict) -> None:
    ddf: pd.DataFrame = data["district_preds"]

    st.subheader(f"714-District Unified Risk Explorer (Reconciled to Parent State IMR)")
    st.caption(
        "Every district's IMR lives on the exact same canonical SRS-harmonized IMR scale as its parent state: "
        "within each state, district ecological ratios are normalized so the mean of all districts equals the parent state's unified IMR."
    )

    f0, f1, f2, f3, f4 = st.columns([0.8, 1.2, 1.0, 0.9, 1.1])
    with f0:
        yr_col_map = {2024: "est_imr_2024", 2025: "est_imr_2025", 2026: "est_imr_2026"}
        sel_yr = st.selectbox("Year", [2024, 2025, 2026], index=0, key="dist_yr")
        imr_col = yr_col_map[sel_yr]
    with f1:
        states = ["All States/UTs"] + sorted(ddf["state"].unique().tolist())
        sel_state = st.selectbox("Filter by State/UT", states, index=0, key="dist_state")
    with f2:
        tiers = ["Critical (>=35)", "High (25-35)", "Moderate (15-25)", "Low (<15)"]
        sel_tiers = st.multiselect("Risk Tier (2024)", tiers, default=tiers, key="dist_tier")
    with f3:
        rels = ["High", "Medium", "Low"]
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
    k2.metric(f"Median Unified IMR ({sel_yr})", f"{filtered[imr_col].median():.1f}" if len(filtered) else "N/A")
    k3.metric("High / Critical Districts", f"{filtered['risk_tier'].isin(['High (25-35)', 'Critical (>=35)']).sum()}")
    k4.metric(
        "Median 2020 -> 2024 Change",
        f"{filtered['change_2020_to_2024'].median():+.1f}" if filtered["change_2020_to_2024"].notna().any() else "N/A",
    )

    c_left, c_right = st.columns(2)
    with c_left:
        st.markdown("**2020 vs Selected Year Unified District IMR Trajectory**")
        traj = filtered[filtered["est_imr_2020"].notna()].copy()
        if not traj.empty:
            fig_traj = px.scatter(
                traj,
                x="est_imr_2020",
                y=imr_col,
                color="risk_tier",
                color_discrete_map={
                    "Low (<15)": "#198754",
                    "Moderate (15-25)": "#ffc107",
                    "High (25-35)": "#fd7e14",
                    "Critical (>=35)": "#dc3545",
                },
                hover_name="district",
                hover_data=["state", "parent_state_2024_imr", "ecological_ratio", "top_risk_driver", "data_reliability"],
                labels={"est_imr_2020": "Unified 2020 District IMR", imr_col: f"Unified {sel_yr} District IMR"},
            )
            max_axis = max(traj["est_imr_2020"].max(), traj[imr_col].max()) * 1.05
            fig_traj.add_shape(type="line", x0=0, y0=0, x1=max_axis, y1=max_axis, line=dict(dash="dash", color="gray"))
            fig_traj.update_layout(height=440, margin=dict(l=10, r=10, t=20, b=20))
            st.plotly_chart(fig_traj, use_container_width=True)
        else:
            st.warning("No districts with valid 2020 comparison in current filter.")

    with c_right:
        st.markdown(f"**Top 20 Priority Intervention Districts ({sel_yr} Unified IMR)**")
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
                color_discrete_map={
                    "Low (<15)": "#198754",
                    "Moderate (15-25)": "#ffc107",
                    "High (25-35)": "#fd7e14",
                    "Critical (>=35)": "#dc3545",
                },
                hover_data=["parent_state_2024_imr", "ecological_ratio", "top_risk_driver", "data_reliability"],
                labels={imr_col: f"Unified {sel_yr} District IMR", "label": ""},
            )
            fig_top.update_layout(height=440, margin=dict(l=10, r=10, t=20, b=20), showlegend=False)
            st.plotly_chart(fig_top, use_container_width=True)

    st.dataframe(filtered, use_container_width=True, hide_index=True)
    st.download_button(
        "Download Reconciled District Estimates CSV",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="nfhs6_district_imr_estimates_unified.csv",
        mime="text/csv",
    )


def render_simulator_tab(data: dict, model: UnifiedIMRModel) -> None:
    st.subheader("Live Policy 'What-If' Intervention Simulator (Unified Baseline)")
    st.markdown(
        "Every state starts at its **exact unified canonical IMR** (zero scale contradiction). "
        "Adjusting NFHS health, nutrition, or education sliders dynamically updates composite indices and computes the structural IMR delta + Shapley waterfall."
    )

    s1, s2, s3 = st.columns([1.3, 1.0, 0.9])
    with s1:
        all_states = ["India"] + list(ALL_INDIA_STATES_36)
        sim_state = st.selectbox("Select State / UT", all_states, index=all_states.index("Uttar Pradesh"), key="sim_state")
    with s2:
        sim_area = st.selectbox("Area Stratum", ["Total", "Rural", "Urban"], index=0, key="sim_area")
    with s3:
        sim_year = st.selectbox("Baseline Year", [2024, 2025, 2026], index=0, key="sim_year")

    base_df, _ = model._get_state_profile_df(sim_state, sim_year, sim_area)
    ref_meds = model.X_ref_state.median()

    st.markdown("#### Adjust NFHS-6 Policy Levers")
    overrides: dict[str, float] = {}
    domains = ["Maternal Care", "Immunization", "Child Nutrition", "Socio-Demographic"]
    cols = st.columns(2)

    for d_idx, dom in enumerate(domains):
        with cols[d_idx % 2]:
            st.markdown(f"**{dom}**")
            for lever in [lv for lv in POLICY_LEVERS if lv["domain"] == dom]:
                feat = str(lever["feature"])
                raw_val = base_df[feat].iloc[0] if feat in base_df.columns else np.nan
                cur_val = float(raw_val) if pd.notna(raw_val) else float(ref_meds.get(feat, 50.0))
                min_v, max_v = float(lever["min"]), float(lever["max"])
                cur_val = float(np.clip(cur_val, min_v, max_v))
                sim_val = st.slider(
                    f"{lever['label']} (baseline: {cur_val:.1f} {lever['unit']})",
                    min_value=min_v,
                    max_value=max_v,
                    value=cur_val,
                    step=float(lever["step"]),
                    key=f"slider_{sim_state}_{sim_area}_{sim_year}_{feat}",
                )
                if abs(sim_val - cur_val) > 1e-6:
                    overrides[feat] = sim_val

    sim_res = model.simulate_policy(sim_state, overrides=overrides, year=sim_year, area=sim_area, compute_shapley=True)

    st.divider()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        f"Baseline {sim_year} Unified IMR",
        f"{sim_res['baseline_imr']:.2f}",
        help=f"90% PI: {sim_res['baseline_lower90']:.1f}–{sim_res['baseline_upper90']:.1f}",
    )
    m2.metric(
        "Simulated Post-Intervention IMR",
        f"{sim_res['simulated_imr']:.2f}",
        delta=f"{sim_res['delta_imr']:+.2f} per 1,000 live births",
        delta_color="inverse",
    )
    m3.metric(
        "Simulated 90% Prediction Interval",
        f"{sim_res['simulated_lower90']:.1f} – {sim_res['simulated_upper90']:.1f}",
    )
    m4.metric(
        "Est. Infant Lives Saved / 100k Births",
        f"{sim_res['lives_saved_per_100k']:,.0f}",
        help="Computed as max(baseline IMR - simulated IMR, 0) × 100",
    )

    contribs = {k: v for k, v in sim_res["attributions"].items() if abs(v) > 0.02}
    if contribs:
        st.markdown("**Intervention Attribution Waterfall (Exact Monte-Carlo Shapley Breakdown)**")
        sorted_diff = sorted(contribs.items(), key=lambda kv: abs(kv[1]), reverse=True)[:10]
        labels = [k for k, _ in sorted_diff]
        vals = [v for _, v in sorted_diff]
        fig_wf = go.Figure(
            go.Waterfall(
                orientation="v",
                measure=["relative"] * len(labels) + ["total"],
                x=labels + ["Net IMR Change"],
                y=vals + [sum(vals)],
                decreasing=dict(marker=dict(color="#198754")),
                increasing=dict(marker=dict(color="#dc3545")),
                totals=dict(marker=dict(color="#0d6efd")),
            )
        )
        fig_wf.update_layout(yaxis_title="Change in IMR (per 1,000 live births)", height=410, margin=dict(l=10, r=10, t=20, b=60))
        st.plotly_chart(fig_wf, use_container_width=True)
    else:
        st.info("Move any policy slider above to compute the exact Shapley IMR attribution waterfall.")


def render_validation_tab(data: dict) -> None:
    report: dict = data["report"]
    ov = report["unified_model_overview"]
    h1_v = report["validation_h1_unseen_2024_major22"]
    a34_v = report["validation_unified_unseen_2024_all34"]
    h2_v = report["validation_h2_unseen_2024"]
    h0_v = report["validation_h0_structural_zero_lag"]

    h1_m = h1_v["winner_metrics"]
    a34_m = a34_v["metrics"]
    h2_m = h2_v["winner_metrics"]
    h0_m = h0_v["state_core_metrics"]

    st.subheader("Unified Model Out-of-Time Validation Across Every Operating Regime (Strictly Untouched 2024)")
    v1, v2, v3, v4 = st.columns(4)
    v1.metric(
        "1-Yr Horizon (Maj-22 -> 2025)",
        f"R² {h1_m['unwt_r2_pct']:.2f}%",
        delta=f"WAPE {h1_m['unwt_wape_acc_pct']:.2f}% · PopR² {h1_m['popwt_r2_pct']:.2f}%",
        delta_color="off",
    )
    v2.metric(
        "All-34 States Combined (2024)",
        f"R² {a34_m['unwt_r2_pct']:.2f}%",
        delta=f"WAPE {a34_m['unwt_wape_acc_pct']:.2f}% · PopR² {a34_m['popwt_r2_pct']:.2f}%",
        delta_color="off",
    )
    v3.metric(
        "2-Yr Horizon (Maj-22 -> 2026)",
        f"R² {h2_m['unwt_r2_pct']:.2f}%",
        delta=f"WAPE {h2_m['unwt_wape_acc_pct']:.2f}% · All34 R² {h2_m['all34_unwt_r2_pct']:.2f}%",
        delta_color="off",
    )
    v4.metric(
        "0-Lag Unseen Regions (Maj-22)",
        f"PopR² {h0_m['oot2024_maj22_popwt_r2_pct']:.2f}%",
        delta=f"WAPE {h0_m['oot2024_maj22_wape_pct']:.2f}% · R² {h0_m['oot2024_maj22_r2_pct']:.2f}%",
        delta_color="off",
    )

    c_l, c_r = st.columns(2)
    with c_l:
        st.markdown("**1. Untouched 2024 Backtest — All 34 SRS States (Major-22 h=1 + Smaller-12 h=2)**")
        bt = data["bt_all34"]
        bt_plot = bt.copy()
        bt_plot["Group"] = np.where(bt_plot["is_major_state"], "Major-22 (h=1)", "Smaller-12 (h=2)")
        fig_b1 = px.scatter(
            bt_plot,
            x="actual_2024_imr",
            y="pred_2024_imr",
            color="Group",
            hover_name="state",
            hover_data=["residual", "lower_90", "upper_90"],
            labels={"actual_2024_imr": "Official SRS 2024 IMR", "pred_2024_imr": "Unified Predicted 2024 IMR"},
        )
        m1 = max(bt["actual_2024_imr"].max(), bt["pred_2024_imr"].max()) * 1.1
        fig_b1.add_shape(type="line", x0=0, y0=0, x1=m1, y1=m1, line=dict(dash="dash", color="#dc3545"))
        fig_b1.update_layout(height=390)
        st.plotly_chart(fig_b1, use_container_width=True)

    with c_r:
        st.markdown("**2. Untouched 2024 2-Year-Ahead Backtest (Train <=2022 -> Test 2024; Validates 2026)**")
        bt2 = data["bt_h2"].copy()
        bt2["Group"] = np.where(bt2["is_major_state"], "Major-22", "Smaller-12")
        fig_b2 = px.scatter(
            bt2,
            x="actual_2024_imr",
            y="pred_2024_h2_imr",
            color="Group",
            hover_name="state",
            hover_data=["srs_2022", "residual", "lower_90", "upper_90"],
            labels={"actual_2024_imr": "Official SRS 2024 IMR", "pred_2024_h2_imr": "2-Yr Ahead Predicted 2024 IMR"},
        )
        m2 = max(bt2["actual_2024_imr"].max(), bt2["pred_2024_h2_imr"].max()) * 1.1
        fig_b2.add_shape(type="line", x0=0, y0=0, x1=m2, y1=m2, line=dict(dash="dash", color="#dc3545"))
        fig_b2.update_layout(height=390)
        st.plotly_chart(fig_b2, use_container_width=True)

    with st.expander("Full Model Selection Benchmark Tables (Causal CV & Unseen 2024)", expanded=False):
        st.markdown("**1-Year-Ahead Dynamic Refiner Candidates (Causal 2021–2023 CV -> Unseen 2024)**")
        st.dataframe(data["h1_comp"], use_container_width=True, hide_index=True)
        st.markdown("**2-Year-Ahead Dynamic Refiner Candidates (Causal 2021–2023 CV -> Unseen 2024)**")
        st.dataframe(data["h2_comp"], use_container_width=True, hide_index=True)
        st.markdown("**Zero-Lag Structural Core Candidates (Pre-2023 State GroupKFold -> Unseen 2024)**")
        st.dataframe(data["struct_comp"], use_container_width=True, hide_index=True)

    col_imp, col_pd = st.columns(2)
    with col_imp:
        st.markdown("**Global OOF Permutation Importance (Canonical IMR Drivers, Top 15)**")
        top15 = data["imp_df"].head(15).iloc[::-1]
        fig_imp = px.bar(
            top15,
            x="rmse_importance_mean",
            y="feature",
            color="direction",
            color_discrete_map={"Risk (+IMR)": "#dc3545", "Protective (-IMR)": "#198754"},
            orientation="h",
            labels={"rmse_importance_mean": "RMSE Increase on Permutation", "feature": ""},
        )
        fig_imp.update_layout(height=470, margin=dict(l=10, r=10, t=10, b=20))
        st.plotly_chart(fig_imp, use_container_width=True)

    with col_pd:
        st.markdown("**1D Partial Dependence Explorer (Structural Core)**")
        pd_curves = data["pd_curves"]
        pd_feat = st.selectbox("Select Predictor", list(pd_curves.keys()), index=0)
        curve = pd_curves[pd_feat]
        fig_pd = px.line(
            x=curve["grid"],
            y=curve["average_imr"],
            markers=True,
            labels={"x": pd_feat, "y": "Marginal Canonical IMR (per 1,000)"},
        )
        fig_pd.update_layout(height=420)
        st.plotly_chart(fig_pd, use_container_width=True)

    with st.expander("Unified Architecture & Leakage Hygiene", expanded=True):
        st.markdown(
            f"""
- **ONE Single Unified Model (`{ov['artifact_path']}`):** Eliminates dual-track scale contradictions by calibrating every component onto **India's official annual SRS-harmonized IMR scale** (deaths per 1,000 live births).
- **Hierarchical Coupling:**
  1. **Dynamic Refiners (`h=1`: `{ov['components']['dynamic_h1_refiner']}`, `h=2`: `{ov['components']['dynamic_h2_refiner']}`)** fuse 14 strictly pre-target spike-immune Theil-Sen/multi-lag SRS features with 16 NFHS-4/5/6 health indicators, covering `2016–2024` (causal), `2025` (`h=1`), and `2026` (`h=2`).
  2. **Zero-Lag Structural Core (`{ov['components']['structural_state_core']}` + District `{ov['components']['structural_district_core']}`)** operates with zero lags for `2015`, Ladakh, unseen custom CSVs, Rural/Urban stratum multipliers, and Live Policy "What-If" deltas.
  3. **Exact Reconciliation:** All-India is aggregated bottom-up by live-birth weights across all 36 States/UTs; all 714 districts reconcile mathematically to their parent state (max mean gap = `{ov['district_parent_state_max_mean_gap']:.4f}` IMR pts).
- **Zero Data Leakage:** All model selections use strictly pre-2024 rolling CV / GroupKFold; 2024 predictions use strictly `<=2023` (`h=1`) and `<=2022` (`h=2`) OOT weights; `year >= 2027` is explicitly guarded against speculative extrapolation.
"""
        )


def main() -> None:
    st.title("🩺 Unified Indian Infant Mortality Rate (IMR) Predictor (2015–2026)")
    st.caption(
        "ONE Single Unified Model · All 36 States/UTs · All 714 Reconciled Districts · Total/Rural/Urban · Any Year Before 2027"
    )

    data = load_dashboard_data()
    model = get_unified_model()

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "🗺️ India Explorer & Any-Year Predictor (2015–2026)",
            "📍 714-District Risk Explorer",
            "🎛️ Policy 'What-If' Simulator",
            "🔬 Unified Model Validation & Explainability",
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


if __name__ == "__main__":
    main()
