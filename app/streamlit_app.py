"""Interactive Streamlit & Plotly Analytics Dashboard for NFHS-6 IMR Prediction."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Ensure src/ is importable when launched via `streamlit run app/streamlit_app.py`
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from imr_predictor.config import (  # noqa: E402
    METRICS_DIR,
    MODELS_DIR,
    POLICY_LEVERS,
    PREDICTIONS_DIR,
    RAW_GEOJSON,
    ROUND_YEAR_MAP,
)
from imr_predictor.data_pipeline import add_engineered_features  # noqa: E402
from imr_predictor.modeling import compute_local_attributions, predict_with_intervals  # noqa: E402

st.set_page_config(
    page_title="NFHS-6 Infant Mortality Rate (IMR) Predictor",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data
def load_dashboard_data() -> dict:
    state_preds = pd.read_csv(PREDICTIONS_DIR / "nfhs6_state_imr_predictions.csv")
    district_preds = pd.read_csv(PREDICTIONS_DIR / "nfhs6_district_imr_estimates.csv")
    fusion_forecasts = pd.read_csv(PREDICTIONS_DIR / "nfhs6_fusion_imr_forecasts.csv")
    comp_df = pd.read_csv(METRICS_DIR / "model_comparison.csv")
    temp_df = pd.read_csv(METRICS_DIR / "temporal_backtest_predictions.csv")
    fusion_comp = pd.read_csv(METRICS_DIR / "fusion_model_comparison.csv")
    fusion_bt24 = pd.read_csv(METRICS_DIR / "fusion_2024_backtest.csv")
    nf5_comp_path = METRICS_DIR / "nfhs5_imr_test_comparison.csv"
    nf5_pred_path = METRICS_DIR / "nfhs5_imr_test_predictions.csv"
    nf5_comp = pd.read_csv(nf5_comp_path) if nf5_comp_path.exists() else pd.DataFrame()
    nf5_preds = pd.read_csv(nf5_pred_path) if nf5_pred_path.exists() else pd.DataFrame()
    imp_df = pd.read_csv(METRICS_DIR / "feature_importance.csv")
    pd_curves = json.loads((METRICS_DIR / "partial_dependence.json").read_text(encoding="utf-8"))
    report = json.loads((METRICS_DIR / "evaluation_report.json").read_text(encoding="utf-8"))
    geojson = json.loads(RAW_GEOJSON.read_text(encoding="utf-8"))
    return {
        "state_preds": state_preds,
        "district_preds": district_preds,
        "fusion_forecasts": fusion_forecasts,
        "comp_df": comp_df,
        "temp_df": temp_df,
        "fusion_comp": fusion_comp,
        "fusion_bt24": fusion_bt24,
        "nf5_comp": nf5_comp,
        "nf5_preds": nf5_preds,
        "imp_df": imp_df,
        "pd_curves": pd_curves,
        "report": report,
        "geojson": geojson,
    }


@st.cache_resource
def load_state_model_bundle() -> dict:
    return joblib.load(MODELS_DIR / "state_imr_model.joblib")


def render_overview_tab(data: dict) -> None:
    state_preds: pd.DataFrame = data["state_preds"]
    report: dict = data["report"]
    geojson: dict = data["geojson"]

    summary = report["nfhs6_india_summary"]
    india_tot = state_preds[(state_preds["state"] == "India") & (state_preds["area"] == "Total")].iloc[0]
    states_tot = state_preds[(state_preds["state"] != "India") & (state_preds["area"] == "Total")]
    highest_state = states_tot.sort_values("nfhs6_pred_imr", ascending=False).iloc[0]
    lowest_state = states_tot.sort_values("nfhs6_pred_imr", ascending=True).iloc[0]

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric(
        "All-India NFHS-6 Predicted IMR",
        f"{summary['india_nfhs6_pred_imr']:.1f}",
        delta=f"{summary['india_nfhs6_pred_imr'] - summary['india_nfhs5_actual_imr']:+.1f} vs NFHS-5 ({summary['india_nfhs5_actual_imr']:.1f})",
        delta_color="inverse",
    )
    c2.metric(
        "All-India 90% Prediction Interval",
        f"{summary['india_nfhs6_imr_lower90']:.1f} – {summary['india_nfhs6_imr_upper90']:.1f}",
        help="State-cluster bootstrap + conformal calibrated 90% prediction interval",
    )
    c3.metric(
        "All-India NFHS-6 Predicted U5MR",
        f"{summary['india_nfhs6_pred_u5mr']:.1f}",
        delta=f"{summary['india_nfhs6_pred_u5mr'] - summary['india_nfhs5_actual_u5mr']:+.1f} vs NFHS-5 ({summary['india_nfhs5_actual_u5mr']:.1f})",
        delta_color="inverse",
    )
    c4.metric(
        "External SRS 2024 Benchmark",
        f"{india_tot['srs_reference_imr']:.0f}",
        help="Official Sample Registration System (SRS 2024) India IMR (never used in training)",
    )
    c5.metric(
        "Highest / Lowest State IMR",
        f"{highest_state['nfhs6_pred_imr']:.1f} / {lowest_state['nfhs6_pred_imr']:.1f}",
        delta=f"{highest_state['state']} vs {lowest_state['state']}",
        delta_color="off",
    )

    st.info(
        "Note: Official NFHS-6 (2023–24) fact sheets omitted direct IMR & U5MR figures, and Manipur was not surveyed in NFHS-6. "
        "This platform provides Track 1 (Multi-Source NFHS-6 + pre-target SRS Vital Registration Fusion) and Track 2 (Pure-NFHS Structural ML + Policy Simulator)."
    )

    t1 = report.get("track1_fusion_forecaster")
    if t1:
        oot = t1["out_of_time_2024_major22"]
        st.success(
            f"**Track 1 Multi-Source Fusion Accuracy (`{t1['model_name']}`, selected via strictly causal `<=2023` rolling CV, tested on unseen 2024):** "
            f"Unweighted **`R² = {oot['unwt_r2_pct']:.2f}%`** · Pop-Weighted **`R² = {oot['popwt_r2_pct']:.2f}%`** · "
            f"Unweighted **WAPE = {oot['unwt_wape_acc_pct']:.2f}%** (`MAE = {oot['unwt_mae']:.2f}`) · "
            f"Pop-Weighted **WAPE = {oot['popwt_wape_acc_pct']:.2f}%** (`MAE = {oot['popwt_mae']:.2f}`) · "
            f"Within ±3 / ±5 IMR = **{oot['within_3_pct']:.1f}% / {oot['within_5_pct']:.1f}%** · "
            f"India 2025 Pop-Weighted Forecast = **{t1['india_pop_weighted_2025_forecast']:.1f}**"
        )
        with st.expander("Track 1: 2025 Forward IMR Forecasts & Unseen 2024 Validation (34 States)", expanded=False):
            ff = data["fusion_forecasts"]
            st.dataframe(ff, use_container_width=True, hide_index=True)
            st.download_button(
                "Download Track 1 2025 Forecasts CSV",
                data=ff.to_csv(index=False).encode("utf-8"),
                file_name="nfhs6_fusion_imr_forecasts.csv",
                mime="text/csv",
            )

    ctrl1, ctrl2 = st.columns([1, 2])
    with ctrl1:
        area_choice = st.selectbox("Select Area Stratum", ["Total", "Rural", "Urban"], index=0, key="ov_area")
    with ctrl2:
        metric_options = {
            "NFHS-6 Predicted IMR": "nfhs6_pred_imr",
            "NFHS-5 Actual IMR": "nfhs5_actual_imr",
            "IMR Change (NFHS-6 Pred - NFHS-5)": "imr_change_vs_nfhs5",
            "NFHS-6 Predicted U5MR": "nfhs6_pred_u5mr",
        }
        metric_label = st.selectbox("Choropleth & Ranking Metric", list(metric_options.keys()), index=0, key="ov_metric")
        metric_col = metric_options[metric_label]

    sub = state_preds[(state_preds["area"] == area_choice) & (state_preds["state"] != "India")].copy()

    col_map, col_rank = st.columns([1.1, 1.0])
    with col_map:
        st.subheader(f"India State/UT Map — {metric_label} ({area_choice})")
        color_scale = "RdBu_r" if metric_col == "imr_change_vs_nfhs5" else "YlOrRd"
        midpoint = 0.0 if metric_col == "imr_change_vs_nfhs5" else None
        fig_map = px.choropleth(
            sub,
            geojson=geojson,
            locations="state",
            featureidkey="properties.state",
            color=metric_col,
            color_continuous_scale=color_scale,
            color_continuous_midpoint=midpoint,
            hover_name="state",
            hover_data={
                "nfhs6_pred_imr": ":.1f",
                "nfhs6_imr_lower90": ":.1f",
                "nfhs6_imr_upper90": ":.1f",
                "nfhs5_actual_imr": ":.1f",
                "imr_change_vs_nfhs5": ":+.1f",
                "top_risk_driver_1": True,
            },
        )
        fig_map.update_geos(fitbounds="locations", visible=False)
        fig_map.update_layout(margin=dict(l=0, r=0, t=10, b=0), height=540)
        st.plotly_chart(fig_map, use_container_width=True)
        st.caption("Manipur appears unshaded because NFHS-6 field survey was not conducted in Manipur.")

    with col_rank:
        st.subheader(f"NFHS-5 Actual vs NFHS-6 Predicted IMR ({area_choice})")
        sub_sorted = sub.sort_values("nfhs6_pred_imr", ascending=True)
        fig_bar = go.Figure()
        fig_bar.add_trace(
            go.Scatter(
                x=sub_sorted["nfhs5_actual_imr"],
                y=sub_sorted["state"],
                mode="markers",
                name="NFHS-5 Actual IMR",
                marker=dict(color="#6c757d", size=8, symbol="diamond"),
            )
        )
        fig_bar.add_trace(
            go.Scatter(
                x=sub_sorted["nfhs6_pred_imr"],
                y=sub_sorted["state"],
                mode="markers",
                name="NFHS-6 Predicted IMR (90% PI)",
                marker=dict(color="#0d6efd", size=9),
                error_x=dict(
                    type="data",
                    symmetric=False,
                    array=np.maximum(sub_sorted["nfhs6_imr_upper90"] - sub_sorted["nfhs6_pred_imr"], 0),
                    arrayminus=np.maximum(sub_sorted["nfhs6_pred_imr"] - sub_sorted["nfhs6_imr_lower90"], 0),
                    color="#9ec5fe",
                    thickness=1.8,
                ),
            )
        )
        fig_bar.update_layout(
            xaxis_title="Infant Mortality Rate (per 1,000 live births)",
            yaxis=dict(tickfont=dict(size=10)),
            height=560,
            margin=dict(l=10, r=10, t=15, b=30),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    st.subheader(f"State/UT Predictions Table ({area_choice})")
    display_cols = [
        "state",
        "nfhs5_actual_imr",
        "nfhs6_pred_imr",
        "nfhs6_imr_lower90",
        "nfhs6_imr_upper90",
        "imr_change_vs_nfhs5",
        "nfhs6_pred_u5mr",
        "srs_reference_imr",
        "top_risk_driver_1",
        "top_protective_driver",
    ]
    tbl = state_preds[state_preds["area"] == area_choice][display_cols].sort_values("nfhs6_pred_imr", ascending=False)
    st.dataframe(tbl, use_container_width=True, hide_index=True)
    st.download_button(
        "Download State Predictions CSV",
        data=tbl.to_csv(index=False).encode("utf-8"),
        file_name=f"nfhs6_state_imr_predictions_{area_choice.lower()}.csv",
        mime="text/csv",
    )


def render_district_tab(data: dict) -> None:
    ddf: pd.DataFrame = data["district_preds"]

    st.subheader(f"District-Level NFHS-6 Risk Explorer ({len(ddf)} Surveyed Districts)")
    st.caption(
        "District estimates apply the district-compatible model (36 harmonized indicators, excluding TFR) trained on state panels. "
        "Small-sample districts flagged by IIPS (`*` or parenthesised estimates) are transparently labeled under Data Reliability."
    )

    f1, f2, f3, f4 = st.columns([1.2, 1.0, 1.0, 1.2])
    with f1:
        states = ["All States/UTs"] + sorted(ddf["state"].unique().tolist())
        sel_state = st.selectbox("Filter by State/UT", states, index=0, key="dist_state")
    with f2:
        tiers = ["Critical (>=35)", "High (25-35)", "Moderate (15-25)", "Low (<15)"]
        sel_tiers = st.multiselect("Risk Tier", tiers, default=tiers, key="dist_tier")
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
    k2.metric(
        "Median Estimated IMR",
        f"{filtered['nfhs6_est_imr'].median():.1f}" if len(filtered) else "N/A",
    )
    k3.metric(
        "High / Critical Districts",
        f"{filtered['risk_tier'].isin(['High (25-35)', 'Critical (>=35)']).sum()}",
    )
    k4.metric(
        "Median NFHS-5 -> 6 Change",
        f"{filtered['est_imr_change'].median():+.1f}" if filtered["est_imr_change"].notna().any() else "N/A",
    )

    c_left, c_right = st.columns(2)
    with c_left:
        st.markdown("**NFHS-5 vs NFHS-6 District IMR Trajectory**")
        traj = filtered[filtered["nfhs5_est_imr"].notna()].copy()
        if not traj.empty:
            fig_traj = px.scatter(
                traj,
                x="nfhs5_est_imr",
                y="nfhs6_est_imr",
                color="risk_tier",
                color_discrete_map={
                    "Low (<15)": "#198754",
                    "Moderate (15-25)": "#ffc107",
                    "High (25-35)": "#fd7e14",
                    "Critical (>=35)": "#dc3545",
                },
                hover_name="district",
                hover_data=["state", "est_imr_change", "top_risk_driver", "data_reliability"],
                labels={"nfhs5_est_imr": "NFHS-5 Estimated IMR", "nfhs6_est_imr": "NFHS-6 Estimated IMR"},
            )
            max_axis = max(traj["nfhs5_est_imr"].max(), traj["nfhs6_est_imr"].max()) * 1.05
            fig_traj.add_shape(type="line", x0=0, y0=0, x1=max_axis, y1=max_axis, line=dict(dash="dash", color="gray"))
            fig_traj.update_layout(height=450, margin=dict(l=10, r=10, t=20, b=20))
            st.plotly_chart(fig_traj, use_container_width=True)
        else:
            st.warning("No districts with valid NFHS-5 comparison in current filter.")

    with c_right:
        st.markdown("**Top 20 Priority Intervention Districts (Highest NFHS-6 Est. IMR)**")
        top20 = filtered.sort_values("nfhs6_est_imr", ascending=False).head(20).iloc[::-1]
        if not top20.empty:
            top20 = top20.copy()
            top20["label"] = top20["district"] + " (" + top20["state"] + ")"
            fig_top = px.bar(
                top20,
                x="nfhs6_est_imr",
                y="label",
                orientation="h",
                color="risk_tier",
                color_discrete_map={
                    "Low (<15)": "#198754",
                    "Moderate (15-25)": "#ffc107",
                    "High (25-35)": "#fd7e14",
                    "Critical (>=35)": "#dc3545",
                },
                hover_data=["nfhs6_imr_lower90", "nfhs6_imr_upper90", "top_risk_driver", "data_reliability"],
                labels={"nfhs6_est_imr": "Estimated NFHS-6 IMR", "label": ""},
            )
            fig_top.update_layout(height=450, margin=dict(l=10, r=10, t=20, b=20), showlegend=False)
            st.plotly_chart(fig_top, use_container_width=True)

    st.dataframe(filtered, use_container_width=True, hide_index=True)
    st.download_button(
        "Download Filtered District Estimates CSV",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="nfhs6_district_imr_estimates_filtered.csv",
        mime="text/csv",
    )


def render_simulator_tab(data: dict) -> None:
    state_preds: pd.DataFrame = data["state_preds"]
    bundle = load_state_model_bundle()

    st.subheader("Policy 'What-If' Intervention Simulator (NFHS-6 Baseline)")
    st.markdown(
        "Select a State/UT (or All-India) to initialize sliders with real **NFHS-6 (2023–24)** indicators, "
        "then simulate targeted health, nutrition, or education interventions. Engineered composite indices update dynamically before scoring."
    )

    s1, s2 = st.columns(2)
    with s1:
        sim_state = st.selectbox("Select State / UT", ["India"] + sorted(state_preds[state_preds["state"] != "India"]["state"].unique()), index=0, key="sim_state")
    with s2:
        avail_areas = state_preds[state_preds["state"] == sim_state]["area"].unique().tolist()
        default_area_idx = avail_areas.index("Total") if "Total" in avail_areas else 0
        sim_area = st.selectbox("Select Area Stratum", avail_areas, index=default_area_idx, key="sim_area")

    base_row = state_preds[(state_preds["state"] == sim_state) & (state_preds["area"] == sim_area)].iloc[0].copy()

    # Build baseline feature dataframe compatible with trained model
    feature_names: list[str] = bundle["feature_names"]
    X_ref: pd.DataFrame = bundle["X_ref"]
    ref_medians = X_ref.median()

    def _prepare_row_df(row_series: pd.Series) -> pd.DataFrame:
        df_one = pd.DataFrame([row_series.to_dict()])
        df_one["area"] = sim_area
        if "survey_year" in feature_names:
            df_one["survey_year"] = ROUND_YEAR_MAP["NFHS-6"]
        df_one = add_engineered_features(df_one, include_tfr=True)
        for col in feature_names:
            if col not in df_one.columns or pd.isna(df_one[col].iloc[0]):
                df_one[col] = float(ref_medians.get(col, 0.0))
        return df_one[feature_names]

    base_X = _prepare_row_df(base_row)
    base_pred, base_low, base_high = predict_with_intervals(bundle, base_X)
    base_imr = float(base_pred[0])

    # Render interactive sliders grouped by domain
    st.markdown("#### Adjust NFHS-6 Policy Levers")
    sim_row = base_row.copy()
    domains = ["Maternal Care", "Immunization", "Child Nutrition", "Socio-Demographic"]
    cols = st.columns(2)

    for d_idx, dom in enumerate(domains):
        with cols[d_idx % 2]:
            st.markdown(f"**{dom}**")
            for lever in [lv for lv in POLICY_LEVERS if lv["domain"] == dom]:
                feat = str(lever["feature"])
                raw_val = base_row.get(feat, np.nan)
                cur_val = float(raw_val) if pd.notna(raw_val) else float(ref_medians[feat])
                min_v = float(lever["min"])
                max_v = float(lever["max"])
                cur_val = float(np.clip(cur_val, min_v, max_v))
                sim_val = st.slider(
                    f"{lever['label']} (NFHS-6 baseline: {cur_val:.1f} {lever['unit']})",
                    min_value=min_v,
                    max_value=max_v,
                    value=cur_val,
                    step=float(lever["step"]),
                    key=f"slider_{sim_state}_{sim_area}_{feat}",
                )
                sim_row[feat] = sim_val

    sim_X = _prepare_row_df(sim_row)
    sim_pred, sim_low, sim_high = predict_with_intervals(bundle, sim_X)
    sim_imr = float(sim_pred[0])
    delta_imr = sim_imr - base_imr
    lives_saved_per_100k = max(-delta_imr, 0.0) * 100.0

    st.divider()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Baseline NFHS-6 Predicted IMR", f"{base_imr:.2f}", help=f"90% CI: {base_low[0]:.1f}–{base_high[0]:.1f}")
    m2.metric(
        "Simulated Post-Intervention IMR",
        f"{sim_imr:.2f}",
        delta=f"{delta_imr:+.2f} per 1,000 live births",
        delta_color="inverse",
    )
    m3.metric("Simulated 90% Prediction Interval", f"{sim_low[0]:.1f} – {sim_high[0]:.1f}")
    m4.metric(
        "Est. Infant Lives Saved / 100k Births",
        f"{lives_saved_per_100k:,.0f}",
        help="Computed as max(baseline IMR - simulated IMR, 0) × 100",
    )

    # Local Feature Attribution Waterfall: difference between Simulated and Baseline state
    _, _, base_contribs = compute_local_attributions(bundle["model"], X_ref, base_X, feature_names, n_samples=40, seed=42)
    _, _, sim_contribs = compute_local_attributions(bundle["model"], X_ref, sim_X, feature_names, n_samples=40, seed=42)

    exclude_meta = {"is_rural", "is_urban", "survey_year"}
    diff_contribs = {
        k: sim_contribs[k] - base_contribs[k]
        for k in feature_names
        if k not in exclude_meta and abs(sim_contribs[k] - base_contribs[k]) > 0.02
    }

    if diff_contribs:
        st.markdown("**Intervention Attribution Breakdown (Contribution to IMR Change)**")
        sorted_diff = sorted(diff_contribs.items(), key=lambda kv: abs(kv[1]), reverse=True)[:10]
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
        fig_wf.update_layout(
            yaxis_title="Change in IMR (per 1,000 live births)",
            height=420,
            margin=dict(l=10, r=10, t=20, b=60),
        )
        st.plotly_chart(fig_wf, use_container_width=True)
    else:
        st.info("Move any policy slider above to visualize the per-indicator IMR impact waterfall.")


def render_rigor_tab(data: dict) -> None:
    comp_df: pd.DataFrame = data["comp_df"]
    temp_df: pd.DataFrame = data["temp_df"]
    imp_df: pd.DataFrame = data["imp_df"]
    pd_curves: dict = data["pd_curves"]
    state_preds: pd.DataFrame = data["state_preds"]
    report: dict = data["report"]

    win_info = report["winning_state_imr_model"]
    srs_info = report["external_srs_benchmark_states"]
    t1 = report.get("track1_fusion_forecaster")

    if t1:
        st.subheader("Track 1 — High-Accuracy Multi-Source Fusion (NFHS-6 + Pre-Target SRS Vital Statistics)")
        oot = t1["out_of_time_2024_major22"]
        f1, f2, f3, f4, f5 = st.columns(5)
        f1.metric("Track 1 Winner (Causal CV)", t1["model_name"])
        f2.metric("Unseen 2024 R² / WAPE", f"{oot['unwt_r2_pct']:.2f}% / {oot['unwt_wape_acc_pct']:.2f}%", help=f"Unweighted MAE = {oot['unwt_mae']:.2f} IMR pts")
        f3.metric("Pop-Weighted R² / WAPE", f"{oot['popwt_r2_pct']:.2f}% / {oot['popwt_wape_acc_pct']:.2f}%", help=f"Pop-Weighted MAE = {oot['popwt_mae']:.2f} IMR pts")
        f4.metric("Within ±3 / ±5 IMR", f"{oot['within_3_pct']:.1f}% / {oot['within_5_pct']:.1f}%", help=f"Spearman ρ = {oot['spearman_rho_pct']:.2f}%")
        f5.metric("2024 90% PI Coverage", f"{t1['oot_2024_pi_coverage_90']:.1%}")

        col_fc, col_fb = st.columns([1.15, 1.0])
        with col_fc:
            st.markdown("**Out-of-Time 2024 Benchmark vs Naive & AR(2) Baselines**")
            st.dataframe(data["fusion_comp"], use_container_width=True, hide_index=True)
        with col_fb:
            st.markdown("**Unseen 2024 Actual vs Predicted IMR (Track 1)**")
            bt = data["fusion_bt24"]
            fig_bt = px.scatter(
                bt,
                x="actual_2024_imr",
                y="pred_2024_imr",
                hover_name="state",
                hover_data=["residual", "lower_90", "upper_90"],
                labels={"actual_2024_imr": "Official 2024 IMR", "pred_2024_imr": "Predicted 2024 IMR"},
            )
            m_b = max(bt["actual_2024_imr"].max(), bt["pred_2024_imr"].max()) * 1.1
            fig_bt.add_shape(type="line", x0=0, y0=0, x1=m_b, y1=m_b, line=dict(dash="dash", color="#dc3545"))
            fig_bt.update_layout(height=380)
            st.plotly_chart(fig_bt, use_container_width=True)
        st.divider()

    st.subheader("Track 2 — General-Purpose Pure-NFHS Structural Model (Zero SRS / Zero Lags — Works on Any Dataset)")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Selected Pure-NFHS Model", win_info["model_name"])
    c2.metric(
        "NFHS-5 All-35 WAPE / R²",
        f"{win_info.get('temporal_total_wape_pct', 0.0):.2f}% / {win_info['temporal_total_r2'] * 100:.2f}%",
        help=f"MAE = {win_info['temporal_total_mae']:.2f}, RMSE = {win_info['temporal_total_rmse']:.2f}",
    )
    c3.metric(
        "NFHS-5 Major-22 WAPE / R²",
        f"{win_info.get('temporal_maj22_wape_pct', 0.0):.2f}% / {win_info.get('temporal_maj22_r2_pct', 0.0):.2f}%",
    )
    c4.metric(
        "NFHS-5 Pop-Wt WAPE / R²",
        f"{win_info.get('temporal_popwt_wape_pct', 0.0):.2f}% / {win_info.get('temporal_popwt_r2_pct', 0.0):.2f}%",
    )
    c5.metric(
        "External SRS Check (NFHS-6)",
        f"r = {srs_info['pearson_r']:.3f}",
        help=f"Spearman ρ = {srs_info['spearman_rho']:.3f}, 90% PI Cov = {win_info['temporal_90pct_pi_coverage']:.1%}",
    )

    n5b = report.get("nfhs5_imr_test_benchmark")
    if n5b and not data["nf5_comp"].empty and not data["nf5_preds"].empty:
        st.subheader("NFHS-5 Dataset IMR Testing Benchmark (Pure-NFHS & Pre-NFHS-5 Multi-Source)")
        nm = n5b["multisource_major22"]
        npu = n5b["pure_nfhs_all35"]
        n1, n2, n3, n4 = st.columns(4)
        n1.metric("Pure-NFHS All-35 WAPE / R²", f"{npu['unwt_wape_acc_pct']:.2f}% / {npu['unwt_r2_pct']:.2f}%")
        n2.metric("Multi-Source Pop-Wt WAPE / R²", f"{nm['popwt_wape_acc_pct']:.2f}% / {nm['popwt_r2_pct']:.2f}%")
        n3.metric("Multi-Source Maj-22 WAPE / R²", f"{nm['unwt_wape_acc_pct']:.2f}% / {nm['unwt_r2_pct']:.2f}%")
        n4.metric("Multi-Source Winner", n5b["multisource_winner_name"])

        col_nc, col_np = st.columns([1.15, 1.0])
        with col_nc:
            st.dataframe(data["nf5_comp"], use_container_width=True, hide_index=True)
        with col_np:
            npdf = data["nf5_preds"]
            fig_n5 = px.scatter(
                npdf,
                x="actual_nfhs5_imr",
                y="multisource_pred_imr",
                hover_name="state",
                hover_data=["pure_nfhs_pred_imr", "nfhs4_actual_imr", "multisource_residual"],
                labels={"actual_nfhs5_imr": "Actual NFHS-5 IMR", "multisource_pred_imr": "Predicted NFHS-5 IMR (Multi-Source)"},
            )
            mn5 = max(npdf["actual_nfhs5_imr"].max(), npdf["multisource_pred_imr"].max()) * 1.1
            fig_n5.add_shape(type="line", x0=0, y0=0, x1=mn5, y1=mn5, line=dict(dash="dash", color="#dc3545"))
            fig_n5.update_layout(height=360)
            st.plotly_chart(fig_n5, use_container_width=True)

    st.subheader("1. Multi-Model Benchmark (5-Fold State GroupKFold + Forward Temporal NFHS-4 → NFHS-5)")
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    col_t, col_s = st.columns(2)
    with col_t:
        st.markdown("**Temporal Backtest: Actual vs Predicted NFHS-5 IMR (Total)**")
        t_sub = temp_df[(temp_df["model"] == win_info["model_name"]) & (temp_df["area"] == "Total")]
        fig_t = px.scatter(
            t_sub,
            x="Infant mortality rate (per 1000)",
            y="predicted",
            hover_name="state",
            hover_data=["residual"],
            labels={
                "Infant mortality rate (per 1000)": "Actual NFHS-5 IMR",
                "predicted": f"Predicted NFHS-5 IMR ({win_info['model_name']})",
            },
        )
        m_val = max(t_sub["Infant mortality rate (per 1000)"].max(), t_sub["predicted"].max()) * 1.1
        fig_t.add_shape(type="line", x0=0, y0=0, x1=m_val, y1=m_val, line=dict(dash="dash", color="#dc3545"))
        fig_t.update_layout(height=420)
        st.plotly_chart(fig_t, use_container_width=True)

    with col_s:
        st.markdown("**Post-Hoc External Check: NFHS-6 Predicted IMR vs SRS (2023–24)**")
        srs_sub = state_preds[(state_preds["area"] == "Total") & (state_preds["state"] != "India") & (state_preds["srs_reference_imr"].notna())]
        fig_s = px.scatter(
            srs_sub,
            x="srs_reference_imr",
            y="nfhs6_pred_imr",
            hover_name="state",
            hover_data=["nfhs6_imr_lower90", "nfhs6_imr_upper90"],
            labels={"srs_reference_imr": "Official SRS State IMR", "nfhs6_pred_imr": "Predicted NFHS-6 State IMR"},
        )
        m_s = max(srs_sub["srs_reference_imr"].max(), srs_sub["nfhs6_pred_imr"].max()) * 1.1
        fig_s.add_shape(type="line", x0=0, y0=0, x1=m_s, y1=m_s, line=dict(dash="dash", color="gray"))
        fig_s.update_layout(height=420)
        st.plotly_chart(fig_s, use_container_width=True)

    col_imp, col_pd = st.columns(2)
    with col_imp:
        st.markdown("**Global Out-of-Fold Permutation Importance (Top 15)**")
        top15 = imp_df.head(15).iloc[::-1]
        fig_imp = px.bar(
            top15,
            x="rmse_importance_mean",
            y="feature",
            color="direction",
            color_discrete_map={"Risk (+IMR)": "#dc3545", "Protective (-IMR)": "#198754"},
            orientation="h",
            labels={"rmse_importance_mean": "RMSE Increase on Permutation", "feature": ""},
        )
        fig_imp.update_layout(height=480, margin=dict(l=10, r=10, t=10, b=20))
        st.plotly_chart(fig_imp, use_container_width=True)

    with col_pd:
        st.markdown("**1D Partial Dependence Explorer**")
        pd_feat = st.selectbox("Select Predictor for Partial Dependence Curve", list(pd_curves.keys()), index=0)
        curve = pd_curves[pd_feat]
        fig_pd = px.line(
            x=curve["grid"],
            y=curve["average_imr"],
            markers=True,
            labels={"x": pd_feat, "y": "Marginal Predicted IMR (per 1,000)"},
        )
        fig_pd.update_layout(height=420)
        st.plotly_chart(fig_pd, use_container_width=True)

    with st.expander("Methodology, Data Provenance & Known Limitations", expanded=True):
        st.markdown(
            """
- **Why Predict NFHS-6 IMR?** Official NFHS-6 (2023–24) National, State/UT, and District fact sheets released by MoHFW/IIPS omitted direct mortality indicators (IMR, NNMR, U5MR). Track 2 learns the structural relationship between 56 shift-free harmonized maternal-child health, immunization, nutrition, fertility, empowerment, and socio-demographic indicators (+ 10 domain indices + 2 strata flags = 68 features) and IMR across **NFHS-4 (2015–16) and NFHS-5 (2019–21)**, then projects IMR onto newly released **NFHS-6** (or any NFHS-style dataset via `scripts/predict_dataset.py`).
- **Leakage Hygiene:** `India` aggregate rows are excluded from all training and cross-validation folds. Median imputation and standardization sit strictly inside `sklearn` pipelines. Pure-NFHS selection uses forward temporal backtesting (`NFHS-4 → NFHS-5`) combined with 5-fold `GroupKFold` by `state` (zero SRS or lag features).
- **Manipur Exclusion:** NFHS-6 field survey was not conducted in Manipur, so Manipur has no NFHS-6 prediction.
- **District Ecological Estimation Caveat:** Official district fact sheets never report direct district IMR and omit TFR. District estimates therefore apply a state-trained district-compatible model (42 overlapping indicators + domain indices) and carry `data_reliability` flags (`High`/`Medium`/`Low`) reflecting IIPS small-sample (`*` / parenthesised) suppression.
- **Data Sources:** Harmonized NFHS-3..6 state compilation (`drpakhare/NFHS-6`, AIIMS Bhopal), NFHS-6 provisional district compilation (`nabinpatra007/nfhs6-district-data-india`), and official SRS (2023–24) benchmarks (used strictly post-hoc).
"""
        )


def main() -> None:
    st.title("🩺 NFHS-6 Infant Mortality Rate (IMR) Predictor & Policy Simulator")
    st.caption("Built from scratch on NFHS-6 (2023–24) State & District Datasets · Leakage-Free Multi-Round ML Pipeline")

    data = load_dashboard_data()

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "🗺️ India Overview & Map",
            "📍 District Risk Explorer (714 Districts)",
            "🎛️ Policy 'What-If' Simulator",
            "🔬 Model Rigor & Explainability",
        ]
    )

    with tab1:
        render_overview_tab(data)
    with tab2:
        render_district_tab(data)
    with tab3:
        render_simulator_tab(data)
    with tab4:
        render_rigor_tab(data)


if __name__ == "__main__":
    main()
