"""Tests for data pipeline, schema integrity, district parsing, GeoJSON alignment, and unified panels."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from imr_predictor.config import (
    ALL_INDIA_STATES_36,
    DISTRICT_MODEL_FEATURES,
    PROCESSED_DISTRICT_NFHS5_CSV,
    PROCESSED_DISTRICT_NFHS6_CSV,
    PROCESSED_STATE_CSV,
    PROCESSED_UNIFIED_PANEL_CSV,
    RAW_GEOJSON,
    STATE_MODEL_FEATURES,
    TARGET_IMR,
    TARGET_U5MR,
)
from imr_predictor.data_pipeline import add_engineered_features, parse_numeric


def test_parse_numeric_edge_cases() -> None:
    assert parse_numeric("42.5") == 42.5
    assert parse_numeric("(37.8)") == 37.8
    assert parse_numeric("  1,234.5 ") == 1234.5
    assert np.isnan(parse_numeric("*"))
    assert np.isnan(parse_numeric("**"))
    assert np.isnan(parse_numeric("NA"))
    assert np.isnan(parse_numeric("-"))
    assert np.isnan(parse_numeric(None))


def test_processed_state_panel_integrity() -> None:
    df = pd.read_csv(PROCESSED_STATE_CSV)
    assert len(df) > 300
    for feat in STATE_MODEL_FEATURES:
        assert feat in df.columns, f"Missing state feature: {feat}"

    n6 = df[df["round"] == "NFHS-6"]
    assert len(n6) == 108  # India + 35 states/UTs * 3 areas
    assert n6[TARGET_IMR].isna().all()
    assert n6[TARGET_U5MR].isna().all()

    labeled = df[df[TARGET_IMR].notna() & (df["state"] != "India")]
    assert len(labeled) >= 200
    assert set(labeled["round"].unique()) == {"NFHS-3", "NFHS-4", "NFHS-5"}


def test_processed_district_datasets_integrity() -> None:
    d6 = pd.read_csv(PROCESSED_DISTRICT_NFHS6_CSV)
    d5 = pd.read_csv(PROCESSED_DISTRICT_NFHS5_CSV)
    assert len(d6) == 714
    assert len(d6) == len(d5)
    assert d6[["state", "district"]].drop_duplicates().shape[0] == len(d6)
    for feat in DISTRICT_MODEL_FEATURES:
        assert feat in d6.columns, f"Missing district feature: {feat}"
    assert d6["missing_feature_count"].max() <= 7


def test_geojson_matches_all_36_states() -> None:
    gj = json.loads(RAW_GEOJSON.read_text(encoding="utf-8"))
    gj_states = {f["properties"]["state"] for f in gj["features"]}
    assert set(ALL_INDIA_STATES_36).issubset(gj_states), f"Unmatched GeoJSON states: {set(ALL_INDIA_STATES_36) - gj_states}"


def test_engineered_features_consistency() -> None:
    sample = pd.DataFrame(
        [
            {
                "ANC visit in first trimester (%)": 70.0,
                "ANC: 4+ visits (%)": 60.0,
                "Institutional births (%)": 90.0,
                "Last birth protected vs neonatal tetanus (%)": 92.0,
                "Mother took IFA 100+ days (%)": 50.0,
                "PNC for mother within 2 days (%)": 80.0,
                "Child received BCG (%)": 95.0,
                "Child received 3 doses polio (%)": 85.0,
                "Child received measles/MCV 1st dose (%)": 88.0,
                "Child received vitamin A dose (%)": 72.0,
                "Children under 5 stunted (%)": 30.0,
                "Children under 5 wasted (%)": 15.0,
                "Children under 5 underweight (%)": 25.0,
                "Women 20-24 married before age 18 (%)": 20.0,
                "Women 15-19 already mothers/pregnant (%)": 6.0,
                "Total fertility rate (children per woman)": 2.0,
                "Women (15-49) with 10+ years schooling (%)": 45.0,
                "Female population age 6+ who ever attended school (%)": 75.0,
                "Households with electricity (%)": 98.0,
                "Households using iodized salt (%)": 96.0,
                "area": "Rural",
            }
        ]
    )
    out = add_engineered_features(sample, include_tfr=True)
    assert np.isclose(out["maternal_care_index"].iloc[0], (70 + 60 + 90 + 92 + 50 + 80) / 6.0)
    assert np.isclose(out["immunization_index"].iloc[0], (95 + 85 + 88 + 72) / 4.0)
    assert np.isclose(out["child_undernutrition_index"].iloc[0], (30 + 15 + 25) / 3.0)
    assert np.isclose(out["early_reproductive_risk_index"].iloc[0], (20 + 6 + 40) / 3.0)
    assert out["is_rural"].iloc[0] == 1.0
    assert out["is_urban"].iloc[0] == 0.0


def test_unified_panel_causal_alignment() -> None:
    udf = pd.read_csv(PROCESSED_UNIFIED_PANEL_CSV)
    labeled = udf[udf["year"] <= 2024]
    assert len(labeled) == 213
    assert set(labeled[labeled["year"] == 2018]["nfhs_round"].unique()) == {"NFHS-4"}
    assert set(labeled[(labeled["year"] >= 2019) & (labeled["year"] <= 2022)]["nfhs_round"].unique()) == {"NFHS-5"}
    assert set(labeled[labeled["year"] >= 2023]["nfhs_round"].unique()) == {"NFHS-6"}

    f25 = udf[udf["year"] == 2025]
    f26 = udf[udf["year"] == 2026]
    assert len(f25) == 34
    assert len(f26) == 34
    assert f25["target_imr"].isna().all()
    assert f26["target_imr"].isna().all()
    assert f25["imr_lag1"].notna().all()
    assert f26["imr_ts5_log"].notna().all()
