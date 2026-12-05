"""Tests for data ingestion, SHA-256 provenance, schemas, strict causality, AHS & Census crosswalks (v7.0)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from imr_predictor.config import (
    ALL_INDIA_STATES_36,
    CONFOUNDED_PROXY_FEATURES,
    DATA_CHECKSUMS_PATH,
    DISTRICT_MODEL_FEATURES,
    PROCESSED_DISTRICT_NFHS5_CSV,
    PROCESSED_DISTRICT_NFHS6_CSV,
    PROCESSED_STATE_CSV,
    PROJECT_ROOT,
    RAW_DISTRICT_GEOJSON,
    RAW_GEOJSON,
    STATE_MODEL_FEATURES,
    TARGET_IMR,
    TARGET_U5MR,
)
from imr_predictor.data_pipeline import (
    add_engineered_features,
    build_ahs_district_benchmark,
    build_district_datasets,
    build_district_population_table,
    build_state_panel,
    build_unified_training_panels,
    latest_released_nfhs_round,
    normalize_district_key,
    parse_numeric,
)
from imr_predictor.schemas import validate_srs_panel, verify_checksums


def test_parse_numeric_edge_cases() -> None:
    assert parse_numeric("42.5") == 42.5
    assert parse_numeric("(37.8)") == 37.8
    assert parse_numeric("  1,234.5 ") == 1234.5
    assert np.isnan(parse_numeric("*"))
    assert np.isnan(parse_numeric("**"))
    assert np.isnan(parse_numeric("NA"))
    assert np.isnan(parse_numeric("-"))
    assert np.isnan(parse_numeric(None))


def test_download_data_write_srs_panel_schema_and_checksums(tmp_path: Path) -> None:
    scripts_dir = PROJECT_ROOT / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    import download_data

    srs_out = tmp_path / "srs_panel_test.csv"
    download_data.write_srs_panel(srs_out)
    df = pd.read_csv(srs_out)
    assert len(df.columns) == 11
    assert list(df.columns) == ["state"] + [f"y{yr}" for yr in range(2015, 2025)]
    validate_srs_panel(df)

    # Verify SHA-256 provenance across all tracked data files
    res = verify_checksums(DATA_CHECKSUMS_PATH, PROJECT_ROOT)
    assert len(res) >= 12
    assert all(res.values()), f"Checksum failures: {[k for k, v in res.items() if not v]}"


def test_clean_feature_sets_prune_confounded_proxies() -> None:
    for f in STATE_MODEL_FEATURES:
        assert f not in CONFOUNDED_PROXY_FEATURES, f"Confounded proxy leaked into STATE_MODEL_FEATURES: {f}"
    for f in DISTRICT_MODEL_FEATURES:
        assert f not in CONFOUNDED_PROXY_FEATURES, f"Confounded proxy leaked into DISTRICT_MODEL_FEATURES: {f}"


def test_processed_state_panel_and_live_builder() -> None:
    df = build_state_panel(save_outputs=False)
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
    assert PROCESSED_STATE_CSV.exists()


def test_district_datasets_census_pop_and_ahs_benchmark(tmp_path: Path) -> None:
    d6, d5 = build_district_datasets(save_outputs=False)
    assert len(d6) == 714
    assert len(d5) == 714
    assert d6[["state", "district"]].drop_duplicates().shape[0] == 714
    for feat in DISTRICT_MODEL_FEATURES:
        assert feat in d6.columns, f"Missing district feature: {feat}"
    assert PROCESSED_DISTRICT_NFHS6_CSV.exists() and PROCESSED_DISTRICT_NFHS5_CSV.exists()

    pop_df = build_district_population_table(d6, save_path=tmp_path / "pop.csv")
    assert len(pop_df) == 714
    assert (pop_df["est_pop_2024"] > 0).all()
    assert (pop_df["match_method"].isin(["exact", "fuzzy"])).sum() >= 580

    ahs_df = build_ahs_district_benchmark(district_n6=d6, save_path=tmp_path / "ahs.csv")
    assert len(ahs_df) == 284
    assert ahs_df["ahs_imr_2012"].notna().all()
    assert ahs_df["nfhs6_district"].notna().sum() >= 250


def test_state_and_district_geojsons_align() -> None:
    gj = json.loads(RAW_GEOJSON.read_text(encoding="utf-8"))
    gj_states = {f["properties"]["state"] for f in gj["features"]}
    assert set(ALL_INDIA_STATES_36).issubset(gj_states)

    dgj = json.loads(RAW_DISTRICT_GEOJSON.read_text(encoding="utf-8"))
    assert len(dgj["features"]) >= 700
    d6 = pd.read_csv(PROCESSED_DISTRICT_NFHS6_CSV)
    gj_keys = {normalize_district_key(str(f["properties"].get("district_name", ""))) for f in dgj["features"]}
    matched = sum(1 for d in d6["district"] if normalize_district_key(str(d)) in gj_keys)
    assert matched >= 600, f"Too few district GeoJSON matches: {matched}"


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


def test_strict_zero_lookahead_forecasting_alignment_and_unique_waves() -> None:
    assert latest_released_nfhs_round(2020) == "NFHS-4"
    assert latest_released_nfhs_round(2021) == "NFHS-5"
    assert latest_released_nfhs_round(2024) == "NFHS-5"
    assert latest_released_nfhs_round(2025) == "NFHS-6"

    sp = build_state_panel(save_outputs=False)
    panels = build_unified_training_panels(sp, save_outputs=False)
    h1 = panels["h1_panel_df"]
    h2 = panels["h2_panel_df"]
    waves = panels["unique_wave_panel_df"]

    # ZERO NFHS-6 look-ahead anywhere in historical 2018-2024 forecasting panels!
    assert "NFHS-6" not in set(h1["nfhs_round"].unique())
    assert "NFHS-6" not in set(h2["nfhs_round"].unique())
    assert set(h1[h1["year"] == 2024]["nfhs_round"].unique()) == {"NFHS-5"}
    assert set(h2[h2["year"] == 2024]["nfhs_round"].unique()) == {"NFHS-5"}

    # Forward 2025/2026 inference frames use NFHS-6 (published 2025)
    assert set(panels["forecast_2025_df"]["nfhs_round"].unique()) == {"NFHS-6"}
    assert set(panels["forecast_2026_df"]["nfhs_round"].unique()) == {"NFHS-6"}

    # Unique state-wave panel has ZERO duplicated (state, nfhs_round) rows
    assert waves[["state", "nfhs_round"]].drop_duplicates().shape[0] == len(waves)
    assert len(waves[waves["is_major_22"].astype(bool)]) == 66
