"""Data ingestion, cleaning, strict causal alignment, feature engineering, and crosswalk builders (v7.0)."""

from __future__ import annotations

import difflib
import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from imr_predictor.config import (
    AHS_DISTRICT_BENCHMARK_CSV,
    AHS_DISTRICT_RAW_CSV,
    CENSUS_2011_DISTRICTS_CSV,
    DISTAL_CONTROL_FEATURES,
    DISTRICT_BASE_FEATURES,
    DISTRICT_INDICATOR_PREFIXES,
    DISTRICT_POPULATION_CSV,
    FUSION_NFHS_FEATURES,
    NFHS_ROUND_RELEASE_YEAR,
    PROCESSED_DISTRICT_NFHS5_CSV,
    PROCESSED_DISTRICT_NFHS6_CSV,
    PROCESSED_STATE_CSV,
    PROCESSED_STATE_PARQUET,
    PROCESSED_UNIFIED_PANEL_CSV,
    RAW_DISTRICT_CSV,
    RAW_STATE_CSV,
    ROUND_YEAR_MAP,
    SRS_PANEL_CSV,
    SRS_REFERENCE_CSV,
    STATE_BASE_FEATURES,
    TARGET_IMR,
    TARGET_NMR,
    TARGET_U5MR,
    canonicalize_state_name,
    project_state_annual_births_thousands,
    project_state_population_millions,
)
from imr_predictor.schemas import (
    validate_district_dataset,
    validate_srs_panel,
    validate_state_panel,
)

_PARENS_RE = re.compile(r"^\(([-+]?\d*\.?\d+)\)$")

# Additional raw NFHS indicator strings mapped to canonical columns (NMR & distal controls)
_EXTRA_RAW_INDICATOR_MAP: dict[str, str] = {
    "neonatal mortality rate (per 1000 live births)": TARGET_NMR,
    "children under age 5 years whose birth was registered with the civil authority (%)": "Children under 5 birth registered (%)",
}

# AHS 2012-13 column -> canonical NFHS feature name mapping for external district validation
AHS_TO_NFHS_FEATURE_MAP: dict[str, str] = {
    "PP_Mothers_Who_Had_Antenatal_Check_Up_In_First_Trimester_Total": "ANC visit in first trimester (%)",
    "PP_Mothers_Who_Received_3_Or_More_Antenatal_Care_Total": "ANC: 4+ visits (%)",
    "PP_Mothers_Who_Consumed_Ifa_For_100_Days_Or_More_Total": "Mother took IFA 100+ days (%)",
    "QQ_Institutional_Delivery_Total": "Institutional births (%)",
    "RR_Mothers_Who_Received_Post_Natal_Check_Up_Within_48_Hrs_Of_Delivery_Total": "PNC for mother within 2 days (%)",
    "TT_Children_Aged_12_23_Months_Who_Have_Received_Bcg_Total": "Child received BCG (%)",
    "TT_Children_Aged_12_23_Months_Who_Have_Received_3_Doses_Of_Polio_Vaccine_Total": "Child received 3 doses polio (%)",
    "TT_Children_Aged_12_23_Months_Who_Have_Received_Measles_Vaccine_Total": "Child received measles/MCV 1st dose (%)",
    "EE_Marriages_Among_Females_Below_Legal_Age_18_Years_Total": "Women 20-24 married before age 18 (%)",
    "EE_Marriages_Among_Males_Below_Legal_Age_21_Years_Total": "Men 25-29 married before age 21 (%)",
    "LL_Total_Fertility_Rate_Total": "Total fertility rate (children per woman)",
    "DD_Female_Total": "Female population age 6+ who ever attended school (%)",
}


def parse_numeric(val: object) -> float:
    """Parse NFHS string cell values into float, stripping parentheses and handling '*', 'NA', '-'."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return np.nan
    if isinstance(val, (int, float, np.number)):
        return float(val)
    text = str(val).strip()
    if not text or text.lower() in {"na", "nan", "none", "null", "*", "**", "-", "--", "nc"}:
        return np.nan
    match = _PARENS_RE.match(text)
    if match:
        text = match.group(1)
    text = text.replace(",", "").strip()
    try:
        return float(text)
    except ValueError:
        return np.nan


def normalize_district_key(name: str) -> str:
    """Normalize district name for fuzzy/exact crosswalk across NFHS, Census, AHS, and GeoJSON."""
    s = re.sub(r"\(.*?\)", "", str(name).lower())
    s = s.replace("&", "and").replace("district", "").replace("rural", "").replace("urban", "")
    return re.sub(r"[^a-z0-9]", "", s)


def _rowwise_nanmean(df: pd.DataFrame, cols: Iterable[str]) -> pd.Series:
    """Compute row-wise mean ignoring NaNs across available columns."""
    present = [c for c in cols if c in df.columns]
    if not present:
        return pd.Series(np.nan, index=df.index, dtype=float)
    arr = df[present].to_numpy(dtype=float)
    valid_counts = np.sum(~np.isnan(arr), axis=1)
    sums = np.nansum(arr, axis=1)
    out = np.where(valid_counts > 0, sums / np.maximum(valid_counts, 1), np.nan)
    return pd.Series(out, index=df.index, dtype=float)


def add_engineered_features(df: pd.DataFrame, include_tfr: bool = True) -> pd.DataFrame:
    """Add domain composite indices consistently for training, inference, and policy simulation."""
    out = df.copy()

    out["maternal_care_index"] = _rowwise_nanmean(
        out,
        [
            "ANC visit in first trimester (%)",
            "ANC: 4+ visits (%)",
            "Institutional births (%)",
            "Last birth protected vs neonatal tetanus (%)",
            "Mother took IFA 100+ days (%)",
            "PNC for mother within 2 days (%)",
        ],
    )

    out["immunization_index"] = _rowwise_nanmean(
        out,
        [
            "Child received BCG (%)",
            "Child received 3 doses polio (%)",
            "Child received measles/MCV 1st dose (%)",
            "Child received vitamin A dose (%)",
        ],
    )

    out["child_undernutrition_index"] = _rowwise_nanmean(
        out,
        [
            "Children under 5 stunted (%)",
            "Children under 5 wasted (%)",
            "Children under 5 underweight (%)",
        ],
    )

    repro_frame = pd.DataFrame(index=out.index)
    if "Women 20-24 married before age 18 (%)" in out.columns:
        repro_frame["early_marriage"] = out["Women 20-24 married before age 18 (%)"].astype(float)
    if "Women 15-19 already mothers/pregnant (%)" in out.columns:
        repro_frame["teen_mother"] = out["Women 15-19 already mothers/pregnant (%)"].astype(float)
    if include_tfr and "Total fertility rate (children per woman)" in out.columns:
        repro_frame["tfr_scaled"] = out["Total fertility rate (children per woman)"].astype(float) * 20.0
    out["early_reproductive_risk_index"] = _rowwise_nanmean(repro_frame, repro_frame.columns)

    out["education_infra_index"] = _rowwise_nanmean(
        out,
        [
            "Women (15-49) with 10+ years schooling (%)",
            "Female population age 6+ who ever attended school (%)",
            "Households with electricity (%)",
            "Households using iodized salt (%)",
        ],
    )

    out["women_empowerment_digital_index"] = _rowwise_nanmean(
        out,
        [
            "Women (15-49) with 10+ years schooling (%)",
            "Female population age 6+ who ever attended school (%)",
            "Women with own mobile phone (%)",
            "Women 15-24 hygienic menstrual protection (%)",
            "Married women participate in HH decisions (%)",
        ],
    )

    out["adult_undernutrition_index"] = _rowwise_nanmean(
        out,
        [
            "Women BMI below normal (%)",
            "Men BMI below normal (%)",
        ],
    )

    out["adult_overweight_index"] = _rowwise_nanmean(
        out,
        [
            "Women overweight/obese (%)",
            "Men overweight/obese (%)",
        ],
    )

    out["nutrition_gradient_index"] = out["adult_undernutrition_index"] - out["adult_overweight_index"]

    out["csection_access_index"] = _rowwise_nanmean(
        out,
        [
            "Births delivered by caesarean section (%)",
            "C-section in public facility (%)",
            "C-section in private facility (%)",
        ],
    )

    if "area" in out.columns:
        out["is_rural"] = (out["area"] == "Rural").astype(float)
        out["is_urban"] = (out["area"] == "Urban").astype(float)
    else:
        if "is_rural" not in out.columns:
            out["is_rural"] = 0.0
        if "is_urban" not in out.columns:
            out["is_urban"] = 0.0

    return out


def _match_district_indicator(indicator_text: object) -> str | None:
    """Match a district CSV indicator string to its canonical state feature name."""
    if not isinstance(indicator_text, str):
        return None
    norm = re.sub(r"\s+", " ", indicator_text.strip().lower())
    for prefix, canonical in DISTRICT_INDICATOR_PREFIXES:
        if norm.startswith(prefix):
            return canonical
    return None


def reshape_long_to_wide(
    raw: pd.DataFrame,
    round_filter: str | None = None,
    area_filter: str | None = "Total",
) -> pd.DataFrame:
    """Centralized helper converting a long-format or wide-format NFHS CSV into wide predictor rows."""
    df = raw.copy()
    if "state" in df.columns:
        df["state"] = df["state"].map(canonicalize_state_name)
    if round_filter and "round" in df.columns:
        df = df[df["round"] == round_filter].copy()
    if area_filter and area_filter.lower() != "all" and "area" in df.columns:
        df = df[df["area"] == area_filter].copy()

    is_long = (
        ("indicator" in df.columns or "harmonized_indicator" in df.columns)
        and any(c in df.columns for c in ("value", "value_raw", "nfhs6_value"))
    )
    if not is_long:
        return df.reset_index(drop=True)

    if "harmonized_indicator" in df.columns:
        df["_ind"] = df["harmonized_indicator"].astype(str)
    elif "indicator" in df.columns:
        df["_ind"] = df["indicator"].map(lambda x: _match_district_indicator(x) or str(x).strip())
    else:
        raise ValueError("Long-format CSV requires 'harmonized_indicator' or 'indicator' column.")

    if "value" in df.columns and "value_raw" in df.columns:
        val_series = df["value"].where(df["value"].notna(), df["value_raw"].map(parse_numeric))
    elif "value" in df.columns:
        val_series = df["value"].map(parse_numeric)
    elif "nfhs6_value" in df.columns:
        val_series = df["nfhs6_value"].map(parse_numeric)
    else:
        val_series = df["value_raw"].map(parse_numeric)
    df["_val"] = pd.to_numeric(val_series, errors="coerce")

    id_cols = [c for c in ("state", "district", "region", "round", "area", "year") if c in df.columns]
    if not id_cols:
        df["_row_id"] = 0
        id_cols = ["_row_id"]

    wide = df.pivot_table(index=id_cols, columns="_ind", values="_val", aggfunc="mean").reset_index()
    wide.columns.name = None
    return wide


def build_state_panel(
    raw_csv_path: Path = RAW_STATE_CSV,
    save_outputs: bool = True,
) -> pd.DataFrame:
    """Pivot harmonized NFHS-3..6 state/UT indicators (including NMR, IMR, U5MR & distal controls)."""
    raw = pd.read_csv(raw_csv_path, low_memory=False)
    required_indicators = (
        set(STATE_BASE_FEATURES)
        | set(DISTAL_CONTROL_FEATURES)
        | {TARGET_NMR, TARGET_IMR, TARGET_U5MR}
    )

    # Map additional raw indicators (NMR and civil birth registration) lacking harmonized names
    raw["_canon_ind"] = raw["harmonized_indicator"]
    if "indicator" in raw.columns:
        raw_lower = raw["indicator"].astype(str).str.strip().str.lower()
        extra_mapped = raw_lower.map(_EXTRA_RAW_INDICATOR_MAP)
        raw["_canon_ind"] = raw["_canon_ind"].where(raw["_canon_ind"].notna(), extra_mapped)

    filtered = raw[raw["_canon_ind"].isin(required_indicators)].copy()
    filtered["state"] = filtered["state"].map(canonicalize_state_name)
    filtered["numeric_value"] = filtered["value"].where(
        filtered["value"].notna(),
        filtered["value_raw"].map(parse_numeric),
    )
    filtered["numeric_value"] = pd.to_numeric(filtered["numeric_value"], errors="coerce")

    pivoted = (
        filtered.pivot_table(
            index=["state", "round", "area"],
            columns="_canon_ind",
            values="numeric_value",
            aggfunc="mean",
        )
        .reset_index()
    )
    pivoted.columns.name = None

    for col in sorted(required_indicators):
        if col not in pivoted.columns:
            pivoted[col] = np.nan

    pivoted["survey_year"] = pivoted["round"].map(ROUND_YEAR_MAP)
    pivoted["release_year"] = pivoted["round"].map(NFHS_ROUND_RELEASE_YEAR)
    pivoted = add_engineered_features(pivoted, include_tfr=True)

    round_order = {"NFHS-3": 3, "NFHS-4": 4, "NFHS-5": 5, "NFHS-6": 6}
    pivoted["_round_ord"] = pivoted["round"].map(round_order)
    pivoted = (
        pivoted.sort_values(["_round_ord", "state", "area"])
        .drop(columns=["_round_ord"])
        .reset_index(drop=True)
    )

    validate_state_panel(pivoted)

    if save_outputs:
        PROCESSED_STATE_CSV.parent.mkdir(parents=True, exist_ok=True)
        pivoted.to_csv(PROCESSED_STATE_CSV, index=False)
        pivoted.to_parquet(PROCESSED_STATE_PARQUET, index=False)

    return pivoted


def _pivot_district_round(df: pd.DataFrame, value_col: str) -> pd.DataFrame:
    """Pivot a single round ('nfhs6_value' or 'nfhs5_value') for district blocks."""
    sub = df[df["canonical_indicator"].notna()].copy()
    sub["parsed_val"] = sub[value_col].map(parse_numeric)

    wide = sub.pivot_table(
        index=["block_id", "state", "district"],
        columns="canonical_indicator",
        values="parsed_val",
        aggfunc="mean",
    ).reset_index()
    wide.columns.name = None

    for feat in DISTRICT_BASE_FEATURES:
        if feat not in wide.columns:
            wide[feat] = np.nan

    meta = (
        df.groupby(["block_id", "state", "district"], as_index=False)
        .agg(
            n_indicators=("indicator_no", "count"),
            small_sample_flag_ratio=("small_sample_flag", lambda s: float(np.mean(s.fillna(False).astype(bool)))),
            boundary_change_single_round=("boundary_change_single_round", lambda s: bool(np.any(s.fillna(False).astype(bool)))),
        )
    )

    merged = meta.merge(wide, on=["block_id", "state", "district"], how="left")
    merged["missing_feature_count"] = merged[DISTRICT_BASE_FEATURES].isna().sum(axis=1)
    merged["area"] = "Total"
    merged = add_engineered_features(merged, include_tfr=False)
    return merged


def build_district_datasets(
    raw_district_csv_path: Path = RAW_DISTRICT_CSV,
    save_outputs: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build clean NFHS-6 and NFHS-5 district feature tables across India."""
    raw = pd.read_csv(raw_district_csv_path, low_memory=False)
    raw["state"] = raw["state"].map(canonicalize_state_name)
    raw["district"] = raw["district"].astype(str).str.strip()
    raw["block_id"] = (raw["indicator_no"] == 1).cumsum()

    block_counts = raw.groupby(["block_id", "state", "district"]).size().reset_index(name="row_count")
    dnh_blocks = block_counts[block_counts["state"] == "Dadra & Nagar Haveli and Daman & Diu"]
    if len(dnh_blocks) == 4:
        ut_agg_ids = dnh_blocks.loc[dnh_blocks["row_count"] > 95, "block_id"].tolist()
        raw = raw[~raw["block_id"].isin(ut_agg_ids)].copy()
        sub_blocks = sorted(dnh_blocks.loc[dnh_blocks["row_count"] <= 95, "block_id"].tolist())
        sub_labels = {
            bid: f"Dadra & Nagar Haveli and Daman & Diu (District {idx + 1})"
            for idx, bid in enumerate(sub_blocks)
        }
        raw["district"] = raw.apply(lambda r: sub_labels.get(r["block_id"], r["district"]), axis=1)

    raw["canonical_indicator"] = raw["indicator"].map(_match_district_indicator)

    df_n6 = _pivot_district_round(raw, "nfhs6_value").drop(columns=["block_id"])
    df_n5 = _pivot_district_round(raw, "nfhs5_value").drop(columns=["block_id"])

    df_n6 = df_n6.sort_values(["state", "district"]).reset_index(drop=True)
    df_n5 = df_n5.sort_values(["state", "district"]).reset_index(drop=True)

    validate_district_dataset(df_n6, "NFHS-6")
    validate_district_dataset(df_n5, "NFHS-5")

    if save_outputs:
        PROCESSED_DISTRICT_NFHS6_CSV.parent.mkdir(parents=True, exist_ok=True)
        df_n6.to_csv(PROCESSED_DISTRICT_NFHS6_CSV, index=False)
        df_n5.to_csv(PROCESSED_DISTRICT_NFHS5_CSV, index=False)

    return df_n6, df_n5


def build_district_population_table(
    district_n6: pd.DataFrame,
    census_csv_path: Path = CENSUS_2011_DISTRICTS_CSV,
    save_path: Path = DISTRICT_POPULATION_CSV,
) -> pd.DataFrame:
    """Crosswalk 714 NFHS-6 districts to Census 2011 populations and scale to projected 2024 state totals."""
    if not census_csv_path.exists():
        rows = [
            {
                "state": str(r["state"]),
                "district": str(r["district"]),
                "census_2011_pop": np.nan,
                "est_pop_2024": 1_000_000.0,
                "match_method": "uniform_fallback",
            }
            for _, r in district_n6.iterrows()
        ]
        out = pd.DataFrame(rows)
        if save_path is not None:
            out.to_csv(save_path, index=False)
        return out

    c11 = pd.read_csv(census_csv_path)
    c11["state_canon"] = c11["State name"].map(canonicalize_state_name)
    # Handle 2011 pre-bifurcation parent states (Telangana <- Andhra Pradesh, Ladakh <- J&K)
    c11["dist_key"] = c11["District name"].map(normalize_district_key)
    c11["pop"] = pd.to_numeric(c11["Population"], errors="coerce")

    parent_pool_map = {
        "Telangana": ["Telangana", "Andhra Pradesh"],
        "Ladakh": ["Ladakh", "Jammu and Kashmir"],
    }

    by_state_key: dict[tuple[str, str], float] = {}
    state_keys_list: dict[str, list[str]] = {}
    for _, cr in c11.iterrows():
        st_c = str(cr["state_canon"])
        dk = str(cr["dist_key"])
        if pd.notna(cr["pop"]) and float(cr["pop"]) > 0:
            by_state_key[(st_c, dk)] = float(cr["pop"])
            state_keys_list.setdefault(st_c, []).append(dk)

    rows = []
    for _, dr in district_n6.iterrows():
        st = str(dr["state"])
        dist = str(dr["district"])
        dk = normalize_district_key(dist)
        search_states = parent_pool_map.get(st, [st])
        matched_pop = np.nan
        method = "state_median_imputed"

        for ss in search_states:
            if (ss, dk) in by_state_key:
                matched_pop = by_state_key[(ss, dk)]
                method = "exact"
                break
        if np.isnan(matched_pop):
            cand_keys = [k for ss in search_states for k in state_keys_list.get(ss, [])]
            best = difflib.get_close_matches(dk, cand_keys, n=1, cutoff=0.72)
            if best:
                for ss in search_states:
                    if (ss, best[0]) in by_state_key:
                        matched_pop = by_state_key[(ss, best[0])]
                        method = "fuzzy"
                        break
        rows.append(
            {
                "state": st,
                "district": dist,
                "census_2011_pop": matched_pop,
                "match_method": method,
            }
        )

    out = pd.DataFrame(rows)
    # Impute newly created post-2011 districts using state median, then scale each state's districts to 2024 pop
    est_pops = np.zeros(len(out), dtype=float)
    for st, grp in out.groupby("state"):
        idx = grp.index
        st_pop_2024 = project_state_population_millions(str(st), 2024) * 1_000_000.0
        vals = grp["census_2011_pop"].to_numpy(dtype=float)
        valid = vals[~np.isnan(vals)]
        fill_v = float(np.median(valid)) if len(valid) > 0 else (st_pop_2024 / max(len(grp), 1))
        filled = np.where(np.isnan(vals), fill_v, vals)
        scaled = filled * (st_pop_2024 / max(float(np.sum(filled)), 1.0))
        est_pops[idx] = scaled

    out["est_pop_2024"] = np.round(est_pops, 0)
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(save_path, index=False)
    return out


def build_ahs_district_benchmark(
    ahs_raw_path: Path = AHS_DISTRICT_RAW_CSV,
    district_n6: pd.DataFrame | None = None,
    save_path: Path = AHS_DISTRICT_BENCHMARK_CSV,
) -> pd.DataFrame:
    """Extract clean 284-district AHS 2012-13 mortality + harmonized covariates for external district validation."""
    if not ahs_raw_path.exists():
        return pd.DataFrame()
    raw = pd.read_csv(ahs_raw_path, low_memory=False)
    out = pd.DataFrame()
    out["state"] = raw["State_Name"].map(canonicalize_state_name)
    out["ahs_district"] = raw["State_District_Name"].astype(str).str.strip()
    out["ahs_imr_2012"] = pd.to_numeric(raw["YY_Infant_Mortality_Rate_Imr_Total_Person"], errors="coerce")
    out["ahs_nmr_2012"] = pd.to_numeric(raw["YY_Neo_Natal_Mortality_Rate_Total"], errors="coerce")
    out["ahs_pnmr_2012"] = pd.to_numeric(raw["YY_Post_Neo_Natal_Mortality_Rate_Total"], errors="coerce")
    out["ahs_u5mr_2012"] = pd.to_numeric(raw["YY_Under_Five_Mortality_Rate_U5MR_Total_Person"], errors="coerce")
    out["ahs_cbr_2012"] = pd.to_numeric(raw["LL_Crude_Birth_Rate_Cbr_Total"], errors="coerce")

    for src_col, canon_col in AHS_TO_NFHS_FEATURE_MAP.items():
        if src_col in raw.columns:
            out[canon_col] = pd.to_numeric(raw[src_col], errors="coerce")

    # Crosswalk AHS district names to NFHS-6 canonical district names within the same state
    if district_n6 is not None and not district_n6.empty:
        n6_lookup: dict[tuple[str, str], str] = {}
        n6_state_keys: dict[str, list[str]] = {}
        for _, r in district_n6.iterrows():
            st = str(r["state"])
            dk = normalize_district_key(str(r["district"]))
            n6_lookup[(st, dk)] = str(r["district"])
            n6_state_keys.setdefault(st, []).append(dk)

        matched_n6: list[str | None] = []
        for _, r in out.iterrows():
            st = str(r["state"])
            dk = normalize_district_key(str(r["ahs_district"]))
            if (st, dk) in n6_lookup:
                matched_n6.append(n6_lookup[(st, dk)])
            else:
                close = difflib.get_close_matches(dk, n6_state_keys.get(st, []), n=1, cutoff=0.72)
                matched_n6.append(n6_lookup[(st, close[0])] if close else None)
        out["nfhs6_district"] = matched_n6

    out = add_engineered_features(out, include_tfr=True)
    out = out.dropna(subset=["ahs_imr_2012"]).reset_index(drop=True)
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(save_path, index=False)
    return out


def load_srs_reference(path: Path = SRS_REFERENCE_CSV) -> pd.DataFrame:
    """Load external SRS state IMR benchmark table with canonicalized state names."""
    df = pd.read_csv(path)
    df["state"] = df["state"].map(canonicalize_state_name)
    return df


def _theilsen_projection(
    xs: list[int] | list[float],
    ys: list[float],
    target_yr: int | float,
    log_space: bool = False,
) -> tuple[float, float]:
    """Compute robust pairwise-median (Theil-Sen) trajectory projection at target_yr."""
    xa = np.asarray(xs, dtype=float)
    ya = np.asarray(ys, dtype=float)
    if len(xa) < 2:
        return float(max(ya[-1], 0.0)), 0.0
    yy = np.log1p(ya) if log_space else ya
    slopes = [
        (yy[j] - yy[i]) / (xa[j] - xa[i])
        for i in range(len(xa))
        for j in range(i + 1, len(xa))
        if xa[j] > xa[i]
    ]
    slope = float(np.median(slopes))
    intercept = float(np.median(yy - slope * xa))
    pred = intercept + slope * float(target_yr)
    if log_space:
        return float(max(np.expm1(pred), 0.0)), slope
    return float(max(pred, 0.0)), slope


def _compute_causal_lag_features(
    hist_yrs: list[int],
    hist_vals: list[float],
    target_yr: int,
) -> dict[str, float]:
    """Compute strictly pre-target (hy < target_yr) multi-lag & spike-immune dynamic features."""
    l1 = float(hist_vals[-1])
    l2 = float(hist_vals[-2]) if len(hist_vals) >= 2 else l1
    l3 = float(hist_vals[-3]) if len(hist_vals) >= 3 else l2
    ts5_lin, s5_lin = _theilsen_projection(hist_yrs[-5:], hist_vals[-5:], target_yr, log_space=False)
    ts5_log, s5_log = _theilsen_projection(hist_yrs[-5:], hist_vals[-5:], target_yr, log_space=True)
    ts_all_log, _ = _theilsen_projection(hist_yrs, hist_vals, target_yr, log_space=True)
    med3 = float(np.median([l1, l2, l3]))
    ema3 = 0.55 * l1 + 0.30 * l2 + 0.15 * l3
    gap12 = max(float(hist_yrs[-1] - hist_yrs[-2]), 1.0) if len(hist_yrs) >= 2 else 1.0
    return {
        "imr_lag1": l1,
        "imr_lag2": l2,
        "imr_lag3": l3,
        "imr_med3": med3,
        "imr_ema3": ema3,
        "imr_ts5_lin": ts5_lin,
        "imr_ts5_log": ts5_log,
        "imr_ts_all_log": ts_all_log,
        "imr_ts_slope": s5_lin,
        "imr_ts_log_slope": s5_log,
        "imr_spike_vs_ts": l1 - ts5_log,
        "imr_spike_vs_med3": l1 - med3,
        "imr_vel": (l1 - l2) / gap12,
        "imr_log_lag1": float(np.log1p(l1)),
    }


def latest_released_nfhs_round(origin_year: int) -> str:
    """Return the latest NFHS round publicly available strictly on or before origin_year (zero look-ahead)."""
    avail = [rd for rd, rel in NFHS_ROUND_RELEASE_YEAR.items() if rel <= int(origin_year)]
    order = {"NFHS-3": 3, "NFHS-4": 4, "NFHS-5": 5, "NFHS-6": 6}
    if not avail:
        return "NFHS-4"
    return max(avail, key=lambda r: order[r])


def contemporaneous_nfhs_round(year: int) -> str:
    """Return the contemporaneous survey-wave NFHS round for nowcasting/structural modeling."""
    if year >= 2023:
        return "NFHS-6"
    if year >= 2019:
        return "NFHS-5"
    if year >= 2014:
        return "NFHS-4"
    return "NFHS-3"


def build_unified_training_panels(
    state_panel_df: pd.DataFrame,
    srs_panel_path: Path = SRS_PANEL_CSV,
    save_outputs: bool = True,
) -> dict[str, pd.DataFrame]:
    """Build strictly causal forecasting (h=1, h=2), unique state-wave, and structural nowcasting panels.

    Strict Zero-Look-Ahead Forecasting Alignment (Workstream 1):
      - For dynamic h=1 (origin t0 = yr - 1): uses ONLY NFHS rounds with release_year <= t0
        (so 2018-2021 use NFHS-4, 2022-2024 use NFHS-5, and 2025 uses NFHS-6 released in 2025!).
      - For dynamic h=2 (origin t0 = yr - 2): uses ONLY NFHS rounds with release_year <= t0
        (so 2019-2022 use NFHS-4, 2023-2024 use NFHS-5, NEVER NFHS-6; 2026 uses NFHS-6!).
      - Contemporaneous structural nowcasting panel (zero-lag state/district scoring) pairs each
        survey round to its fieldwork-window SRS years, AND we separately export the non-duplicated
        unique state-wave panel (one row per state x NFHS wave) for pseudoreplication-free inference.
    """
    srs = pd.read_csv(srs_panel_path)
    validate_srs_panel(srs)
    srs["state"] = srs["state"].map(canonicalize_state_name)

    # 1. Within-round Rural/Total & Urban/Total ratios from NFHS-4 and NFHS-5
    ru_ratios: dict[tuple[str, str, str], float] = {}
    for rd in ("NFHS-4", "NFHS-5"):
        sub_rd = state_panel_df[(state_panel_df["round"] == rd) & (state_panel_df["state"] != "India")]
        t_map = sub_rd[sub_rd["area"] == "Total"].set_index("state")[TARGET_IMR].to_dict()
        for _, r in sub_rd[sub_rd["area"].isin(["Rural", "Urban"])].iterrows():
            st = str(r["state"])
            tv = t_map.get(st, np.nan)
            if pd.notna(r[TARGET_IMR]) and pd.notna(tv) and float(tv) > 0:
                ru_ratios[(st, rd, str(r["area"]))] = float(np.clip(float(r[TARGET_IMR]) / float(tv), 0.45, 1.75))

    # 2. Structural canonical panel (2015-2024, Total + Rural + Urban, zero lags, contemporaneous nowcasting)
    struct_rows: list[dict] = []
    for yr in range(2015, 2025):
        rd = contemporaneous_nfhs_round(yr)
        sub_rd = state_panel_df[(state_panel_df["round"] == rd) & (state_panel_df["state"] != "India")]
        col = f"y{yr}"
        for _, r in srs.iterrows():
            st = str(r["state"])
            if pd.isna(r[col]):
                continue
            base_imr = float(r[col])
            is_major = bool(pd.notna(r["y2023"]))
            pop_m = project_state_population_millions(st, yr)
            births_k = project_state_annual_births_thousands(st, yr)
            st_rows = sub_rd[sub_rd["state"] == st]
            for _, nr in st_rows.iterrows():
                area = str(nr["area"])
                if area == "Total":
                    y_canon = base_imr
                else:
                    ratio_rd = "NFHS-5" if rd == "NFHS-6" else rd
                    ratio = ru_ratios.get((st, ratio_rd, area), np.nan)
                    if np.isnan(ratio):
                        continue
                    y_canon = base_imr * ratio
                row_dict = nr.to_dict()
                row_dict["state"] = st
                row_dict["area"] = area
                row_dict["year"] = int(yr)
                row_dict["nfhs_round"] = rd
                row_dict["canonical_imr"] = float(y_canon)
                row_dict["pop_m"] = pop_m
                row_dict["births_k"] = births_k
                row_dict["is_major_22"] = is_major
                struct_rows.append(row_dict)

    structural_panel_df = (
        pd.DataFrame(struct_rows)
        .sort_values(["year", "state", "area"])
        .reset_index(drop=True)
    )

    # 2b. Unique State-Wave Panel (1 row per state x wave at exact survey midpoint SRS year; ZERO pseudoreplication!)
    wave_year_pairs = [("NFHS-4", 2016), ("NFHS-5", 2020), ("NFHS-6", 2024)]
    wave_rows: list[dict] = []
    for rd, mid_yr in wave_year_pairs:
        sub_rd = state_panel_df[
            (state_panel_df["round"] == rd)
            & (state_panel_df["area"] == "Total")
            & (state_panel_df["state"] != "India")
        ]
        col = f"y{mid_yr}"
        for _, r in srs.iterrows():
            st = str(r["state"])
            if pd.isna(r[col]):
                continue
            hit = sub_rd[sub_rd["state"] == st]
            if hit.empty:
                continue
            row_dict = hit.iloc[0].to_dict()
            row_dict["state"] = st
            row_dict["year"] = int(mid_yr)
            row_dict["nfhs_round"] = rd
            row_dict["canonical_imr"] = float(r[col])
            row_dict["pop_m"] = project_state_population_millions(st, mid_yr)
            row_dict["births_k"] = project_state_annual_births_thousands(st, mid_yr)
            row_dict["is_major_22"] = bool(pd.notna(r["y2023"]))
            # Previous-wave SRS IMR for non-endogenous regime stratification
            prev_yr = max(2015, mid_yr - 4)
            row_dict["lagged_srs_imr"] = float(r[f"y{prev_yr}"]) if pd.notna(r[f"y{prev_yr}"]) else float(r[col])
            wave_rows.append(row_dict)

    unique_wave_panel_df = (
        pd.DataFrame(wave_rows)
        .sort_values(["year", "state"])
        .reset_index(drop=True)
    )

    # 3. Strictly Causal Dynamic h=1 (2018-2024) and h=2 (2019-2024) panels + 2025/2026 frames
    df_tot = state_panel_df[
        (state_panel_df["area"] == "Total") & (state_panel_df["state"] != "India")
    ].copy()
    nf_tables = {
        rd: df_tot[df_tot["round"] == rd].set_index("state")
        for rd in ("NFHS-3", "NFHS-4", "NFHS-5", "NFHS-6")
    }
    nfhs_cols = list(dict.fromkeys(FUSION_NFHS_FEATURES))
    all_srs_yrs = list(range(2015, 2025))

    def _make_dyn_row(
        st: str,
        yr: int,
        horizon: int,
        origin_yr: int,
        nf_round: str,
        nf_tbl: pd.DataFrame,
        hist_yrs: list[int],
        hist_vals: list[float],
        target_val: float,
        is_major: bool,
    ) -> dict:
        lag_feats = _compute_causal_lag_features(hist_yrs, hist_vals, yr)
        pop_m = project_state_population_millions(st, yr)
        births_k = project_state_annual_births_thousands(st, yr)
        row = {
            "state": st,
            "year": int(yr),
            "origin_year": int(origin_yr),
            "horizon": int(horizon),
            "nfhs_round": nf_round,
            **lag_feats,
            "target_imr": target_val,
            "pop_m": pop_m,
            "births_w": births_k,
            "is_major_22": bool(is_major),
        }
        for col in nfhs_cols:
            row[col] = float(nf_tbl.loc[st, col]) if st in nf_tbl.index and col in nf_tbl.columns and pd.notna(nf_tbl.loc[st, col]) else np.nan
        return row

    h1_rows: list[dict] = []
    h2_rows: list[dict] = []
    for yr in range(2018, 2025):
        c_tgt = f"y{yr}"
        rd_h1 = latest_released_nfhs_round(yr - 1)
        rd_h2 = latest_released_nfhs_round(yr - 2)
        nf_h1 = nf_tables[rd_h1]
        nf_h2 = nf_tables[rd_h2]

        for _, r in srs.iterrows():
            st = str(r["state"])
            if pd.isna(r[c_tgt]):
                continue
            is_major = bool(pd.notna(r["y2023"]))
            tgt_val = float(r[c_tgt])

            # h=1 strictly pre-target SRS lags (hy <= yr - 1) & strictly released NFHS round (<= yr - 1)
            hy1 = [hy for hy in all_srs_yrs if hy <= yr - 1 and pd.notna(r[f"y{hy}"])]
            hv1 = [float(r[f"y{hy}"]) for hy in hy1]
            if st in nf_h1.index and len(hy1) >= 2 and hy1[-1] >= yr - 1:
                h1_rows.append(_make_dyn_row(st, yr, 1, yr - 1, rd_h1, nf_h1, hy1, hv1, tgt_val, is_major))

            # h=2 strictly 2-year-prior SRS lags (hy <= yr - 2) & strictly released NFHS round (<= yr - 2)
            if yr >= 2019:
                hy2 = [hy for hy in all_srs_yrs if hy <= yr - 2 and pd.notna(r[f"y{hy}"])]
                hv2 = [float(r[f"y{hy}"]) for hy in hy2]
                if st in nf_h2.index and len(hy2) >= 2 and hy2[-1] >= yr - 2:
                    h2_rows.append(_make_dyn_row(st, yr, 2, yr - 2, rd_h2, nf_h2, hy2, hv2, tgt_val, is_major))

    h1_panel_df = pd.DataFrame(h1_rows).sort_values(["year", "state"]).reset_index(drop=True)
    h2_panel_df = pd.DataFrame(h2_rows).sort_values(["year", "state"]).reset_index(drop=True)

    # Forward 2025 (h=1) and 2026 (h=2) inference frames using NFHS-6 (published 2025) + <= 2024 SRS history
    nf6 = nf_tables["NFHS-6"]
    f25_rows: list[dict] = []
    f26_rows: list[dict] = []
    for _, r in srs.iterrows():
        st = str(r["state"])
        if st not in nf6.index or pd.isna(r["y2024"]):
            continue
        hy = [y for y in all_srs_yrs if pd.notna(r[f"y{y}"])]
        hv = [float(r[f"y{y}"]) for y in hy]
        is_major = bool(pd.notna(r["y2023"]))
        f25_rows.append(_make_dyn_row(st, 2025, 1, 2024, "NFHS-6", nf6, hy, hv, float(np.nan), is_major))
        f26_rows.append(_make_dyn_row(st, 2026, 2, 2024, "NFHS-6", nf6, hy, hv, float(np.nan), is_major))

    forecast_2025_df = pd.DataFrame(f25_rows).sort_values("state").reset_index(drop=True)
    forecast_2026_df = pd.DataFrame(f26_rows).sort_values("state").reset_index(drop=True)

    if save_outputs:
        PROCESSED_UNIFIED_PANEL_CSV.parent.mkdir(parents=True, exist_ok=True)
        pd.concat([h1_panel_df, forecast_2025_df, forecast_2026_df], ignore_index=True).to_csv(
            PROCESSED_UNIFIED_PANEL_CSV, index=False
        )

    return {
        "structural_panel_df": structural_panel_df,
        "unique_wave_panel_df": unique_wave_panel_df,
        "h1_panel_df": h1_panel_df,
        "h2_panel_df": h2_panel_df,
        "forecast_2025_df": forecast_2025_df,
        "forecast_2026_df": forecast_2026_df,
    }
