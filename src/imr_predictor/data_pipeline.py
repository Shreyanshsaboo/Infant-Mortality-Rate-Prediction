"""Data ingestion, cleaning, feature engineering, and state/district dataset builders."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from imr_predictor.config import (
    DISTRICT_BASE_FEATURES,
    DISTRICT_INDICATOR_PREFIXES,
    ENGINEERED_FEATURES,
    FUSION_NFHS_FEATURES,
    PROCESSED_DISTRICT_NFHS5_CSV,
    PROCESSED_DISTRICT_NFHS6_CSV,
    PROCESSED_FUSION_CSV,
    PROCESSED_STATE_CSV,
    PROCESSED_STATE_PARQUET,
    PROCESSED_UNIFIED_PANEL_CSV,
    RAW_DISTRICT_CSV,
    RAW_STATE_CSV,
    ROUND_YEAR_MAP,
    SRS_PANEL_CSV,
    SRS_REFERENCE_CSV,
    STATE_BASE_FEATURES,
    STATE_POP_MILLIONS,
    TARGET_IMR,
    TARGET_U5MR,
    canonicalize_state_name,
)

_PARENS_RE = re.compile(r"^\(([-+]?\d*\.?\d+)\)$")


def parse_numeric(val: object) -> float:
    """Parse NFHS string cell values into float, stripping parentheses and handling '*', 'NA', '-'."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return np.nan
    if isinstance(val, (int, float, np.number)):
        return float(val)
    text = str(val).strip()
    if not text or text.lower() in {"na", "nan", "none", "null", "*", "**", "-", "--", "nc"}:
        return np.nan
    # Strip footnote markers or parentheses like '(45.2)'
    match = _PARENS_RE.match(text)
    if match:
        text = match.group(1)
    text = text.replace(",", "").strip()
    try:
        return float(text)
    except ValueError:
        return np.nan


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


def build_state_panel(
    raw_csv_path: Path = RAW_STATE_CSV,
    save_outputs: bool = True,
) -> pd.DataFrame:
    """Pivot harmonized NFHS-3..6 state/UT indicators into a tidy modeling panel."""
    raw = pd.read_csv(raw_csv_path, low_memory=False)
    required_indicators = set(STATE_BASE_FEATURES) | {TARGET_IMR, TARGET_U5MR}

    filtered = raw[
        raw["harmonized_indicator"].isin(required_indicators)
    ].copy()
    filtered["state"] = filtered["state"].map(canonicalize_state_name)
    filtered["numeric_value"] = filtered["value"].where(
        filtered["value"].notna(),
        filtered["value_raw"].map(parse_numeric),
    )
    filtered["numeric_value"] = pd.to_numeric(filtered["numeric_value"], errors="coerce")

    pivoted = (
        filtered.pivot_table(
            index=["state", "round", "area"],
            columns="harmonized_indicator",
            values="numeric_value",
            aggfunc="mean",
        )
        .reset_index()
    )
    pivoted.columns.name = None

    # Ensure every expected column exists
    for col in sorted(required_indicators):
        if col not in pivoted.columns:
            pivoted[col] = np.nan

    pivoted["survey_year"] = pivoted["round"].map(ROUND_YEAR_MAP)
    pivoted = add_engineered_features(pivoted, include_tfr=True)

    round_order = {"NFHS-3": 3, "NFHS-4": 4, "NFHS-5": 5, "NFHS-6": 6}
    pivoted["_round_ord"] = pivoted["round"].map(round_order)
    pivoted = (
        pivoted.sort_values(["_round_ord", "state", "area"])
        .drop(columns=["_round_ord"])
        .reset_index(drop=True)
    )

    if save_outputs:
        PROCESSED_STATE_CSV.parent.mkdir(parents=True, exist_ok=True)
        pivoted.to_csv(PROCESSED_STATE_CSV, index=False)
        pivoted.to_parquet(PROCESSED_STATE_PARQUET, index=False)

    return pivoted


def _match_district_indicator(indicator_text: object) -> str | None:
    """Match a district CSV indicator string to its canonical state feature name."""
    if not isinstance(indicator_text, str):
        return None
    norm = re.sub(r"\s+", " ", indicator_text.strip().lower())
    for prefix, canonical in DISTRICT_INDICATOR_PREFIXES:
        if norm.startswith(prefix):
            return canonical
    return None


def _pivot_district_round(
    df: pd.DataFrame,
    value_col: str,
) -> pd.DataFrame:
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
    # Districts represent total area (urban + rural combined)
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

    # Segment district blocks cleanly whenever indicator_no resets to 1.
    raw["block_id"] = (raw["indicator_no"] == 1).cumsum()

    # Identify duplicate UT-total block for Dadra & Nagar Haveli and Daman & Diu:
    # Block 1 has ~101 indicators (UT aggregate) while blocks 2..4 have ~93 indicators (3 districts).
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
        raw["district"] = raw.apply(
            lambda r: sub_labels.get(r["block_id"], r["district"]),
            axis=1,
        )

    raw["canonical_indicator"] = raw["indicator"].map(_match_district_indicator)

    df_n6 = _pivot_district_round(raw, "nfhs6_value").drop(columns=["block_id"])
    df_n5 = _pivot_district_round(raw, "nfhs5_value").drop(columns=["block_id"])

    df_n6 = df_n6.sort_values(["state", "district"]).reset_index(drop=True)
    df_n5 = df_n5.sort_values(["state", "district"]).reset_index(drop=True)

    if save_outputs:
        PROCESSED_DISTRICT_NFHS6_CSV.parent.mkdir(parents=True, exist_ok=True)
        df_n6.to_csv(PROCESSED_DISTRICT_NFHS6_CSV, index=False)
        df_n5.to_csv(PROCESSED_DISTRICT_NFHS5_CSV, index=False)

    return df_n6, df_n5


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


def build_multisource_fusion_panel(
    state_panel_df: pd.DataFrame,
    srs_panel_path: Path = SRS_PANEL_CSV,
    save_outputs: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build causal multi-year NFHS + pre-target SRS fusion panel (2018-2024) + 2025 forecast frame.

    Causal alignment rule:
      - Year 2018 uses NFHS-4 (2015-16) covariates and strictly prior SRS lags (2015-2017).
      - Years 2019-2022 use NFHS-5 (2019-21) covariates and strictly prior SRS lags.
      - Years 2023-2025 use NFHS-6 (2023-24) covariates and strictly prior SRS lags.
    """
    srs = pd.read_csv(srs_panel_path)
    srs["state"] = srs["state"].map(canonicalize_state_name)

    df_tot = state_panel_df[
        (state_panel_df["area"] == "Total") & (state_panel_df["state"] != "India")
    ].copy()
    nf4 = df_tot[df_tot["round"] == "NFHS-4"].set_index("state")
    nf5 = df_tot[df_tot["round"] == "NFHS-5"].set_index("state")
    nf6 = df_tot[df_tot["round"] == "NFHS-6"].set_index("state")

    nfhs_cols = list(dict.fromkeys(FUSION_NFHS_FEATURES))
    all_srs_yrs = list(range(2015, 2025))

    def _assemble_row(
        st: str,
        yr: int,
        nf_tbl: pd.DataFrame,
        hist_yrs: list[int],
        hist_vals: list[float],
        target_val: float,
        is_major: bool,
    ) -> dict:
        lag_feats = _compute_causal_lag_features(hist_yrs, hist_vals, yr)
        pop_m = float(STATE_POP_MILLIONS.get(st, 1.0))
        tfr_col = "Total fertility rate (children per woman)"
        tfr = float(nf_tbl.loc[st, tfr_col]) if pd.notna(nf_tbl.loc[st, tfr_col]) else 2.0
        row = {
            "state": st,
            "year": int(yr),
            "nfhs_round": "NFHS-6" if yr >= 2023 else ("NFHS-5" if yr >= 2019 else "NFHS-4"),
            **lag_feats,
            "target_imr": target_val,
            "pop_m": pop_m,
            "births_w": pop_m * max(tfr, 1.0),
            "is_major_22": bool(is_major),
        }
        for col in nfhs_cols:
            row[col] = float(nf_tbl.loc[st, col]) if col in nf_tbl.columns and pd.notna(nf_tbl.loc[st, col]) else np.nan
        return row

    labeled_rows: list[dict] = []
    for yr in range(2018, 2025):
        nf = nf6 if yr >= 2023 else (nf5 if yr >= 2019 else nf4)
        nf_round_tbl = nf
        c_tgt = f"y{yr}"
        for _, r in srs.iterrows():
            st = r["state"]
            if st not in nf_round_tbl.index or pd.isna(r[c_tgt]):
                continue
            hist_yrs = [hy for hy in all_srs_yrs if hy < yr and pd.notna(r[f"y{hy}"])]
            hist_vals = [float(r[f"y{hy}"]) for hy in hist_yrs]
            if len(hist_yrs) < 2 or hist_yrs[-1] < yr - 1:
                continue
            labeled_rows.append(
                _assemble_row(
                    st=st,
                    yr=yr,
                    nf_tbl=nf_round_tbl,
                    hist_yrs=hist_yrs,
                    hist_vals=hist_vals,
                    target_val=float(r[c_tgt]),
                    is_major=bool(pd.notna(r["y2023"])),
                )
            )

    fusion_df = pd.DataFrame(labeled_rows).sort_values(["year", "state"]).reset_index(drop=True)

    # Forward 2025 inference frame using NFHS-6 covariates + strictly <= 2024 SRS history
    f2025_rows: list[dict] = []
    for _, r in srs.iterrows():
        st = r["state"]
        if st not in nf6.index or pd.isna(r["y2024"]):
            continue
        hist_yrs = [hy for hy in all_srs_yrs if pd.notna(r[f"y{hy}"])]
        hist_vals = [float(r[f"y{hy}"]) for hy in hist_yrs]
        f2025_rows.append(
            _assemble_row(
                st=st,
                yr=2025,
                nf_tbl=nf6,
                hist_yrs=hist_yrs,
                hist_vals=hist_vals,
                target_val=float(np.nan),
                is_major=bool(pd.notna(r["y2023"])),
            )
        )

    forecast_2025_df = pd.DataFrame(f2025_rows).sort_values("state").reset_index(drop=True)

    if save_outputs:
        PROCESSED_FUSION_CSV.parent.mkdir(parents=True, exist_ok=True)
        pd.concat([fusion_df, forecast_2025_df], ignore_index=True).to_csv(PROCESSED_FUSION_CSV, index=False)

    return fusion_df, forecast_2025_df


def build_unified_training_panels(
    state_panel_df: pd.DataFrame,
    srs_panel_path: Path = SRS_PANEL_CSV,
    save_outputs: bool = True,
) -> dict[str, pd.DataFrame]:
    """Build all canonical SRS-harmonized training panels (h=0 structural, h=1 dynamic, h=2 dynamic) + 2025/2026 frames.

    Canonical scale rule:
      - Every Total-stratum label is India's official annual RGI SRS IMR (2015-2024).
      - Rural & Urban structural rows scale official annual SRS Total IMR by within-round NFHS-4/5
        area-to-total ratios (clamped to [0.45, 1.75]), eliminating the survey-vs-SRS scale mismatch.
      - Dynamic h=1 rows strictly use pre-target SRS lags (hy <= yr - 1).
      - Dynamic h=2 rows strictly use 2-year-prior SRS lags (hy <= yr - 2), directly validating 2026
        forecasts and covering all 12 smaller states/UTs whose 2023 SRS value is blank.
    """
    srs = pd.read_csv(srs_panel_path)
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

    # 2. Structural canonical panel (2015-2024, Total + Rural + Urban, zero lags)
    struct_rows: list[dict] = []
    for yr in range(2015, 2025):
        rd = "NFHS-6" if yr >= 2023 else ("NFHS-5" if yr >= 2019 else "NFHS-4")
        sub_rd = state_panel_df[(state_panel_df["round"] == rd) & (state_panel_df["state"] != "India")]
        col = f"y{yr}"
        for _, r in srs.iterrows():
            st = str(r["state"])
            if pd.isna(r[col]):
                continue
            base_imr = float(r[col])
            is_major = bool(pd.notna(r["y2023"]))
            pop_m = float(STATE_POP_MILLIONS.get(st, 1.0))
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
                row_dict["is_major_22"] = is_major
                struct_rows.append(row_dict)

    structural_panel_df = (
        pd.DataFrame(struct_rows)
        .sort_values(["year", "state", "area"])
        .reset_index(drop=True)
    )

    # 3. Causal Dynamic h=1 (2018-2024) and h=2 (2019-2024) panels + 2025/2026 forecast frames
    df_tot = state_panel_df[
        (state_panel_df["area"] == "Total") & (state_panel_df["state"] != "India")
    ].copy()
    nf4 = df_tot[df_tot["round"] == "NFHS-4"].set_index("state")
    nf5 = df_tot[df_tot["round"] == "NFHS-5"].set_index("state")
    nf6 = df_tot[df_tot["round"] == "NFHS-6"].set_index("state")

    nfhs_cols = list(dict.fromkeys(FUSION_NFHS_FEATURES))
    all_srs_yrs = list(range(2015, 2025))

    def _make_dyn_row(
        st: str,
        yr: int,
        horizon: int,
        nf_tbl: pd.DataFrame,
        hist_yrs: list[int],
        hist_vals: list[float],
        target_val: float,
        is_major: bool,
    ) -> dict:
        lag_feats = _compute_causal_lag_features(hist_yrs, hist_vals, yr)
        pop_m = float(STATE_POP_MILLIONS.get(st, 1.0))
        tfr_col = "Total fertility rate (children per woman)"
        tfr = float(nf_tbl.loc[st, tfr_col]) if pd.notna(nf_tbl.loc[st, tfr_col]) else 2.0
        row = {
            "state": st,
            "year": int(yr),
            "horizon": int(horizon),
            "nfhs_round": "NFHS-6" if yr >= 2023 else ("NFHS-5" if yr >= 2019 else "NFHS-4"),
            **lag_feats,
            "target_imr": target_val,
            "pop_m": pop_m,
            "births_w": pop_m * max(tfr, 1.0),
            "is_major_22": bool(is_major),
        }
        for col in nfhs_cols:
            row[col] = float(nf_tbl.loc[st, col]) if col in nf_tbl.columns and pd.notna(nf_tbl.loc[st, col]) else np.nan
        return row

    h1_rows: list[dict] = []
    h2_rows: list[dict] = []
    for yr in range(2018, 2025):
        nf_tbl = nf6 if yr >= 2023 else (nf5 if yr >= 2019 else nf4)
        c_tgt = f"y{yr}"
        for _, r in srs.iterrows():
            st = str(r["state"])
            if st not in nf_tbl.index or pd.isna(r[c_tgt]):
                continue
            is_major = bool(pd.notna(r["y2023"]))
            tgt_val = float(r[c_tgt])

            # h=1 strictly pre-target lags (hy <= yr - 1)
            hy1 = [hy for hy in all_srs_yrs if hy <= yr - 1 and pd.notna(r[f"y{hy}"])]
            hv1 = [float(r[f"y{hy}"]) for hy in hy1]
            if len(hy1) >= 2 and hy1[-1] >= yr - 1:
                h1_rows.append(_make_dyn_row(st, yr, 1, nf_tbl, hy1, hv1, tgt_val, is_major))

            # h=2 strictly 2-year-prior lags (hy <= yr - 2, starting from 2019)
            if yr >= 2019:
                hy2 = [hy for hy in all_srs_yrs if hy <= yr - 2 and pd.notna(r[f"y{hy}"])]
                hv2 = [float(r[f"y{hy}"]) for hy in hy2]
                if len(hy2) >= 2 and hy2[-1] >= yr - 2:
                    h2_rows.append(_make_dyn_row(st, yr, 2, nf_tbl, hy2, hv2, tgt_val, is_major))

    h1_panel_df = pd.DataFrame(h1_rows).sort_values(["year", "state"]).reset_index(drop=True)
    h2_panel_df = pd.DataFrame(h2_rows).sort_values(["year", "state"]).reset_index(drop=True)

    # Forward 2025 (h=1) and 2026 (h=2) inference frames using NFHS-6 + strictly <= 2024 SRS history
    f25_rows: list[dict] = []
    f26_rows: list[dict] = []
    for _, r in srs.iterrows():
        st = str(r["state"])
        if st not in nf6.index or pd.isna(r["y2024"]):
            continue
        hy = [y for y in all_srs_yrs if pd.notna(r[f"y{y}"])]
        hv = [float(r[f"y{y}"]) for y in hy]
        is_major = bool(pd.notna(r["y2023"]))
        f25_rows.append(_make_dyn_row(st, 2025, 1, nf6, hy, hv, float(np.nan), is_major))
        f26_rows.append(_make_dyn_row(st, 2026, 2, nf6, hy, hv, float(np.nan), is_major))

    forecast_2025_df = pd.DataFrame(f25_rows).sort_values("state").reset_index(drop=True)
    forecast_2026_df = pd.DataFrame(f26_rows).sort_values("state").reset_index(drop=True)

    if save_outputs:
        PROCESSED_UNIFIED_PANEL_CSV.parent.mkdir(parents=True, exist_ok=True)
        pd.concat([h1_panel_df, forecast_2025_df, forecast_2026_df], ignore_index=True).to_csv(
            PROCESSED_UNIFIED_PANEL_CSV, index=False
        )
        pd.concat([h1_panel_df.drop(columns=["horizon"]), forecast_2025_df.drop(columns=["horizon"])], ignore_index=True).to_csv(
            PROCESSED_FUSION_CSV, index=False
        )

    return {
        "structural_panel_df": structural_panel_df,
        "h1_panel_df": h1_panel_df,
        "h2_panel_df": h2_panel_df,
        "forecast_2025_df": forecast_2025_df,
        "forecast_2026_df": forecast_2026_df,
    }
