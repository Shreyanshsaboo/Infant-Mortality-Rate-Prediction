"""Fail-fast schema, range, and provenance validators for all ingested mortality and survey tables."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from imr_predictor.config import (
    ALL_INDIA_STATES_36,
    DISTRICT_BASE_FEATURES,
    STATE_BASE_FEATURES,
    TARGET_IMR,
    TARGET_NMR,
    TARGET_U5MR,
)


class SchemaValidationError(ValueError):
    """Raised when an input dataset violates expected columns, types, or epidemiological ranges."""


def compute_sha256(path: Path) -> str:
    """Compute hex SHA-256 checksum for a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_checksums(checksums_path: Path, project_root: Path) -> dict[str, bool]:
    """Verify SHA-256 checksums listed in data/checksums.sha256."""
    if not checksums_path.exists():
        raise FileNotFoundError(f"Checksum manifest missing: {checksums_path}")
    results: dict[str, bool] = {}
    for raw_line in checksums_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            raise SchemaValidationError(f"Malformed checksum line: {line}")
        expected_hex, rel_path = parts[0].strip(), parts[1].strip()
        target = project_root / rel_path
        if not target.exists():
            results[rel_path] = False
        else:
            results[rel_path] = compute_sha256(target) == expected_hex
    return results


def validate_srs_panel(df: pd.DataFrame) -> None:
    """Validate official 2015-2024 SRS panel columns, row count, and IMR bounds."""
    expected_cols = ["state"] + [f"y{yr}" for yr in range(2015, 2025)]
    if list(df.columns) != expected_cols:
        raise SchemaValidationError(
            f"SRS panel column mismatch: expected {expected_cols}, got {list(df.columns)}"
        )
    if len(df) < 30:
        raise SchemaValidationError(f"SRS panel unexpectedly small: {len(df)} rows")
    if df["state"].isna().any() or df["state"].duplicated().any():
        raise SchemaValidationError("SRS panel contains null or duplicate state names")
    for yr in range(2015, 2025):
        col = f"y{yr}"
        vals = pd.to_numeric(df[col], errors="coerce").dropna()
        if vals.empty:
            raise SchemaValidationError(f"SRS panel column {col} has no numeric values")
        if (vals < 0.0).any() or (vals > 150.0).any():
            raise SchemaValidationError(f"SRS panel column {col} has out-of-range IMR values")
    # Ensure 2024 is actually lower on average than 2015 (detects shifted columns!)
    if float(pd.to_numeric(df["y2024"], errors="coerce").mean()) >= float(
        pd.to_numeric(df["y2015"], errors="coerce").mean()
    ):
        raise SchemaValidationError("SRS panel sanity check failed: mean(y2024) >= mean(y2015)")


def validate_srs_historical(df: pd.DataFrame) -> None:
    """Validate 54-year SRS historical panel (1971-2024)."""
    if "state" not in df.columns:
        raise SchemaValidationError("Historical SRS panel missing 'state' column")
    required_yrs = [f"y{yr}" for yr in (1971, 1981, 1991, 2000, 2015, 2024)]
    missing = [c for c in required_yrs if c not in df.columns]
    if missing:
        raise SchemaValidationError(f"Historical SRS panel missing columns: {missing}")
    if "India" not in set(df["state"].astype(str)):
        raise SchemaValidationError("Historical SRS panel missing 'India' national series")
    for col in [c for c in df.columns if c.startswith("y")]:
        vals = pd.to_numeric(df[col], errors="coerce").dropna()
        if not vals.empty and ((vals < 0.0).any() or (vals > 260.0).any()):
            raise SchemaValidationError(f"Historical SRS column {col} contains out-of-range IMR values")


def validate_state_panel(df: pd.DataFrame) -> None:
    """Validate harmonized NFHS-3..6 state panel."""
    required_meta = {"state", "round", "area", "survey_year"}
    if not required_meta.issubset(df.columns):
        raise SchemaValidationError(f"State panel missing metadata columns: {required_meta - set(df.columns)}")
    missing_feats = [f for f in STATE_BASE_FEATURES if f not in df.columns]
    if missing_feats:
        raise SchemaValidationError(f"State panel missing base features: {missing_feats[:5]}")
    for col in STATE_BASE_FEATURES:
        vals = pd.to_numeric(df[col], errors="coerce").dropna()
        if vals.empty:
            continue
        if "fertility" in col.lower():
            if (vals < 0.5).any() or (vals > 8.0).any():
                raise SchemaValidationError(f"TFR out of range in state panel: [{vals.min()}, {vals.max()}]")
        elif "(%)" in col:
            if (vals < -0.5).any() or (vals > 105.0).any():
                raise SchemaValidationError(f"Percentage feature '{col}' out of [0, 100]: [{vals.min()}, {vals.max()}]")
    for mort_col in (TARGET_NMR, TARGET_IMR, TARGET_U5MR):
        if mort_col in df.columns:
            vals = pd.to_numeric(df[mort_col], errors="coerce").dropna()
            if not vals.empty and ((vals < 0.0).any() or (vals > 250.0).any()):
                raise SchemaValidationError(f"Mortality column '{mort_col}' out of range")


def validate_district_dataset(df: pd.DataFrame, round_label: str = "NFHS-6") -> None:
    """Validate wide district feature table across India."""
    required = {"state", "district", "small_sample_flag_ratio", "missing_feature_count"}
    if not required.issubset(df.columns):
        raise SchemaValidationError(f"{round_label} district table missing: {required - set(df.columns)}")
    if len(df) < 650:
        raise SchemaValidationError(f"{round_label} district table too small: {len(df)} rows")
    if df[["state", "district"]].duplicated().any():
        raise SchemaValidationError(f"{round_label} district table has duplicate (state, district) keys")
    missing_feats = [f for f in DISTRICT_BASE_FEATURES if f not in df.columns]
    if missing_feats:
        raise SchemaValidationError(f"{round_label} district table missing features: {missing_feats[:5]}")
    unknown_states = set(df["state"].unique()) - set(ALL_INDIA_STATES_36)
    if unknown_states:
        raise SchemaValidationError(f"{round_label} district table has non-canonical states: {unknown_states}")


def validate_coherent_mortality(nmr: float | np.ndarray, imr: float | np.ndarray, u5mr: float | np.ndarray) -> None:
    """Assert mathematical coherence 0 < NMR <= IMR <= U5MR."""
    nmr_a = np.asarray(nmr, dtype=float)
    imr_a = np.asarray(imr, dtype=float)
    u5_a = np.asarray(u5mr, dtype=float)
    if not (np.all(nmr_a > 0.0) and np.all(nmr_a <= imr_a + 1e-6) and np.all(imr_a <= u5_a + 1e-6)):
        raise SchemaValidationError("Coherent mortality ordering violated (expected 0 < NMR <= IMR <= U5MR)")
