"""Universal CLI for predicting IMR (and evaluating accuracy) on any NFHS-style or tabular health CSV."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from imr_predictor.config import (  # noqa: E402
    MODELS_DIR,
    ROUND_YEAR_MAP,
    SRS_PANEL_CSV,
    STATE_BASE_FEATURES,
    STATE_POP_MILLIONS,
    TARGET_IMR,
    assign_risk_tier,
    canonicalize_state_name,
)
from imr_predictor.data_pipeline import (  # noqa: E402
    _match_district_indicator,
    add_engineered_features,
    parse_numeric,
)
from imr_predictor.modeling import predict_with_intervals  # noqa: E402


def _reshape_long_to_wide(
    raw: pd.DataFrame,
    round_filter: str | None = None,
    area_filter: str | None = "Total",
) -> pd.DataFrame:
    """Convert a long-format NFHS state/district CSV into a wide feature table."""
    df = raw.copy()
    if "state" in df.columns:
        df["state"] = df["state"].map(canonicalize_state_name)
    if round_filter and "round" in df.columns:
        df = df[df["round"] == round_filter].copy()
    if area_filter and area_filter.lower() != "all" and "area" in df.columns:
        df = df[df["area"] == area_filter].copy()

    # Select indicator column and numeric value column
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

    id_cols = [c for c in ("state", "district", "region", "round", "area") if c in df.columns]
    if not id_cols:
        df["_row_id"] = 0
        id_cols = ["_row_id"]

    wide = df.pivot_table(index=id_cols, columns="_ind", values="_val", aggfunc="mean").reset_index()
    wide.columns.name = None
    return wide


def load_and_prepare_dataset(
    input_path: Path,
    round_filter: str | None = None,
    area_filter: str | None = "Total",
) -> pd.DataFrame:
    """Load either long-format or wide-format CSV into standardized predictor rows."""
    raw = pd.read_csv(input_path, low_memory=False)
    is_long = (
        ("indicator" in raw.columns or "harmonized_indicator" in raw.columns)
        and any(c in raw.columns for c in ("value", "value_raw", "nfhs6_value"))
    )
    if is_long:
        df = _reshape_long_to_wide(raw, round_filter=round_filter, area_filter=area_filter)
    else:
        df = raw.copy()
        if "state" in df.columns:
            df["state"] = df["state"].map(canonicalize_state_name)
        if round_filter and "round" in df.columns:
            df = df[df["round"] == round_filter].copy()
        if area_filter and area_filter.lower() != "all" and "area" in df.columns:
            df = df[df["area"] == area_filter].copy()
        df = df.reset_index(drop=True)

    # Exclude national aggregate rows when predicting state/district panels alongside India
    if "state" in df.columns and (df["state"] != "India").any():
        df = df[df["state"] != "India"].copy().reset_index(drop=True)

    return df


def _choose_bundle(df: pd.DataFrame, model_type: str) -> tuple[dict, str]:
    """Select the appropriate Pure-NFHS bundle without requiring any SRS or lag features."""
    if model_type == "state":
        return joblib.load(MODELS_DIR / "state_imr_model.joblib"), "state"
    if model_type == "district":
        return joblib.load(MODELS_DIR / "district_imr_model.joblib"), "district"
    if model_type == "nfhs4_temporal":
        return joblib.load(MODELS_DIR / "state_imr_nfhs4_temporal_model.joblib"), "nfhs4_temporal"

    # Auto mode: use state bundle if >=60% of STATE_BASE_FEATURES exist; otherwise district bundle
    present_ratio = sum(1 for c in STATE_BASE_FEATURES if c in df.columns) / max(len(STATE_BASE_FEATURES), 1)
    if present_ratio >= 0.60 and ("Total fertility rate (children per woman)" in df.columns or present_ratio >= 0.75):
        return joblib.load(MODELS_DIR / "state_imr_model.joblib"), "state"
    return joblib.load(MODELS_DIR / "district_imr_model.joblib"), "district"


def _compute_metrics_summary(df_eval: pd.DataFrame, target_col: str) -> dict[str, object]:
    """Compute unweighted, Major-22, and population-weighted evaluation metrics when ground truth is present."""
    y_true = df_eval[target_col].to_numpy(dtype=float)
    y_pred = df_eval["pred_imr"].to_numpy(dtype=float)
    err = np.abs(y_true - y_pred)
    rho, _ = spearmanr(y_true, y_pred)

    summary: dict[str, object] = {
        "n_rows": int(len(df_eval)),
        "unwt_wape_acc_pct": round(float((1.0 - np.sum(err) / max(np.sum(y_true), 1e-9)) * 100.0), 2),
        "unwt_r2_pct": round(float(r2_score(y_true, y_pred) * 100.0), 2) if len(y_true) > 1 else None,
        "unwt_mae": round(float(mean_absolute_error(y_true, y_pred)), 3),
        "unwt_rmse": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 3),
        "spearman_rho_pct": round(float(rho) * 100.0, 2) if not np.isnan(rho) else None,
        "within_3_pct": round(float(np.mean(err <= 3.0) * 100.0), 2),
        "within_5_pct": round(float(np.mean(err <= 5.0) * 100.0), 2),
    }

    if "state" in df_eval.columns and df_eval["state"].isin(STATE_POP_MILLIONS).mean() >= 0.5:
        pw = df_eval["state"].map(lambda s: float(STATE_POP_MILLIONS.get(s, 1.0))).to_numpy(dtype=float)
        summary["popwt_wape_acc_pct"] = round(
            float((1.0 - np.average(err, weights=pw) / max(np.average(y_true, weights=pw), 1e-9)) * 100.0),
            2,
        )
        summary["popwt_r2_pct"] = round(float(r2_score(y_true, y_pred, sample_weight=pw) * 100.0), 2)
        if SRS_PANEL_CSV.exists():
            srs = pd.read_csv(SRS_PANEL_CSV)
            srs["state"] = srs["state"].map(canonicalize_state_name)
            major22 = set(srs.loc[srs["y2023"].notna(), "state"])
            m22 = df_eval["state"].isin(major22).to_numpy(dtype=bool)
            if m22.sum() >= 5:
                err22 = err[m22]
                y22 = y_true[m22]
                summary["major22_n"] = int(m22.sum())
                summary["major22_wape_acc_pct"] = round(float((1.0 - np.sum(err22) / np.sum(y22)) * 100.0), 2)
                summary["major22_r2_pct"] = round(float(r2_score(y22, y_pred[m22]) * 100.0), 2)
    return summary


def run_prediction(
    input_path: Path,
    output_path: Path | None = None,
    round_filter: str | None = None,
    area_filter: str | None = "Total",
    target_col: str = TARGET_IMR,
    model_type: str = "auto",
) -> tuple[pd.DataFrame, dict[str, object] | None]:
    """Predict IMR on any dataset CSV cleanly and evaluate if ground truth is available."""
    df = load_and_prepare_dataset(input_path, round_filter=round_filter, area_filter=area_filter)
    bundle, resolved_type = _choose_bundle(df, model_type)

    if "area" not in df.columns:
        df["area"] = area_filter if area_filter and area_filter.lower() != "all" else "Total"
    if "survey_year" not in df.columns:
        if "round" in df.columns:
            df["survey_year"] = df["round"].map(ROUND_YEAR_MAP).fillna(2023.5)
        else:
            df["survey_year"] = 2023.5

    df_feat = add_engineered_features(df, include_tfr=bool(bundle.get("include_tfr", True)))
    for col in bundle["feature_names"]:
        if col not in df_feat.columns:
            df_feat[col] = np.nan

    preds, lower90, upper90 = predict_with_intervals(bundle, df_feat)

    id_cols = [c for c in ("state", "district", "region", "round", "area") if c in df.columns]
    out = df[id_cols].copy()
    if target_col in df.columns:
        out[target_col] = pd.to_numeric(df[target_col], errors="coerce")
    out["pred_imr"] = np.round(preds, 2)
    out["imr_lower90"] = np.round(lower90, 2)
    out["imr_upper90"] = np.round(upper90, 2)
    out["risk_tier"] = [assign_risk_tier(v) for v in preds]
    out["model_bundle"] = f"{resolved_type}:{bundle['model_name']}"

    metrics: dict[str, object] | None = None
    if target_col in out.columns and out[target_col].notna().sum() >= 2:
        eval_df = out[out[target_col].notna()].copy()
        metrics = _compute_metrics_summary(eval_df, target_col)
        metrics["model_bundle"] = f"{resolved_type}:{bundle['model_name']}"

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(output_path, index=False)

    return out, metrics


def main() -> int:
    parser = argparse.ArgumentParser(description="Predict IMR on any NFHS-style dataset CSV (zero SRS lags needed).")
    parser.add_argument("--input", required=True, type=Path, help="Input CSV file (long or wide NFHS-style table)")
    parser.add_argument("--output", required=False, type=Path, default=None, help="Optional output CSV path")
    parser.add_argument("--round", dest="round_filter", default=None, help="Optional round filter (e.g., NFHS-5)")
    parser.add_argument("--area", dest="area_filter", default="Total", help="Area filter: Total, Rural, Urban, or all")
    parser.add_argument("--target-col", default=TARGET_IMR, help="Optional ground-truth IMR column for evaluation")
    parser.add_argument(
        "--model-type",
        choices=["auto", "state", "district", "nfhs4_temporal"],
        default="auto",
        help="Model bundle selector (use 'nfhs4_temporal' for strict out-of-sample testing on NFHS-5)",
    )
    args = parser.parse_args()

    out, metrics = run_prediction(
        input_path=args.input,
        output_path=args.output,
        round_filter=args.round_filter,
        area_filter=args.area_filter,
        target_col=args.target_col,
        model_type=args.model_type,
    )
    print(f"Predicted IMR for {len(out)} rows using {out['model_bundle'].iloc[0]}")
    if metrics is not None:
        print("=== Ground-Truth Evaluation Metrics ===")
        print(json.dumps(metrics, indent=2))
    else:
        print(out.head(10).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
