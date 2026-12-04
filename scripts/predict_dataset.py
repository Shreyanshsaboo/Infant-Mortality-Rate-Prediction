"""Universal CLI for the Single Unified Indian IMR Model (any state, district, area, year 1971-2050, or custom CSV)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from imr_predictor.config import (  # noqa: E402
    METRICS_DIR,
    SRS_PANEL_CSV,
    STATE_POP_MILLIONS,
    TARGET_IMR,
    UNIFIED_MODEL_PATH,
    canonicalize_state_name,
)
from imr_predictor.data_pipeline import _match_district_indicator, parse_numeric  # noqa: E402
from imr_predictor.unified_model import load_unified_model  # noqa: E402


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

    if "state" in df.columns and (df["state"] != "India").any():
        df = df[df["state"] != "India"].copy().reset_index(drop=True)
    return df


def _compute_metrics_summary(df_eval: pd.DataFrame, target_col: str) -> dict[str, object]:
    """Compute unweighted, Major-22, and population-weighted evaluation metrics when ground truth exists."""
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
    year: int = 2024,
    use_state_history: bool = False,
    model_path: Path = UNIFIED_MODEL_PATH,
) -> tuple[pd.DataFrame, dict[str, object] | None]:
    """Predict canonical IMR on any dataset CSV through the ONE UnifiedIMRModel."""
    model = load_unified_model(model_path)
    df = load_and_prepare_dataset(input_path, round_filter=round_filter, area_filter=area_filter)
    if "area" not in df.columns:
        df["area"] = area_filter if area_filter and area_filter.lower() != "all" else "Total"

    out = model.predict_dataframe(df, year=year, use_state_history=use_state_history)
    if target_col in df.columns:
        out[target_col] = pd.to_numeric(df[target_col], errors="coerce").to_numpy()

    metrics: dict[str, object] | None = None
    if target_col in out.columns and out[target_col].notna().sum() >= 2:
        eval_df = out[out[target_col].notna()].copy()
        metrics = _compute_metrics_summary(eval_df, target_col)
        metrics["model_artifact"] = str(model_path.name)

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(output_path, index=False)

    return out, metrics


def _parse_years_range(spec: str) -> list[int]:
    if "-" in spec:
        a, b = spec.split("-", 1)
        return list(range(int(a.strip()), int(b.strip()) + 1))
    return [int(x.strip()) for x in spec.split(",") if x.strip()]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Single Unified Indian IMR Predictor CLI: query any state, district, area, year (1971-2050), or custom CSV."
    )
    parser.add_argument("--state", default=None, help="Indian State/UT name or 'India' (direct query mode)")
    parser.add_argument("--district", default=None, help="Indian District name (direct query mode)")
    parser.add_argument("--year", type=int, default=2024, help="Prediction year (1971-2050; 2015 is NFHS-4 start)")
    parser.add_argument("--years", default=None, help="Year range for trajectory query (e.g., 2015-2050 or 1971-2050)")
    parser.add_argument("--area", dest="area_filter", default="Total", help="Area stratum: Total, Rural, Urban, or all (CSV mode)")
    parser.add_argument("--input", type=Path, default=None, help="Optional external CSV file (long or wide health table)")
    parser.add_argument("--output", type=Path, default=None, help="Optional output CSV path")
    parser.add_argument("--round", dest="round_filter", default=None, help="Optional round filter for NFHS CSVs")
    parser.add_argument("--target-col", default=TARGET_IMR, help="Optional ground-truth IMR column in CSV for evaluation")
    parser.add_argument(
        "--scenarios",
        action="store_true",
        help="Output 3-scenario projections (Baseline, Accelerated SDG 3.2, Conservative) for --state",
    )
    parser.add_argument(
        "--sdg-milestones",
        action="store_true",
        help="Output UN SDG 3.2 target-year countdown (IMR <= 20, <= 15, <= 12) across India & 36 States/UTs",
    )
    parser.add_argument(
        "--preset",
        default=None,
        help="Run a curated monotone policy preset simulation (e.g. 'Kerala Convergence Package', 'NHM Maternal Care Boost')",
    )
    parser.add_argument(
        "--equity",
        action="store_true",
        help="Output Rural vs Urban IMR equity disparity table (2015-2050) across India & all 36 States/UTs",
    )
    parser.add_argument(
        "--brief",
        action="store_true",
        help="Generate an Executive Markdown Health Policy Brief for --state (including SDG countdown, equity, top interventions, top districts & lives saved)",
    )
    parser.add_argument(
        "--recommend",
        action="store_true",
        help="Rank top 5 highest-leverage actionable public-health interventions for --state (or --state + --district)",
    )
    parser.add_argument(
        "--research-summary",
        action="store_true",
        help="Print reproducible research paper statistical proofs, ablations, 714-district inequality & Moran's I spatial audit",
    )
    parser.add_argument(
        "--use-history",
        action="store_true",
        help="In CSV mode, fuse known Indian state rows with pre-target SRS history for maximum accuracy",
    )
    args = parser.parse_args()

    if args.input is not None:
        out, metrics = run_prediction(
            input_path=args.input,
            output_path=args.output,
            round_filter=args.round_filter,
            area_filter=args.area_filter,
            target_col=args.target_col,
            year=args.year,
            use_state_history=args.use_history,
        )
        print(f"Predicted canonical IMR for {len(out)} rows via unified_imr_model.joblib ({out['mode_used'].iloc[0]})")
        if metrics is not None:
            print("=== Ground-Truth Evaluation Metrics ===")
            print(json.dumps(metrics, indent=2))
        else:
            print(out.head(15).to_string(index=False))
        return 0

    model = load_unified_model(UNIFIED_MODEL_PATH)
    if args.sdg_milestones:
        sdg_df = model.compute_sdg_milestones(include_india=True)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            sdg_df.to_csv(args.output, index=False)
        print(
            sdg_df[
                [
                    "state",
                    "imr_2024",
                    "imr_2030_baseline",
                    "imr_2050_baseline",
                    "year_le_12_baseline",
                    "year_le_12_accelerated",
                    "years_accelerated_to_sdg12",
                ]
            ].to_string(index=False)
        )
        return 0

    if args.equity:
        eq_df = model.compute_rural_urban_equity(years=(2015, 2024, 2035, 2050), include_india=True)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            eq_df.to_csv(args.output, index=False)
        print(
            eq_df[["state", "rural_2024", "urban_2024", "gap_r_minus_u_2024", "rural_2050", "urban_2050", "gap_r_minus_u_2050"]].to_string(
                index=False
            )
        )
        return 0

    if args.brief:
        brief_md = model.generate_state_policy_brief(args.state or "India")
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(brief_md, encoding="utf-8")
        print(brief_md)
        return 0

    if args.recommend:
        rec_df = model.recommend_top_interventions(
            state=args.state or "India",
            district=args.district,
            year=args.year,
            area=args.area_filter,
            step_pp=10.0,
            top_k=5,
        )
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            rec_df.to_csv(args.output, index=False)
        print(rec_df.to_string(index=False))
        return 0

    if args.research_summary:
        res_path = METRICS_DIR / "research_paper_tables.json"
        if not res_path.exists():
            raise FileNotFoundError(f"Research analytics table not found at {res_path}. Run scripts/run_pipeline.py first.")
        tables = json.loads(res_path.read_text(encoding="utf-8"))
        summary_out = {
            "mechanisms_summary": tables["mechanisms_and_regimes_summary"],
            "spatial_morans_i_audit": tables["spatial_morans_i_audit"],
            "district_inequality_by_year": tables["district_inequality_by_year"],
            "national_counterfactual_packages": tables["national_counterfactual_packages"],
        }
        print(json.dumps(summary_out, indent=2))
        return 0

    if args.state is None and args.district is None:
        parser.error("Provide --state / --district, --sdg-milestones, --equity, --brief, --recommend, --research-summary, OR --input <file.csv>.")

    if args.preset is not None:
        st_q = args.state or "India"
        overrides = model.get_policy_preset_overrides(st_q, args.preset, year=args.year, area=args.area_filter)
        if args.district is not None:
            sim = model.simulate_district_policy(st_q, args.district, overrides, year=args.year)
            sim["preset_name"] = args.preset
            print(json.dumps(sim, indent=2, default=str))
            return 0
        sim = model.simulate_policy(st_q, overrides, year=args.year, area=args.area_filter)
        traj_p = model.project_policy_trajectory(st_q, overrides, start_year=max(args.year, 2024), end_year=2050, area=args.area_filter)
        sim["preset_name"] = args.preset
        sim["cumulative_lives_saved_to_2050"] = int(traj_p["cumulative_lives_saved"].iloc[-1])
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            traj_p.to_csv(args.output, index=False)
        print(json.dumps(sim, indent=2, default=str))
        return 0

    if args.scenarios and args.district is None:
        yr_list = _parse_years_range(args.years) if args.years is not None else list(range(2024, 2051))
        sc_df = model.predict_scenarios(args.state or "India", years=yr_list, area=args.area_filter)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            sc_df.to_csv(args.output, index=False)
        print(sc_df.to_string(index=False))
        return 0

    if args.years is not None and args.district is None:
        yr_list = _parse_years_range(args.years)
        traj = model.predict_state_trajectory(args.state or "India", years=yr_list, area=args.area_filter)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            traj.to_csv(args.output, index=False)
        print(traj[["state", "area", "year", "pred_imr", "lower_90", "upper_90", "official_srs_imr", "risk_tier", "mode_used"]].to_string(index=False))
        return 0

    res = model.predict_region(state=args.state, year=args.year, area=args.area_filter, district=args.district)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([res]).to_csv(args.output, index=False)
    print(json.dumps(res, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
