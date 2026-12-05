"""Hierarchical State-Space B3 Demographic Forecaster & Coherent NMR/IMR/U5MR Age-Schedule Engine (v7.0)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from imr_predictor.config import (
    NFHS_ROUND_RELEASE_YEAR,
    OWID_IGME_CSV,
    OWID_NMR_CSV,
    OWID_U5MR_CSV,
    TARGET_IMR,
    TARGET_NMR,
    TARGET_U5MR,
    project_state_annual_births_thousands,
)
from imr_predictor.modeling import compute_eval_metrics
from imr_predictor.schemas import validate_coherent_mortality

# Asian & emerging middle-income UN IGME demographic transition peers traversing IMR 100 -> 2
UN_IGME_TRANSITION_PEERS: set[str] = {
    "JPN", "KOR", "SGP", "LKA", "THA", "MYS", "CHN", "VNM", "IDN", "BGD", "NPL", "BTN",
    "CHL", "CRI", "BRA", "MEX", "TUR", "IRN", "EGY", "TUN", "OMN", "SAU", "COL", "PER", "PHL", "IND",
}
SOUTH_SE_ASIA_REGIONAL_PEERS: set[str] = {
    "IND", "BGD", "NPL", "LKA", "BTN", "THA", "IDN", "VNM", "PHL", "MYS",
}

CAUSAL_READINESS_WEIGHTS_POS: list[tuple[str, float]] = [
    ("Women (15-49) with 10+ years schooling (%)", 2.0),
    ("ANC: 4+ visits (%)", 1.5),
    ("Institutional births (%)", 1.3),
    ("ANC visit in first trimester (%)", 1.0),
    ("Child received measles/MCV 1st dose (%)", 1.0),
    ("Child received BCG (%)", 0.8),
    ("Households with electricity (%)", 0.8),
]
CAUSAL_READINESS_WEIGHTS_NEG: list[tuple[str, float]] = [
    ("Children under 5 stunted (%)", 1.5),
    ("Children under 5 underweight (%)", 1.3),
    ("Total fertility rate (children per woman)", 1.3),
    ("Women 20-24 married before age 18 (%)", 1.0),
]


def load_owid_series(path: Path, value_name: str) -> pd.DataFrame:
    """Load an OWID/UN IGME mortality CSV and normalize to deaths per 1,000 live births."""
    raw = pd.read_csv(path)
    cols_lower = {c.lower(): c for c in raw.columns}
    ent_col = cols_lower.get("entity", raw.columns[0])
    code_col = cols_lower.get("code", raw.columns[1])
    yr_col = cols_lower.get("year", raw.columns[2])
    val_col = [c for c in raw.columns if c not in (ent_col, code_col, yr_col)][0]

    df = raw[raw[code_col].notna() & (~raw[code_col].astype(str).str.startswith("OWID_"))].copy()
    df = df.rename(columns={ent_col: "Entity", code_col: "Code", yr_col: "Year", val_col: value_name})
    df[value_name] = pd.to_numeric(df[value_name], errors="coerce")
    df["Year"] = pd.to_numeric(df["Year"], errors="coerce").astype("Int64")
    df = df.dropna(subset=[value_name, "Year"]).copy()
    df["Year"] = df["Year"].astype(int)

    # OWID Grapher exports rates per 100 live births (percentage) in several series -> scale to per 1,000
    ind_2020 = df[(df["Code"] == "IND") & (df["Year"] == 2020)][value_name]
    if not ind_2020.empty and float(ind_2020.iloc[0]) < 10.0:
        df[value_name] = df[value_name] * 10.0
    return df[["Entity", "Code", "Year", value_name]].reset_index(drop=True)


def load_owid_global_peers(path: Path = OWID_IGME_CSV) -> pd.DataFrame:
    """Load official OWID / UN IGME global IMR table scaled to deaths per 1,000 live births."""
    return load_owid_series(path, "imr")


def _srs_obs_log_sigma(state: str, year: int, imr_val: float) -> float:
    """Approximate SRS observation std dev in log-excess space using state annual live births."""
    if state == "India":
        return 0.020
    births_k = max(project_state_annual_births_thousands(state, year), 0.5)
    # SRS samples roughly ~0.55% of India's births per year with cluster design effect ~1.8
    eff_sample_births = max(births_k * 5.5, 45.0)
    y_eff = max(float(imr_val), 3.0)
    # Relative binomial SE = sqrt((1 - p) / (n * p))
    p = min(y_eff / 1000.0, 0.25)
    rel_se = np.sqrt(1.8 * (1.0 - p) / max(eff_sample_births * p, 1.5))
    return float(np.clip(rel_se, 0.032, 0.34))


def smooth_srs_state_space(
    hist_map: dict[int, float],
    state: str,
    max_year: int,
    floor: float = 1.8,
    expected_arr_fn: Any | None = None,
) -> dict[int, float]:
    """Causal Huber-robust birth-weighted state-space filter strictly using observations <= max_year.

    Separates SRS binomial observation jitter (e.g., Kerala 5->8, Mizoram 4->30->12, Manipur 2) from
    true latent log-excess mortality without hardcoding state-specific special cases.
    """
    ys = sorted(y for y in hist_map if y <= max_year and pd.notna(hist_map[y]))
    if not ys:
        return {}

    smoothed: dict[int, float] = {}
    z_est = float(np.log(max(float(hist_map[ys[0]]) - floor, 0.25)))
    p_var = 0.06  # initial latent variance
    q_per_yr = 0.0022  # latent structural process variance per year

    smoothed[ys[0]] = float(floor + np.exp(z_est))
    prev_yr = ys[0]

    for yr in ys[1:]:
        dt = max(yr - prev_yr, 1)
        y_prev = float(floor + np.exp(z_est))
        drift = float(expected_arr_fn(y_prev)) if expected_arr_fn is not None else 0.036
        # Predict step along demographic drift
        z_pred = z_est - drift * dt
        p_pred = p_var + q_per_yr * dt

        y_obs = float(hist_map[yr])
        z_obs = float(np.log(max(y_obs - floor, 0.25)))
        sig_obs = _srs_obs_log_sigma(state, yr, max(y_prev, y_obs))
        r_var = sig_obs * sig_obs

        # Huber outlier inflation for single-year sampling spikes (> 2.2 std dev innovation)
        innov = z_obs - z_pred
        innov_sd = float(np.sqrt(p_pred + r_var))
        std_innov = abs(innov) / max(innov_sd, 1e-6)
        if std_innov > 2.2:
            r_var *= (std_innov / 2.2) ** 2

        k_gain = p_pred / (p_pred + r_var)
        z_est = z_pred + k_gain * innov
        p_var = (1.0 - k_gain) * p_pred
        smoothed[yr] = float(floor + np.exp(z_est))
        prev_yr = yr

    return smoothed


def smooth_anchor_at_t0(
    hist_map: dict[int, float],
    t0: int,
    floor: float = 1.8,
    pop_m: float = 20.0,
    state: str | None = None,
    expected_arr_fn: Any | None = None,
) -> float | None:
    """State-space / spike-immune anchor strictly from observations <= t0."""
    ys = sorted(y for y in hist_map if y <= t0 and pd.notna(hist_map[y]))
    if not ys:
        return None

    # Use birth-weighted state-space filter when state name is available
    if state is not None:
        sm = smooth_srs_state_space(hist_map, state=state, max_year=t0, floor=floor, expected_arr_fn=expected_arr_fn)
        last_yr = ys[-1]
        y_sm = sm[last_yr]
        if last_yr < t0:
            gap = t0 - last_yr
            r_step = float(expected_arr_fn(y_sm)) if expected_arr_fn is not None else 0.036
            y_sm = float(floor + max(y_sm - floor, 0.20) * np.exp(-r_step * gap))
        return float(y_sm)

    # Fallback spike-immune Theil-Sen anchor (used by standalone unit tests without state context)
    win = 3 if float(pop_m) >= 6.0 else 5
    rec_ys = ys[-win:]
    rec_vs = [float(hist_map[y]) for y in rec_ys]
    z_rec = np.log(np.maximum(np.asarray(rec_vs) - floor, 0.35))
    if len(rec_ys) >= 2:
        slopes = [
            (z_rec[j] - z_rec[i]) / (rec_ys[j] - rec_ys[i])
            for i in range(len(rec_ys))
            for j in range(i + 1, len(rec_ys))
            if rec_ys[j] > rec_ys[i]
        ]
        sl = float(np.clip(np.median(slopes), -0.075, 0.015))
        z0 = float(np.median(z_rec)) + sl * (t0 - float(np.median(rec_ys)))
    else:
        z0 = float(z_rec[-1])
    return float(floor + np.exp(z0))


def build_causal_nfhs_readiness_residuals(
    panel_df: pd.DataFrame | None,
    srs_history: dict[str, dict[int, float]],
    max_year: int,
    floor: float = 1.8,
) -> dict[str, float]:
    """Compute strictly pre-cutoff (release_year <= max_year) driver-weighted NFHS readiness residuals."""
    if panel_df is None or panel_df.empty:
        return {}
    avail_rounds = [rd for rd, rel_yr in NFHS_ROUND_RELEASE_YEAR.items() if rel_yr <= max_year]
    if not avail_rounds:
        return {}
    tot = panel_df[
        (panel_df["area"] == "Total")
        & (panel_df["state"] != "India")
        & (panel_df["round"].isin(avail_rounds))
    ].copy()
    if tot.empty:
        return {}
    tot["_ord"] = tot["round"].map({"NFHS-3": 3, "NFHS-4": 4, "NFHS-5": 5, "NFHS-6": 6})
    latest = tot.sort_values("_ord").groupby("state", as_index=False).last()
    num = np.zeros(len(latest), dtype=float)
    den = np.zeros(len(latest), dtype=float)
    for c, wt in CAUSAL_READINESS_WEIGHTS_POS:
        if c in latest.columns and latest[c].notna().sum() >= 15:
            s = latest[c].astype(float)
            z = ((s - float(s.mean())) / max(float(s.std()), 1e-6)).to_numpy(dtype=float)
            ok = ~np.isnan(z)
            num[ok] += float(wt) * z[ok]
            den[ok] += float(wt)
    for c, wt in CAUSAL_READINESS_WEIGHTS_NEG:
        if c in latest.columns and latest[c].notna().sum() >= 15:
            s = latest[c].astype(float)
            z = (-(s - float(s.mean())) / max(float(s.std()), 1e-6)).to_numpy(dtype=float)
            ok = ~np.isnan(z)
            num[ok] += float(wt) * z[ok]
            den[ok] += float(wt)
    if float(np.max(den)) <= 0.0:
        return {}
    raw_z = {
        str(st): (float(num[i] / den[i]) if den[i] > 0 else 0.0)
        for i, st in enumerate(latest["state"].tolist())
    }
    sts, xs, ys = [], [], []
    for st, zv in raw_z.items():
        yc = smooth_anchor_at_t0(srs_history.get(st, {}), max_year, floor=floor, state=st)
        if yc is not None and yc > floor + 0.5:
            sts.append(st)
            xs.append(np.log(yc - floor))
            ys.append(zv)
    if len(sts) < 12:
        return {}
    sl, ic = np.polyfit(np.asarray(xs, dtype=float), np.asarray(ys, dtype=float), 1)
    resid = np.asarray(ys, dtype=float) - (ic + sl * np.asarray(xs, dtype=float))
    sd = max(float(np.std(resid)), 0.35)
    return {st: float(np.clip(r / sd, -2.2, 2.2)) for st, r in zip(sts, resid)}


class CoherentMortalitySchedule:
    """Coherent age-bracket mortality engine guaranteeing 0 < NMR < IMR < U5MR (Workstream 3).

    Learns global+India level-dependent NMR/IMR share and U5MR/IMR multiplier curves from
    UN IGME (1950-2024), combined with Empirical-Bayes shrunk state-specific NFHS-4/5 residuals
    so UN SDG Target 3.2 (NMR <= 12 and U5MR <= 25) is tracked accurately alongside IMR.
    """

    def __init__(
        self,
        log_imr_grid: np.ndarray,
        nmr_share_curve: np.ndarray,
        u5_ratio_curve: np.ndarray,
        state_nmr_logit_delta: dict[str, float] | None = None,
        state_u5_log_delta: dict[str, float] | None = None,
        validation_metrics: dict[str, Any] | None = None,
    ):
        self.log_imr_grid = np.asarray(log_imr_grid, dtype=float)
        self.nmr_share_curve = np.asarray(nmr_share_curve, dtype=float)
        self.u5_ratio_curve = np.asarray(u5_ratio_curve, dtype=float)
        self.state_nmr_logit_delta = state_nmr_logit_delta or {}
        self.state_u5_log_delta = state_u5_log_delta or {}
        self.validation_metrics = validation_metrics or {}

    @classmethod
    def fit_from_sources(
        cls,
        state_panel_df: pd.DataFrame,
        owid_imr_path: Path = OWID_IGME_CSV,
        owid_nmr_path: Path = OWID_NMR_CSV,
        owid_u5mr_path: Path = OWID_U5MR_CSV,
        max_year: int = 2024,
    ) -> "CoherentMortalitySchedule":
        imr_df = load_owid_series(owid_imr_path, "imr")
        nmr_df = load_owid_series(owid_nmr_path, "nmr")
        u5_df = load_owid_series(owid_u5mr_path, "u5mr")

        m = (
            imr_df.merge(nmr_df[["Code", "Year", "nmr"]], on=["Code", "Year"], how="inner")
            .merge(u5_df[["Code", "Year", "u5mr"]], on=["Code", "Year"], how="inner")
        )
        m = m[
            (m["Code"].isin(UN_IGME_TRANSITION_PEERS))
            & (m["Year"] <= max_year)
            & (m["imr"] >= 2.0)
            & (m["nmr"] > 0.5)
            & (m["nmr"] < m["imr"] * 0.96)
            & (m["u5mr"] > m["imr"] * 1.03)
        ].copy()
        m["nmr_share"] = np.clip(m["nmr"] / m["imr"], 0.35, 0.88)
        m["u5_ratio"] = np.clip(m["u5mr"] / m["imr"], 1.05, 1.90)
        # Upweight India (54yr series) and South/SE Asia so India's true NMR/IMR & U5MR/IMR age-schedule dominates
        # for IMR >= 16 while low-IMR global peers smoothly guide the future IMR < 16 frontier.
        m["w"] = np.where(m["Code"] == "IND", 45.0, np.where(m["Code"].isin(SOUTH_SE_ASIA_REGIONAL_PEERS), 4.0, 1.0))

        log_y = np.log(m["imr"].to_numpy(dtype=float))
        w_arr = m["w"].to_numpy(dtype=float)
        nmr_s = m["nmr_share"].to_numpy(dtype=float)
        u5_r = m["u5_ratio"].to_numpy(dtype=float)

        grid = np.linspace(np.log(2.0), np.log(180.0), 80)
        bw = 0.38
        nmr_curve = np.zeros_like(grid)
        u5_curve = np.zeros_like(grid)
        for idx, gx in enumerate(grid):
            kw = w_arr * np.exp(-0.5 * ((log_y - gx) / bw) ** 2)
            kw_s = max(float(np.sum(kw)), 1e-9)
            nmr_curve[idx] = float(np.clip(np.sum(kw * nmr_s) / kw_s, 0.38, 0.86))
            u5_curve[idx] = float(np.clip(np.sum(kw * u5_r) / kw_s, 1.08, 1.85))

        # Fit Empirical-Bayes shrunk state-specific NMR share & U5MR/IMR residuals from NFHS-4/5
        def _logit(p: float) -> float:
            p_c = float(np.clip(p, 0.05, 0.95))
            return float(np.log(p_c / (1.0 - p_c)))

        nmr_deltas: dict[str, float] = {}
        u5_deltas: dict[str, float] = {}

        tot = state_panel_df[(state_panel_df["area"] == "Total") & (state_panel_df["state"] != "India")].copy()
        n5 = tot[tot["round"] == "NFHS-5"]
        for _, r in n5.iterrows():
            st = str(r["state"])
            if pd.notna(r.get(TARGET_NMR)) and pd.notna(r.get(TARGET_IMR)) and float(r[TARGET_IMR]) >= 4.0:
                obs_s = float(np.clip(float(r[TARGET_NMR]) / float(r[TARGET_IMR]), 0.38, 0.88))
                base_s = float(np.interp(np.log(float(r[TARGET_IMR])), grid, nmr_curve))
                # Shrink 45% toward global/India curve to filter survey variance
                nmr_deltas[st] = round(float(np.clip((_logit(obs_s) - _logit(base_s)) * 0.55, -0.55, 0.55)), 4)

        n45 = tot[tot["round"].isin(["NFHS-4", "NFHS-5"])]
        for st, grp in n45.groupby("state"):
            diffs = []
            for _, r in grp.iterrows():
                if pd.notna(r.get(TARGET_U5MR)) and pd.notna(r.get(TARGET_IMR)) and float(r[TARGET_IMR]) >= 4.0:
                    obs_r = float(np.clip(float(r[TARGET_U5MR]) / float(r[TARGET_IMR]), 1.06, 1.75))
                    base_r = float(np.interp(np.log(float(r[TARGET_IMR])), grid, u5_curve))
                    diffs.append(np.log(obs_r - 1.0) - np.log(max(base_r - 1.0, 0.04)))
            if diffs:
                u5_deltas[str(st)] = round(float(np.clip(float(np.mean(diffs)) * 0.50, -0.45, 0.45)), 4)

        sched = cls(
            log_imr_grid=grid,
            nmr_share_curve=nmr_curve,
            u5_ratio_curve=u5_curve,
            state_nmr_logit_delta=nmr_deltas,
            state_u5_log_delta=u5_deltas,
        )

        # Validate coherence & accuracy against UN IGME India 1971-2024 historical NMR & U5MR
        ind_m = m[(m["Code"] == "IND") & (m["Year"] >= 1971) & (m["Year"] <= max_year)].sort_values("Year")
        val_info: dict[str, Any] = {}
        if len(ind_m) >= 10:
            p_nmr = [sched.decompose(float(y), state="India", year=int(yr))["pred_nmr"] for y, yr in zip(ind_m["imr"], ind_m["Year"])]
            p_u5 = [sched.decompose(float(y), state="India", year=int(yr))["pred_u5mr"] for y, yr in zip(ind_m["imr"], ind_m["Year"])]
            val_info["india_1971_2024_nmr"] = compute_eval_metrics(ind_m["nmr"].to_numpy(), p_nmr)
            val_info["india_1971_2024_u5mr"] = compute_eval_metrics(ind_m["u5mr"].to_numpy(), p_u5)

        # Validate state-level NFHS-5 NMR & U5MR reconstruction
        n5_valid = n5.dropna(subset=[TARGET_NMR, TARGET_IMR, TARGET_U5MR])
        if len(n5_valid) >= 15:
            p_st_nmr = [sched.decompose(float(r[TARGET_IMR]), state=str(r["state"]), year=2020)["pred_nmr"] for _, r in n5_valid.iterrows()]
            p_st_u5 = [sched.decompose(float(r[TARGET_IMR]), state=str(r["state"]), year=2020)["pred_u5mr"] for _, r in n5_valid.iterrows()]
            val_info["nfhs5_states_nmr"] = compute_eval_metrics(n5_valid[TARGET_NMR].to_numpy(), p_st_nmr)
            val_info["nfhs5_states_u5mr"] = compute_eval_metrics(n5_valid[TARGET_U5MR].to_numpy(), p_st_u5)

        sched.validation_metrics = val_info
        return sched

    def decompose(
        self,
        imr: float,
        state: str = "India",
        year: int = 2024,
        lower_90: float | None = None,
        upper_90: float | None = None,
    ) -> dict[str, float]:
        """Decompose IMR into coherent NMR (0-28d), PNMR (1-11m), and U5MR (0-5y) with 0 < NMR < IMR < U5MR."""
        y = max(float(imr), 0.5)
        ly = float(np.log(max(y, 2.0)))
        base_s = float(np.interp(ly, self.log_imr_grid, self.nmr_share_curve))
        base_r = float(np.interp(ly, self.log_imr_grid, self.u5_ratio_curve))

        # State-specific age-schedule deviation decays gently over multi-decade convergence
        decay = float(np.exp(-0.02 * max(int(year) - 2024, 0)))
        d_nmr = float(self.state_nmr_logit_delta.get(state, 0.0)) * decay
        d_u5 = float(self.state_u5_log_delta.get(state, 0.0)) * decay

        base_logit = float(np.log(np.clip(base_s, 0.05, 0.95) / (1.0 - np.clip(base_s, 0.05, 0.95))))
        eff_share = float(np.clip(1.0 / (1.0 + np.exp(-(base_logit + d_nmr))), 0.35, 0.89))
        eff_u5_ratio = float(np.clip(1.0 + max(base_r - 1.0, 0.04) * np.exp(d_u5), 1.05, 1.95))

        nmr = max(y * eff_share, 0.25)
        nmr = min(nmr, y * 0.95)
        pnmr = max(y - nmr, 0.05)
        u5mr = max(y * eff_u5_ratio, y + 0.15)
        validate_coherent_mortality(nmr, y, u5mr)

        out: dict[str, float] = {
            "pred_nmr": round(nmr, 2),
            "pred_pnmr": round(pnmr, 2),
            "pred_u5mr": round(u5mr, 2),
            "neonatal_share_pct": round(100.0 * nmr / y, 1),
        }
        if lower_90 is not None and upper_90 is not None:
            lo_y = max(float(lower_90), 0.35)
            hi_y = max(float(upper_90), y)
            out["nmr_lower90"] = round(max(lo_y * eff_share * 0.94, 0.20), 2)
            out["nmr_upper90"] = round(min(hi_y * eff_share * 1.06, hi_y * 0.95), 2)
            out["u5mr_lower90"] = round(max(lo_y * eff_u5_ratio * 0.96, lo_y + 0.10), 2)
            out["u5mr_upper90"] = round(hi_y * eff_u5_ratio * 1.05, 2)
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "log_imr_grid": self.log_imr_grid.tolist(),
            "nmr_share_curve": self.nmr_share_curve.tolist(),
            "u5_ratio_curve": self.u5_ratio_curve.tolist(),
            "state_nmr_logit_delta": self.state_nmr_logit_delta,
            "state_u5_log_delta": self.state_u5_log_delta,
            "validation_metrics": self.validation_metrics,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CoherentMortalitySchedule":
        return cls(
            log_imr_grid=np.asarray(data["log_imr_grid"], dtype=float),
            nmr_share_curve=np.asarray(data["nmr_share_curve"], dtype=float),
            u5_ratio_curve=np.asarray(data["u5_ratio_curve"], dtype=float),
            state_nmr_logit_delta={str(k): float(v) for k, v in data.get("state_nmr_logit_delta", {}).items()},
            state_u5_log_delta={str(k): float(v) for k, v in data.get("state_u5_log_delta", {}).items()},
            validation_metrics=dict(data.get("validation_metrics", {})),
        )


class HierarchicalStateSpaceB3:
    """Bias-Corrected Hierarchical State-Space UN IGME B3 Demographic Forecaster (v7.0).

    Features:
      - Birth-weighted Huber-robust state-space observation smoothing (eliminates small-state SRS spikes).
      - Pre-cutoff CV-selected Indian + South/SE Asian cohort weighting across moderate-to-high IMR
        (eliminates the v6.0 -8.4 high-IMR downward bias).
      - Strictly out-of-sample expanding temporal conformal quantiles for calibrated 90% PIs.
      - Cross-state empirical error correlation for correlated national Monte Carlo intervals.
    """

    def __init__(
        self,
        log_y: np.ndarray,
        obs_r: np.ndarray,
        obs_w: np.ndarray,
        floor: float = 1.8,
        bandwidth: float = 0.45,
        eb_shrink: float = 0.72,
        ar_rho: float = 0.90,
        nfhs_rho: float = 0.95,
        taper_start: float = 11.0,
        taper_min: float = 0.58,
        india_weight: float = 0.35,
        sa_boost: float = 2.0,
        sa_midpoint: float = 42.0,
        sa_scale: float = 12.0,
        nfhs_readiness_coef: float = 0.012,
        state_deltas: dict[str, float] | None = None,
        nfhs_nudges: dict[str, float] | None = None,
        horizon_q90_log_excess: dict[int, float] | None = None,
        cross_state_corr: float = 0.35,
    ):
        self.log_y = np.asarray(log_y, dtype=float)
        self.obs_r = np.asarray(obs_r, dtype=float)
        self.obs_w = np.asarray(obs_w, dtype=float)
        self.floor = float(floor)
        self.bandwidth = float(bandwidth)
        self.eb_shrink = float(eb_shrink)
        self.ar_rho = float(ar_rho)
        self.nfhs_rho = float(nfhs_rho)
        self.taper_start = float(taper_start)
        self.taper_min = float(taper_min)
        self.india_weight = float(india_weight)
        self.sa_boost = float(sa_boost)
        self.sa_midpoint = float(sa_midpoint)
        self.sa_scale = float(sa_scale)
        self.nfhs_readiness_coef = float(nfhs_readiness_coef)
        self.state_deltas = state_deltas or {}
        self.nfhs_nudges = nfhs_nudges or {}
        self.horizon_q90_log_excess = {int(k): float(v) for k, v in (horizon_q90_log_excess or {
            1: 0.14, 2: 0.18, 5: 0.25, 10: 0.34, 15: 0.40, 20: 0.45, 25: 0.50, 26: 0.51
        }).items()}
        self.cross_state_corr = float(np.clip(cross_state_corr, 0.05, 0.85))

    def expected_arr(self, y_val: float) -> float:
        """Evaluate bias-corrected global+India transition ARR at mortality level y_val."""
        ly = np.log(max(float(y_val), 4.5))
        kw = self.obs_w * np.exp(-0.5 * ((self.log_y - ly) / self.bandwidth) ** 2)
        if np.sum(kw) < 1e-9:
            base_r = 0.035
        else:
            base_r = float(np.clip(np.sum(kw * self.obs_r) / np.sum(kw), 0.016, 0.068))
        if y_val < self.taper_start:
            frac = max(float(y_val) - self.floor, 0.0) / max(self.taper_start - self.floor, 1.0)
            taper = self.taper_min + (1.0 - self.taper_min) * frac
            base_r *= taper
        return float(np.clip(base_r, 0.012, 0.068))

    def estimate_state_delta(
        self,
        hist_map: dict[int, float],
        max_year: int,
        pop_m: float,
        state: str | None = None,
    ) -> float:
        """Compute Empirical-Bayes shrunken multi-year Theil-Sen ARR deviation strictly <= max_year."""
        work_map = (
            smooth_srs_state_space(hist_map, state=state, max_year=max_year, floor=self.floor, expected_arr_fn=self.expected_arr)
            if state is not None
            else hist_map
        )
        ys = sorted(y for y in work_map if max_year - 15 <= y <= max_year and pd.notna(work_map[y]))
        if len(ys) < 2:
            ys = sorted(y for y in work_map if y <= max_year and pd.notna(work_map[y]))[-5:]
        if len(ys) < 2:
            return 0.0
        res_deltas = []
        for i in range(len(ys)):
            for j in range(i + 1, len(ys)):
                y1, y2 = ys[i], ys[j]
                if (y2 - y1) < 3 and len(ys) >= 4:
                    continue
                v1, v2 = float(work_map[y1]), float(work_map[y2])
                if v1 > self.floor + 0.8 and v2 > self.floor + 0.8 and y2 > y1:
                    obs_arr = -(np.log(v2 - self.floor) - np.log(v1 - self.floor)) / (y2 - y1)
                    res_deltas.append(obs_arr - self.expected_arr(0.5 * (v1 + v2)))
        raw_delta = float(np.median(res_deltas)) if res_deltas else 0.0
        pop_f = np.log1p(pop_m) / (np.log1p(pop_m) + 2.5)
        span_f = min(ys[-1] - ys[0], 12) / 12.0
        return float(np.clip(raw_delta, -0.022, 0.025)) * (1.0 - self.eb_shrink) * pop_f * span_f

    def project_forward(
        self,
        start_imr: float,
        steps: int,
        delta_0: float = 0.0,
        nfhs_nudge: float = 0.0,
        scenario_arr_shift: float = 0.0,
    ) -> float:
        """Integrate excess-IMR forward by `steps` years along the hierarchical B3 curve."""
        y_curr = max(float(start_imr), self.floor + 0.15)
        d_st = float(np.clip(delta_0, -0.025, 0.028))
        d_nf = float(np.clip(nfhs_nudge, -0.022, 0.022))
        sc_shift = float(scenario_arr_shift)
        for s in range(1, max(int(steps), 0) + 1):
            base_r = self.expected_arr(y_curr) + d_st * (self.ar_rho ** s) + d_nf * (self.nfhs_rho ** s)
            r_t = float(np.clip(base_r + sc_shift, 0.006, 0.088))
            y_curr = self.floor + (y_curr - self.floor) * np.exp(-r_t)
        return float(y_curr)

    def project_backward(self, anchor_imr: float, steps: int) -> float:
        """Integrate excess-IMR backward by `steps` years for pre-reporting historical backcasting."""
        y_curr = max(float(anchor_imr), self.floor + 0.25)
        for _ in range(max(int(steps), 0)):
            r_t = float(np.clip(self.expected_arr(y_curr) * 0.85, 0.015, 0.052))
            y_curr = min(self.floor + (y_curr - self.floor) * np.exp(r_t), 220.0)
        return float(y_curr)

    def log_excess_q90(self, horizon: int) -> float:
        """Interpolate out-of-sample calibrated 90% log-excess half-width for forecast horizon h >= 1."""
        h = max(int(horizon), 1)
        ks = sorted(self.horizon_q90_log_excess.keys())
        vs = [self.horizon_q90_log_excess[k] for k in ks]
        return float(np.interp(h, ks, vs))

    def interval_for(self, pred_imr: float, horizon: int, is_major: bool = True) -> tuple[float, float]:
        """Compute strictly positive asymmetric 90% PI in log-excess space."""
        q_z = self.log_excess_q90(horizon) * (1.0 if is_major else 1.25)
        excess = max(float(pred_imr) - self.floor, 0.25)
        low = max(self.floor + excess * np.exp(-q_z), 0.5)
        high = self.floor + excess * np.exp(q_z)
        return float(low), float(high)

    def correlated_national_interval(
        self,
        state_preds: list[float],
        state_lows: list[float],
        state_highs: list[float],
        weights: np.ndarray,
        n_draws: int = 1500,
        seed: int = 42,
    ) -> tuple[float, float]:
        """Compute All-India 90% PI via equicorrelated Monte Carlo propagation across states (NOT naive bound averaging)."""
        p = np.asarray(state_preds, dtype=float)
        lo = np.asarray(state_lows, dtype=float)
        hi = np.asarray(state_highs, dtype=float)
        w = np.asarray(weights, dtype=float)
        w = w / max(float(np.sum(w)), 1e-9)

        # Approximate per-state log-excess Gaussian sigma from 90% PI half-width (z_0.95 = 1.6449)
        ex_p = np.maximum(p - self.floor, 0.20)
        ex_lo = np.maximum(lo - self.floor, 0.10)
        ex_hi = np.maximum(hi - self.floor, 0.25)
        sig_z = 0.5 * (np.log(ex_hi / ex_p) + np.log(ex_p / ex_lo)) / 1.64485
        sig_z = np.clip(sig_z, 0.01, 0.60)

        rho = float(self.cross_state_corr)
        rng = np.random.default_rng(seed)
        common = rng.standard_normal(size=(n_draws, 1))
        indiv = rng.standard_normal(size=(n_draws, len(p)))
        z_draws = np.sqrt(rho) * common + np.sqrt(max(1.0 - rho, 0.0)) * indiv
        y_draws = self.floor + ex_p[None, :] * np.exp(z_draws * sig_z[None, :])
        nat_draws = y_draws @ w
        p_nat = float(p @ w)
        lo_nat = min(float(np.percentile(nat_draws, 5.0)), p_nat)
        hi_nat = max(float(np.percentile(nat_draws, 95.0)), p_nat)
        return float(max(lo_nat, 0.5)), float(hi_nat)

    def to_dict(self) -> dict[str, Any]:
        return {
            "log_y": self.log_y.tolist(),
            "obs_r": self.obs_r.tolist(),
            "obs_w": self.obs_w.tolist(),
            "floor": self.floor,
            "bandwidth": self.bandwidth,
            "eb_shrink": self.eb_shrink,
            "ar_rho": self.ar_rho,
            "nfhs_rho": self.nfhs_rho,
            "taper_start": self.taper_start,
            "taper_min": self.taper_min,
            "india_weight": self.india_weight,
            "sa_boost": self.sa_boost,
            "sa_midpoint": self.sa_midpoint,
            "sa_scale": self.sa_scale,
            "nfhs_readiness_coef": self.nfhs_readiness_coef,
            "state_deltas": self.state_deltas,
            "nfhs_nudges": self.nfhs_nudges,
            "horizon_q90_log_excess": {str(k): float(v) for k, v in self.horizon_q90_log_excess.items()},
            "cross_state_corr": self.cross_state_corr,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "HierarchicalStateSpaceB3":
        return cls(
            log_y=np.asarray(data["log_y"], dtype=float),
            obs_r=np.asarray(data["obs_r"], dtype=float),
            obs_w=np.asarray(data["obs_w"], dtype=float),
            floor=float(data.get("floor", 1.8)),
            bandwidth=float(data.get("bandwidth", 0.45)),
            eb_shrink=float(data.get("eb_shrink", 0.72)),
            ar_rho=float(data.get("ar_rho", 0.90)),
            nfhs_rho=float(data.get("nfhs_rho", 0.95)),
            taper_start=float(data.get("taper_start", 11.0)),
            taper_min=float(data.get("taper_min", 0.58)),
            india_weight=float(data.get("india_weight", 0.35)),
            sa_boost=float(data.get("sa_boost", 2.0)),
            sa_midpoint=float(data.get("sa_midpoint", 42.0)),
            sa_scale=float(data.get("sa_scale", 12.0)),
            nfhs_readiness_coef=float(data.get("nfhs_readiness_coef", 0.012)),
            state_deltas={str(k): float(v) for k, v in data.get("state_deltas", {}).items()},
            nfhs_nudges={str(k): float(v) for k, v in data.get("nfhs_nudges", {}).items()},
            horizon_q90_log_excess={int(k): float(v) for k, v in data.get("horizon_q90_log_excess", {}).items()},
            cross_state_corr=float(data.get("cross_state_corr", 0.35)),
        )


def fit_igme_forecaster_strict(
    countries_df: pd.DataFrame,
    max_year: int,
    srs_history: dict[str, dict[int, float]] | None = None,
    major_22_states: set[str] | None = None,
    floor: float = 1.8,
    bandwidth: float = 0.45,
    recent_years: int = 35,
    india_weight: float = 0.35,
    eb_shrink: float = 0.72,
    ar_rho: float = 0.90,
    taper_start: float = 11.0,
    taper_min: float = 0.58,
    sa_high_imr_boost: float = 2.0,
    sa_imr_midpoint: float = 42.0,
    sa_imr_scale: float = 12.0,
    nfhs_readiness_coef: float = 0.012,
) -> HierarchicalStateSpaceB3:
    """Fit bias-corrected UN IGME B3 curve strictly on transitions with year <= max_year."""
    sub = countries_df[
        (countries_df["Code"].isin(UN_IGME_TRANSITION_PEERS))
        & (countries_df["Year"] <= max_year)
        & (countries_df["Year"] >= max(1950, max_year - recent_years))
    ].sort_values(["Code", "Year"])

    obs_y, obs_r, obs_w = [], [], []
    for code, grp in sub.groupby("Code"):
        y_map = dict(zip(grp["Year"].to_numpy(), grp["imr"].to_numpy()))
        is_sa = str(code) in SOUTH_SE_ASIA_REGIONAL_PEERS
        for y1 in y_map:
            y2 = y1 + 5
            if y2 in y_map and y2 <= max_year:
                v1, v2 = float(y_map[y1]), float(y_map[y2])
                if v1 > floor + 1.2 and v2 > floor + 0.8:
                    arr = -(np.log(v2 - floor) - np.log(v1 - floor)) / 5.0
                    if -0.01 <= arr <= 0.12:
                        y_mid = 0.5 * (v1 + v2)
                        p_mult = (
                            1.0 + sa_high_imr_boost / (1.0 + float(np.exp(-(y_mid - sa_imr_midpoint) / sa_imr_scale)))
                            if (is_sa and sa_high_imr_boost > 0.0)
                            else 1.0
                        )
                        obs_y.append(y_mid)
                        obs_r.append(arr)
                        obs_w.append(p_mult * np.exp(-0.02 * (max_year - y2)))

    igme_w_sum = max(float(np.sum(obs_w)), 1.0)
    if india_weight > 0.0 and srs_history and major_22_states:
        ind_y, ind_r, ind_w = [], [], []
        for st in sorted(major_22_states):
            hmap = srs_history.get(st, {})
            pop_w = np.log1p(float(project_state_annual_births_thousands(st, max_year)))
            for y1 in sorted(hmap.keys()):
                y2 = y1 + 5
                if y2 <= max_year and y2 in hmap and y1 >= max(1971, max_year - 35):
                    v1, v2 = float(hmap[y1]), float(hmap[y2])
                    if v1 > floor + 1.2 and v2 > floor + 0.8:
                        arr = -(np.log(v2 - floor) - np.log(v1 - floor)) / 5.0
                        if -0.02 <= arr <= 0.12:
                            ind_y.append(0.5 * (v1 + v2))
                            ind_r.append(arr)
                            ind_w.append(pop_w * np.exp(-0.025 * (max_year - y2)))
        if ind_w:
            scale = (india_weight / max(1.0 - india_weight, 1e-6)) * (igme_w_sum / max(float(np.sum(ind_w)), 1e-6))
            obs_y.extend(ind_y)
            obs_r.extend(ind_r)
            obs_w.extend([w * scale for w in ind_w])

    return HierarchicalStateSpaceB3(
        log_y=np.log(np.asarray(obs_y, dtype=float)),
        obs_r=np.asarray(obs_r, dtype=float),
        obs_w=np.asarray(obs_w, dtype=float),
        floor=floor,
        bandwidth=bandwidth,
        eb_shrink=eb_shrink,
        ar_rho=ar_rho,
        taper_start=taper_start,
        taper_min=taper_min,
        india_weight=india_weight,
        sa_boost=sa_high_imr_boost,
        sa_midpoint=sa_imr_midpoint,
        sa_scale=sa_imr_scale,
        nfhs_readiness_coef=nfhs_readiness_coef,
    )


# Backward-compatible class alias
UNIGMEDemographicForecaster = HierarchicalStateSpaceB3
_smooth_anchor_at_t0 = smooth_anchor_at_t0
