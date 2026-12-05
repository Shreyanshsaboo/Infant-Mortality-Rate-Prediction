"""Production FastAPI REST service for the Unified Indian Child Mortality Platform (v7.0)."""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import PlainTextResponse, Response
from pydantic import BaseModel, Field

from imr_predictor.config import (
    ALL_INDIA_STATES_36,
    MAX_SUPPORTED_YEAR,
    MIN_SUPPORTED_YEAR,
    MODEL_VERSION,
    UNIFIED_BUNDLE_DIR,
)
from imr_predictor.models.unified import UnifiedIMRModel, _json_sanitize, load_unified_model

app = FastAPI(
    title="Unified Indian Child Mortality Platform API",
    description=(
        "Coherent NMR/IMR/U5MR forecasting (1971-2050), UN SDG Target 3.2 countdown, "
        "Fay-Herriot 714-district estimation, bootstrap-CI policy simulation, and NHM budget optimization."
    ),
    version=MODEL_VERSION,
)


@lru_cache(maxsize=1)
def get_model() -> UnifiedIMRModel:
    return load_unified_model(UNIFIED_BUNDLE_DIR)


class PolicySimulateRequest(BaseModel):
    state: str = Field(default="Uttar Pradesh", description="Indian State/UT name or 'India'")
    district: str | None = Field(default=None, description="Optional district name within state")
    year: int = Field(default=2024, ge=MIN_SUPPORTED_YEAR, le=MAX_SUPPORTED_YEAR)
    area: str = Field(default="Total", description="Total, Rural, or Urban")
    preset: str | None = Field(default=None, description="Optional named policy preset")
    overrides: dict[str, float] = Field(default_factory=dict, description="Custom indicator targets")


class BudgetOptimizeRequest(BaseModel):
    state: str = Field(default="Uttar Pradesh", description="Indian State/UT name or 'India'")
    budget_inr_crore: float = Field(default=250.0, gt=0.0, le=500_000.0)
    year: int = Field(default=2024, ge=MIN_SUPPORTED_YEAR, le=MAX_SUPPORTED_YEAR)
    area: str = Field(default="Total")


def _clean_json(obj: Any) -> Any:
    res = _json_sanitize(obj)
    if isinstance(res, float) and (math.isnan(res) or math.isinf(res)):
        return None
    return res


@app.get("/health")
def health() -> dict[str, Any]:
    model = get_model()
    return {
        "status": "ok",
        "model_version": model.version,
        "states_covered": len(ALL_INDIA_STATES_36),
        "districts_covered": int(len(model.district_n6_df)) if model.district_n6_df is not None else 0,
        "supported_years": [MIN_SUPPORTED_YEAR, MAX_SUPPORTED_YEAR],
    }


@app.get("/predict/state")
def predict_state(
    state: str = Query(default="India", description="Indian State/UT name or 'India'"),
    year: int = Query(default=2024, ge=MIN_SUPPORTED_YEAR, le=MAX_SUPPORTED_YEAR),
    area: str = Query(default="Total", description="Total, Rural, or Urban"),
) -> dict[str, Any]:
    model = get_model()
    try:
        res = model.predict_region(state=state, year=year, area=area)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _clean_json(res)


@app.get("/predict/district")
def predict_district(
    state: str = Query(..., description="Parent Indian State/UT name"),
    district: str = Query(..., description="District name"),
    year: int = Query(default=2024, ge=MIN_SUPPORTED_YEAR, le=MAX_SUPPORTED_YEAR),
) -> dict[str, Any]:
    model = get_model()
    try:
        res = model.predict_region(state=state, district=district, year=year)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return _clean_json(res)


@app.get("/scenarios")
def get_scenarios(
    state: str = Query(default="India"),
    start_year: int = Query(default=2024, ge=MIN_SUPPORTED_YEAR, le=MAX_SUPPORTED_YEAR),
    end_year: int = Query(default=2050, ge=MIN_SUPPORTED_YEAR, le=MAX_SUPPORTED_YEAR),
    area: str = Query(default="Total"),
) -> dict[str, Any]:
    if end_year < start_year:
        raise HTTPException(status_code=400, detail="end_year must be >= start_year.")
    model = get_model()
    try:
        st_canon = model._resolve_state(state)
        sc_df = model.predict_scenarios(st_canon, years=range(start_year, end_year + 1), area=area)
        sdg_df = model.compute_sdg_milestones(include_india=(st_canon == "India"))
        sdg_row = sdg_df[sdg_df["state"] == st_canon].iloc[0].to_dict()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _clean_json(
        {
            "state": st_canon,
            "area": area,
            "sdg32_milestones": sdg_row,
            "scenarios": sc_df.to_dict(orient="records"),
        }
    )


@app.post("/policy/simulate")
def simulate_policy(req: PolicySimulateRequest) -> dict[str, Any]:
    model = get_model()
    try:
        overrides = dict(req.overrides)
        if req.preset is not None:
            if req.district is not None:
                preset_ov = model.get_district_policy_preset_overrides(
                    req.state, req.district, req.preset, year=req.year
                )
            else:
                preset_ov = model.get_policy_preset_overrides(
                    req.state, req.preset, year=req.year, area=req.area
                )
            preset_ov.update(overrides)
            overrides = preset_ov

        if req.district is not None:
            res = model.simulate_district_policy(req.state, req.district, overrides, year=req.year)
        else:
            res = model.simulate_policy(
                req.state, overrides, year=req.year, area=req.area, compute_shapley=False
            )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _clean_json(res)


@app.get("/policy/recommend")
def recommend_interventions(
    state: str = Query(default="Uttar Pradesh"),
    district: str | None = Query(default=None),
    year: int = Query(default=2024, ge=MIN_SUPPORTED_YEAR, le=MAX_SUPPORTED_YEAR),
    area: str = Query(default="Total"),
    step_pp: float = Query(default=10.0, gt=0.0, le=50.0),
    top_k: int = Query(default=5, ge=1, le=12),
) -> dict[str, Any]:
    model = get_model()
    try:
        rec_df = model.recommend_top_interventions(
            state=state, district=district, year=year, area=area, step_pp=step_pp, top_k=top_k
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _clean_json({"state": state, "district": district, "recommendations": rec_df.to_dict(orient="records")})


@app.post("/policy/optimize")
def optimize_budget(req: BudgetOptimizeRequest) -> dict[str, Any]:
    model = get_model()
    try:
        plan = model.optimize_budget_allocation(
            state=req.state, budget_inr_crore=req.budget_inr_crore, year=req.year, area=req.area
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _clean_json(plan)


@app.get("/brief/{state}")
def get_policy_brief(
    state: str,
    fmt: str = Query(default="markdown", alias="format", pattern="^(markdown|pdf)$"),
) -> Response:
    model = get_model()
    try:
        st_canon = model._resolve_state(state)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    if fmt == "pdf":
        pdf_bytes = model.generate_state_policy_brief_pdf(st_canon)
        fname = f"policy_brief_{st_canon.lower().replace(' ', '_')}.pdf"
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={"Content-Disposition": f'attachment; filename="{fname}"'},
        )
    md_text = model.generate_state_policy_brief(st_canon)
    return PlainTextResponse(content=md_text, media_type="text/markdown; charset=utf-8")
