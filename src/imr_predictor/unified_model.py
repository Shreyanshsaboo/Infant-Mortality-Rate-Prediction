"""Backward-compatible facade re-exporting modular v7.0 UnifiedIMRModel and training APIs."""

from imr_predictor.modeling import SelectKBestTargetModel
from imr_predictor.modeling import sqrt_conformal_interval as _sqrt_conformal_interval
from imr_predictor.models.demographic import (
    CoherentMortalitySchedule,
    HierarchicalStateSpaceB3,
    UNIGMEDemographicForecaster,
)
from imr_predictor.models.demographic import (
    smooth_anchor_at_t0 as _smooth_anchor_at_t0,
)
from imr_predictor.models.policy import MonotonePolicyEngine
from imr_predictor.models.unified import UnifiedIMRModel, load_unified_model
from imr_predictor.training.trainer import train_unified_imr_model

__all__ = [
    "CoherentMortalitySchedule",
    "HierarchicalStateSpaceB3",
    "UNIGMEDemographicForecaster",
    "MonotonePolicyEngine",
    "SelectKBestTargetModel",
    "UnifiedIMRModel",
    "load_unified_model",
    "train_unified_imr_model",
    "_smooth_anchor_at_t0",
    "_sqrt_conformal_interval",
]
