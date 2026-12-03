"""Unified Indian Infant Mortality Rate (IMR) Predictor package (1971-2050)."""

from imr_predictor.unified_model import (
    MonotonePolicyEngine,
    UNIGMEDemographicForecaster,
    UnifiedIMRModel,
    load_unified_model,
    train_unified_imr_model,
)

__version__ = "4.0.0"
__all__ = [
    "UnifiedIMRModel",
    "UNIGMEDemographicForecaster",
    "MonotonePolicyEngine",
    "load_unified_model",
    "train_unified_imr_model",
    "__version__",
]
