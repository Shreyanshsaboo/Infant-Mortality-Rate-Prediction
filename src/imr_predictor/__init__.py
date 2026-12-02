"""Unified Indian Infant Mortality Rate (IMR) Predictor package (2015-2026)."""

from imr_predictor.unified_model import UnifiedIMRModel, load_unified_model, train_unified_imr_model

__version__ = "2.0.0"
__all__ = ["UnifiedIMRModel", "load_unified_model", "train_unified_imr_model", "__version__"]
