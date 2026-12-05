"""Training, pre-cutoff hyperparameter selection, and leak-free backtesting package (v7.0)."""

from imr_predictor.training.backtest import (
    evaluate_long_horizon_backtests,
    run_uniform_peer_b3_ablation,
    tune_b3_hyperparameters_pre_cutoff,
)
from imr_predictor.training.trainer import train_unified_imr_model

__all__ = [
    "evaluate_long_horizon_backtests",
    "run_uniform_peer_b3_ablation",
    "tune_b3_hyperparameters_pre_cutoff",
    "train_unified_imr_model",
]
