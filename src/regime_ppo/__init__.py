"""Regime-aware portfolio allocation with Proximal Policy Optimisation (PPO)."""

from .backtest import ExperimentResult, run_experiment
from .config import ExperimentConfig, load_config
from .data import Dataset, build_dataset
from .env import PortfolioEnv, actions_to_weights, weight_bounds

__all__ = [
    "Dataset",
    "ExperimentConfig",
    "ExperimentResult",
    "PortfolioEnv",
    "actions_to_weights",
    "build_dataset",
    "load_config",
    "run_experiment",
    "weight_bounds",
]

__version__ = "1.0.0"
