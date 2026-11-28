"""Typed experiment configuration, loaded from YAML.

Every tunable used by the pipeline lives here so that an experiment is fully
described by a single config file (see ``configs/``).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml

DEFAULT_TICKERS = [
    "AAPL",
    "AMZN",
    "QQQ",
    "CAT",
    "GS",
    "AXP",
    "GLD",
    "XOM",
    "NEE",
    "JNJ",
    "TGT",
    "LMT",
]


@dataclass
class DataConfig:
    tickers: list[str] = field(default_factory=lambda: list(DEFAULT_TICKERS))
    benchmark: str = "SPY"
    price_start: str = "2013-03-31"  # warm-up so 200-day features exist at `start`
    start: str = "2015-04-01"  # first quarter traded = quarter ending after this date
    end: str = "2025-04-01"
    gdp_series: str = "GDP"  # FRED: nominal GDP, quarterly, SAAR
    cpi_series: str = "MEDCPIM158SFRBCLE"  # FRED: Cleveland Fed median CPI, % chg (annual rate)
    cache_dir: str = "data/raw"
    source: str = "online"  # "online" (yfinance + FRED, cached) | "synthetic" (tests/CI only)


@dataclass
class RegimeConfig:
    # How quarter-on-quarter inflation direction is measured from the CPI series.
    #   "diff"       -> change in the inflation rate, in percentage points (recommended:
    #                   the FRED series is already a % change, so differencing is the
    #                   natural "is inflation accelerating?" signal)
    #   "pct_change" -> relative change of the series (original dissertation code)
    inflation_measure: str = "diff"
    lag_quarters: int = 1
    vol_ceilings: dict[str, float] = field(
        default_factory=lambda: {
            "Reflation": 0.22,
            "Disinflation": 0.18,
            "Stagflation": 0.10,
            "Deflation": 0.12,
        }
    )


@dataclass
class FeatureConfig:
    # True  -> price levels are expressed as ratios (price / moving average - 1) and
    #          volatilities are annualised, so every input is O(0.01-1).
    # False -> raw price and moving-average levels (original dissertation features).
    scale_invariant: bool = True


@dataclass
class EnvConfig:
    initial_nav: float = 12_000.0
    transaction_cost_bps: float = 20.0
    apply_transaction_costs: bool = True  # original code computed but never charged costs
    vol_penalty: float = 0.5
    vol_lookback_quarters: int = 5
    annualise_vol: bool = True  # compare annualised vol with the (annual) ceilings
    action_scale: float = 1.0  # softmax logit range; 1.0 = dissertation mapping
    log_nav_observation: bool = True  # observe log(NAV / initial NAV) instead of raw $
    trade_final_quarter: bool = True  # original episode stopped one quarter early


@dataclass
class PPOConfig:
    policy: str = "MlpPolicy"
    learning_rate: float = 3e-4
    n_steps: int = 128
    batch_size: int = 64
    n_epochs: int = 10
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.01


@dataclass
class TrainingConfig:
    total_timesteps: int = 20_000
    seeds: list[int] = field(default_factory=lambda: [0, 1, 2, 3, 4])
    deterministic_eval: bool = True


@dataclass
class EvaluationConfig:
    # "walk_forward": expanding-window, out-of-sample. For each test_start the agent is
    #                 trained on all quarters before it and evaluated until the next one.
    # "in_sample":    train and evaluate on the full period (original dissertation setup).
    scheme: str = "walk_forward"
    test_starts: list[str] = field(
        default_factory=lambda: ["2021-01-01", "2022-01-01", "2023-01-01", "2024-01-01"]
    )
    risk_free_rate: float = 0.0  # annual, used in Sharpe/Sortino


@dataclass
class ExperimentConfig:
    name: str = "walk_forward"
    output_dir: str = "reports"
    model_dir: str = "models"
    data: DataConfig = field(default_factory=DataConfig)
    regimes: RegimeConfig = field(default_factory=RegimeConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    env: EnvConfig = field(default_factory=EnvConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _build(cls: type, values: dict[str, Any] | None):
    """Recursively build a dataclass from a (possibly partial) dict."""
    values = values or {}
    known = {f.name: f for f in fields(cls)}
    unknown = set(values) - set(known)
    if unknown:
        raise ValueError(f"Unknown {cls.__name__} keys: {sorted(unknown)}")
    kwargs = {}
    for name, f in known.items():
        if name not in values:
            continue
        default = f.default_factory() if callable(f.default_factory) else f.default  # type: ignore[misc]
        if is_dataclass(default):
            kwargs[name] = _build(type(default), values[name])
        else:
            kwargs[name] = values[name]
    return cls(**kwargs)


def load_config(path: str | Path | None = None, **overrides: Any) -> ExperimentConfig:
    """Load an :class:`ExperimentConfig` from YAML (missing keys fall back to defaults)."""
    raw: dict[str, Any] = {}
    if path is not None:
        with open(path) as fh:
            raw = yaml.safe_load(fh) or {}
    raw.update(overrides)
    return _build(ExperimentConfig, raw)
