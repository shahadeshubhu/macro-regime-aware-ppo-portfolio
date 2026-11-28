"""Training, walk-forward evaluation and benchmark strategies."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .config import EnvConfig, ExperimentConfig
from .data import Dataset
from .env import PortfolioEnv
from .metrics import performance_summary

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Benchmarks
# --------------------------------------------------------------------------- #
def rebalanced_strategy(returns: pd.DataFrame, target_weights: pd.DataFrame, cost_bps: float) -> pd.DataFrame:
    """Quarterly-rebalanced strategy with proportional transaction costs.

    Turnover is measured against the holdings *after* last quarter's price drift, the
    same convention used by :class:`~regime_ppo.env.PortfolioEnv`.
    """
    n = returns.shape[1]
    held = np.full(n, 1.0 / n)
    rows = []
    for (date, r), (_, w) in zip(returns.iterrows(), target_weights.iterrows()):
        w, r = w.to_numpy(), r.to_numpy()
        turnover = float(np.abs(w - held).sum())
        gross = float(w @ r)
        net = gross - cost_bps / 1e4 * turnover
        held = w * (1 + r) / (1 + gross)
        rows.append({"date": date, "net_return": net, "turnover": turnover})
    return pd.DataFrame(rows).set_index("date")


def equal_weight(returns: pd.DataFrame, cost_bps: float) -> pd.DataFrame:
    w = pd.DataFrame(1.0 / returns.shape[1], index=returns.index, columns=returns.columns)
    return rebalanced_strategy(returns, w, cost_bps)


def inverse_volatility(returns: pd.DataFrame, asset_features: pd.DataFrame, cost_bps: float) -> pd.DataFrame:
    """Weights proportional to 1 / trailing 120-day volatility (lagged, so no look-ahead)."""
    vol = asset_features[[f"{t}_Vol120D" for t in returns.columns]].to_numpy()
    inv = 1.0 / vol
    w = pd.DataFrame(inv / inv.sum(axis=1, keepdims=True), index=returns.index, columns=returns.columns)
    return rebalanced_strategy(returns, w, cost_bps)


def benchmark_returns(
    data: Dataset, index: pd.Index, cost_bps: float, benchmark_name: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Benchmark net returns and turnover over ``index``."""
    rets = data.returns.loc[index]
    ew = equal_weight(rets, cost_bps)
    iv = inverse_volatility(rets, data.asset_features.loc[index], cost_bps)
    return pd.DataFrame(
        {
            "Equal weight": ew["net_return"],
            "Inverse volatility": iv["net_return"],
            f"{benchmark_name} (buy & hold)": data.benchmark_returns.loc[index],
        }
    ), pd.DataFrame({"Equal weight": ew["turnover"], "Inverse volatility": iv["turnover"]})


# --------------------------------------------------------------------------- #
# Agent
# --------------------------------------------------------------------------- #
def train_agent(data: Dataset, cfg: ExperimentConfig, start: int, end: int, seed: int):
    """Train a PPO agent on quarters ``[start, end)``."""
    from stable_baselines3 import PPO
    from stable_baselines3.common.utils import set_random_seed

    set_random_seed(seed)
    env = PortfolioEnv(data, cfg.env, start=start, end=end)
    p = cfg.ppo
    model = PPO(
        policy=p.policy,
        env=env,
        seed=seed,
        device="cpu",
        verbose=0,
        learning_rate=p.learning_rate,
        n_steps=p.n_steps,
        batch_size=p.batch_size,
        n_epochs=p.n_epochs,
        gamma=p.gamma,
        gae_lambda=p.gae_lambda,
        clip_range=p.clip_range,
        ent_coef=p.ent_coef,
    )
    model.learn(total_timesteps=cfg.training.total_timesteps)
    return model


def rollout(
    model,
    data: Dataset,
    env_cfg: EnvConfig,
    start: int,
    end: int,
    *,
    initial_nav: float | None = None,
    initial_weights: np.ndarray | None = None,
    deterministic: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Run a trained policy over quarters ``[start, end)``.

    Returns the per-quarter log, the target weights chosen each quarter, and the
    drifted holdings at the end (to chain the next walk-forward fold).
    """
    env = PortfolioEnv(data, env_cfg, start=start, end=end)
    obs, _ = env.reset(options={"initial_nav": initial_nav, "initial_weights": initial_weights})
    logs, weights = [], []
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=deterministic)
        obs, _, done, _, info = env.step(action)
        weights.append(info.pop("target_weights"))
        logs.append(info)
    idx = data.index[[row["t"] for row in logs]]
    log = pd.DataFrame(logs, index=idx).drop(columns="t")
    log["regime"] = data.regime.loc[idx]
    return log, pd.DataFrame(weights, index=idx, columns=data.tickers), env.weights.copy()


# --------------------------------------------------------------------------- #
# Experiment
# --------------------------------------------------------------------------- #
@dataclass
class Fold:
    train_start: int
    train_end: int
    test_start: int
    test_end: int


def make_folds(data: Dataset, cfg: ExperimentConfig) -> list[Fold]:
    ev = cfg.evaluation
    n = len(data)
    if ev.scheme == "in_sample":
        return [Fold(0, n, 0, n)]
    if ev.scheme != "walk_forward":
        raise ValueError(f"Unknown evaluation scheme: {ev.scheme!r}")
    starts = [int(data.index.searchsorted(pd.Timestamp(s))) for s in ev.test_starts]
    starts = sorted(s for s in set(starts) if 0 < s < n)
    if not starts:
        raise ValueError("No valid test_starts inside the data range")
    bounds = starts + [n]
    return [Fold(0, s, s, e) for s, e in zip(bounds[:-1], bounds[1:])]


METRIC_ORDER = [
    "Total return",
    "CAGR",
    "Volatility",
    "Sharpe",
    "Sortino",
    "Max drawdown",
    "Calmar",
    "Beta",
    "Correlation",
    "Avg turnover",
]


@dataclass
class ExperimentResult:
    """All outputs of an experiment; serialisable to a directory."""

    config: ExperimentConfig
    agent_logs: dict[int, pd.DataFrame]  # seed -> per-quarter log
    agent_weights: dict[int, pd.DataFrame]  # seed -> target weights
    benchmarks: pd.DataFrame  # benchmark net returns
    benchmark_turnover: pd.DataFrame
    folds: list[Fold] = field(default_factory=list)

    @property
    def agent_returns(self) -> pd.DataFrame:
        return pd.DataFrame({f"seed_{s}": log["net_return"] for s, log in self.agent_logs.items()})

    @property
    def market(self) -> pd.Series:
        return self.benchmarks.iloc[:, -1]

    def per_seed_metrics(self) -> pd.DataFrame:
        rf = self.config.evaluation.risk_free_rate
        rows = {
            f"seed_{s}": performance_summary(log["net_return"], self.market, log["turnover"], rf)
            for s, log in self.agent_logs.items()
        }
        return pd.DataFrame(rows).T[METRIC_ORDER]

    def summary(self) -> pd.DataFrame:
        """Metrics table: PPO (mean and std over seeds) followed by each benchmark."""
        rf = self.config.evaluation.risk_free_rate
        per_seed = self.per_seed_metrics()
        rows = {"PPO agent (mean)": per_seed.mean(), "PPO agent (std)": per_seed.std(ddof=1)}
        for name in self.benchmarks.columns:
            turnover = self.benchmark_turnover[name] if name in self.benchmark_turnover else None
            rows[name] = pd.Series(performance_summary(self.benchmarks[name], self.market, turnover, rf))
        table = pd.DataFrame(rows).T
        return table[[c for c in METRIC_ORDER if c in table.columns]]

    # ------------------------------------------------------------------ #
    def save(self, directory: str | Path) -> Path:
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "config.yaml", "w") as fh:
            yaml.safe_dump(self.config.to_dict(), fh, sort_keys=False)
        for s, log in self.agent_logs.items():
            log.to_csv(out / f"agent_log_seed{s}.csv")
            self.agent_weights[s].to_csv(out / f"agent_weights_seed{s}.csv")
        self.benchmarks.to_csv(out / "benchmark_returns.csv")
        self.benchmark_turnover.to_csv(out / "benchmark_turnover.csv")
        self.summary().to_csv(out / "metrics.csv")
        (out / "folds.json").write_text(json.dumps([f.__dict__ for f in self.folds], indent=2))
        (out / "results.md").write_text(format_summary_markdown(self.summary()))
        return out

    @classmethod
    def load(cls, directory: str | Path) -> ExperimentResult:
        from .config import load_config

        d = Path(directory)
        cfg = load_config(d / "config.yaml")
        seeds = sorted(int(p.stem.removeprefix("agent_log_seed")) for p in d.glob("agent_log_seed*.csv"))
        read = lambda p: pd.read_csv(p, index_col=0, parse_dates=True)  # noqa: E731
        folds = (
            [Fold(**f) for f in json.loads((d / "folds.json").read_text())]
            if (d / "folds.json").exists()
            else []
        )
        return cls(
            config=cfg,
            agent_logs={s: read(d / f"agent_log_seed{s}.csv") for s in seeds},
            agent_weights={s: read(d / f"agent_weights_seed{s}.csv") for s in seeds},
            benchmarks=read(d / "benchmark_returns.csv"),
            benchmark_turnover=read(d / "benchmark_turnover.csv"),
            folds=folds,
        )


def format_summary_markdown(summary: pd.DataFrame) -> str:
    pct = {"Total return", "CAGR", "Volatility", "Max drawdown", "Avg turnover"}
    cols = list(summary.columns)
    lines = ["| Strategy | " + " | ".join(cols) + " |", "|---|" + "---:|" * len(cols)]
    for name, row in summary.iterrows():
        cells = ["" if pd.isna(v) else (f"{v:.1%}" if c in pct else f"{v:.2f}") for c, v in row.items()]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def run_experiment(cfg: ExperimentConfig, data: Dataset | None = None, save: bool = True) -> ExperimentResult:
    """Train and evaluate the agent for every seed and fold, plus benchmarks."""
    from .data import build_dataset

    data = data if data is not None else build_dataset(cfg)
    folds = make_folds(data, cfg)
    logger.info("Evaluation: %s, %d fold(s), seeds=%s", cfg.evaluation.scheme, len(folds), cfg.training.seeds)

    logs: dict[int, pd.DataFrame] = {}
    weights: dict[int, pd.DataFrame] = {}
    model_dir = Path(cfg.model_dir) / cfg.name
    for seed in cfg.training.seeds:
        nav, held = cfg.env.initial_nav, None
        seed_logs, seed_weights = [], []
        for k, fold in enumerate(folds):
            logger.info(
                "seed %d | fold %d: train %s..%s, test %s..%s",
                seed,
                k,
                data.index[fold.train_start].date(),
                data.index[fold.train_end - 1].date(),
                data.index[fold.test_start].date(),
                data.index[fold.test_end - 1].date(),
            )
            model = train_agent(data, cfg, fold.train_start, fold.train_end, seed)
            if save:
                model_dir.mkdir(parents=True, exist_ok=True)
                model.save(model_dir / f"fold{k}_seed{seed}")
            log, w, held = rollout(
                model,
                data,
                cfg.env,
                fold.test_start,
                fold.test_end,
                initial_nav=nav,
                initial_weights=held,
                deterministic=cfg.training.deterministic_eval,
            )
            nav = float(log["nav"].iloc[-1])
            seed_logs.append(log)
            seed_weights.append(w)
        logs[seed] = pd.concat(seed_logs)
        weights[seed] = pd.concat(seed_weights)

    eval_index = next(iter(logs.values())).index
    bench, bench_turnover = benchmark_returns(
        data,
        eval_index,
        cfg.env.transaction_cost_bps if cfg.env.apply_transaction_costs else 0.0,
        cfg.data.benchmark,
    )
    result = ExperimentResult(cfg, logs, weights, bench, bench_turnover, folds)
    if save:
        path = result.save(Path(cfg.output_dir) / cfg.name)
        logger.info("Saved results to %s", path)
    return result
