"""Static figures for the report (matplotlib)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, PercentFormatter

from .backtest import ExperimentResult
from .metrics import drawdown_series, rolling_sharpe
from .regimes import REGIMES

# Fixed categorical order: identity never depends on rank.
STRATEGY_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
REGIME_COLORS = dict(zip(REGIMES, ["#e87ba4", "#008300", "#6250d6", "#e34948"]))
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def set_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 160,
            "savefig.bbox": "tight",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.labelcolor": MUTED,
            "axes.edgecolor": GRID,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "text.color": INK,
            "legend.frameon": False,
            "lines.linewidth": 1.8,
        }
    )


def _dollars(ax) -> None:
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:,.0f}"))


def _with_start(nav: pd.Series | pd.DataFrame, nav0: float):
    """Prepend the initial capital one quarter before the first return."""
    start = nav.index[0] - pd.offsets.QuarterEnd(1)
    if isinstance(nav, pd.Series):
        head = pd.Series([nav0], index=[start])
    else:
        head = pd.DataFrame([[nav0] * nav.shape[1]], index=[start], columns=nav.columns)
    return pd.concat([head, nav])


def _strategies(result: ExperimentResult) -> dict[str, pd.Series]:
    """PPO (seed-mean of returns) followed by benchmarks, in a fixed order."""
    return {"PPO agent (seed mean)": result.agent_returns.mean(axis=1), **dict(result.benchmarks.items())}


def _mark_retraining(result: ExperimentResult, ax) -> None:
    """Dotted vertical line wherever the walk-forward agent was retrained."""
    if len(result.folds) < 2:
        return
    index = result.agent_returns.index
    offset = result.folds[0].test_start
    for fold in result.folds[1:]:
        pos = fold.test_start - offset
        if 0 < pos < len(index):
            x = index[pos] - pd.Timedelta(days=45)
            ax.axvline(x, color=MUTED, linestyle=":", linewidth=1)
    ax.text(
        0.995,
        0.02,
        "dotted lines: agent retrained",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        color=MUTED,
        fontsize=8,
    )


def nav_comparison(result: ExperimentResult, ax=None):
    """Growth of the initial capital: PPO seed range as a band, benchmarks as lines."""
    ax = ax or plt.subplots(figsize=(11, 5))[1]
    nav0 = result.config.env.initial_nav
    seed_navs = _with_start(nav0 * (1 + result.agent_returns).cumprod(), nav0)
    ax.fill_between(
        seed_navs.index,
        seed_navs.min(axis=1),
        seed_navs.max(axis=1),
        color=STRATEGY_COLORS[0],
        alpha=0.15,
        linewidth=0,
        label="PPO seed range",
    )
    for (name, rets), color in zip(_strategies(result).items(), STRATEGY_COLORS):
        nav = _with_start(nav0 * (1 + rets).cumprod(), nav0)
        ax.plot(nav.index, nav, color=color, label=name, linewidth=2.2 if name.startswith("PPO") else 1.6)
    _mark_retraining(result, ax)
    ax.set_title("Portfolio value")
    ax.set_ylabel("Net asset value")
    _dollars(ax)
    ax.legend(loc="upper left")
    return ax


def drawdowns(result: ExperimentResult, ax=None):
    ax = ax or plt.subplots(figsize=(11, 4))[1]
    for (name, rets), color in zip(_strategies(result).items(), STRATEGY_COLORS):
        ax.plot(drawdown_series(rets), color=color, label=name)
    ax.set_title("Drawdown from peak")
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.legend(loc="lower left")
    return ax


def rolling_sharpe_chart(result: ExperimentResult, window: int = 4, ax=None):
    ax = ax or plt.subplots(figsize=(11, 4))[1]
    for (name, rets), color in zip(_strategies(result).items(), STRATEGY_COLORS):
        ax.plot(rolling_sharpe(rets, window), color=color, label=name)
    ax.axhline(0, color=MUTED, linewidth=0.8)
    ax.set_title(f"Rolling {window}-quarter Sharpe ratio (annualised, rf = 0)")
    ax.legend(loc="lower left")
    return ax


def weights_heatmap(weights: pd.DataFrame, ax=None, title: str = "PPO target weights by quarter"):
    ax = ax or plt.subplots(figsize=(11, 4.5))[1]
    data = weights.T.to_numpy()
    im = ax.imshow(data, aspect="auto", cmap="Blues", vmin=0, vmax=max(0.2, float(data.max())))
    ax.set_yticks(range(len(weights.columns)), weights.columns)
    step = max(1, int(np.ceil(len(weights) / 8)))
    ax.set_xticks(range(0, len(weights), step), [f"{d.year} Q{d.quarter}" for d in weights.index[::step]])
    ax.grid(False)
    cbar = plt.colorbar(im, ax=ax, fraction=0.025, pad=0.01, format=PercentFormatter(1.0, decimals=0))
    cbar.outline.set_visible(False)
    ax.set_title(title)
    return ax


def return_attribution(weights: pd.DataFrame, returns: pd.DataFrame, ax=None):
    """Contribution of each asset to the (arithmetic) sum of quarterly returns: sum_t w_it * r_it."""
    ax = ax or plt.subplots(figsize=(8, 4.5))[1]
    contrib = (weights * returns.loc[weights.index, weights.columns]).sum().sort_values()
    ax.barh(contrib.index, contrib.values, color=STRATEGY_COLORS[0], height=0.65)
    ax.axvline(0, color=MUTED, linewidth=0.8)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax.grid(axis="y", visible=False)
    ax.set_title("Return contribution by asset (sum of weight × return)")
    return ax


def regime_timeline(regime: pd.Series, vol_ceiling: pd.Series | None = None, ax=None):
    """Regime in force each quarter (after the publication lag)."""
    ax = ax or plt.subplots(figsize=(11, 1.8))[1]
    width = pd.Timedelta(days=80)
    for name in REGIMES:
        mask = regime == name
        if mask.any():
            ax.bar(
                regime.index[mask],
                np.ones(mask.sum()),
                width=width,
                color=REGIME_COLORS[name],
                label=f"{name} ({mask.sum()})",
            )
    ax.set_yticks([])
    ax.grid(False)
    ax.set_title("Macroeconomic regime by quarter (count in legend)")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.3))
    return ax


def save_report_figures(result: ExperimentResult, returns: pd.DataFrame, out_dir: str | Path) -> list[Path]:
    """Write the standard set of report figures as PNGs."""
    set_style()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    first_seed = next(iter(result.agent_weights))
    figures = {
        "nav_comparison.png": lambda: nav_comparison(result),
        "drawdowns.png": lambda: drawdowns(result),
        "rolling_sharpe.png": lambda: rolling_sharpe_chart(result),
        "weights_heatmap.png": lambda: weights_heatmap(
            result.agent_weights[first_seed], title=f"PPO target weights by quarter (seed {first_seed})"
        ),
        "return_attribution.png": lambda: return_attribution(result.agent_weights[first_seed], returns),
        "regimes.png": lambda: regime_timeline(next(iter(result.agent_logs.values()))["regime"]),
    }
    paths = []
    for name, draw in figures.items():
        ax = draw()
        ax.figure.savefig(out / name)
        plt.close(ax.figure)
        paths.append(out / name)
    return paths


__all__ = [
    "set_style",
    "nav_comparison",
    "drawdowns",
    "rolling_sharpe_chart",
    "weights_heatmap",
    "return_attribution",
    "regime_timeline",
    "save_report_figures",
]
