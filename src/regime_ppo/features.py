"""Asset-level technical features (trend, volatility, drawdown), sampled quarterly."""

from __future__ import annotations

import numpy as np
import pandas as pd

QUARTER = "QE-DEC"
TRADING_DAYS = 252


def daily_features(prices: pd.DataFrame, *, scale_invariant: bool = True) -> pd.DataFrame:
    """Daily feature panel with MultiIndex columns ``(ticker, feature)``.

    Features
    --------
    * Trend: 20/50/200-day moving averages (as ``price / MA - 1`` when scale-invariant).
    * Volatility: 20/50/120-day standard deviation of daily returns (annualised when
      scale-invariant).
    * Drawdown: worst 200-day drawdown from the rolling 200-day high, and the current
      price relative to that high ("recovery").
    """
    prices = prices.sort_index()
    rets = prices.pct_change()

    ma = {w: prices.rolling(w, min_periods=w).mean() for w in (20, 50, 200)}
    vol = {w: rets.rolling(w, min_periods=w).std() for w in (20, 50, 120)}
    roll_max = prices.rolling(200, min_periods=200).max()
    drawdown = prices / roll_max - 1.0

    if scale_invariant:
        trend = {f"PxToMA{w}": prices / m - 1.0 for w, m in ma.items()}
        vols = {f"Vol{w}D": v * np.sqrt(TRADING_DAYS) for w, v in vol.items()}
    else:
        trend = {f"MA{w}": m for w, m in ma.items()}
        vols = {f"Vol{w}D": v for w, v in vol.items()}

    panel = {
        **trend,
        **vols,
        "MaxDD200D": drawdown.rolling(200, min_periods=200).min(),
        "Recovery200D": prices / roll_max,
    }
    return pd.concat(panel, axis=1).swaplevel(axis=1).sort_index(axis=1)


def build_asset_features(prices: pd.DataFrame, *, scale_invariant: bool = True) -> pd.DataFrame:
    """Quarterly asset features, **lagged one quarter** (row ``q`` = info at end of ``q-1``).

    Columns are flattened to ``<TICKER>_<FEATURE>``.
    """
    price_q = prices.resample(QUARTER).last()
    quarterly = {"ReturnQ": price_q.pct_change()}
    if not scale_invariant:
        quarterly["CloseQ"] = price_q
    quarterly_panel = pd.concat(quarterly, axis=1).swaplevel(axis=1)

    feats_q = daily_features(prices, scale_invariant=scale_invariant).resample(QUARTER).last()
    combined = pd.concat([quarterly_panel, feats_q], axis=1).sort_index(axis=1)
    combined.columns = [f"{ticker}_{feat}" for ticker, feat in combined.columns]
    return combined.shift(1)
