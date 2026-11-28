"""Data acquisition and assembly of the quarterly modelling dataset.

Market data comes from Yahoo Finance (split/dividend-adjusted closes) and macro data
from FRED. Downloads are cached as CSV under ``data/raw`` so experiments are
repeatable offline once the cache exists.

Timing convention used throughout the project
---------------------------------------------
Every quarterly table is indexed by calendar quarter-end (e.g. ``2015-06-30``).
For row ``q``:

* ``returns.loc[q]``         realised asset returns *during* quarter ``q``;
* ``asset_features.loc[q]``  features computed from prices up to the end of ``q-1``;
* ``macro.loc[q]``           regime information for quarter ``q - lag_quarters``.

So the agent chooses weights for quarter ``q`` using only information available
before ``q`` starts, and is then rewarded with the returns of ``q``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DataConfig, ExperimentConfig
from .features import build_asset_features
from .regimes import build_macro_regimes

logger = logging.getLogger(__name__)

QUARTER = "QE-DEC"
FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}"


@dataclass
class Dataset:
    """Aligned quarterly inputs for the environment and the evaluation."""

    returns: pd.DataFrame  # (T, N) asset returns per quarter
    asset_features: pd.DataFrame  # (T, N * k) lagged asset features
    macro: pd.DataFrame  # (T, m) lagged macro / regime features
    regime: pd.Series  # (T,) regime label used at each quarter
    benchmark_returns: pd.Series  # (T,) benchmark (e.g. SPY) quarterly return

    @property
    def tickers(self) -> list[str]:
        return list(self.returns.columns)

    @property
    def index(self) -> pd.DatetimeIndex:
        return self.returns.index  # type: ignore[return-value]

    def __len__(self) -> int:
        return len(self.returns)

    def validate(self) -> None:
        frames = {
            "asset_features": self.asset_features,
            "macro": self.macro,
            "regime": self.regime,
            "benchmark_returns": self.benchmark_returns,
        }
        for name, frame in frames.items():
            if not frame.index.equals(self.returns.index):
                raise ValueError(f"{name} index is not aligned with returns")
        for name, frame in {"returns": self.returns, **frames}.items():
            if frame.isna().to_numpy().any():
                raise ValueError(f"{name} contains missing values")


# --------------------------------------------------------------------------- #
# Raw data
# --------------------------------------------------------------------------- #
def download_prices(tickers: list[str], start: str, end: str, cache_dir: str | Path) -> pd.DataFrame:
    """Daily adjusted close prices (columns = tickers), cached to CSV."""
    cache = Path(cache_dir) / f"prices_{start}_{end}.csv"
    if cache.exists():
        prices = pd.read_csv(cache, index_col=0, parse_dates=True)
        if set(tickers).issubset(prices.columns):
            return prices[tickers]

    import yfinance as yf  # imported lazily: only needed when downloading

    logger.info("Downloading daily prices for %d tickers from Yahoo Finance", len(tickers))
    raw = yf.download(
        tickers=tickers,
        start=start,
        end=end,
        interval="1d",
        auto_adjust=True,
        group_by="ticker",
        progress=False,
    )
    prices = pd.DataFrame({t: raw[t]["Close"] for t in tickers}).sort_index()
    prices.index = pd.to_datetime(prices.index).tz_localize(None)
    cache.parent.mkdir(parents=True, exist_ok=True)
    prices.to_csv(cache)
    return prices


def download_fred(series: str, cache_dir: str | Path) -> pd.Series:
    """A FRED series as a date-indexed Series, cached to ``<cache_dir>/<series>.csv``.

    A CSV exported manually from the FRED website (columns ``observation_date`` and
    ``<series>``) can be dropped into the cache directory instead of downloading.
    """
    cache = Path(cache_dir) / f"{series}.csv"
    if not cache.exists():
        logger.info("Downloading %s from FRED", series)
        df = pd.read_csv(FRED_CSV_URL.format(series=series))
        cache.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(cache, index=False)
    df = pd.read_csv(cache)
    date_col = df.columns[0]  # "observation_date" (current FRED) or "DATE" (older exports)
    s = pd.to_numeric(df[series], errors="coerce")
    s.index = pd.to_datetime(df[date_col])
    return s.dropna().rename(series)


def synthetic_inputs(cfg: DataConfig, seed: int = 7) -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """Random-walk prices and macro series with the same shape as the real data.

    Used only by the test-suite / CI so the full pipeline can run without network
    access. Results produced from synthetic data are meaningless.
    """
    rng = np.random.default_rng(seed)
    days = pd.bdate_range(cfg.price_start, cfg.end)
    names = list(cfg.tickers) + [cfg.benchmark]
    mu = rng.uniform(0.02, 0.15, len(names)) / 252
    sigma = rng.uniform(0.15, 0.35, len(names)) / np.sqrt(252)
    log_rets = rng.normal(mu, sigma, size=(len(days), len(names)))
    prices = pd.DataFrame(100 * np.exp(np.cumsum(log_rets, axis=0)), index=days, columns=names)

    quarters = pd.date_range(pd.Timestamp(cfg.price_start) - pd.DateOffset(years=1), cfg.end, freq="QS")
    gdp = pd.Series(18_000 * np.exp(np.cumsum(rng.normal(0.01, 0.01, len(quarters)))), index=quarters)
    months = pd.date_range(quarters[0], cfg.end, freq="MS")
    cpi = pd.Series(np.clip(2.5 + np.cumsum(rng.normal(0, 0.4, len(months))), 0.2, 8), index=months)
    return prices[cfg.tickers], prices[cfg.benchmark], gdp, cpi


# --------------------------------------------------------------------------- #
# Assembly
# --------------------------------------------------------------------------- #
def quarterly_returns(prices: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    """Quarter-on-quarter simple returns from quarter-end prices."""
    return prices.resample(QUARTER).last().pct_change()


def build_dataset(cfg: ExperimentConfig) -> Dataset:
    """Download (or load) all inputs and return an aligned, validated :class:`Dataset`."""
    d = cfg.data
    if d.source == "synthetic":
        prices, bench_prices, gdp, cpi = synthetic_inputs(d)
    elif d.source == "online":
        all_prices = download_prices(d.tickers + [d.benchmark], d.price_start, d.end, d.cache_dir)
        prices, bench_prices = all_prices[d.tickers], all_prices[d.benchmark]
        gdp = download_fred(d.gdp_series, d.cache_dir)
        cpi = download_fred(d.cpi_series, d.cache_dir)
    else:
        raise ValueError(f"Unknown data source: {d.source!r}")

    returns = quarterly_returns(prices)
    bench = quarterly_returns(bench_prices).rename("benchmark")
    features = build_asset_features(prices, scale_invariant=cfg.features.scale_invariant)
    macro_full = build_macro_regimes(
        gdp,
        cpi,
        inflation_measure=cfg.regimes.inflation_measure,
        vol_ceilings=cfg.regimes.vol_ceilings,
        lag_quarters=cfg.regimes.lag_quarters,
    )

    window = slice(pd.Timestamp(d.start), pd.Timestamp(d.end) - pd.Timedelta(days=1))
    returns = returns.loc[window]
    idx = returns.index
    regime = macro_full["regime"].reindex(idx)
    macro = macro_full.drop(columns="regime").reindex(idx)

    ds = Dataset(
        returns=returns,
        asset_features=features.reindex(idx),
        macro=macro,
        regime=regime,
        benchmark_returns=bench.reindex(idx),
    )
    ds.validate()
    logger.info(
        "Dataset: %d quarters (%s to %s), %d assets", len(ds), idx[0].date(), idx[-1].date(), returns.shape[1]
    )
    return ds
