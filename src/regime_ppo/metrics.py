"""Performance and risk metrics for quarterly return series."""

from __future__ import annotations

import numpy as np
import pandas as pd

PERIODS_PER_YEAR = 4


def nav_from_returns(returns: pd.Series, initial: float = 1.0) -> pd.Series:
    return initial * (1.0 + returns).cumprod()


def max_drawdown(returns: pd.Series) -> float:
    """Worst peak-to-trough decline, measured from the starting capital."""
    wealth = np.concatenate([[1.0], (1.0 + returns.to_numpy()).cumprod()])
    peaks = np.maximum.accumulate(wealth)
    return float((wealth / peaks - 1.0).min())


def drawdown_series(returns: pd.Series) -> pd.Series:
    wealth = (1.0 + returns).cumprod()
    peaks = np.maximum(wealth.cummax(), 1.0)
    return wealth / peaks - 1.0


def cagr(returns: pd.Series, periods_per_year: int = PERIODS_PER_YEAR) -> float:
    growth = float((1.0 + returns).prod())
    return growth ** (periods_per_year / len(returns)) - 1.0


def annualised_vol(returns: pd.Series, periods_per_year: int = PERIODS_PER_YEAR) -> float:
    return float(returns.std(ddof=1) * np.sqrt(periods_per_year))


def sharpe_ratio(returns: pd.Series, rf: float = 0.0, periods_per_year: int = PERIODS_PER_YEAR) -> float:
    excess = returns - rf / periods_per_year
    sd = excess.std(ddof=1)
    return float(excess.mean() / sd * np.sqrt(periods_per_year)) if sd > 0 else np.nan


def sortino_ratio(returns: pd.Series, rf: float = 0.0, periods_per_year: int = PERIODS_PER_YEAR) -> float:
    excess = returns - rf / periods_per_year
    downside = np.sqrt(np.mean(np.minimum(excess, 0.0) ** 2))
    return float(excess.mean() / downside * np.sqrt(periods_per_year)) if downside > 0 else np.nan


def beta(returns: pd.Series, market: pd.Series) -> float:
    aligned = pd.concat([returns, market], axis=1).dropna()
    cov = np.cov(aligned.iloc[:, 0], aligned.iloc[:, 1], ddof=1)
    return float(cov[0, 1] / cov[1, 1])


def performance_summary(
    returns: pd.Series,
    market: pd.Series | None = None,
    turnover: pd.Series | None = None,
    rf: float = 0.0,
) -> dict[str, float]:
    """Headline statistics for one strategy (annualised where relevant)."""
    mdd = max_drawdown(returns)
    growth = cagr(returns)
    out = {
        "Total return": float((1.0 + returns).prod() - 1.0),
        "CAGR": growth,
        "Volatility": annualised_vol(returns),
        "Sharpe": sharpe_ratio(returns, rf),
        "Sortino": sortino_ratio(returns, rf),
        "Max drawdown": mdd,
        "Calmar": growth / abs(mdd) if mdd < 0 else np.nan,
    }
    if market is not None:
        out["Beta"] = beta(returns, market)
        out["Correlation"] = float(returns.corr(market))
    if turnover is not None:
        out["Avg turnover"] = float(turnover.mean())
    return out


def rolling_sharpe(returns: pd.Series, window: int = 4) -> pd.Series:
    """Rolling annualised Sharpe ratio (rf = 0)."""
    return returns.rolling(window).mean() / returns.rolling(window).std() * np.sqrt(PERIODS_PER_YEAR)


def rolling_beta(returns: pd.Series, market: pd.Series, window: int = 8) -> pd.Series:
    return returns.rolling(window).cov(market) / market.rolling(window).var()
