"""Rule-based macroeconomic regime classification.

Each quarter is assigned to one of four regimes from the *direction* of nominal GDP
growth and of inflation:

=================  ==============  ===================
Regime             GDP growth      Inflation change
=================  ==============  ===================
Reflation          > 0             > 0
Disinflation       > 0             <= 0
Stagflation        <= 0            > 0
Deflation          <= 0            <= 0
=================  ==============  ===================

Each regime carries a volatility ceiling (annualised) that the environment uses to
penalise portfolios that take more risk than the regime allows.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

REGIMES = ["Reflation", "Disinflation", "Stagflation", "Deflation"]
QUARTER = "QE-DEC"


def run_length(labels: pd.Series) -> pd.Series:
    """Number of consecutive periods the current label has persisted (1, 2, 3, ...)."""
    block_id = (labels != labels.shift()).cumsum()
    return labels.groupby(block_id).cumcount().add(1).astype(float)


def classify_regime(gdp_growth: pd.Series, inflation_change: pd.Series) -> pd.Series:
    """Map growth / inflation directions to regime labels."""
    growth_up = gdp_growth > 0
    inflation_up = inflation_change > 0
    labels = np.select(
        [growth_up & inflation_up, growth_up & ~inflation_up, ~growth_up & inflation_up],
        REGIMES[:3],
        default=REGIMES[3],
    )
    return pd.Series(labels, index=gdp_growth.index, name="regime")


def build_macro_regimes(
    gdp: pd.Series,
    cpi: pd.Series,
    *,
    inflation_measure: str = "diff",
    vol_ceilings: dict[str, float],
    lag_quarters: int = 1,
) -> pd.DataFrame:
    """Quarterly macro feature table, lagged so that row ``q`` only uses data up to ``q - lag``.

    Parameters
    ----------
    gdp:
        Nominal GDP level (any frequency; resampled to quarter-end).
    cpi:
        Inflation series. For the default FRED series (Cleveland Fed median CPI) this is
        already a percent change at an annual rate.
    inflation_measure:
        ``"diff"`` (change in the inflation rate, percentage points) or ``"pct_change"``
        (relative change, as in the original dissertation code).
    vol_ceilings:
        Annualised volatility ceiling per regime.
    lag_quarters:
        Publication lag applied to every macro feature.

    Returns
    -------
    DataFrame with ``gdp_growth``, ``inflation_change``, one-hot ``regime_*`` columns,
    ``regime_duration_q``, ``vol_ceiling`` and the (non-numeric) ``regime`` label.
    """
    missing = set(REGIMES) - set(vol_ceilings)
    if missing:
        raise ValueError(f"vol_ceilings is missing regimes: {sorted(missing)}")

    gdp_q = gdp.resample(QUARTER).last()
    cpi_q = cpi.resample(QUARTER).last()

    gdp_growth = gdp_q.pct_change() * 100.0
    if inflation_measure == "diff":
        inflation_change = cpi_q.diff()
    elif inflation_measure == "pct_change":
        inflation_change = cpi_q.pct_change() * 100.0
    else:
        raise ValueError(f"Unknown inflation_measure: {inflation_measure!r}")

    df = pd.concat({"gdp_growth": gdp_growth, "inflation_change": inflation_change}, axis=1).dropna()
    df["regime"] = classify_regime(df["gdp_growth"], df["inflation_change"])
    for name in REGIMES:
        df[f"regime_{name}"] = (df["regime"] == name).astype(float)
    df["regime_duration_q"] = run_length(df["regime"])
    df["vol_ceiling"] = df["regime"].map(vol_ceilings).astype(float)

    return df.shift(lag_quarters).iloc[lag_quarters:]
