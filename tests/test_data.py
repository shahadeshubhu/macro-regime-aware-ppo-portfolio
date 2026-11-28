import numpy as np
import pandas as pd

from regime_ppo.config import load_config
from regime_ppo.features import build_asset_features
from regime_ppo.regimes import REGIMES, build_macro_regimes, classify_regime, run_length


def test_dataset_is_aligned_and_complete(dataset):
    dataset.validate()
    assert len(dataset) == 40  # 2015 Q2 .. 2025 Q1
    assert dataset.index[0] == pd.Timestamp("2015-06-30")
    assert dataset.index[-1] == pd.Timestamp("2025-03-31")


def test_classify_regime_quadrants():
    growth = pd.Series([1.0, 1.0, -1.0, -1.0, 0.0])
    inflation = pd.Series([0.5, -0.5, 0.5, -0.5, 0.0])
    assert classify_regime(growth, inflation).tolist() == [
        "Reflation",
        "Disinflation",
        "Stagflation",
        "Deflation",
        "Deflation",
    ]


def test_run_length():
    s = pd.Series(list("aabbba"))
    assert run_length(s).tolist() == [1, 2, 1, 2, 3, 1]


def test_macro_is_lagged():
    q = pd.date_range("2020-03-31", periods=6, freq="QE")
    gdp = pd.Series([100, 101, 100, 102, 103, 102], index=q, dtype=float)
    cpi = pd.Series([2.0, 2.5, 2.4, 2.6, 2.6, 3.0], index=q)
    ceilings = dict(zip(REGIMES, [0.2, 0.18, 0.1, 0.12]))

    lag0 = build_macro_regimes(gdp, cpi, vol_ceilings=ceilings, lag_quarters=0)
    lag1 = build_macro_regimes(gdp, cpi, vol_ceilings=ceilings, lag_quarters=1)

    # The regime used in a quarter is the one observed a quarter earlier.
    pd.testing.assert_series_equal(lag1["regime"], lag0["regime"].shift(1).iloc[1:])
    assert lag0.loc["2020-06-30", "regime"] == "Reflation"  # GDP up, inflation up
    assert lag0.loc["2020-09-30", "regime"] == "Deflation"  # GDP down, inflation down
    assert lag0.loc["2020-06-30", "vol_ceiling"] == 0.2


def test_inflation_measures_differ_only_in_scale_when_rate_positive():
    q = pd.date_range("2020-03-31", periods=8, freq="QE")
    gdp = pd.Series(np.linspace(100, 110, 8), index=q)
    cpi = pd.Series([2.0, 2.4, 2.1, 2.1, 3.0, 2.2, 2.5, 2.4], index=q)
    ceilings = dict(zip(REGIMES, [0.2, 0.18, 0.1, 0.12]))
    a = build_macro_regimes(gdp, cpi, inflation_measure="diff", vol_ceilings=ceilings, lag_quarters=0)
    b = build_macro_regimes(gdp, cpi, inflation_measure="pct_change", vol_ceilings=ceilings, lag_quarters=0)
    assert (a["regime"] == b["regime"]).all()
    assert np.allclose(a["inflation_change"], [0.4, -0.3, 0.0, 0.9, -0.8, 0.3, -0.1])


def test_asset_features_have_no_look_ahead():
    """Changing prices from quarter q onwards must not change features used up to q."""
    days = pd.bdate_range("2012-01-01", "2020-12-31")
    rng = np.random.default_rng(0)
    prices = pd.DataFrame(
        100 * np.exp(np.cumsum(rng.normal(0, 0.01, (len(days), 2)), axis=0)), index=days, columns=["X", "Y"]
    )
    shock_from = pd.Timestamp("2018-04-01")  # start of 2018 Q2
    shocked = prices.copy()
    shocked.loc[shock_from:] *= 3.0

    base = build_asset_features(prices)
    alt = build_asset_features(shocked)
    # Row 2018-06-30 is used to trade Q2 2018 and must only reflect data to 2018-03-31.
    upto = pd.Timestamp("2018-06-30")
    pd.testing.assert_frame_equal(base.loc[:upto], alt.loc[:upto])
    assert not base.loc["2018-09-30"].equals(alt.loc["2018-09-30"])


def test_scale_invariant_features_are_bounded(dataset):
    values = dataset.asset_features.to_numpy()
    assert np.abs(values).max() < 10


def test_config_rejects_unknown_keys():
    import pytest

    with pytest.raises(ValueError, match="Unknown EnvConfig keys"):
        load_config(env={"not_a_setting": 1})
