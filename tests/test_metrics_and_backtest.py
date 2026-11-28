import dataclasses

import numpy as np
import pandas as pd
import pytest

from regime_ppo import metrics
from regime_ppo.backtest import equal_weight, make_folds


def test_cagr_and_drawdown():
    r = pd.Series([0.10, -0.20, 0.25, 0.0])
    assert np.isclose(metrics.cagr(r), (1.1 * 0.8 * 1.25) ** (4 / 4) - 1)
    assert np.isclose(metrics.max_drawdown(r), -0.20)
    # A loss in the very first period counts as drawdown from initial capital.
    assert np.isclose(metrics.max_drawdown(pd.Series([-0.1, 0.05])), -0.1)


def test_sharpe_annualisation():
    r = pd.Series([0.02, 0.04, 0.02, 0.04])
    assert np.isclose(metrics.sharpe_ratio(r), r.mean() / r.std() * 2)


def test_beta_of_scaled_series():
    rng = np.random.default_rng(0)
    m = pd.Series(rng.normal(0.02, 0.08, 200))
    assert np.isclose(metrics.beta(1.5 * m, m), 1.5)


def test_equal_weight_without_costs_is_mean_return(dataset):
    ew = equal_weight(dataset.returns, cost_bps=0)
    pd.testing.assert_series_equal(
        ew["net_return"], dataset.returns.mean(axis=1), check_names=False, check_freq=False
    )


def test_walk_forward_folds_are_out_of_sample(dataset, cfg):
    folds = make_folds(dataset, cfg)
    assert len(folds) == 4
    for f in folds:
        assert f.train_end <= f.test_start  # never train on the test quarters
    assert folds[0].test_start == dataset.index.searchsorted(pd.Timestamp("2021-01-01"))
    assert folds[-1].test_end == len(dataset)
    assert all(a.test_end == b.test_start for a, b in zip(folds, folds[1:]))


@pytest.mark.slow
def test_end_to_end_walk_forward(dataset, cfg, tmp_path):
    pytest.importorskip("stable_baselines3")
    from regime_ppo.backtest import ExperimentResult, run_experiment

    run_cfg = dataclasses.replace(cfg, output_dir=str(tmp_path), model_dir=str(tmp_path / "models"))
    result = run_experiment(run_cfg, data=dataset, save=True)

    returns = result.agent_returns
    assert returns.index[0] == pd.Timestamp("2021-03-31")
    assert returns.index[-1] == dataset.index[-1]
    assert np.allclose(result.agent_weights[0].sum(axis=1), 1.0)
    summary = result.summary()
    assert {"PPO agent (mean)", "Equal weight"}.issubset(summary.index)

    reloaded = ExperimentResult.load(tmp_path / run_cfg.name)
    pd.testing.assert_frame_equal(reloaded.summary(), summary, check_freq=False)


class _RandomPolicy:
    """Stand-in for a trained PPO model (same predict/save interface)."""

    def __init__(self, n_assets, seed):
        self.rng = np.random.default_rng(seed)
        self.n = n_assets

    def predict(self, obs, deterministic=True):
        return self.rng.uniform(-1, 1, self.n), None

    def save(self, path):
        pass


def test_walk_forward_pipeline_with_stub_policy(dataset, cfg, tmp_path, monkeypatch):
    """Exercises fold chaining, benchmarks, saving and figures without training PPO."""
    import regime_ppo.backtest as bt
    from regime_ppo.plotting import save_report_figures

    monkeypatch.setattr(bt, "train_agent", lambda data, c, s, e, seed: _RandomPolicy(len(data.tickers), seed))
    run_cfg = dataclasses.replace(cfg, output_dir=str(tmp_path), model_dir=str(tmp_path / "models"))
    run_cfg.training = dataclasses.replace(cfg.training, seeds=[0, 1])
    result = bt.run_experiment(run_cfg, data=dataset, save=True)

    log = result.agent_logs[0]
    assert len(log) == 17  # 2021 Q1 .. 2025 Q1
    # NAV is continuous across folds: each quarter's NAV follows from the previous one.
    nav = np.concatenate([[run_cfg.env.initial_nav], log["nav"].to_numpy()])
    assert np.allclose(nav[1:] / nav[:-1] - 1, log["net_return"])
    assert result.benchmarks.index.equals(log.index)
    assert result.summary().loc["PPO agent (std)", "CAGR"] > 0

    paths = save_report_figures(result, dataset.returns, tmp_path / "figures")
    assert all(p.stat().st_size > 10_000 for p in paths)


def test_update_readme_replaces_only_marked_block(tmp_path):
    from regime_ppo.cli import update_readme

    readme = tmp_path / "README.md"
    readme.write_text("intro\n<!-- RESULTS:x:START -->\nold\n<!-- RESULTS:x:END -->\noutro\n")
    assert update_readme(readme, "x", "| new |")
    assert readme.read_text() == "intro\n<!-- RESULTS:x:START -->\n| new |\n<!-- RESULTS:x:END -->\noutro\n"
    assert not update_readme(readme, "missing", "z")
