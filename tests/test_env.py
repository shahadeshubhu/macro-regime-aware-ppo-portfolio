import dataclasses

import numpy as np
import pytest

from regime_ppo.env import PortfolioEnv, actions_to_weights, weight_bounds


@pytest.mark.parametrize("scale", [1.0, 3.0])
def test_weights_are_long_only_and_bounded(scale):
    rng = np.random.default_rng(1)
    lo, hi = weight_bounds(12, scale)
    for _ in range(200):
        w = actions_to_weights(rng.uniform(-3, 3, 12), scale)
        assert np.isclose(w.sum(), 1.0)
        assert (w >= lo - 1e-12).all() and (w <= hi + 1e-12).all()


def test_dissertation_mapping_is_near_equal_weight():
    lo, hi = weight_bounds(12, 1.0)
    assert 0.03 < lo < 0.035 and 0.19 < hi < 0.20


def test_gymnasium_api(dataset, cfg):
    from gymnasium.utils.env_checker import check_env

    check_env(PortfolioEnv(dataset, cfg.env), skip_render_check=True)


def _run(env, action):
    env.reset()
    infos, done = [], False
    while not done:
        _, _, done, _, info = env.step(action)
        infos.append(info)
    return infos


def test_episode_covers_every_quarter(dataset, cfg):
    env = PortfolioEnv(dataset, cfg.env)
    assert len(_run(env, np.zeros(env.n_assets))) == len(dataset)
    short = PortfolioEnv(dataset, dataclasses.replace(cfg.env, trade_final_quarter=False))
    assert len(_run(short, np.zeros(env.n_assets))) == len(dataset) - 1


def test_transaction_costs_reduce_nav(dataset, cfg):
    rng = np.random.default_rng(0)
    actions = rng.uniform(-1, 1, (len(dataset), len(dataset.tickers)))

    def final_nav(env_cfg):
        env = PortfolioEnv(dataset, env_cfg)
        env.reset()
        for a in actions:
            _, _, done, _, info = env.step(a)
            if done:
                break
        return info["nav"]

    with_costs = final_nav(cfg.env)
    without = final_nav(dataclasses.replace(cfg.env, apply_transaction_costs=False))
    assert with_costs < without


def test_equal_weight_action_matches_manual_nav(dataset, cfg):
    env_cfg = dataclasses.replace(cfg.env, apply_transaction_costs=False)
    infos = _run(PortfolioEnv(dataset, env_cfg), np.zeros(len(dataset.tickers)))
    expected = env_cfg.initial_nav * (1 + dataset.returns.mean(axis=1)).prod()
    assert np.isclose(infos[-1]["nav"], expected)


def test_volatility_penalty(dataset, cfg):
    strict = dataclasses.replace(cfg.env, vol_penalty=1.0)
    env = PortfolioEnv(dataset, strict)
    env.vol_ceiling[:] = 1e-6  # any risk breaches the ceiling
    infos = _run(env, np.zeros(env.n_assets))
    assert all(i["penalty"] > 0 for i in infos[1:])
    env.vol_ceiling[:] = 10.0  # ceiling never binds
    assert all(i["penalty"] == 0 for i in _run(env, np.zeros(env.n_assets)))


def test_test_window_uses_prior_history_for_vol(dataset, cfg):
    env = PortfolioEnv(dataset, cfg.env, start=30, end=40)
    env.reset()
    _, _, _, _, info = env.step(np.zeros(env.n_assets))
    assert info["realised_vol"] > 0  # first test quarter already has a 5-quarter window


def test_reset_options_chain_state(dataset, cfg):
    env = PortfolioEnv(dataset, cfg.env, start=10, end=20)
    w0 = np.array([0.7, 0.1, 0.1, 0.1])
    obs, _ = env.reset(options={"initial_nav": 24_000, "initial_weights": w0})
    assert env.nav == 24_000
    assert np.allclose(obs[-5:-1], w0)
    assert np.isclose(obs[-1], np.log(2.0))
