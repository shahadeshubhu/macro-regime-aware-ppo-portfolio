"""Gymnasium environment for quarterly, regime-aware portfolio allocation.

One episode walks through a contiguous block of quarters ``[start, end)``. At each step
the agent observes lagged asset and macro features plus its current holdings, outputs
target weights, and is rewarded with the quarter's net portfolio return minus a
penalty when realised volatility exceeds the current regime's ceiling.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .config import EnvConfig
from .data import Dataset


def actions_to_weights(action: np.ndarray, scale: float = 1.0) -> np.ndarray:
    """Map an action in ``[-1, 1]^N`` to long-only weights that sum to one.

    The action is rescaled to logits in ``[0, scale]`` and passed through a softmax.
    Because the logits are bounded, so are the weights: the largest possible ratio
    between any two weights is ``exp(scale)`` (see :func:`weight_bounds`). With
    ``scale=1`` (the original design) the policy is a bounded tilt around equal weight.
    """
    logits = scale * (np.clip(action, -1.0, 1.0) + 1.0) / 2.0
    z = np.exp(logits - logits.max())
    return z / z.sum()


def weight_bounds(n_assets: int, scale: float = 1.0) -> tuple[float, float]:
    """Smallest and largest single-asset weight reachable by :func:`actions_to_weights`."""
    e = np.exp(scale)
    return 1.0 / (1.0 + (n_assets - 1) * e), e / (e + n_assets - 1)


class PortfolioEnv(gym.Env):
    """Quarterly portfolio allocation environment.

    Parameters
    ----------
    data:
        The full aligned :class:`~regime_ppo.data.Dataset`.
    cfg:
        Environment settings.
    start, end:
        Integer positions delimiting the quarters traded in an episode. Quarters before
        ``start`` are still used as history for the volatility estimate, which lets a
        test episode start mid-sample without information loss.
    """

    metadata = {"render_modes": []}

    def __init__(self, data: Dataset, cfg: EnvConfig, start: int = 0, end: int | None = None):
        super().__init__()
        self.cfg = cfg
        self.returns = data.returns.to_numpy(dtype=np.float64)
        self.features = np.hstack(
            [data.asset_features.to_numpy(dtype=np.float64), data.macro.to_numpy(dtype=np.float64)]
        )
        self.vol_ceiling = data.macro["vol_ceiling"].to_numpy(dtype=np.float64).copy()
        self.n_assets = self.returns.shape[1]
        self.start = start
        self.end = len(data) if end is None else end
        if not 0 <= self.start < self.end <= len(data):
            raise ValueError(f"Invalid episode window [{start}, {end}) for {len(data)} quarters")
        # The original implementation terminated one step early, never trading the last quarter.
        self.last_step = self.end if cfg.trade_final_quarter else self.end - 1

        obs_dim = self.features.shape[1] + self.n_assets + 1
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(obs_dim,), dtype=np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(self.n_assets,), dtype=np.float32)

        self.t = self.start
        self.nav = cfg.initial_nav
        self.weights = np.full(self.n_assets, 1.0 / self.n_assets)

    # ------------------------------------------------------------------ #
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        options = options or {}
        self.t = self.start
        nav0 = options.get("initial_nav")
        self.nav = self.cfg.initial_nav if nav0 is None else float(nav0)
        w0 = options.get("initial_weights")
        self.weights = np.full(self.n_assets, 1.0 / self.n_assets) if w0 is None else np.asarray(w0, float)
        return self._observation(), {}

    def _observation(self) -> np.ndarray:
        if self.cfg.log_nav_observation:
            nav_obs = np.log(self.nav / self.cfg.initial_nav)
        else:
            nav_obs = self.nav
        row = min(self.t, self.end - 1)
        return np.concatenate([self.features[row], self.weights, [nav_obs]]).astype(np.float32)

    def realised_vol(self, weights: np.ndarray) -> float:
        """Portfolio volatility over the trailing window ending at the current quarter."""
        lo = max(0, self.t - self.cfg.vol_lookback_quarters + 1)
        window = self.returns[lo : self.t + 1]
        if len(window) < 2:
            return 0.0
        vol = float(np.sqrt(weights @ np.cov(window, rowvar=False) @ weights))
        return vol * 2.0 if self.cfg.annualise_vol else vol  # sqrt(4 quarters)

    def step(self, action: np.ndarray):
        target = actions_to_weights(np.asarray(action, dtype=np.float64), self.cfg.action_scale)

        turnover = float(np.abs(target - self.weights).sum())
        cost = self.cfg.transaction_cost_bps / 1e4 * turnover

        r = self.returns[self.t]
        gross = float(target @ r)
        net = gross - cost if self.cfg.apply_transaction_costs else gross

        vol = self.realised_vol(target)
        ceiling = float(self.vol_ceiling[self.t])
        penalty = self.cfg.vol_penalty * max(0.0, vol - ceiling) / ceiling if ceiling > 0 else 0.0

        reward = net - penalty
        self.nav *= 1.0 + net
        # Holdings drift with prices until the next rebalance.
        self.weights = target * (1.0 + r) / (1.0 + gross)

        info = {
            "t": self.t,
            "gross_return": gross,
            "net_return": net,
            "transaction_cost": cost,
            "turnover": turnover,
            "realised_vol": vol,
            "vol_ceiling": ceiling,
            "penalty": penalty,
            "nav": self.nav,
            "target_weights": target,
        }
        self.t += 1
        terminated = self.t >= self.last_step
        obs = np.zeros(self.observation_space.shape, dtype=np.float32) if terminated else self._observation()
        return obs, float(reward), terminated, False, info
