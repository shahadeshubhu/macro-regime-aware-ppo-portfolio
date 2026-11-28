# Regime-Aware Portfolio Allocation with PPO

A reinforcement-learning agent that allocates a 12-asset portfolio each quarter, conditioned on the
macroeconomic regime, trained with Proximal Policy Optimisation (Stable-Baselines3) in a custom
Gymnasium environment and evaluated **out of sample** against transparent benchmarks.

*MSc Data Science dissertation, University of Nottingham (2025) — Shubhankar Shahade.
Refactored after submission into a tested, configurable Python package.*

---

## Highlights

- **End-to-end research pipeline:** data acquisition (Yahoo Finance, FRED) → regime classification →
  feature engineering → custom RL environment → training → walk-forward backtest → report, all driven
  by a single YAML config.
- **Leakage-safe by construction:** every feature is lagged to information available before the
  quarter traded; a unit test perturbs future prices and asserts that earlier features don't change.
- **Honest evaluation:** expanding-window walk-forward retraining, 5 random seeds (mean ± std),
  20 bp transaction costs on every strategy, and benchmarks that are hard to beat (equal weight,
  inverse volatility, SPY).
- **Engineering:** typed configs, 26 pytest tests, CLI, GitHub Actions CI, reproducible seeds.

## Results

### Walk-forward (out-of-sample)

Agents are retrained at the start of each year on all prior quarters and then trade that year unseen.

<!-- RESULTS:walk_forward:START -->
*Run `make walk-forward` to generate this table and the chart below.*
<!-- RESULTS:walk_forward:END -->

### Original dissertation setup (in-sample, for reference)

<!-- RESULTS:dissertation_in_sample:START -->
*Run `make dissertation` to regenerate with seeds.*
<!-- RESULTS:dissertation_in_sample:END -->

Figures from the original dissertation notebook (single unseeded run, trained and evaluated on the
same 39 quarters, Q2 2015 – Q4 2024, no transaction costs charged; data in
[`reports/original_dissertation/`](reports/original_dissertation/)):

| Strategy | Total return | CAGR | Volatility | Sharpe | Max drawdown |
|---|---:|---:|---:|---:|---:|
| PPO agent (in-sample) | 416.3% | 18.3% | 16.5% | 1.13 | -18.5% |
| Equal weight | 369.1% | 17.2% | 15.6% | 1.12 | -16.4% |

The agent's quarterly returns had a **0.99 correlation** with the equal-weight portfolio. That finding
shaped the revisions below: with the original action mapping the policy can only tilt modestly
around equal weight, and an in-sample result cannot separate skill from memorisation of 40
observations.

## Method

### Data
| | |
|---|---|
| Universe | AAPL, AMZN, QQQ, CAT, GS, AXP, GLD, XOM, NEE, JNJ, TGT, LMT |
| Prices | Daily adjusted closes (Yahoo Finance), 2013–2025; quarter-end sampling |
| Macro | Nominal GDP (`GDP`) and Cleveland Fed median CPI inflation (`MEDCPIM158SFRBCLE`) from FRED |
| Sample | 40 quarters traded, Q2 2015 – Q1 2025 |
| Benchmark | SPY (total return) |

### Macro regimes
Each quarter is classified by the sign of nominal GDP growth and of the change in inflation —
**Reflation** (↑↑), **Disinflation** (growth ↑, inflation ↓), **Stagflation** (growth ↓, inflation ↑),
**Deflation** (↓↓) — and assigned an annualised volatility ceiling (22% / 18% / 10% / 12%).
All macro inputs are lagged one quarter.

### Features (per asset, end of previous quarter)
Last-quarter return; price relative to 20/50/200-day moving averages; 20/50/120-day realised
volatility; worst 200-day drawdown; price relative to its 200-day high. Plus macro growth,
inflation change, regime one-hot, regime duration and volatility ceiling.

### Environment
- **Observation:** asset + macro features, current (price-drifted) weights, log NAV growth.
- **Action:** $a \in [-1,1]^{12}$ mapped to long-only weights by a bounded softmax,
  $w_i \propto \exp\big(k\,(a_i+1)/2\big)$. The weight ratio is capped at $e^k$; at $k=1$ each weight
  lies in **[3.2%, 19.8%]**.
- **Reward:** net return minus a volatility penalty,
  $R_t = w_t^\top r_t - c\,\lVert w_t - w_{t^-}\rVert_1 - \lambda\,\max(0, \sigma_t - \bar\sigma_t)/\bar\sigma_t$,
  with $c = 20$ bp, $\lambda = 0.5$ and $\sigma_t$ the annualised 5-quarter realised volatility.

### Evaluation
Expanding-window walk-forward with test years 2021, 2022, 2023 and 2024–Q1 2025 (17 quarters out of
sample). NAV and holdings carry across folds. Five seeds per configuration. PPO hyperparameters:
learning rate 3e-4, γ 0.99, GAE λ 0.95, n_steps 128, batch 64, 10 epochs, clip 0.2, entropy 0.01,
20k timesteps.

## Revisions since submission

A code review of the dissertation notebook led to the following changes. Each one can be switched
back via config, and [`configs/dissertation_in_sample.yaml`](configs/dissertation_in_sample.yaml)
restores the original behaviour.

| Area | Original notebook | Now |
|---|---|---|
| Evaluation | Trained and tested on the same 40 quarters | Walk-forward out-of-sample, 5 seeds |
| Transaction costs | Computed, never deducted | Deducted from NAV and reward (all strategies) |
| Volatility penalty | Quarterly vol vs annual ceilings (bound in 2 of 39 quarters) | Annualised before comparison |
| Inflation signal | `pct_change` of a series that is already a % change | Change in percentage points (same signs, sensible scale) |
| Observation scaling | Raw prices, moving averages and $ NAV (scales up to ~10⁴) | Price/MA ratios, annualised vols, log NAV |
| Episode | Final quarter never traded; first-step covariance was NaN | All quarters traded; vol needs ≥ 2 observations |
| Reproducibility | Unseeded training, stochastic evaluation | Seeded; deterministic evaluation |
| Benchmarking | S&P price index; beta computed on `pct_change` of returns | SPY total return, inverse-vol baseline, correct beta |
| Attribution | Final weight × cumulative return | Σₜ wₜ,ᵢ · rₜ,ᵢ |

## Repository structure

```
├── configs/                     # one YAML file per experiment
│   ├── walk_forward.yaml              main out-of-sample experiment
│   ├── walk_forward_wide_actions.yaml sensitivity: action_scale = 3
│   └── dissertation_in_sample.yaml    original dissertation settings
├── notebooks/
│   └── regime_aware_ppo.ipynb   # narrative walkthrough of method and results
├── src/regime_ppo/
│   ├── config.py                # typed experiment configuration
│   ├── data.py                  # downloads, caching, dataset alignment
│   ├── regimes.py               # macro regime classification
│   ├── features.py              # asset features (lagged)
│   ├── env.py                   # Gymnasium portfolio environment
│   ├── backtest.py              # training, walk-forward, benchmarks
│   ├── metrics.py               # performance and risk metrics
│   ├── plotting.py              # report figures
│   └── cli.py                   # `regime-ppo` command
├── tests/                       # pytest suite (runs offline on synthetic data)
└── reports/                     # generated tables and figures
```

## Quickstart

```bash
git clone https://github.com/shahadeshubhu/macro-regime-aware-ppo-portfolio.git
cd macro-regime-aware-ppo-portfolio
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

make test            # 26 tests, offline
make data            # download and cache prices + macro data
make walk-forward    # train/evaluate (≈ 15 min on a laptop CPU), updates this README
make dissertation    # original in-sample setup for comparison
```

Or use the CLI directly, e.g. a quick single-seed check:

```bash
regime-ppo run --config configs/walk_forward.yaml --seeds 0 --timesteps 5000
```

## Limitations

- **Small sample.** 40 quarterly observations (17 out of sample) is very little data for a neural
  policy or for statistical inference. This is a research experiment, not a trading strategy.
- **Constrained actions.** At `action_scale = 1` the agent stays close to equal weight by design;
  `walk_forward_wide_actions.yaml` tests a wider range.
- **Simple regimes.** Nominal GDP rarely contracts, so nearly all quarters are Reflation or
  Disinflation and the volatility ceiling varies little.
- **Data timing and selection.** A one-quarter lag approximates publication delays (real-time
  ALFRED vintages are not used), and the universe was chosen with hindsight.
- No cash asset, no shorting, feed-forward (non-recurrent) policy.

## Future work

Monthly rebalancing for more training data; probabilistic regimes (hidden Markov models) and richer
macro inputs (yield curve, credit spreads); a recurrent policy and a cash asset; a differential-Sharpe
reward; sensitivity analysis over costs, penalty strength and action range.

## License

MIT
