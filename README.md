# Bayesian Demand Forecasting & Newsvendor Optimization

[![CI](https://github.com/Khanna-Aman/bayesian-demand-forecasting/actions/workflows/ci.yml/badge.svg)](https://github.com/Khanna-Aman/bayesian-demand-forecasting/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-1d4ed8.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-0f766e.svg)](LICENSE)

Non-centered hierarchical Bayesian demand forecasting in PyMC, paired with temporal holdout calibration diagnostics and exact critical-fractile Newsvendor inventory optimization.

![Hierarchical Bayesian 60-day temporal holdout forecasts and Newsvendor stocking schedule](docs/assets/posterior_fan_charts.png)

## Benchmark Scope & Honesty

All experiments run on a **controlled 4-category synthetic daily retail demand benchmark** (`Electronics`, `Clothing`, `Home`, `Sports`; 365 days, known additive trend + weekly/monthly seasonality + category-specific Gaussian noise). Using a known data-generating process isolates three statistical questions cleanly without fabricated enterprise revenue claims:

1. **Temporal calibration:** Do posterior predictive intervals hit nominal 90% and 95% coverage on unseen Days 305 to 364?
2. **Hierarchical partial pooling:** When one category (`Sports`) is truncated to a 21-day cold-start history (Days 284 to 304), does cross-category pooling prevent unpooled trend blow-up?
3. **Asymmetric decision value:** How much realized holdout cost does critical-fractile Newsvendor ordering (`Q*_t = Quantile_{p/(p+h)}`) save relative to point-mean ordering and a Seasonal Naive baseline?

## Verified Out-of-Sample Results

Every figure below is computed by 4-chain NUTS MCMC (`1,000` tune + `1,000` draws per chain = `4,000` draws, `target_accept=0.95`, `max Rhat <= 1.006`, `min ESS >= 1,587`, **`0` divergences** across all 4 Bayesian fits) and recorded in [`data/backtest_metrics.json`](data/backtest_metrics.json).

| Regime (Days 305 to 364 Holdout) | Model | MAE | RMSE | Cov95 | W95 | CRPS | Realized NV Cost (`h=1, p=5`) | Max Rhat / Div |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Full History** (305d train, 4 cats) | **Hierarchical PyMC** | **14.36** | **18.46** | **94.6%** | **71.5** | **10.14** | 26.48 / day | 1.003 / 0 |
| Full History (305d train, 4 cats) | Unpooled PyMC | 14.36 | 18.47 | 95.0% | 71.7 | 10.14 | 26.32 / day | 1.006 / 0 |
| Full History (305d train, 4 cats) | Seasonal Naive | 19.97 | 25.89 | 91.2% | 85.0 | 14.18 | 38.05 / day | n/a |
| **Cold-Start `Sports`** (21d train -> 60d test) | **Hierarchical PyMC** | **10.96** | **14.20** | **100.0%** | **74.7** | **8.15** | 21.60 / day | 1.003 / 0 |
| Cold-Start `Sports` (21d train -> 60d test) | Unpooled PyMC | 12.86 | 16.12 | 100.0% | 98.5 | 9.53 | 20.14 / day | 1.004 / 0 |
| Cold-Start `Sports` (21d train -> 60d test) | Seasonal Naive | 16.54 | 19.46 | 75.0% | 55.8 | 11.52 | 25.62 / day | n/a |

**Key empirical takeaways (including nuanced findings):**
- **Full-history parity (expected Bayesian behavior):** With 305 days per category, likelihood information dominates hyperpriors, so Hierarchical and Unpooled converge to nearly identical accuracy (`MAE 14.36`, `CRPS 10.14`, ~95% coverage) while cutting realized Newsvendor cost by **30.4%** vs Seasonal Naive (`26.48` vs `38.05/day`) and **45.2%** vs point-mean ordering (`48.30/day`).
- **Cold-start shrinkage where pooling matters:** With only 21 training days on `Sports` (shorter than one 30-day cycle), Unpooled PyMC flips the true `+0.120/day` trend negative (`-0.026/day`, SD `0.390`, 90% CI `[-0.672, +0.618]`). Hierarchical pooling shrinks the slope back to `+0.084/day` (SD `0.089`), cutting posterior SD by **77.3%**, holdout `MAE` by **14.8%** (`10.96` vs `12.86`), `CRPS` by **14.5%** (`8.15` vs `9.53`), and 95% interval width by **24.2%** (`74.7` vs `98.5`).
- **Honest cost nuance on single-seed `Sports`:** Although Unpooled has worse point bias (`-8.66` vs `-3.56`) and worse CRPS on cold-start `Sports`, its over-dispersed posterior (`W95 = 98.5`) pushes its 83.3rd quantile `Q*` slightly higher (`137.17` vs `136.09`), yielding a `20.14` vs `21.60/day` realized cost on this single 60-day draw under `5:1` stockout asymmetry.
- **Asymmetric Newsvendor leverage:** On full-history holdout (`h = 1.0`), critical-fractile ordering cuts realized daily cost vs point-mean ordering by **13.8%** (`p = 2`), **45.2%** (`p = 5`), **65.6%** (`p = 10`), and **79.5%** (`p = 20`).

| Partial Pooling & Calibration Diagnostics | Realized Holdout Newsvendor Cost & Asymmetry |
|---|---|
| ![Cold-start parameter shrinkage and CRPS calibration](docs/assets/shrinkage_and_calibration.png) | ![Realized Newsvendor inventory cost and cost-ratio curve](docs/assets/newsvendor_cost_optimization.png) |

## Cold-Start Parameter Shrinkage (`Sports`, 21 Training Days)

| Natural-Scale Parameter | Ground Truth | Unpooled PyMC (Mean +/- SD, 90% CI) | Hierarchical PyMC (Mean +/- SD, 90% CI) | Posterior SD Reduction |
|---|---:|---|---|---:|
| Daily trend (`trend_per_day`) | `+0.120` | `-0.026 +/- 0.390` `[-0.672, +0.618]` | `+0.084 +/- 0.089` `[-0.066, +0.214]` | **-77.3%** |
| Day-0 baseline (`baseline`) | `80.0` | `122.6 +/- 115.3` `[-65.7, 315.9]` | `91.1 +/- 26.3` `[53.2, 136.4]` | **-77.2%** |
| Monthly amplitude (`delta`) | `12.5` | `15.6 +/- 7.2` `[4.1, 27.7]` | `17.2 +/- 5.8` `[7.5, 26.5]` | **-19.2%** |

## Package Layout

| Component | Purpose |
|---|---|
| `src/bayesian_demand/data.py` | Controlled 4-category synthetic panel generator and strict zero-leakage temporal/cold-start splits |
| `src/bayesian_demand/models.py` | Non-centered `HierarchicalBayesianModel`, `UnpooledBayesianModel`, `SeasonalNaiveModel`, and full ArviZ diagnostics |
| `src/bayesian_demand/newsvendor.py` | Critical-fractile Newsvendor optimizer (`Q*`), analytical Normal check, realized cost evaluator, and `(h, p)` sensitivity sweep |
| `src/bayesian_demand/metrics.py` | MAE, RMSE, 90%/95% predictive coverage and width, exact `O(S log S)` CRPS, and pinball loss |
| `src/bayesian_demand/backtest.py` & `cli.py` | End-to-end MCMC backtester, wheel-safe packaged ledger loader (`ledger.py`), and `bayesian-demand` CLI |
| `scripts/generate_charts.py` | Deterministic Matplotlib generator producing `docs/assets/*.png` strictly from `data/backtest_metrics.json` |

## Quickstart & CLI

```bash
# Install package (with optional matplotlib chart tools and dev checks)
pip install -e ".[dev]"

# Inspect verified MCMC holdout & cold-start metrics from the packaged ledger
bayesian-demand summary

# Compute Newsvendor stocking policy for any category and (h, p) cost ratio
bayesian-demand optimize --regime sparse_cold_start --category Sports --holding-cost 1.0 --penalty-cost 5.0

# Re-run the full 4-chain PyMC NUTS backtest locally (~2 min on Apple Silicon)
bayesian-demand backtest --out data/backtest_metrics.json --draws 1000 --tune 1000 --chains 4

# Regenerate all three JSON-driven PNG figures
python scripts/generate_charts.py --ledger data/backtest_metrics.json --out-dir docs/assets
```

## Verification & Architecture

- **Fast CI vs Real MCMC Split:** `pytest` runs deterministic tests covering data splits, Newsvendor closed-form and convex optimality, the exact `(h + p) * pinball_loss` identity, empirical CRPS vs `O(S^2)` energy formula, CLI wheel-install fallback, ledger convergence invariants, and lightweight PyMC model-graph + prior-predictive smoke checks (`0 skipped`). Full 4-chain NUTS inference is run via `bayesian-demand backtest` and audited in [`data/backtest_metrics.json`](data/backtest_metrics.json).
- **Local quality gates:** `ruff check src/ tests/ scripts/`, `mypy src/` (strict mode), and `pytest tests/ -v`.
- **Deep dive:** See [`docs/architecture.md`](docs/architecture.md) for the mathematical model formulation, system pipeline diagram, and module map, or open the slim companion walkthrough in [`notebooks/bayesian_demand_walkthrough.ipynb`](notebooks/bayesian_demand_walkthrough.ipynb).

## License

Licensed under the MIT License. See [`LICENSE`](LICENSE) for full terms.
