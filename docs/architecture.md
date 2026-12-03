# Architecture & Probabilistic Specification

This document details the modeling equations, inference geometry, decision-theoretic optimizer, and verification boundary of `bayesian-demand-forecasting`.

## 1. End-to-End Pipeline

```mermaid
flowchart LR
    D["Synthetic DGP (4 Categories, 365d)"] --> S["Temporal Split (Train 0-304, Test 305-364)"]
    S --> H["Hierarchical PyMC (Non-Centered NUTS)"]
    S --> U["Unpooled PyMC (Independent Priors)"]
    S --> N["Seasonal Naive (7d Lag Residual Bootstrap)"]
    H --> P["Posterior Predictive Draws (4000 x 240)"]
    U --> P
    N --> P
    P --> O["Asymmetric Newsvendor Q* = Quantile(tau)"]
    O --> E["Holdout Scoring (MAE, RMSE, Cov90/95, CRPS, Cost)"]
    E --> L["Verified Ledger (data/backtest_metrics.json)"]
    L --> C["CLI & Deterministic PNG Charts"]
```

## 2. Non-Centered Hierarchical Model Specification

To avoid intercept-slope posterior correlation and Neal's funnel in sparse categories, time is standardized strictly on the training split:

$$t_z = \frac{t - \bar{t}_{\text{train}}}{s_{\text{train}}}$$

For category $i \in \{1, \dots, 4\}$ and day $t$:

$$D_{i,t} \sim \text{Normal}\!\left(\mu_{i,t},\, \sigma_i^2\right)$$

$$\mu_{i,t} = \alpha_i + \beta_i t_z + \gamma_i \sin\!\left(\frac{2\pi t}{7}\right) + \delta_i \sin\!\left(\frac{2\pi t}{30}\right)$$

Each category parameter vector uses a non-centered hierarchical parameterization with global hyperpriors:

- $\alpha_i = \mu_\alpha + \sigma_\alpha \cdot \tilde{\alpha}_i$, with $\tilde{\alpha}_i \sim \text{Normal}(0, 1)$
- $\beta_i = \mu_\beta + \sigma_\beta \cdot \tilde{\beta}_i$, with $\tilde{\beta}_i \sim \text{Normal}(0, 1)$
- $\gamma_i = \mu_\gamma + \sigma_\gamma \cdot \tilde{\gamma}_i$, with $\tilde{\gamma}_i \sim \text{Normal}(0, 1)$
- $\delta_i = \mu_\delta + \sigma_\delta \cdot \tilde{\delta}_i$, with $\tilde{\delta}_i \sim \text{Normal}(0, 1)$
- $\sigma_i = \exp(\mu_{\log\sigma} + \sigma_{\log\sigma} \cdot \tilde{\sigma}_i)$, with $\tilde{\sigma}_i \sim \text{Normal}(0, 1)$

Parameters are projected back to the natural daily scale for shrinkage reporting:

$$\text{trend\_per\_day}_i = \frac{\beta_i}{s_{\text{train}}}, \qquad \text{baseline\_day0}_i = \alpha_i - \text{trend\_per\_day}_i \cdot \bar{t}_{\text{train}}$$

### Controlled Ablations

1. **Unpooled PyMC (`UnpooledBayesianModel`):** Identical likelihood, time scaling, and seasonal basis, but independent weakly-informative priors per category (zero hyperpriors). This isolates the exact effect of cross-category partial pooling.
2. **Seasonal Naive (`SeasonalNaiveModel`):** Day-of-week averages over the trailing 28 training days paired with variance-corrected 7-day lag residual bootstrap draws (`(y_t - y_{t-7}) / sqrt(2)`) to form a comparable predictive distribution.

## 3. Asymmetric Newsvendor Decision Rule

Given per-unit holding cost $h > 0$ and stockout penalty $p > 0$, expected single-period cost is convex and piecewise linear:

$$C(Q) = h\,\mathbb{E}[\max(Q - D, 0)] + p\,\mathbb{E}[\max(D - Q, 0)]$$

Setting the subgradient to zero yields the exact critical fractile:

$$\tau = \frac{p}{p + h}, \qquad Q^*_{i,t} = F^{-1}_{D_{i,t} \mid y_{\text{train}}}(\tau)$$

Computed per holdout day directly from the 4,000 posterior predictive draws (clamped at 0). By construction, realized Newsvendor cost obeys the exact scaling identity:

$$\frac{1}{N}\sum_{n=1}^{N} C(Q_n, y_n) = (h + p) \cdot \text{PinballLoss}_\tau(y, Q)$$

## 4. Proper Probabilistic Scoring (CRPS)

Empirical Continuous Ranked Probability Score is computed exactly in $O(S \log S)$ time using sorted predictive draws $x_{(0)} \le \dots \le x_{(S-1)}$:

$$\text{CRPS}(F_S, y) = \frac{1}{S}\sum_{s=1}^{S} |x_s - y| - \frac{1}{S^2}\sum_{k=0}^{S-1} (2k - S + 1)\, x_{(k)}$$

## 5. Module Inventory & Packaging

| Path | Responsibility |
|---|---|
| `src/bayesian_demand/data.py` | Deterministic 4-category synthetic panel generator and strict zero-leakage temporal / cold-start splits |
| `src/bayesian_demand/models.py` | `HierarchicalBayesianModel`, `UnpooledBayesianModel`, `SeasonalNaiveModel`, and all-parameter ArviZ diagnostics |
| `src/bayesian_demand/newsvendor.py` | Critical fractile solver, closed-form Normal check, realized cost evaluator, and `(h, p)` sensitivity sweep |
| `src/bayesian_demand/metrics.py` | MAE, RMSE, 90%/95% interval coverage and width, exact $O(S \log S)$ CRPS, and pinball loss |
| `src/bayesian_demand/backtest.py` | Full-history and sparse cold-start MCMC backtest orchestrator and ledger writer |
| `src/bayesian_demand/ledger.py` | Wheel-install-safe JSON loader (`./data/` with `importlib.resources` package-data fallback) and schema validator |
| `src/bayesian_demand/cli.py` | `bayesian-demand` entry point (`summary`, `optimize`, `backtest`, `check-data`) |
| `scripts/generate_charts.py` | Deterministic Matplotlib generator producing `docs/assets/*.png` strictly from `data/backtest_metrics.json` |

## 6. Fast CI vs Real MCMC Boundary

Full 4-chain NUTS inference across both regimes (4 PyMC fits, 16,000 posterior draws total) takes ~2 minutes locally and writes its audited diagnostics and trajectories to `data/backtest_metrics.json` (mirrored inside `src/bayesian_demand/data/backtest_metrics.json` for wheel installs).

GitHub Actions CI stays fast and deterministic (under ~60 seconds) without faking MCMC numbers:
- Compiles both PyMC graphical models and runs `pm.sample_prior_predictive` smoke checks to verify graph integrity across Python 3.11 and 3.12 on Linux and macOS.
- Enforces mathematical identities (Newsvendor optimality, pinball equivalence, exact CRPS vs $O(S^2)$ reference) and ledger convergence/shrinkage invariants.
- Builds a non-editable `.whl`, installs it in an isolated environment, and verifies CLI commands from outside the repository directory.
- Regenerates all three PNG figures from the ledger into a temporary directory.
