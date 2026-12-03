"""Point, probabilistic calibration, CRPS, pinball, and Newsvendor evaluation metrics."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from bayesian_demand.newsvendor import (
    critical_fractile,
    optimize_order_quantities,
    realized_newsvendor_cost,
)


@dataclass(frozen=True)
class ForecastMetrics:
    """Comprehensive out-of-sample probabilistic forecast and decision metrics."""

    n_obs: int
    mae: float
    rmse: float
    coverage_90: float
    coverage_95: float
    mean_width_90: float
    mean_width_95: float
    crps: float
    pinball_critical: float
    mean_daily_newsvendor_cost: float
    total_newsvendor_cost: float
    mean_daily_point_policy_cost: float
    newsvendor_vs_point_savings_pct: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize metrics to a JSON-friendly dictionary."""
        return asdict(self)


def mae(
    actual: np.ndarray[Any, np.dtype[np.float64]],
    pred: np.ndarray[Any, np.dtype[np.float64]],
) -> float:
    """Mean absolute error."""
    a = np.asarray(actual, dtype=np.float64)
    p = np.asarray(pred, dtype=np.float64)
    if a.shape != p.shape or a.size == 0:
        raise ValueError(f"Non-empty matching shapes required: {a.shape} vs {p.shape}")
    return float(np.mean(np.abs(a - p)))


def rmse(
    actual: np.ndarray[Any, np.dtype[np.float64]],
    pred: np.ndarray[Any, np.dtype[np.float64]],
) -> float:
    """Root mean squared error."""
    a = np.asarray(actual, dtype=np.float64)
    p = np.asarray(pred, dtype=np.float64)
    if a.shape != p.shape or a.size == 0:
        raise ValueError(f"Non-empty matching shapes required: {a.shape} vs {p.shape}")
    return float(np.sqrt(np.mean((a - p) ** 2)))


def interval_coverage(
    actual: np.ndarray[Any, np.dtype[np.float64]],
    lower: np.ndarray[Any, np.dtype[np.float64]],
    upper: np.ndarray[Any, np.dtype[np.float64]],
) -> float:
    """Empirical fraction of observations inside [lower, upper]."""
    a = np.asarray(actual, dtype=np.float64)
    lo = np.asarray(lower, dtype=np.float64)
    hi = np.asarray(upper, dtype=np.float64)
    if not (a.shape == lo.shape == hi.shape) or a.size == 0:
        raise ValueError("actual, lower, and upper must be non-empty with identical shapes")
    return float(np.mean((a >= lo) & (a <= hi)))


def interval_width(
    lower: np.ndarray[Any, np.dtype[np.float64]],
    upper: np.ndarray[Any, np.dtype[np.float64]],
) -> float:
    """Mean predictive interval width."""
    lo = np.asarray(lower, dtype=np.float64)
    hi = np.asarray(upper, dtype=np.float64)
    if lo.shape != hi.shape or lo.size == 0:
        raise ValueError("lower and upper must be non-empty with identical shapes")
    return float(np.mean(hi - lo))


def pinball_loss(
    actual: np.ndarray[Any, np.dtype[np.float64]],
    pred_quantile: np.ndarray[Any, np.dtype[np.float64]],
    tau: float,
) -> float:
    """Mean quantile (pinball) loss at quantile level tau in (0, 1)."""
    if not (0.0 < tau < 1.0):
        raise ValueError(f"tau must lie in (0, 1), got {tau}")
    a = np.asarray(actual, dtype=np.float64)
    q = np.asarray(pred_quantile, dtype=np.float64)
    if a.shape != q.shape or a.size == 0:
        raise ValueError("actual and pred_quantile must be non-empty with identical shapes")
    diff = a - q
    loss = np.where(diff >= 0.0, tau * diff, (tau - 1.0) * diff)
    return float(np.mean(loss))


def crps_empirical(
    actual: np.ndarray[Any, np.dtype[np.float64]],
    predictive_draws: np.ndarray[Any, np.dtype[np.float64]],
) -> float:
    """Compute exact empirical Continuous Ranked Probability Score (CRPS).

    Uses the O(S log S) sorted-order-statistic identity for the energy representation:
        CRPS(F_S, y) = (1/S) sum_i |x_i - y| - (1/(2 S^2)) sum_{i,j} |x_i - x_j|
    where sum_{i,j} |x_i - x_j| = 2 * sum_{k=0}^{S-1} (2*k - S + 1) * x_{(k)}.

    Args:
        actual: Shape (n_obs,) observed holdout values.
        predictive_draws: Shape (n_draws, n_obs) predictive samples.
    """
    y = np.asarray(actual, dtype=np.float64)
    draws = np.asarray(predictive_draws, dtype=np.float64)
    if draws.ndim != 2 or draws.shape[1] != y.shape[0] or draws.shape[0] < 2:
        raise ValueError(
            f"Expected predictive_draws (n_draws >= 2, {y.shape[0]}), got {draws.shape}"
        )

    n_draws = draws.shape[0]
    term_obs = np.mean(np.abs(draws - y[None, :]), axis=0)

    sorted_draws = np.sort(draws, axis=0)
    weights = (2.0 * np.arange(n_draws, dtype=np.float64) - (n_draws - 1.0))[:, None]
    # 0.5 * E|X - X'| = (1 / S^2) * sum_k (2k - S + 1) * x_{(k)}
    term_spread = np.sum(weights * sorted_draws, axis=0) / float(n_draws * n_draws)
    return float(np.mean(term_obs - term_spread))


def summarize_forecast_metrics(
    actual: np.ndarray[Any, np.dtype[np.float64]],
    predictive_draws: np.ndarray[Any, np.dtype[np.float64]],
    holding_cost: float = 1.0,
    penalty_cost: float = 5.0,
) -> ForecastMetrics:
    """Compute point, calibration, CRPS, pinball, and Newsvendor metrics from draws."""
    y = np.asarray(actual, dtype=np.float64)
    draws = np.asarray(predictive_draws, dtype=np.float64)
    if draws.ndim != 2 or draws.shape[1] != y.shape[0]:
        raise ValueError(
            f"predictive_draws shape {draws.shape} incompatible with actual shape {y.shape}"
        )

    pred_mean = np.mean(draws, axis=0)
    q025, q05, q95, q975 = np.quantile(draws, [0.025, 0.05, 0.95, 0.975], axis=0)
    tau = critical_fractile(holding_cost, penalty_cost)
    q_opt = optimize_order_quantities(
        draws, holding_cost=holding_cost, penalty_cost=penalty_cost
    )

    nv_costs = realized_newsvendor_cost(
        q_opt, y, holding_cost=holding_cost, penalty_cost=penalty_cost
    )
    point_costs = realized_newsvendor_cost(
        pred_mean, y, holding_cost=holding_cost, penalty_cost=penalty_cost
    )
    mean_nv = float(np.mean(nv_costs))
    mean_pt = float(np.mean(point_costs))
    savings_pct = 100.0 * (mean_pt - mean_nv) / max(mean_pt, 1e-12)

    return ForecastMetrics(
        n_obs=int(y.shape[0]),
        mae=mae(y, pred_mean),
        rmse=rmse(y, pred_mean),
        coverage_90=interval_coverage(y, q05, q95),
        coverage_95=interval_coverage(y, q025, q975),
        mean_width_90=interval_width(q05, q95),
        mean_width_95=interval_width(q025, q975),
        crps=crps_empirical(y, draws),
        pinball_critical=pinball_loss(y, q_opt, tau=tau),
        mean_daily_newsvendor_cost=mean_nv,
        total_newsvendor_cost=float(np.sum(nv_costs)),
        mean_daily_point_policy_cost=mean_pt,
        newsvendor_vs_point_savings_pct=float(savings_pct),
    )
