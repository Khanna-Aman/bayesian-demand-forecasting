"""Asymmetric Newsvendor inventory optimization under demand uncertainty."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.stats import norm


@dataclass(frozen=True)
class NewsvendorDecision:
    """Single-period or summary Newsvendor stocking decision."""

    holding_cost: float
    penalty_cost: float
    critical_fractile: float
    optimal_quantity: float
    expected_cost: float
    mean_demand: float
    demand_std: float
    safety_stock: float


def _validate_costs(holding_cost: float, penalty_cost: float) -> None:
    if holding_cost <= 0.0 or penalty_cost <= 0.0:
        raise ValueError(
            "Both holding_cost and penalty_cost must be strictly positive; "
            f"got holding_cost={holding_cost}, penalty_cost={penalty_cost}"
        )


def critical_fractile(holding_cost: float, penalty_cost: float) -> float:
    """Return the optimal service-level quantile tau = p / (p + h)."""
    _validate_costs(holding_cost, penalty_cost)
    return float(penalty_cost / (penalty_cost + holding_cost))


def expected_newsvendor_cost(
    order_quantity: float,
    demand_samples: np.ndarray[Any, np.dtype[np.float64]],
    holding_cost: float = 1.0,
    penalty_cost: float = 5.0,
) -> float:
    """Compute Monte Carlo expected asymmetric inventory cost E[C(Q, D)].

    C(Q, D) = h * max(Q - D, 0) + p * max(D - Q, 0).
    """
    _validate_costs(holding_cost, penalty_cost)
    samples = np.asarray(demand_samples, dtype=np.float64)
    if samples.size == 0:
        raise ValueError("demand_samples must be non-empty")
    overstock = np.maximum(order_quantity - samples, 0.0)
    understock = np.maximum(samples - order_quantity, 0.0)
    return float(holding_cost * np.mean(overstock) + penalty_cost * np.mean(understock))


def realized_newsvendor_cost(
    order_quantities: np.ndarray[Any, np.dtype[np.float64]],
    actual_demand: np.ndarray[Any, np.dtype[np.float64]],
    holding_cost: float = 1.0,
    penalty_cost: float = 5.0,
) -> np.ndarray[Any, np.dtype[np.float64]]:
    """Compute realized per-period Newsvendor cost against observed holdout demand."""
    _validate_costs(holding_cost, penalty_cost)
    q = np.asarray(order_quantities, dtype=np.float64)
    d = np.asarray(actual_demand, dtype=np.float64)
    if q.shape != d.shape:
        raise ValueError(f"Shape mismatch: order_quantities {q.shape} vs actual_demand {d.shape}")
    overstock = np.maximum(q - d, 0.0)
    understock = np.maximum(d - q, 0.0)
    return np.asarray(
        holding_cost * overstock + penalty_cost * understock, dtype=np.float64
    )


def analytical_normal_order_quantity(
    mean: float,
    std: float,
    holding_cost: float = 1.0,
    penalty_cost: float = 5.0,
) -> float:
    """Closed-form Newsvendor order quantity for Normal(mean, std^2) demand."""
    if std < 0.0:
        raise ValueError(f"std must be non-negative, got {std}")
    tau = critical_fractile(holding_cost, penalty_cost)
    return float(max(mean + std * float(norm.ppf(tau)), 0.0))


def optimize_single_order_quantity(
    demand_samples: np.ndarray[Any, np.dtype[np.float64]],
    holding_cost: float = 1.0,
    penalty_cost: float = 5.0,
) -> NewsvendorDecision:
    """Solve the empirical Bayes Newsvendor problem exactly via the critical fractile.

    Because C(Q) is convex and piecewise linear with subgradient
    h * F(Q) - p * (1 - F(Q)), any quantile at tau = p / (p + h) is a global minimizer.
    """
    tau = critical_fractile(holding_cost, penalty_cost)
    samples = np.asarray(demand_samples, dtype=np.float64).ravel()
    if samples.size == 0:
        raise ValueError("demand_samples must be non-empty")

    optimal_q = float(max(float(np.quantile(samples, tau)), 0.0))
    exp_cost = expected_newsvendor_cost(
        optimal_q,
        samples,
        holding_cost=holding_cost,
        penalty_cost=penalty_cost,
    )
    mean_d = float(np.mean(samples))
    std_d = float(np.std(samples))
    return NewsvendorDecision(
        holding_cost=float(holding_cost),
        penalty_cost=float(penalty_cost),
        critical_fractile=tau,
        optimal_quantity=optimal_q,
        expected_cost=exp_cost,
        mean_demand=mean_d,
        demand_std=std_d,
        safety_stock=optimal_q - mean_d,
    )


def optimize_order_quantities(
    predictive_draws: np.ndarray[Any, np.dtype[np.float64]],
    holding_cost: float = 1.0,
    penalty_cost: float = 5.0,
) -> np.ndarray[Any, np.dtype[np.float64]]:
    """Compute per-period optimal Newsvendor order quantities across a forecast horizon.

    Args:
        predictive_draws: Array of shape (n_draws, n_obs) containing posterior predictive
            demand samples for each forecast observation.
        holding_cost: Per-unit overstock holding cost h > 0.
        penalty_cost: Per-unit stockout penalty cost p > 0.

    Returns:
        1D array of shape (n_obs,) with daily optimal order quantities Q*_t.
    """
    tau = critical_fractile(holding_cost, penalty_cost)
    draws = np.asarray(predictive_draws, dtype=np.float64)
    if draws.ndim != 2 or draws.shape[0] < 2:
        raise ValueError(
            f"predictive_draws must have shape (n_draws >= 2, n_obs), got {draws.shape}"
        )
    quantiles = np.quantile(draws, tau, axis=0)
    return np.asarray(np.maximum(quantiles, 0.0), dtype=np.float64)


def sensitivity_grid(
    predictive_draws: np.ndarray[Any, np.dtype[np.float64]],
    actual_demand: np.ndarray[Any, np.dtype[np.float64]],
    holding_costs: tuple[float, ...] = (0.5, 1.0, 2.0),
    penalty_costs: tuple[float, ...] = (2.0, 5.0, 10.0, 20.0),
) -> list[dict[str, float]]:
    """Evaluate realized Newsvendor cost across a grid of (holding, penalty) ratios."""
    records: list[dict[str, float]] = []
    mean_forecast = np.mean(predictive_draws, axis=0)
    for h in holding_costs:
        for p in penalty_costs:
            q_opt = optimize_order_quantities(predictive_draws, holding_cost=h, penalty_cost=p)
            cost_bayes = float(np.mean(realized_newsvendor_cost(q_opt, actual_demand, h, p)))
            cost_mean = float(
                np.mean(realized_newsvendor_cost(mean_forecast, actual_demand, h, p))
            )
            records.append(
                {
                    "holding_cost": float(h),
                    "penalty_cost": float(p),
                    "cost_ratio_p_over_h": float(p / h),
                    "critical_fractile": critical_fractile(h, p),
                    "mean_order_qty": float(np.mean(q_opt)),
                    "mean_safety_stock": float(np.mean(q_opt - mean_forecast)),
                    "realized_cost_newsvendor": cost_bayes,
                    "realized_cost_point_mean": cost_mean,
                    "cost_reduction_pct": float(
                        100.0 * (cost_mean - cost_bayes) / max(cost_mean, 1e-12)
                    ),
                }
            )
    return records
