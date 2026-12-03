"""Unit tests for Newsvendor optimality, closed-form identities, CRPS, and pinball loss."""

from __future__ import annotations

import numpy as np
import pytest

from bayesian_demand.metrics import (
    crps_empirical,
    interval_coverage,
    interval_width,
    mae,
    pinball_loss,
    rmse,
    summarize_forecast_metrics,
)
from bayesian_demand.newsvendor import (
    analytical_normal_order_quantity,
    critical_fractile,
    expected_newsvendor_cost,
    optimize_order_quantities,
    optimize_single_order_quantity,
    realized_newsvendor_cost,
    sensitivity_grid,
)


def test_newsvendor_matches_analytical_normal_closed_form() -> None:
    rng = np.random.default_rng(12345)
    mu, sigma = 180.0, 22.0
    samples = rng.normal(loc=mu, scale=sigma, size=200_000)

    for h, p in ((1.0, 2.0), (1.0, 5.0), (2.0, 10.0), (1.0, 20.0)):
        exact_q = analytical_normal_order_quantity(mu, sigma, holding_cost=h, penalty_cost=p)
        decision = optimize_single_order_quantity(samples, holding_cost=h, penalty_cost=p)
        assert decision.critical_fractile == pytest.approx(p / (p + h), rel=1e-12)
        assert decision.optimal_quantity == pytest.approx(exact_q, abs=0.4)
        assert decision.safety_stock > 0.0


def test_newsvendor_global_convex_optimality() -> None:
    rng = np.random.default_rng(7)
    samples = rng.gamma(shape=12.0, scale=10.0, size=5000)
    decision = optimize_single_order_quantity(samples, holding_cost=1.5, penalty_cost=6.0)
    q_star = decision.optimal_quantity
    opt_cost = decision.expected_cost

    for delta in (-25.0, -5.0, -1.0, 1.0, 5.0, 25.0):
        perturbed_cost = expected_newsvendor_cost(
            q_star + delta, samples, holding_cost=1.5, penalty_cost=6.0
        )
        assert opt_cost <= perturbed_cost + 1e-9


def test_newsvendor_pinball_loss_exact_identity() -> None:
    """Realized Newsvendor cost equals (h + p) times pinball loss at tau = p / (p + h)."""
    rng = np.random.default_rng(99)
    actual = rng.normal(150.0, 20.0, size=100)
    orders = rng.normal(165.0, 15.0, size=100)
    h, p = 1.25, 4.75
    tau = critical_fractile(h, p)

    mean_nv_cost = float(np.mean(realized_newsvendor_cost(orders, actual, h, p)))
    mean_pinball = pinball_loss(actual, orders, tau=tau)
    assert mean_nv_cost == pytest.approx((h + p) * mean_pinball, rel=1e-12)


def test_crps_matches_exact_quadratic_energy_formula_and_point_limit() -> None:
    rng = np.random.default_rng(11)
    draws = rng.normal(loc=100.0, scale=15.0, size=(80, 12))
    actual = rng.normal(loc=102.0, scale=15.0, size=12)

    fast_crps = crps_empirical(actual, draws)

    # Brute-force O(S^2) reference computation
    per_obs = []
    for col in range(actual.shape[0]):
        x = draws[:, col]
        term1 = np.mean(np.abs(x - actual[col]))
        term2 = 0.5 * np.mean(np.abs(x[:, None] - x[None, :]))
        per_obs.append(term1 - term2)
    ref_crps = float(np.mean(per_obs))
    assert fast_crps == pytest.approx(ref_crps, rel=1e-12)

    # Degenerate point distribution limit: CRPS collapses to MAE
    point_pred = np.full((10, 5), 42.0)
    target = np.array([40.0, 41.0, 42.0, 45.0, 50.0])
    assert crps_empirical(target, point_pred) == pytest.approx(
        mae(target, point_pred[0]), rel=1e-12
    )


def test_sensitivity_grid_monotonic_in_penalty_cost() -> None:
    rng = np.random.default_rng(21)
    draws = rng.normal(loc=120.0, scale=18.0, size=(1000, 30))
    actual = rng.normal(loc=120.0, scale=18.0, size=30)

    grid = sensitivity_grid(
        draws, actual, holding_costs=(1.0,), penalty_costs=(1.0, 3.0, 5.0, 15.0)
    )
    order_qtys = [row["mean_order_qty"] for row in grid]
    assert order_qtys == sorted(order_qtys)
    assert order_qtys[-1] > order_qtys[0]


def test_summarize_forecast_metrics_and_validation_guards() -> None:
    rng = np.random.default_rng(31)
    true_mu = np.linspace(100.0, 140.0, 60)
    draws = rng.normal(loc=true_mu[None, :], scale=10.0, size=(2000, 60))
    actual = rng.normal(loc=true_mu, scale=10.0)

    summary = summarize_forecast_metrics(actual, draws, holding_cost=1.0, penalty_cost=5.0)
    assert summary.n_obs == 60
    assert summary.mae > 0.0
    assert summary.rmse >= summary.mae
    assert 0.75 <= summary.coverage_90 <= 1.0
    assert 0.85 <= summary.coverage_95 <= 1.0
    assert summary.mean_width_95 > summary.mean_width_90
    assert summary.newsvendor_vs_point_savings_pct > 0.0

    q_vec = optimize_order_quantities(draws, holding_cost=1.0, penalty_cost=5.0)
    assert q_vec.shape == (60,)
    assert interval_coverage(actual, np.zeros(60), np.full(60, 500.0)) == 1.0
    assert interval_width(np.zeros(60), np.full(60, 10.0)) == 10.0
    assert rmse(np.array([1.0, 2.0]), np.array([1.0, 2.0])) == 0.0

    with pytest.raises(ValueError, match="strictly positive"):
        critical_fractile(0.0, 5.0)
    with pytest.raises(ValueError, match="tau"):
        pinball_loss(np.array([1.0]), np.array([1.0]), tau=1.5)
