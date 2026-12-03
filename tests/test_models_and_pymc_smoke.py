"""Fast model tests: Seasonal Naive baseline + PyMC model-build and prior-predictive smoke."""

from __future__ import annotations

import numpy as np

from bayesian_demand.data import DEFAULT_CATEGORIES, generate_demand_data, make_temporal_split
from bayesian_demand.metrics import summarize_forecast_metrics
from bayesian_demand.models import (
    HierarchicalBayesianModel,
    SeasonalNaiveModel,
    UnpooledBayesianModel,
)


def test_seasonal_naive_fit_predict_and_reproducibility() -> None:
    ds = generate_demand_data(n_days=120, seed=42)
    split = make_temporal_split(ds.frame, train_days=90)

    model = SeasonalNaiveModel(season_period=7, trailing_window_days=28).fit(split.train)
    draws1 = model.predict_draws(split.test, n_draws=500, seed=7)
    draws2 = model.predict_draws(split.test, n_draws=500, seed=7)

    assert draws1.shape == (500, len(split.test))
    assert (draws1 >= 1.0).all()
    np.testing.assert_array_equal(draws1, draws2)

    metrics = summarize_forecast_metrics(split.test["demand"].to_numpy(), draws1)
    assert np.isfinite(metrics.crps)
    assert metrics.mae > 0.0


def test_hierarchical_pymc_graph_and_prior_predictive_smoke() -> None:
    """Fast CI check: compiles non-centered PyMC graph and draws prior predictive samples."""
    ds = generate_demand_data(n_days=90, seed=42)
    split = make_temporal_split(
        ds.frame, train_days=70, sparse_category="Sports", sparse_train_days=14
    )
    cat_names = tuple(spec.name for spec in DEFAULT_CATEGORIES)

    hier = HierarchicalBayesianModel(len(cat_names), cat_names)
    model = hier.build_model(split.train)

    expected_rvs = {
        "mu_alpha",
        "sigma_alpha",
        "mu_beta",
        "sigma_beta",
        "mu_gamma",
        "sigma_gamma",
        "mu_delta",
        "sigma_delta",
        "mu_log_sigma",
        "sigma_log_sigma",
        "alpha_offset",
        "beta_offset",
        "gamma_offset",
        "delta_offset",
        "log_sigma_offset",
        "y",
    }
    rv_names = {rv.name for rv in model.free_RVs} | {rv.name for rv in model.observed_RVs}
    assert expected_rvs.issubset(rv_names)
    assert hier.t_std_ > 0.0

    prior_y = hier.sample_prior_predictive(split.train, draws=16, random_seed=42)
    assert prior_y.shape == (16, len(split.train))
    assert np.all(np.isfinite(prior_y))


def test_unpooled_pymc_graph_and_prior_predictive_smoke() -> None:
    """Fast CI check: compiles independent unpooled PyMC baseline and draws prior samples."""
    ds = generate_demand_data(n_days=90, seed=42)
    split = make_temporal_split(ds.frame, train_days=70)
    cat_names = tuple(spec.name for spec in DEFAULT_CATEGORIES)

    unpooled = UnpooledBayesianModel(len(cat_names), cat_names)
    model = unpooled.build_model(split.train)

    rv_names = {rv.name for rv in model.free_RVs} | {rv.name for rv in model.observed_RVs}
    assert {"alpha", "beta", "gamma", "delta", "sigma", "y"}.issubset(rv_names)
    assert "mu_beta" not in rv_names

    prior_y = unpooled.sample_prior_predictive(split.train, draws=16, random_seed=42)
    assert prior_y.shape == (16, len(split.train))
    assert np.all(np.isfinite(prior_y))
