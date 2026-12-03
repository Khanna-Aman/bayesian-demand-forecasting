"""Hierarchical Bayesian demand forecasting and asymmetric Newsvendor optimization."""

from bayesian_demand.data import (
    DEFAULT_CATEGORIES,
    CategorySpec,
    DemandDataset,
    TemporalSplit,
    generate_demand_data,
    make_temporal_split,
)
from bayesian_demand.metrics import (
    ForecastMetrics,
    crps_empirical,
    interval_coverage,
    interval_width,
    mae,
    pinball_loss,
    rmse,
    summarize_forecast_metrics,
)
from bayesian_demand.newsvendor import (
    NewsvendorDecision,
    analytical_normal_order_quantity,
    critical_fractile,
    expected_newsvendor_cost,
    optimize_order_quantities,
    optimize_single_order_quantity,
    realized_newsvendor_cost,
    sensitivity_grid,
)

__all__ = [
    "CategorySpec",
    "DEFAULT_CATEGORIES",
    "DemandDataset",
    "ForecastMetrics",
    "NewsvendorDecision",
    "TemporalSplit",
    "analytical_normal_order_quantity",
    "critical_fractile",
    "crps_empirical",
    "expected_newsvendor_cost",
    "generate_demand_data",
    "interval_coverage",
    "interval_width",
    "mae",
    "make_temporal_split",
    "optimize_order_quantities",
    "optimize_single_order_quantity",
    "pinball_loss",
    "realized_newsvendor_cost",
    "rmse",
    "sensitivity_grid",
    "summarize_forecast_metrics",
]
