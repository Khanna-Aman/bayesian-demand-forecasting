"""End-to-end temporal holdout and sparse cold-start backtest orchestrator."""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import arviz as az
import numpy as np
import pandas as pd
import pymc as pm

from bayesian_demand.data import (
    DEFAULT_CATEGORIES,
    CategorySpec,
    TemporalSplit,
    generate_demand_data,
    make_temporal_split,
)
from bayesian_demand.metrics import summarize_forecast_metrics
from bayesian_demand.models import (
    HierarchicalBayesianModel,
    MCMCConfig,
    SeasonalNaiveModel,
    UnpooledBayesianModel,
)
from bayesian_demand.newsvendor import (
    critical_fractile,
    optimize_order_quantities,
    sensitivity_grid,
)


def _evaluate_predictions(
    test_df: pd.DataFrame,
    draws: np.ndarray[Any, np.dtype[np.float64]],
    category_names: tuple[str, ...],
    holding_cost: float,
    penalty_cost: float,
) -> dict[str, Any]:
    """Compute overall and per-category holdout metrics plus compact trajectory summary."""
    actual = np.asarray(test_df["demand"].to_numpy(), dtype=np.float64)
    overall = summarize_forecast_metrics(
        actual, draws, holding_cost=holding_cost, penalty_cost=penalty_cost
    ).to_dict()

    per_category: dict[str, Any] = {}
    trajectories: dict[str, Any] = {}
    q_opt_all = optimize_order_quantities(
        draws, holding_cost=holding_cost, penalty_cost=penalty_cost
    )

    for cat_name in category_names:
        mask = (test_df["category"] == cat_name).to_numpy()
        cat_actual = actual[mask]
        cat_draws = draws[:, mask]
        cat_days = [int(d) for d in test_df.loc[mask, "day"].to_numpy()]
        cat_true_mean = [float(v) for v in test_df.loc[mask, "true_mean"].to_numpy()]

        per_category[cat_name] = summarize_forecast_metrics(
            cat_actual, cat_draws, holding_cost=holding_cost, penalty_cost=penalty_cost
        ).to_dict()

        q025, q05, q50, q95, q975 = np.quantile(
            cat_draws, [0.025, 0.05, 0.50, 0.95, 0.975], axis=0
        )
        cat_mean = np.mean(cat_draws, axis=0)
        trajectories[cat_name] = {
            "days": cat_days,
            "actual": [round(float(v), 3) for v in cat_actual],
            "true_mean": [round(v, 3) for v in cat_true_mean],
            "mean": [round(float(v), 3) for v in cat_mean],
            "p025": [round(float(v), 3) for v in q025],
            "p05": [round(float(v), 3) for v in q05],
            "p50": [round(float(v), 3) for v in q50],
            "p95": [round(float(v), 3) for v in q95],
            "p975": [round(float(v), 3) for v in q975],
            "optimal_q": [round(float(v), 3) for v in q_opt_all[mask]],
        }

    return {
        "overall": overall,
        "by_category": per_category,
        "trajectories": trajectories,
    }


def run_regime_backtest(
    split: TemporalSplit,
    categories: tuple[CategorySpec, ...],
    mcmc_config: MCMCConfig,
    holding_cost: float = 1.0,
    penalty_cost: float = 5.0,
) -> dict[str, Any]:
    """Fit all three models on one temporal split and evaluate strictly out of sample."""
    category_names = tuple(spec.name for spec in categories)
    n_categories = len(categories)

    hierarchical = HierarchicalBayesianModel(n_categories, category_names)
    hier_diag = hierarchical.fit(split.train, config=mcmc_config)
    hier_draws = hierarchical.predict_draws(split.test, seed=mcmc_config.random_seed + 101)
    hier_eval = _evaluate_predictions(
        split.test, hier_draws, category_names, holding_cost, penalty_cost
    )

    unpooled = UnpooledBayesianModel(n_categories, category_names)
    unpooled_diag = unpooled.fit(split.train, config=mcmc_config)
    unpooled_draws = unpooled.predict_draws(split.test, seed=mcmc_config.random_seed + 202)
    unpooled_eval = _evaluate_predictions(
        split.test, unpooled_draws, category_names, holding_cost, penalty_cost
    )

    naive = SeasonalNaiveModel(season_period=7, trailing_window_days=28)
    naive.fit(split.train)
    naive_draws = naive.predict_draws(
        split.test, n_draws=hier_draws.shape[0], seed=mcmc_config.random_seed + 303
    )
    naive_eval = _evaluate_predictions(
        split.test, naive_draws, category_names, holding_cost, penalty_cost
    )

    # Sensitivity grid on the hierarchical posterior predictive draws
    actual_all = np.asarray(split.test["demand"].to_numpy(), dtype=np.float64)
    nv_sensitivity = sensitivity_grid(hier_draws, actual_all)

    # Compact training-tail context for plotting fan charts
    train_tail: dict[str, dict[str, list[float] | list[int]]] = {}
    for cat_name in category_names:
        sub = split.train.loc[split.train["category"] == cat_name].sort_values("day").tail(60)
        train_tail[cat_name] = {
            "days": [int(d) for d in sub["day"].to_numpy()],
            "demand": [round(float(v), 3) for v in sub["demand"].to_numpy()],
        }

    train_counts = {
        cat_name: int((split.train["category"] == cat_name).sum()) for cat_name in category_names
    }

    return {
        "split": {
            "name": split.name,
            "train_end_day": split.train_end_day,
            "test_start_day": split.test_start_day,
            "test_end_day": split.test_end_day,
            "n_train_obs": int(len(split.train)),
            "n_test_obs": int(len(split.test)),
            "train_obs_per_category": train_counts,
            "sparse_category": split.sparse_category,
            "sparse_train_days": split.sparse_train_days,
        },
        "train_tail": train_tail,
        "models": {
            "hierarchical_bayesian": {
                **hier_eval,
                "diagnostics": hier_diag.to_dict(),
                "parameter_posteriors": hierarchical.natural_parameter_summaries(),
            },
            "unpooled_bayesian": {
                **unpooled_eval,
                "diagnostics": unpooled_diag.to_dict(),
                "parameter_posteriors": unpooled.natural_parameter_summaries(),
            },
            "seasonal_naive": {
                **naive_eval,
                "diagnostics": None,
                "parameter_posteriors": None,
            },
        },
        "newsvendor_sensitivity_hierarchical": nv_sensitivity,
    }


def run_full_benchmark(
    n_days: int = 365,
    train_days: int = 305,
    sparse_category: str = "Sports",
    sparse_train_days: int = 21,
    holding_cost: float = 1.0,
    penalty_cost: float = 5.0,
    mcmc_config: MCMCConfig | None = None,
    seed: int = 42,
    categories: tuple[CategorySpec, ...] = DEFAULT_CATEGORIES,
) -> dict[str, Any]:
    """Run both full-history and sparse cold-start temporal holdout benchmarks."""
    cfg = mcmc_config or MCMCConfig(random_seed=seed)
    dataset = generate_demand_data(n_days=n_days, categories=categories, seed=seed)

    full_split = make_temporal_split(
        dataset.frame,
        train_days=train_days,
        name="full_history",
    )
    sparse_split = make_temporal_split(
        dataset.frame,
        train_days=train_days,
        sparse_category=sparse_category,
        sparse_train_days=sparse_train_days,
        name="sparse_cold_start",
    )

    full_result = run_regime_backtest(
        full_split,
        categories=categories,
        mcmc_config=cfg,
        holding_cost=holding_cost,
        penalty_cost=penalty_cost,
    )
    sparse_result = run_regime_backtest(
        sparse_split,
        categories=categories,
        mcmc_config=cfg,
        holding_cost=holding_cost,
        penalty_cost=penalty_cost,
    )

    return {
        "schema_version": "1.0.0",
        "generated_at_utc": datetime.now(tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "environment": {
            "pymc_version": str(pm.__version__),
            "arviz_version": str(az.__version__),
            "numpy_version": str(np.__version__),
            "pandas_version": str(pd.__version__),
        },
        "benchmark_config": {
            "n_days": n_days,
            "train_days": train_days,
            "holdout_days": n_days - train_days,
            "sparse_category": sparse_category,
            "sparse_train_days": sparse_train_days,
            "holding_cost": holding_cost,
            "penalty_cost": penalty_cost,
            "critical_fractile": critical_fractile(holding_cost, penalty_cost),
            "data_seed": seed,
            "mcmc": asdict(cfg),
        },
        "true_parameters": dataset.true_params_dict(),
        "regimes": {
            "full_history": full_result,
            "sparse_cold_start": sparse_result,
        },
    }


def write_ledger(payload: dict[str, Any], out_path: Path) -> Path:
    """Write benchmark ledger JSON deterministically with trailing newline."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=False) + "\n"
    out_path.write_text(text, encoding="utf-8")
    return out_path
