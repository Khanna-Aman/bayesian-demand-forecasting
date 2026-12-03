"""Command-line interface for bayesian-demand-forecasting."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from bayesian_demand.backtest import run_full_benchmark, write_ledger
from bayesian_demand.data import generate_demand_data, make_temporal_split
from bayesian_demand.ledger import load_ledger
from bayesian_demand.models import MCMCConfig
from bayesian_demand.newsvendor import (
    analytical_normal_order_quantity,
    critical_fractile,
    realized_newsvendor_cost,
)

MODEL_LABELS = {
    "hierarchical_bayesian": "Hierarchical PyMC",
    "unpooled_bayesian": "Unpooled PyMC",
    "seasonal_naive": "Seasonal Naive",
}


def _format_regime_table(regime_name: str, regime_data: dict[str, Any]) -> str:
    split = regime_data["split"]
    sparse_note = (
        f" (sparse: {split['sparse_category']}={split['sparse_train_days']}d)"
        if split.get("sparse_category")
        else ""
    )
    lines = [
        f"=== Regime: {regime_name} | Train 0-{split['train_end_day']} "
        f"-> Holdout {split['test_start_day']}-{split['test_end_day']}{sparse_note} ===",
        f"{'Model':<20} {'MAE':>7} {'RMSE':>7} {'Cov90':>7} {'Cov95':>7} "
        f"{'CRPS':>7} {'NV Cost':>9} {'Rhat':>6} {'Div':>4}",
        "-" * 83,
    ]
    for model_key in ("hierarchical_bayesian", "unpooled_bayesian", "seasonal_naive"):
        entry = regime_data["models"][model_key]
        m = entry["overall"]
        diag = entry.get("diagnostics")
        rhat_str = f"{diag['max_rhat']:.3f}" if diag else "  n/a"
        div_str = f"{diag['n_divergences']:d}" if diag else " n/a"
        lines.append(
            f"{MODEL_LABELS[model_key]:<20} "
            f"{m['mae']:>7.2f} "
            f"{m['rmse']:>7.2f} "
            f"{100.0 * m['coverage_90']:>6.1f}% "
            f"{100.0 * m['coverage_95']:>6.1f}% "
            f"{m['crps']:>7.2f} "
            f"{m['mean_daily_newsvendor_cost']:>9.2f} "
            f"{rhat_str:>6} "
            f"{div_str:>4}"
        )

    if split.get("sparse_category"):
        cat = split["sparse_category"]
        lines.append("")
        lines.append(f"  Cold-start category spotlight ({cat}, 60-day holdout):")
        lines.append(
            f"  {'Model':<20} {'MAE':>7} {'RMSE':>7} {'Cov95':>7} "
            f"{'W95':>7} {'CRPS':>7} {'NV Cost':>9}"
        )
        for model_key in ("hierarchical_bayesian", "unpooled_bayesian", "seasonal_naive"):
            cm = regime_data["models"][model_key]["by_category"][cat]
            lines.append(
                f"  {MODEL_LABELS[model_key]:<20} "
                f"{cm['mae']:>7.2f} "
                f"{cm['rmse']:>7.2f} "
                f"{100.0 * cm['coverage_95']:>6.1f}% "
                f"{cm['mean_width_95']:>7.1f} "
                f"{cm['crps']:>7.2f} "
                f"{cm['mean_daily_newsvendor_cost']:>9.2f}"
            )
    return "\n".join(lines)


def _cmd_summary(args: argparse.Namespace) -> int:
    ledger = load_ledger(Path(args.ledger) if args.ledger else None)
    if args.json:
        out = (
            ledger["regimes"]
            if args.regime == "all"
            else {args.regime: ledger["regimes"][args.regime]}
        )
        print(json.dumps(out, indent=2))
        return 0

    regimes = (
        ("full_history", "sparse_cold_start") if args.regime == "all" else (args.regime,)
    )
    blocks = [_format_regime_table(r, ledger["regimes"][r]) for r in regimes]
    print("\n\n".join(blocks))
    return 0


def _cmd_optimize(args: argparse.Namespace) -> int:
    ledger = load_ledger(Path(args.ledger) if args.ledger else None)
    regime_data = ledger["regimes"][args.regime]
    trajectories = regime_data["models"]["hierarchical_bayesian"]["trajectories"]
    if args.category not in trajectories:
        valid = ", ".join(sorted(trajectories))
        raise SystemExit(f"Unknown category '{args.category}'. Valid categories: {valid}")

    traj = trajectories[args.category]
    mean_arr = np.asarray(traj["mean"], dtype=np.float64)
    p025_arr = np.asarray(traj["p025"], dtype=np.float64)
    p975_arr = np.asarray(traj["p975"], dtype=np.float64)
    actual_arr = np.asarray(traj["actual"], dtype=np.float64)

    cfg = ledger["benchmark_config"]
    tau = critical_fractile(args.holding_cost, args.penalty_cost)
    matches_ledger_costs = (
        abs(args.holding_cost - float(cfg["holding_cost"])) < 1e-12
        and abs(args.penalty_cost - float(cfg["penalty_cost"])) < 1e-12
    )
    if matches_ledger_costs and "optimal_q" in traj:
        q_opt = np.asarray(traj["optimal_q"], dtype=np.float64)
        method_label = "exact_posterior_predictive_quantile"
    else:
        # Analytical Normal approximation from posterior predictive mean & 95% PI
        approx_std = (p975_arr - p025_arr) / (2.0 * 1.959963984540054)
        q_opt = np.array(
            [
                analytical_normal_order_quantity(
                    float(m),
                    float(s),
                    holding_cost=args.holding_cost,
                    penalty_cost=args.penalty_cost,
                )
                for m, s in zip(mean_arr, approx_std, strict=True)
            ],
            dtype=np.float64,
        )
        method_label = "normal_approximation_from_pi95"

    nv_cost = float(
        np.mean(realized_newsvendor_cost(q_opt, actual_arr, args.holding_cost, args.penalty_cost))
    )
    pt_cost = float(
        np.mean(
            realized_newsvendor_cost(mean_arr, actual_arr, args.holding_cost, args.penalty_cost)
        )
    )
    savings_pct = 100.0 * (pt_cost - nv_cost) / max(pt_cost, 1e-12)

    result = {
        "regime": args.regime,
        "category": args.category,
        "method": method_label,
        "holding_cost": args.holding_cost,
        "penalty_cost": args.penalty_cost,
        "critical_fractile": round(tau, 4),
        "horizon_days": int(len(actual_arr)),
        "mean_forecast_demand": round(float(np.mean(mean_arr)), 2),
        "mean_optimal_order_qty": round(float(np.mean(q_opt)), 2),
        "mean_safety_stock": round(float(np.mean(q_opt - mean_arr)), 2),
        "realized_daily_cost_newsvendor": round(nv_cost, 2),
        "realized_daily_cost_point_mean": round(pt_cost, 2),
        "cost_reduction_vs_point_pct": round(savings_pct, 2),
    }

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"Newsvendor Inventory Policy ({args.regime} | {args.category})")
        print("-" * 62)
        print(f"  Cost parameters      : h={args.holding_cost:.2f}, p={args.penalty_cost:.2f}")
        print(f"  Critical fractile    : tau = {tau:.4f}")
        print(f"  Mean forecast demand : {result['mean_forecast_demand']:.2f} units/day")
        print(f"  Mean optimal order Q*: {result['mean_optimal_order_qty']:.2f} units/day")
        print(f"  Mean safety stock    : +{result['mean_safety_stock']:.2f} units/day")
        print(
            f"  Realized holdout cost: {result['realized_daily_cost_newsvendor']:.2f}/day "
            f"(vs {result['realized_daily_cost_point_mean']:.2f}/day point-mean, "
            f"-{result['cost_reduction_vs_point_pct']:.1f}%)"
        )
    return 0


def _cmd_check_data(args: argparse.Namespace) -> int:
    dataset = generate_demand_data(n_days=args.n_days, seed=args.seed)
    full_split = make_temporal_split(dataset.frame, train_days=args.train_days)
    sparse_split = make_temporal_split(
        dataset.frame,
        train_days=args.train_days,
        sparse_category="Sports",
        sparse_train_days=args.sparse_train_days,
    )
    summary = {
        "n_days": dataset.n_days,
        "n_categories": len(dataset.categories),
        "total_rows": int(len(dataset.frame)),
        "full_split_train_rows": int(len(full_split.train)),
        "full_split_test_rows": int(len(full_split.test)),
        "sparse_split_train_rows": int(len(sparse_split.train)),
        "sparse_sports_train_days": int((sparse_split.train["category"] == "Sports").sum()),
    }
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_backtest(args: argparse.Namespace) -> int:
    cfg = MCMCConfig(
        draws=args.draws,
        tune=args.tune,
        chains=args.chains,
        cores=args.cores,
        target_accept=args.target_accept,
        random_seed=args.seed,
    )
    payload = run_full_benchmark(
        n_days=args.n_days,
        train_days=args.train_days,
        sparse_category=args.sparse_category,
        sparse_train_days=args.sparse_train_days,
        holding_cost=args.holding_cost,
        penalty_cost=args.penalty_cost,
        mcmc_config=cfg,
        seed=args.seed,
    )
    out_path = write_ledger(payload, Path(args.out))
    print(f"Wrote verified MCMC backtest ledger to {out_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="bayesian-demand",
        description=(
            "Hierarchical Bayesian demand forecasting, temporal holdout evaluation, "
            "and asymmetric Newsvendor inventory optimization."
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_summary = subparsers.add_parser(
        "summary", help="Display verified holdout backtest metrics and MCMC diagnostics."
    )
    p_summary.add_argument("--ledger", type=str, default=None, help="Path to metrics JSON ledger.")
    p_summary.add_argument(
        "--regime",
        choices=("all", "full_history", "sparse_cold_start"),
        default="all",
        help="Backtest regime to display.",
    )
    p_summary.add_argument("--json", action="store_true", help="Emit raw JSON output.")
    p_summary.set_defaults(func=_cmd_summary)

    p_opt = subparsers.add_parser(
        "optimize", help="Compute Newsvendor optimal order quantities and realized holdout cost."
    )
    p_opt.add_argument("--ledger", type=str, default=None, help="Path to metrics JSON ledger.")
    p_opt.add_argument(
        "--regime",
        choices=("full_history", "sparse_cold_start"),
        default="sparse_cold_start",
        help="Holdout regime to optimize over.",
    )
    p_opt.add_argument(
        "--category",
        type=str,
        default="Sports",
        help="Category name (Electronics, Clothing, Home, Sports).",
    )
    p_opt.add_argument("--holding-cost", type=float, default=1.0, help="Holding cost h > 0.")
    p_opt.add_argument("--penalty-cost", type=float, default=5.0, help="Stockout penalty p > 0.")
    p_opt.add_argument("--json", action="store_true", help="Emit JSON summary.")
    p_opt.set_defaults(func=_cmd_optimize)

    p_data = subparsers.add_parser(
        "check-data", help="Verify deterministic synthetic panel and temporal splits."
    )
    p_data.add_argument("--n-days", type=int, default=365)
    p_data.add_argument("--train-days", type=int, default=305)
    p_data.add_argument("--sparse-train-days", type=int, default=21)
    p_data.add_argument("--seed", type=int, default=42)
    p_data.set_defaults(func=_cmd_check_data)

    p_bt = subparsers.add_parser(
        "backtest", help="Run full PyMC NUTS MCMC backtest across both regimes."
    )
    p_bt.add_argument("--out", type=str, default="data/backtest_metrics.json")
    p_bt.add_argument("--n-days", type=int, default=365)
    p_bt.add_argument("--train-days", type=int, default=305)
    p_bt.add_argument("--sparse-category", type=str, default="Sports")
    p_bt.add_argument("--sparse-train-days", type=int, default=21)
    p_bt.add_argument("--holding-cost", type=float, default=1.0)
    p_bt.add_argument("--penalty-cost", type=float, default=5.0)
    p_bt.add_argument("--draws", type=int, default=1000)
    p_bt.add_argument("--tune", type=int, default=1000)
    p_bt.add_argument("--chains", type=int, default=4)
    p_bt.add_argument("--cores", type=int, default=1)
    p_bt.add_argument("--target-accept", type=float, default=0.95)
    p_bt.add_argument("--seed", type=int, default=42)
    p_bt.set_defaults(func=_cmd_backtest)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the bayesian-demand CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)
    func = args.func
    return int(func(args))


if __name__ == "__main__":
    raise SystemExit(main())
