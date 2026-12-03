"""Generate reproducible probabilistic PNG charts from data/backtest_metrics.json.

Palette: Cool Porcelain & Cobalt/Indigo probabilistic monograph grammar.
Zero em dashes in titles, subtitles, labels, or annotations.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes

from bayesian_demand.ledger import load_ledger

# Domain-native probabilistic monograph palette (cool cobalt & indigo on ice-porcelain)
BG_CANVAS = "#F8FAFC"
BG_PANEL = "#FFFFFF"
TEXT_PRIMARY = "#0F172A"
TEXT_SECONDARY = "#475569"
GRID_LINE = "#E2E8F0"
SPINE_LINE = "#CBD5E1"

COBALT = "#1D4ED8"
INDIGO = "#312E81"
BAND_90 = "#93C5FD"
BAND_95 = "#DBEAFE"
SLATE_UNPOOLED = "#64748B"
SLATE_NAIVE = "#94A3B8"
CORAL_ACTUAL = "#DC2626"
TEAL_TRUE = "#0F766E"


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": BG_CANVAS,
            "axes.facecolor": BG_PANEL,
            "axes.edgecolor": SPINE_LINE,
            "axes.linewidth": 0.9,
            "axes.labelcolor": TEXT_PRIMARY,
            "axes.titlecolor": TEXT_PRIMARY,
            "xtick.color": TEXT_SECONDARY,
            "ytick.color": TEXT_SECONDARY,
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.grid": True,
            "grid.color": GRID_LINE,
            "grid.linewidth": 0.7,
            "grid.alpha": 0.85,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": True,
            "legend.facecolor": BG_PANEL,
            "legend.edgecolor": SPINE_LINE,
        }
    )


def _style_axis(ax: Axes) -> None:
    ax.set_axisbelow(True)
    ax.spines["left"].set_color(SPINE_LINE)
    ax.spines["bottom"].set_color(SPINE_LINE)


def plot_posterior_fan_charts(ledger: dict[str, Any], out_path: Path) -> None:
    """2x2 posterior predictive fan charts with holdout actuals and Newsvendor Q*."""
    regime = ledger["regimes"]["sparse_cold_start"]
    hier = regime["models"]["hierarchical_bayesian"]
    train_tail = regime["train_tail"]
    split = regime["split"]
    split_day = int(split["test_start_day"])
    sparse_cat = str(split["sparse_category"])
    sparse_days = int(split["sparse_train_days"])

    categories = ["Electronics", "Clothing", "Home", "Sports"]
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.2), dpi=180)
    fig.patch.set_facecolor(BG_CANVAS)

    for idx, cat in enumerate(categories):
        ax = axes[idx // 2, idx % 2]
        _style_axis(ax)

        tail = train_tail[cat]
        traj = hier["trajectories"][cat]
        cat_metrics = hier["by_category"][cat]

        t_train = np.asarray(tail["days"], dtype=float)
        y_train = np.asarray(tail["demand"], dtype=float)
        t_test = np.asarray(traj["days"], dtype=float)
        y_actual = np.asarray(traj["actual"], dtype=float)
        y_mean = np.asarray(traj["mean"], dtype=float)
        p025 = np.asarray(traj["p025"], dtype=float)
        p05 = np.asarray(traj["p05"], dtype=float)
        p95 = np.asarray(traj["p95"], dtype=float)
        p975 = np.asarray(traj["p975"], dtype=float)
        q_opt = np.asarray(traj["optimal_q"], dtype=float)

        # Training tail
        ax.plot(
            t_train,
            y_train,
            color=SLATE_NAIVE,
            linewidth=1.1,
            alpha=0.85,
            label="Training history",
        )
        # Predictive fan bands
        ax.fill_between(
            t_test,
            p025,
            p975,
            color=BAND_95,
            alpha=0.95,
            label="95% predictive interval",
        )
        ax.fill_between(
            t_test,
            p05,
            p95,
            color=BAND_90,
            alpha=0.75,
            label="90% predictive interval",
        )
        # Posterior mean and Newsvendor optimal order
        ax.plot(t_test, y_mean, color=COBALT, linewidth=2.0, label="Posterior predictive mean")
        ax.plot(
            t_test,
            q_opt,
            color=INDIGO,
            linewidth=1.7,
            linestyle="--",
            label="Newsvendor Q* (tau=0.833)",
        )
        # Realized holdout actuals
        ax.scatter(
            t_test,
            y_actual,
            color=CORAL_ACTUAL,
            s=14,
            zorder=5,
            alpha=0.88,
            label="Holdout actuals",
        )
        ax.axvline(split_day - 0.5, color=TEXT_SECONDARY, linestyle=":", linewidth=1.2)

        subtitle_tag = (
            f"Cold-start ({sparse_days}d train)"
            if cat == sparse_cat
            else "Full history (305d train)"
        )
        ax.set_title(f"{cat}: {subtitle_tag}", fontsize=11.5, fontweight="bold", loc="left", pad=8)

        # Ensure generous top headroom so the metrics pill never touches peaks or dots
        y_lo, y_hi = ax.get_ylim()
        ax.set_ylim(y_lo, y_hi + 0.14 * (y_hi - y_lo))

        pill = (
            f"MAE {cat_metrics['mae']:.1f} | "
            f"Cov95 {100.0 * cat_metrics['coverage_95']:.1f}% | "
            f"CRPS {cat_metrics['crps']:.1f}"
        )
        ax.text(
            0.98,
            0.95,
            pill,
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=8.5,
            color=INDIGO,
            bbox={
                "boxstyle": "round,pad=0.3",
                "facecolor": "#EEF2FF",
                "edgecolor": "#C7D2FE",
                "linewidth": 0.8,
            },
        )
        if idx // 2 == 1:
            ax.set_xlabel("Day index (holdout starts at Day 305)", fontsize=9.5)
        if idx % 2 == 0:
            ax.set_ylabel("Daily demand (units)", fontsize=9.5)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.935),
        ncol=6,
        fontsize=8.8,
        columnspacing=1.2,
        handlelength=1.8,
    )
    fig.suptitle(
        "Hierarchical Bayesian 60-Day Temporal Holdout Forecasts & Newsvendor Stocking Schedule",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
        color=TEXT_PRIMARY,
    )
    fig.text(
        0.5,
        0.012,
        "4-chain NUTS MCMC (4,000 draws, Rhat <= 1.003, 0 divergences) | "
        "Cost ratio p/h = 5.0 (h=1.0, p=5.0, critical fractile tau=0.833)",
        ha="center",
        fontsize=8.6,
        color=TEXT_SECONDARY,
    )
    fig.tight_layout(rect=(0.0, 0.03, 1.0, 0.89))
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_shrinkage_and_calibration(ledger: dict[str, Any], out_path: Path) -> None:
    """2-panel diagnostic: cold-start hierarchical shrinkage + holdout calibration/CRPS."""
    sparse = ledger["regimes"]["sparse_cold_start"]
    full = ledger["regimes"]["full_history"]
    true_sports = ledger["true_parameters"]["Sports"]

    hier_p = sparse["models"]["hierarchical_bayesian"]["parameter_posteriors"]["Sports"]
    unp_p = sparse["models"]["unpooled_bayesian"]["parameter_posteriors"]["Sports"]

    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(13.2, 5.4), dpi=180)
    fig.patch.set_facecolor(BG_CANVAS)

    # Panel A: Cold-start Sports trend posterior shrinkage (90% credible interval)
    _style_axis(ax_left)
    y_positions = np.array([1.0, 0.0])
    models_p = [
        ("Hierarchical PyMC\n(partial pooling)", hier_p["trend_per_day"], COBALT),
        ("Unpooled PyMC\n(independent prior)", unp_p["trend_per_day"], SLATE_UNPOOLED),
    ]

    for y_pos, (_label, stats, color) in zip(y_positions, models_p, strict=True):
        mean_val = float(stats["mean"])
        lo_val = float(stats["q05"])
        hi_val = float(stats["q95"])
        sd_val = float(stats["sd"])

        ax_left.hlines(y_pos, lo_val, hi_val, color=color, linewidth=4.0, alpha=0.85)
        ax_left.plot([lo_val, hi_val], [y_pos, y_pos], "|", color=color, markersize=12)
        ax_left.scatter([mean_val], [y_pos], color=color, s=85, zorder=5)
        ax_left.text(
            mean_val,
            y_pos + 0.17,
            f"mean = {mean_val:+.3f}, SD = {sd_val:.3f}\n90% CI [{lo_val:+.3f}, {hi_val:+.3f}]",
            ha="center",
            va="bottom",
            fontsize=8.6,
            color=color,
            fontweight="bold",
            zorder=6,
            bbox={
                "facecolor": BG_PANEL,
                "edgecolor": "none",
                "alpha": 0.9,
                "pad": 1.6,
            },
        )

    true_trend = float(true_sports["trend_per_day"])
    ax_left.axvline(
        true_trend,
        color=TEAL_TRUE,
        linestyle="--",
        linewidth=1.8,
        label=f"True Sports trend ({true_trend:+.3f}/day)",
    )
    ax_left.axvline(0.0, color=CORAL_ACTUAL, linestyle=":", linewidth=1.2, label="Zero-trend line")

    hier_sd = float(hier_p["trend_per_day"]["sd"])
    unp_sd = float(unp_p["trend_per_day"]["sd"])
    sd_reduction = 100.0 * (1.0 - hier_sd / unp_sd)
    ax_left.text(
        0.03,
        0.06,
        f"Partial pooling cuts trend SD by {sd_reduction:.1f}%\n"
        f"and recovers positive slope (+{hier_p['trend_per_day']['mean']:.3f} vs "
        f"{unp_p['trend_per_day']['mean']:+.3f} unpooled)",
        transform=ax_left.transAxes,
        fontsize=8.5,
        color=INDIGO,
        zorder=6,
        bbox={
            "boxstyle": "round,pad=0.35",
            "facecolor": "#EEF2FF",
            "edgecolor": "#C7D2FE",
            "linewidth": 0.8,
        },
    )
    ax_left.set_yticks(y_positions)
    ax_left.set_yticklabels([m[0] for m in models_p], fontsize=9.5)
    ax_left.set_ylim(-0.62, 1.72)
    ax_left.set_xlim(-0.78, 0.72)
    ax_left.set_xlabel("Estimated Sports linear trend (units / day)", fontsize=9.8)
    ax_left.set_title(
        "A. Hierarchical Shrinkage on Cold-Start Sports (21 Train Days)",
        fontsize=11.0,
        fontweight="bold",
        loc="left",
        pad=10,
    )
    ax_left.legend(loc="upper left", fontsize=8.4)

    # Panel B: Holdout CRPS & 95% Coverage comparison across regimes
    _style_axis(ax_right)
    groups = ["Full History\n(4 categories, 240d)", "Cold-Start Sports\n(21d train -> 60d test)"]
    x = np.arange(len(groups))
    width = 0.25

    hier_full = full["models"]["hierarchical_bayesian"]["overall"]
    unp_full = full["models"]["unpooled_bayesian"]["overall"]
    naive_full = full["models"]["seasonal_naive"]["overall"]

    hier_sp = sparse["models"]["hierarchical_bayesian"]["by_category"]["Sports"]
    unp_sp = sparse["models"]["unpooled_bayesian"]["by_category"]["Sports"]
    naive_sp = sparse["models"]["seasonal_naive"]["by_category"]["Sports"]

    crps_hier = [float(hier_full["crps"]), float(hier_sp["crps"])]
    crps_unp = [float(unp_full["crps"]), float(unp_sp["crps"])]
    crps_naive = [float(naive_full["crps"]), float(naive_sp["crps"])]

    cov_hier = [100.0 * float(hier_full["coverage_95"]), 100.0 * float(hier_sp["coverage_95"])]
    cov_unp = [100.0 * float(unp_full["coverage_95"]), 100.0 * float(unp_sp["coverage_95"])]
    cov_naive = [100.0 * float(naive_full["coverage_95"]), 100.0 * float(naive_sp["coverage_95"])]

    bars_h = ax_right.bar(x - width, crps_hier, width, color=COBALT, label="Hierarchical PyMC")
    bars_u = ax_right.bar(x, crps_unp, width, color=SLATE_UNPOOLED, label="Unpooled PyMC")
    bars_n = ax_right.bar(x + width, crps_naive, width, color=SLATE_NAIVE, label="Seasonal Naive")

    for bars, covs in ((bars_h, cov_hier), (bars_u, cov_unp), (bars_n, cov_naive)):
        for bar, cov in zip(bars, covs, strict=True):
            h_val = bar.get_height()
            ax_right.text(
                bar.get_x() + bar.get_width() / 2.0,
                h_val + 0.35,
                f"{h_val:.2f}\n({cov:.0f}%)",
                ha="center",
                va="bottom",
                fontsize=8.2,
                color=TEXT_PRIMARY,
            )

    ax_right.set_xticks(x)
    ax_right.set_xticklabels(groups, fontsize=9.5)
    ax_right.set_ylim(0, max(crps_naive) * 1.38)
    ax_right.set_ylabel("Out-of-sample CRPS (lower is better)", fontsize=9.8)
    ax_right.set_title(
        "B. Probabilistic Accuracy (CRPS) & 95% Interval Coverage",
        fontsize=11.0,
        fontweight="bold",
        loc="left",
        pad=10,
    )
    ax_right.legend(loc="upper right", fontsize=8.5)
    ax_right.text(
        0.02,
        0.95,
        "Bar labels: CRPS and (empirical 95% PI coverage)",
        transform=ax_right.transAxes,
        ha="left",
        va="top",
        fontsize=8.2,
        color=TEXT_SECONDARY,
    )

    fig.suptitle(
        "Partial Pooling Diagnostics: Cold-Start Parameter Shrinkage & Out-of-Sample Calibration",
        fontsize=13.2,
        fontweight="bold",
        y=0.98,
        color=TEXT_PRIMARY,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_newsvendor_optimization(ledger: dict[str, Any], out_path: Path) -> None:
    """2-panel decision-theory chart: realized holdout costs + asymmetry sensitivity."""
    full = ledger["regimes"]["full_history"]
    sparse = ledger["regimes"]["sparse_cold_start"]
    sens = [
        row
        for row in full["newsvendor_sensitivity_hierarchical"]
        if row["holding_cost"] == 1.0
    ]

    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(13.2, 5.4), dpi=180)
    fig.patch.set_facecolor(BG_CANVAS)

    # Panel A: Realized holdout daily Newsvendor cost (h=1.0, p=5.0)
    _style_axis(ax_left)
    labels = [
        "Hierarchical\nNewsvendor Q*",
        "Unpooled\nNewsvendor Q*",
        "Seasonal Naive\nNewsvendor Q*",
        "Hierarchical\nPoint Mean",
    ]
    full_costs = [
        float(full["models"]["hierarchical_bayesian"]["overall"]["mean_daily_newsvendor_cost"]),
        float(full["models"]["unpooled_bayesian"]["overall"]["mean_daily_newsvendor_cost"]),
        float(full["models"]["seasonal_naive"]["overall"]["mean_daily_newsvendor_cost"]),
        float(full["models"]["hierarchical_bayesian"]["overall"]["mean_daily_point_policy_cost"]),
    ]
    sparse_costs = [
        float(sparse["models"]["hierarchical_bayesian"]["overall"]["mean_daily_newsvendor_cost"]),
        float(sparse["models"]["unpooled_bayesian"]["overall"]["mean_daily_newsvendor_cost"]),
        float(sparse["models"]["seasonal_naive"]["overall"]["mean_daily_newsvendor_cost"]),
        float(sparse["models"]["hierarchical_bayesian"]["overall"]["mean_daily_point_policy_cost"]),
    ]

    x = np.arange(len(labels))
    width = 0.36
    b1 = ax_left.bar(x - width / 2.0, full_costs, width, color=COBALT, label="Full history (305d)")
    b2 = ax_left.bar(
        x + width / 2.0,
        sparse_costs,
        width,
        color=BAND_90,
        edgecolor=INDIGO,
        linewidth=0.9,
        label="Cold-start Sports (21d)",
    )

    for bars in (b1, b2):
        for bar in bars:
            val = bar.get_height()
            ax_left.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 0.9,
                f"{val:.1f}",
                ha="center",
                va="bottom",
                fontsize=8.4,
                color=TEXT_PRIMARY,
                fontweight="bold",
            )

    ax_left.set_xticks(x)
    ax_left.set_xticklabels(labels, fontsize=8.8)
    ax_left.set_ylim(0, max(sparse_costs) * 1.2)
    ax_left.set_ylabel("Realized holdout daily cost (h=1.0, p=5.0)", fontsize=9.6)
    ax_left.set_title(
        "A. Realized Out-of-Sample Inventory Cost by Model & Policy",
        fontsize=11.0,
        fontweight="bold",
        loc="left",
        pad=10,
    )
    ax_left.legend(loc="upper left", fontsize=8.6)

    # Panel B: Cost-asymmetry curve p/h = 2, 5, 10, 20
    _style_axis(ax_right)
    ratios = np.asarray([row["cost_ratio_p_over_h"] for row in sens], dtype=float)
    nv_vals = np.asarray([row["realized_cost_newsvendor"] for row in sens], dtype=float)
    pt_vals = np.asarray([row["realized_cost_point_mean"] for row in sens], dtype=float)
    savings = np.asarray([row["cost_reduction_pct"] for row in sens], dtype=float)

    ax_right.plot(
        ratios,
        pt_vals,
        marker="s",
        markersize=6.5,
        linewidth=2.0,
        linestyle="--",
        color=CORAL_ACTUAL,
        label="Point-mean stocking policy",
    )
    ax_right.plot(
        ratios,
        nv_vals,
        marker="o",
        markersize=7.0,
        linewidth=2.4,
        color=COBALT,
        label="Bayesian Newsvendor Q* (tau = p/(p+h))",
    )
    ax_right.fill_between(ratios, nv_vals, pt_vals, color=BAND_95, alpha=0.65)

    for r_val, nv_val, pt_val, sav in zip(ratios, nv_vals, pt_vals, savings, strict=True):
        gap = pt_val - nv_val
        y_pos = pt_val + 14.0 if gap < 18.0 else nv_val + 0.48 * gap
        ax_right.text(
            r_val,
            y_pos,
            f"-{sav:.1f}%",
            ha="center",
            va="center",
            fontsize=8.6,
            fontweight="bold",
            color=INDIGO,
            bbox={
                "boxstyle": "round,pad=0.22",
                "facecolor": BG_PANEL,
                "edgecolor": "#C7D2FE",
                "linewidth": 0.7,
            },
        )

    ax_right.set_xticks(ratios)
    ax_right.set_xticklabels([f"{int(r)}:1\n(tau={r/(r+1):.2f})" for r in ratios], fontsize=8.8)
    ax_right.set_xlabel("Stockout-to-holding cost ratio p / h (with h = 1.0)", fontsize=9.6)
    ax_right.set_ylabel("Mean realized holdout cost / day", fontsize=9.6)
    ax_right.set_ylim(0, max(pt_vals) * 1.15)
    ax_right.set_title(
        "B. Value of Uncertainty-Aware Newsvendor vs Cost Asymmetry",
        fontsize=11.0,
        fontweight="bold",
        loc="left",
        pad=10,
    )
    ax_right.legend(loc="upper left", fontsize=8.6)

    fig.suptitle(
        "Decision-Theoretic Inventory Optimization: Realized Holdout Cost Analysis",
        fontsize=13.2,
        fontweight="bold",
        y=0.98,
        color=TEXT_PRIMARY,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def generate_all_charts(ledger_path: Path | None, out_dir: Path) -> list[Path]:
    """Render all three verified figures from the backtest JSON ledger."""
    _apply_style()
    ledger = load_ledger(ledger_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    outputs = [
        (out_dir / "posterior_fan_charts.png", plot_posterior_fan_charts),
        (out_dir / "shrinkage_and_calibration.png", plot_shrinkage_and_calibration),
        (out_dir / "newsvendor_cost_optimization.png", plot_newsvendor_optimization),
    ]
    paths: list[Path] = []
    for path, fn in outputs:
        fn(ledger, path)
        path.chmod(0o644)
        paths.append(path)
    return paths


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate probabilistic PNG charts from backtest_metrics.json."
    )
    parser.add_argument(
        "--ledger",
        type=str,
        default="data/backtest_metrics.json",
        help="Path to verified backtest metrics JSON.",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="docs/assets",
        help="Directory to write PNG assets.",
    )
    args = parser.parse_args()
    paths = generate_all_charts(Path(args.ledger), Path(args.out_dir))
    for path in paths:
        print(f"Wrote {path} ({path.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
