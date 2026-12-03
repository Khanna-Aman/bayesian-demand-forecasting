"""Controlled synthetic retail demand benchmark and temporal holdout splits."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class CategorySpec:
    """Ground-truth data generating parameters for a single retail category."""

    name: str
    baseline: float
    trend_per_day: float
    weekly_amplitude: float
    monthly_amplitude: float
    noise_std: float


DEFAULT_CATEGORIES: tuple[CategorySpec, ...] = (
    CategorySpec(
        name="Electronics",
        baseline=150.0,
        trend_per_day=0.15,
        weekly_amplitude=40.0,
        monthly_amplitude=20.0,
        noise_std=20.0,
    ),
    CategorySpec(
        name="Clothing",
        baseline=200.0,
        trend_per_day=0.10,
        weekly_amplitude=60.0,
        monthly_amplitude=30.0,
        noise_std=25.0,
    ),
    CategorySpec(
        name="Home",
        baseline=100.0,
        trend_per_day=0.08,
        weekly_amplitude=30.0,
        monthly_amplitude=15.0,
        noise_std=15.0,
    ),
    CategorySpec(
        name="Sports",
        baseline=80.0,
        trend_per_day=0.12,
        weekly_amplitude=25.0,
        monthly_amplitude=12.5,
        noise_std=12.0,
    ),
)


@dataclass(frozen=True)
class DemandDataset:
    """Generated synthetic demand panel and its ground-truth specification."""

    frame: pd.DataFrame
    categories: tuple[CategorySpec, ...]
    n_days: int
    seed: int

    def true_params_dict(self) -> dict[str, dict[str, Any]]:
        """Return category-indexed ground-truth parameters for diagnostics."""
        return {spec.name: asdict(spec) for spec in self.categories}


@dataclass(frozen=True)
class TemporalSplit:
    """Strict chronological train/test split with optional cold-start truncation."""

    name: str
    train: pd.DataFrame
    test: pd.DataFrame
    train_end_day: int
    test_start_day: int
    test_end_day: int
    sparse_category: str | None = None
    sparse_train_days: int | None = None


def seasonal_features(days: np.ndarray[Any, np.dtype[np.float64]]) -> tuple[
    np.ndarray[Any, np.dtype[np.float64]],
    np.ndarray[Any, np.dtype[np.float64]],
]:
    """Compute weekly (7-day) and monthly (30-day) sinusoidal seasonal bases."""
    day_arr = np.asarray(days, dtype=np.float64)
    weekly = np.sin(2.0 * np.pi * day_arr / 7.0)
    monthly = np.sin(2.0 * np.pi * day_arr / 30.0)
    return weekly, monthly


def generate_demand_data(
    n_days: int = 365,
    categories: tuple[CategorySpec, ...] = DEFAULT_CATEGORIES,
    seed: int = 42,
) -> DemandDataset:
    """Generate a reproducible 4-category synthetic daily retail demand panel.

    Each category follows an additive structural demand signal:
        mu_{i,t} = baseline_i + trend_i * t
                   + weekly_amp_i * sin(2*pi*t/7)
                   + monthly_amp_i * sin(2*pi*t/30)
        y_{i,t}  = max(Normal(mu_{i,t}, noise_std_i), 1.0)
    """
    if n_days < 30:
        raise ValueError(f"n_days must be at least 30, got {n_days}")
    if len(categories) < 2:
        raise ValueError("categories must contain at least 2 entries for hierarchical pooling")

    rng = np.random.default_rng(seed)
    days = np.arange(n_days, dtype=np.float64)
    weekly_sin, monthly_sin = seasonal_features(days)

    rows: list[dict[str, Any]] = []
    for cat_id, spec in enumerate(categories):
        if spec.noise_std <= 0.0:
            raise ValueError(f"noise_std must be positive for category {spec.name}")
        mu = (
            spec.baseline
            + spec.trend_per_day * days
            + spec.weekly_amplitude * weekly_sin
            + spec.monthly_amplitude * monthly_sin
        )
        observed = np.maximum(rng.normal(loc=mu, scale=spec.noise_std), 1.0)
        for day_idx in range(n_days):
            rows.append(
                {
                    "day": int(day_idx),
                    "category": spec.name,
                    "category_id": int(cat_id),
                    "true_mean": float(mu[day_idx]),
                    "demand": float(observed[day_idx]),
                }
            )

    frame = (
        pd.DataFrame(rows)
        .sort_values(["day", "category_id"], kind="mergesort")
        .reset_index(drop=True)
    )
    return DemandDataset(frame=frame, categories=categories, n_days=n_days, seed=seed)


def make_temporal_split(
    frame: pd.DataFrame,
    train_days: int = 305,
    sparse_category: str | None = None,
    sparse_train_days: int | None = None,
    name: str | None = None,
) -> TemporalSplit:
    """Create a strict temporal holdout split with zero lookahead leakage.

    Training covers days [0, train_days - 1] and holdout covers days [train_days, max_day].
    If sparse_category and sparse_train_days are provided, that category keeps only
    the most recent `sparse_train_days` days inside the training window while all
    other categories retain full history.
    """
    max_day = int(frame["day"].max())
    if train_days <= 14 or train_days > max_day:
        raise ValueError(
            f"train_days must satisfy 14 < train_days <= {max_day}, got {train_days}"
        )

    train_df = frame.loc[frame["day"] < train_days].copy()
    test_df = frame.loc[frame["day"] >= train_days].copy()

    if sparse_category is not None:
        if sparse_train_days is None or sparse_train_days < 7 or sparse_train_days >= train_days:
            raise ValueError(
                "sparse_train_days must satisfy 7 <= sparse_train_days < train_days "
                f"when sparse_category is set; got {sparse_train_days}"
            )
        known_categories = set(frame["category"].unique())
        if sparse_category not in known_categories:
            expected = sorted(known_categories)
            raise ValueError(
                f"Unknown sparse_category '{sparse_category}'. Expected one of {expected}"
            )
        cutoff_day = train_days - sparse_train_days
        keep_mask = (train_df["category"] != sparse_category) | (train_df["day"] >= cutoff_day)
        train_df = train_df.loc[keep_mask].copy()

    split_name = name or ("sparse_cold_start" if sparse_category else "full_history")
    return TemporalSplit(
        name=split_name,
        train=train_df.reset_index(drop=True),
        test=test_df.reset_index(drop=True),
        train_end_day=train_days - 1,
        test_start_day=train_days,
        test_end_day=max_day,
        sparse_category=sparse_category,
        sparse_train_days=sparse_train_days,
    )
