"""Deterministic unit tests for synthetic panel generation and temporal splits."""

from __future__ import annotations

import numpy as np
import pytest

from bayesian_demand.data import (
    DEFAULT_CATEGORIES,
    generate_demand_data,
    make_temporal_split,
    seasonal_features,
)


def test_generate_demand_data_reproducible_and_valid() -> None:
    ds1 = generate_demand_data(n_days=365, seed=42)
    ds2 = generate_demand_data(n_days=365, seed=42)
    ds3 = generate_demand_data(n_days=365, seed=99)

    assert len(ds1.frame) == 365 * len(DEFAULT_CATEGORIES)
    assert list(ds1.frame.columns) == ["day", "category", "category_id", "true_mean", "demand"]
    assert (ds1.frame["demand"] >= 1.0).all()
    assert ds1.frame.equals(ds2.frame)
    assert not ds1.frame["demand"].equals(ds3.frame["demand"])


def test_seasonal_features_periodicity() -> None:
    days = np.array([0.0, 7.0, 30.0, 210.0])
    weekly, monthly = seasonal_features(days)
    np.testing.assert_allclose(weekly[[0, 1, 3]], 0.0, atol=1e-12)
    np.testing.assert_allclose(monthly[[0, 2, 3]], 0.0, atol=1e-12)


def test_full_temporal_split_has_zero_lookahead() -> None:
    ds = generate_demand_data(n_days=365, seed=42)
    split = make_temporal_split(ds.frame, train_days=305)

    assert split.name == "full_history"
    assert split.train_end_day == 304
    assert split.test_start_day == 305
    assert split.test_end_day == 364
    assert int(split.train["day"].max()) < int(split.test["day"].min())
    assert len(split.train) == 305 * 4
    assert len(split.test) == 60 * 4


def test_sparse_cold_start_split_truncates_only_target_category() -> None:
    ds = generate_demand_data(n_days=365, seed=42)
    split = make_temporal_split(
        ds.frame,
        train_days=305,
        sparse_category="Sports",
        sparse_train_days=21,
    )

    assert split.name == "sparse_cold_start"
    assert split.sparse_category == "Sports"
    assert split.sparse_train_days == 21
    assert int(split.train["day"].max()) == 304
    assert int(split.test["day"].min()) == 305

    counts = split.train.groupby("category")["day"].count().to_dict()
    assert counts == {"Electronics": 305, "Clothing": 305, "Home": 305, "Sports": 21}
    sports_days = split.train.loc[split.train["category"] == "Sports", "day"]
    assert int(sports_days.min()) == 284
    assert int(sports_days.max()) == 304
    assert len(split.test) == 60 * 4


def test_invalid_generation_and_split_args_raise() -> None:
    with pytest.raises(ValueError, match="n_days"):
        generate_demand_data(n_days=10)

    ds = generate_demand_data(n_days=60, seed=1)
    with pytest.raises(ValueError, match="train_days"):
        make_temporal_split(ds.frame, train_days=10)
    with pytest.raises(ValueError, match="Unknown sparse_category"):
        make_temporal_split(
            ds.frame, train_days=45, sparse_category="Books", sparse_train_days=14
        )
    with pytest.raises(ValueError, match="sparse_train_days"):
        make_temporal_split(
            ds.frame, train_days=45, sparse_category="Sports", sparse_train_days=3
        )
