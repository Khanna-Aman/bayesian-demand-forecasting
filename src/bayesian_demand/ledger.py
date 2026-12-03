"""Wheel-install-safe loader and schema validator for backtest_metrics.json."""

from __future__ import annotations

import json
from importlib import resources
from pathlib import Path
from typing import Any

LEDGER_FILENAME = "backtest_metrics.json"
REQUIRED_REGIMES = ("full_history", "sparse_cold_start")
REQUIRED_MODELS = ("hierarchical_bayesian", "unpooled_bayesian", "seasonal_naive")


def resolve_default_ledger_path() -> Path | None:
    """Locate a repository-level data/backtest_metrics.json if running from source."""
    candidates = [
        Path.cwd() / "data" / LEDGER_FILENAME,
        Path(__file__).resolve().parents[2] / "data" / LEDGER_FILENAME,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def load_ledger(path: Path | None = None) -> dict[str, Any]:
    """Load the verified backtest ledger from an explicit path, repo data/, or wheel resources."""
    if path is not None:
        if not path.is_file():
            raise FileNotFoundError(f"Ledger file not found: {path}")
        raw = path.read_text(encoding="utf-8")
    else:
        local_path = resolve_default_ledger_path()
        if local_path is not None:
            raw = local_path.read_text(encoding="utf-8")
        else:
            pkg_resource = resources.files("bayesian_demand").joinpath("data", LEDGER_FILENAME)
            if not pkg_resource.is_file():
                raise FileNotFoundError(
                    "Could not locate backtest_metrics.json in ./data/ or installed package data."
                )
            raw = pkg_resource.read_text(encoding="utf-8")

    payload: dict[str, Any] = json.loads(raw)
    validate_ledger(payload)
    return payload


def validate_ledger(payload: dict[str, Any]) -> None:
    """Validate structural integrity and required metrics keys in a backtest ledger."""
    for top_key in ("schema_version", "benchmark_config", "true_parameters", "regimes"):
        if top_key not in payload:
            raise ValueError(f"Ledger missing top-level key: {top_key}")

    regimes = payload["regimes"]
    for regime_name in REQUIRED_REGIMES:
        if regime_name not in regimes:
            raise ValueError(f"Ledger missing regime: {regime_name}")
        models = regimes[regime_name].get("models", {})
        for model_name in REQUIRED_MODELS:
            if model_name not in models:
                raise ValueError(f"Regime '{regime_name}' missing model: {model_name}")
            overall = models[model_name].get("overall", {})
            for metric_key in (
                "mae",
                "rmse",
                "coverage_90",
                "coverage_95",
                "crps",
                "pinball_critical",
                "mean_daily_newsvendor_cost",
            ):
                if metric_key not in overall:
                    raise ValueError(
                        f"Missing metric '{metric_key}' for {regime_name}/{model_name}"
                    )
