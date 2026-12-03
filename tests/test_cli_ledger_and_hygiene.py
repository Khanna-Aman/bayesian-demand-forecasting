"""Ledger integrity, CLI end-to-end tests, wheel fallback lookup, and repo hygiene guards."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from bayesian_demand.cli import main as cli_main
from bayesian_demand.ledger import load_ledger

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_ledger_schema_convergence_and_package_parity() -> None:
    root_ledger = REPO_ROOT / "data" / "backtest_metrics.json"
    pkg_ledger = REPO_ROOT / "src" / "bayesian_demand" / "data" / "backtest_metrics.json"

    assert root_ledger.is_file()
    assert pkg_ledger.is_file()
    assert root_ledger.read_bytes() == pkg_ledger.read_bytes()

    ledger = load_ledger(root_ledger)
    for regime_name in ("full_history", "sparse_cold_start"):
        models = ledger["regimes"][regime_name]["models"]
        for bayes_key in ("hierarchical_bayesian", "unpooled_bayesian"):
            diag = models[bayes_key]["diagnostics"]
            assert diag["converged"] is True
            assert diag["max_rhat"] <= 1.01
            assert diag["min_ess_bulk"] >= 400.0
            assert diag["min_ess_tail"] >= 400.0
            assert diag["n_divergences"] == 0

    # Partial pooling shrinkage & forecast gain on cold-start Sports
    sparse = ledger["regimes"]["sparse_cold_start"]["models"]
    hier_sports = sparse["hierarchical_bayesian"]["by_category"]["Sports"]
    unp_sports = sparse["unpooled_bayesian"]["by_category"]["Sports"]
    naive_sports = sparse["seasonal_naive"]["by_category"]["Sports"]

    assert hier_sports["mae"] < unp_sports["mae"] < naive_sports["mae"]
    assert hier_sports["crps"] < unp_sports["crps"] < naive_sports["crps"]

    hier_trend_sd = sparse["hierarchical_bayesian"]["parameter_posteriors"]["Sports"][
        "trend_per_day"
    ]["sd"]
    unp_trend_sd = sparse["unpooled_bayesian"]["parameter_posteriors"]["Sports"][
        "trend_per_day"
    ]["sd"]
    assert hier_trend_sd < 0.5 * unp_trend_sd


def test_cli_subcommands_work_from_isolated_cwd(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)

    rc = cli_main(["summary", "--regime", "all"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Hierarchical PyMC" in out
    assert "Cold-start category spotlight (Sports" in out

    rc = cli_main(["summary", "--regime", "sparse_cold_start", "--json"])
    assert rc == 0
    parsed_summary = json.loads(capsys.readouterr().out)
    assert "sparse_cold_start" in parsed_summary

    rc = cli_main(
        [
            "optimize",
            "--regime",
            "sparse_cold_start",
            "--category",
            "Sports",
            "--holding-cost",
            "1.0",
            "--penalty-cost",
            "5.0",
            "--json",
        ]
    )
    assert rc == 0
    opt = json.loads(capsys.readouterr().out)
    assert opt["method"] == "exact_posterior_predictive_quantile"
    assert opt["critical_fractile"] == pytest.approx(5.0 / 6.0, abs=1e-4)
    assert opt["cost_reduction_vs_point_pct"] > 30.0

    rc = cli_main(
        [
            "optimize",
            "--regime",
            "full_history",
            "--category",
            "Electronics",
            "--holding-cost",
            "1.0",
            "--penalty-cost",
            "10.0",
            "--json",
        ]
    )
    assert rc == 0
    opt_custom = json.loads(capsys.readouterr().out)
    assert opt_custom["method"] == "normal_approximation_from_pi95"
    assert opt_custom["critical_fractile"] == pytest.approx(10.0 / 11.0, abs=1e-4)

    rc = cli_main(["check-data"])
    assert rc == 0
    data_out = json.loads(capsys.readouterr().out)
    assert data_out["total_rows"] == 1460
    assert data_out["sparse_sports_train_days"] == 21


def test_repo_hygiene_zero_em_dash_and_zero_personal_paths() -> None:
    """Enforce zero em dashes (U+2014) and zero local filesystem path leaks."""
    text_suffixes = {".py", ".md", ".toml", ".yml", ".yaml", ".json", ".ipynb", ".txt"}
    skip_dirs = {".git", ".venv", "__pycache__", ".mypy_cache", ".pytest_cache", ".ruff_cache"}
    forbidden_tokens = ("\u2014", "/Users/", "PROFILE.md", "Aman_Resume")

    offenders: list[str] = []
    for path in REPO_ROOT.rglob("*"):
        if any(part in skip_dirs for part in path.parts):
            continue
        if not path.is_file() or path.suffix not in text_suffixes:
            continue
        # Do not self-flag this test's own literal token tuple
        if path.resolve() == Path(__file__).resolve():
            continue
        content = path.read_text(encoding="utf-8", errors="ignore")
        for token in forbidden_tokens:
            if token in content:
                offenders.append(f"{path.relative_to(REPO_ROOT)} contains {token!r}")

    assert not offenders, "Hygiene violations:\n" + "\n".join(offenders)
