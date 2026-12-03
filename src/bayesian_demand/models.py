"""Bayesian Hierarchical, Unpooled PyMC, and Seasonal Naive forecasting models."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import arviz as az
import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt

from bayesian_demand.data import seasonal_features


@dataclass(frozen=True)
class MCMCConfig:
    """Configuration for PyMC NUTS Hamiltonian Monte Carlo sampling."""

    draws: int = 1000
    tune: int = 1000
    chains: int = 4
    cores: int = 1
    target_accept: float = 0.95
    random_seed: int = 42


@dataclass(frozen=True)
class MCMCDiagnostics:
    """Full-model MCMC convergence and effective sample size diagnostics."""

    chains: int
    draws_per_chain: int
    total_draws: int
    n_parameters: int
    max_rhat: float
    min_ess_bulk: float
    min_ess_tail: float
    n_divergences: int
    converged: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize diagnostics to a JSON-friendly dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class ParameterSummary:
    """Posterior summary for a category-level parameter on its natural daily scale."""

    mean: float
    sd: float
    q05: float
    q95: float

    def to_dict(self) -> dict[str, float]:
        """Serialize summary to plain floats."""
        return asdict(self)


def _extract_posterior_array(idata: Any, var_name: str) -> np.ndarray[Any, np.dtype[np.float64]]:
    """Extract posterior samples flattened over (chain, draw) for ArviZ 0.x and 1.x."""
    posterior = idata["posterior"]
    values = np.asarray(posterior[var_name], dtype=np.float64)
    # Leading axes are (chain, draw, ...)
    if values.ndim < 2:
        raise ValueError(f"Unexpected posterior array shape {values.shape} for {var_name}")
    flat_draws = values.shape[0] * values.shape[1]
    return values.reshape((flat_draws,) + values.shape[2:])


def extract_mcmc_diagnostics(
    idata: Any,
    var_names: list[str] | None = None,
    rhat_threshold: float = 1.01,
    min_ess_threshold: float = 400.0,
) -> MCMCDiagnostics:
    """Compute convergence diagnostics across all named (or all posterior) parameters."""
    posterior = idata["posterior"]
    chosen_vars = var_names if var_names is not None else list(posterior.data_vars)
    summary_df = az.summary(idata, var_names=chosen_vars)

    rhat_values = pd.to_numeric(summary_df["r_hat"], errors="coerce").dropna()
    ess_bulk_col = "ess_bulk" if "ess_bulk" in summary_df.columns else "n_eff"
    ess_bulk_values = pd.to_numeric(summary_df[ess_bulk_col], errors="coerce").dropna()
    ess_tail_values = (
        pd.to_numeric(summary_df["ess_tail"], errors="coerce").dropna()
        if "ess_tail" in summary_df.columns
        else ess_bulk_values
    )

    sample_stats = idata["sample_stats"]
    diverging = np.asarray(sample_stats["diverging"], dtype=np.int64)
    n_divergences = int(diverging.sum())

    first_var = next(iter(posterior.data_vars))
    first_shape = np.asarray(posterior[first_var]).shape
    chains = int(first_shape[0])
    draws_per_chain = int(first_shape[1])

    max_rhat = float(rhat_values.max()) if len(rhat_values) else float("nan")
    min_ess_bulk = float(ess_bulk_values.min()) if len(ess_bulk_values) else 0.0
    min_ess_tail = float(ess_tail_values.min()) if len(ess_tail_values) else 0.0

    converged = bool(
        np.isfinite(max_rhat)
        and max_rhat <= rhat_threshold
        and min_ess_bulk >= min_ess_threshold
        and min_ess_tail >= min_ess_threshold
        and n_divergences == 0
    )

    return MCMCDiagnostics(
        chains=chains,
        draws_per_chain=draws_per_chain,
        total_draws=chains * draws_per_chain,
        n_parameters=int(len(summary_df)),
        max_rhat=max_rhat,
        min_ess_bulk=min_ess_bulk,
        min_ess_tail=min_ess_tail,
        n_divergences=n_divergences,
        converged=converged,
    )


class _BasePyMCDemandModel:
    """Shared training-scaling, sampling, prediction, and parameter summary logic."""

    model_name: str = "base"

    def __init__(self, n_categories: int, category_names: tuple[str, ...]) -> None:
        self.n_categories = n_categories
        self.category_names = category_names
        self.t_mean_: float = 0.0
        self.t_std_: float = 1.0
        self.idata_: Any = None
        self.diagnostics_: MCMCDiagnostics | None = None

    def _fit_time_scaler(self, train_df: pd.DataFrame) -> np.ndarray[Any, np.dtype[np.float64]]:
        days = np.asarray(train_df["day"].to_numpy(), dtype=np.float64)
        self.t_mean_ = float(np.mean(days))
        std = float(np.std(days))
        self.t_std_ = std if std > 1e-8 else 1.0
        return (days - self.t_mean_) / self.t_std_

    def _transform_time(self, days: np.ndarray[Any, np.dtype[np.float64]]) -> np.ndarray[
        Any, np.dtype[np.float64]
    ]:
        return (np.asarray(days, dtype=np.float64) - self.t_mean_) / self.t_std_

    def build_model(self, train_df: pd.DataFrame) -> pm.Model:
        """Build the PyMC probabilistic graphical model from training observations."""
        raise NotImplementedError

    def _diagnostic_var_names(self) -> list[str]:
        raise NotImplementedError

    def sample_prior_predictive(
        self,
        train_df: pd.DataFrame,
        draws: int = 32,
        random_seed: int = 42,
    ) -> np.ndarray[Any, np.dtype[np.float64]]:
        """Draw prior predictive samples for fast CI model-graph verification."""
        model = self.build_model(train_df)
        with model:
            prior = pm.sample_prior_predictive(draws=draws, random_seed=random_seed)
        y_prior = np.asarray(prior["prior_predictive"]["y"], dtype=np.float64)
        return y_prior.reshape((-1, y_prior.shape[-1]))

    def fit(self, train_df: pd.DataFrame, config: MCMCConfig | None = None) -> MCMCDiagnostics:
        """Run NUTS MCMC inference on training observations and compute diagnostics."""
        cfg = config or MCMCConfig()
        model = self.build_model(train_df)
        with model:
            self.idata_ = pm.sample(
                draws=cfg.draws,
                tune=cfg.tune,
                chains=cfg.chains,
                cores=cfg.cores,
                target_accept=cfg.target_accept,
                random_seed=cfg.random_seed,
                progressbar=False,
                return_inferencedata=True,
            )
        self.diagnostics_ = extract_mcmc_diagnostics(
            self.idata_, var_names=self._diagnostic_var_names()
        )
        return self.diagnostics_

    def predict_draws(
        self,
        future_df: pd.DataFrame,
        seed: int = 42,
    ) -> np.ndarray[Any, np.dtype[np.float64]]:
        """Generate posterior predictive draws of shape (n_draws, len(future_df))."""
        if self.idata_ is None:
            raise RuntimeError("Model must be fit before calling predict_draws")

        alpha = _extract_posterior_array(self.idata_, "alpha")
        beta = _extract_posterior_array(self.idata_, "beta")
        gamma = _extract_posterior_array(self.idata_, "gamma")
        delta = _extract_posterior_array(self.idata_, "delta")
        sigma = _extract_posterior_array(self.idata_, "sigma")

        days = np.asarray(future_df["day"].to_numpy(), dtype=np.float64)
        t_z = self._transform_time(days)
        weekly_sin, monthly_sin = seasonal_features(days)
        cat_ids = np.asarray(future_df["category_id"].to_numpy(), dtype=np.int64)

        mu = (
            alpha[:, cat_ids]
            + beta[:, cat_ids] * t_z[None, :]
            + gamma[:, cat_ids] * weekly_sin[None, :]
            + delta[:, cat_ids] * monthly_sin[None, :]
        )
        obs_sigma = sigma[:, cat_ids]

        rng = np.random.default_rng(seed)
        draws = rng.normal(loc=mu, scale=obs_sigma)
        return np.asarray(np.maximum(draws, 1.0), dtype=np.float64)

    def natural_parameter_summaries(self) -> dict[str, dict[str, dict[str, float]]]:
        """Return posterior summaries on the natural daily scale for every category."""
        if self.idata_ is None:
            raise RuntimeError("Model must be fit before calling natural_parameter_summaries")

        alpha_z = _extract_posterior_array(self.idata_, "alpha")
        beta_z = _extract_posterior_array(self.idata_, "beta")
        gamma = _extract_posterior_array(self.idata_, "gamma")
        delta = _extract_posterior_array(self.idata_, "delta")
        sigma = _extract_posterior_array(self.idata_, "sigma")

        trend_per_day = beta_z / self.t_std_
        baseline_day0 = alpha_z - trend_per_day * self.t_mean_

        param_arrays = {
            "baseline": baseline_day0,
            "trend_per_day": trend_per_day,
            "weekly_amplitude": gamma,
            "monthly_amplitude": delta,
            "noise_std": sigma,
        }

        output: dict[str, dict[str, dict[str, float]]] = {}
        for cat_idx, cat_name in enumerate(self.category_names):
            cat_summary: dict[str, dict[str, float]] = {}
            for param_name, arr in param_arrays.items():
                samples = arr[:, cat_idx]
                q05, q95 = np.quantile(samples, [0.05, 0.95])
                cat_summary[param_name] = ParameterSummary(
                    mean=float(np.mean(samples)),
                    sd=float(np.std(samples)),
                    q05=float(q05),
                    q95=float(q95),
                ).to_dict()
            output[cat_name] = cat_summary
        return output


class HierarchicalBayesianModel(_BasePyMCDemandModel):
    """Non-centered hierarchical Bayesian demand model with partial pooling across categories."""

    model_name = "hierarchical_bayesian"

    def build_model(self, train_df: pd.DataFrame) -> pm.Model:
        """Build the non-centered hierarchical PyMC model."""
        t_z = self._fit_time_scaler(train_df)
        days = np.asarray(train_df["day"].to_numpy(), dtype=np.float64)
        weekly_sin, monthly_sin = seasonal_features(days)
        cat_ids = np.asarray(train_df["category_id"].to_numpy(), dtype=np.int64)
        demand = np.asarray(train_df["demand"].to_numpy(), dtype=np.float64)

        coords = {"category": list(self.category_names)}
        with pm.Model(coords=coords) as model:
            # Global hyperpriors across categories
            mu_alpha = pm.Normal("mu_alpha", mu=150.0, sigma=60.0)
            sigma_alpha = pm.HalfNormal("sigma_alpha", sigma=60.0)

            mu_beta = pm.Normal("mu_beta", mu=10.0, sigma=15.0)
            sigma_beta = pm.HalfNormal("sigma_beta", sigma=10.0)

            mu_gamma = pm.Normal("mu_gamma", mu=35.0, sigma=25.0)
            sigma_gamma = pm.HalfNormal("sigma_gamma", sigma=25.0)

            mu_delta = pm.Normal("mu_delta", mu=18.0, sigma=15.0)
            sigma_delta = pm.HalfNormal("sigma_delta", sigma=15.0)

            mu_log_sigma = pm.Normal("mu_log_sigma", mu=float(np.log(18.0)), sigma=0.5)
            sigma_log_sigma = pm.HalfNormal("sigma_log_sigma", sigma=0.4)

            # Non-centered category offsets (avoids Neal's funnel in sparse categories)
            alpha_offset = pm.Normal("alpha_offset", mu=0.0, sigma=1.0, dims="category")
            beta_offset = pm.Normal("beta_offset", mu=0.0, sigma=1.0, dims="category")
            gamma_offset = pm.Normal("gamma_offset", mu=0.0, sigma=1.0, dims="category")
            delta_offset = pm.Normal("delta_offset", mu=0.0, sigma=1.0, dims="category")
            log_sigma_offset = pm.Normal("log_sigma_offset", mu=0.0, sigma=1.0, dims="category")

            alpha = pm.Deterministic(
                "alpha", mu_alpha + sigma_alpha * alpha_offset, dims="category"
            )
            beta = pm.Deterministic("beta", mu_beta + sigma_beta * beta_offset, dims="category")
            gamma = pm.Deterministic(
                "gamma", mu_gamma + sigma_gamma * gamma_offset, dims="category"
            )
            delta = pm.Deterministic(
                "delta", mu_delta + sigma_delta * delta_offset, dims="category"
            )
            sigma = pm.Deterministic(
                "sigma",
                pt.exp(mu_log_sigma + sigma_log_sigma * log_sigma_offset),
                dims="category",
            )

            mu = (
                alpha[cat_ids]
                + beta[cat_ids] * t_z
                + gamma[cat_ids] * weekly_sin
                + delta[cat_ids] * monthly_sin
            )
            pm.Normal("y", mu=mu, sigma=sigma[cat_ids], observed=demand)

        return model

    def _diagnostic_var_names(self) -> list[str]:
        return [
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
            "alpha",
            "beta",
            "gamma",
            "delta",
            "sigma",
        ]


class UnpooledBayesianModel(_BasePyMCDemandModel):
    """Independent per-category Bayesian baseline with zero cross-category pooling."""

    model_name = "unpooled_bayesian"

    def build_model(self, train_df: pd.DataFrame) -> pm.Model:
        """Build the unpooled PyMC baseline with independent category priors."""
        t_z = self._fit_time_scaler(train_df)
        days = np.asarray(train_df["day"].to_numpy(), dtype=np.float64)
        weekly_sin, monthly_sin = seasonal_features(days)
        cat_ids = np.asarray(train_df["category_id"].to_numpy(), dtype=np.int64)
        demand = np.asarray(train_df["demand"].to_numpy(), dtype=np.float64)

        coords = {"category": list(self.category_names)}
        with pm.Model(coords=coords) as model:
            alpha = pm.Normal("alpha", mu=150.0, sigma=100.0, dims="category")
            beta = pm.Normal("beta", mu=0.0, sigma=60.0, dims="category")
            gamma = pm.Normal("gamma", mu=0.0, sigma=60.0, dims="category")
            delta = pm.Normal("delta", mu=0.0, sigma=60.0, dims="category")
            sigma = pm.HalfNormal("sigma", sigma=50.0, dims="category")

            mu = (
                alpha[cat_ids]
                + beta[cat_ids] * t_z
                + gamma[cat_ids] * weekly_sin
                + delta[cat_ids] * monthly_sin
            )
            pm.Normal("y", mu=mu, sigma=sigma[cat_ids], observed=demand)

        return model

    def _diagnostic_var_names(self) -> list[str]:
        return ["alpha", "beta", "gamma", "delta", "sigma"]


class SeasonalNaiveModel:
    """Non-parametric 7-day seasonal naive baseline with empirical residual draws."""

    model_name = "seasonal_naive"

    def __init__(self, season_period: int = 7, trailing_window_days: int = 28) -> None:
        if season_period < 2:
            raise ValueError(f"season_period must be >= 2, got {season_period}")
        self.season_period = season_period
        self.trailing_window_days = trailing_window_days
        self._dow_means: dict[int, np.ndarray[Any, np.dtype[np.float64]]] = {}
        self._residuals: dict[int, np.ndarray[Any, np.dtype[np.float64]]] = {}

    def fit(self, train_df: pd.DataFrame) -> SeasonalNaiveModel:
        """Fit per-category day-of-week averages and empirical lag residuals."""
        self._dow_means.clear()
        self._residuals.clear()

        for cat_id_raw, group in train_df.groupby("category_id"):
            cat_id = int(str(cat_id_raw))
            ordered = group.sort_values("day")
            recent = ordered.tail(self.trailing_window_days)
            recent_days = np.asarray(recent["day"].to_numpy(), dtype=np.int64)
            recent_demand = np.asarray(recent["demand"].to_numpy(), dtype=np.float64)

            overall_mean = float(np.mean(recent_demand))
            dow_means = np.full(self.season_period, overall_mean, dtype=np.float64)
            for phase in range(self.season_period):
                phase_vals = recent_demand[recent_days % self.season_period == phase]
                if phase_vals.size > 0:
                    dow_means[phase] = float(np.mean(phase_vals))
            self._dow_means[cat_id] = dow_means

            all_demand = np.asarray(ordered["demand"].to_numpy(), dtype=np.float64)
            if all_demand.size > self.season_period:
                lag_residuals = all_demand[self.season_period :] - all_demand[: -self.season_period]
                # Rescale 1-step seasonal differencing variance (Var(y_t - y_{t-7}) = 2*sigma^2)
                scaled = (lag_residuals - float(np.mean(lag_residuals))) / float(np.sqrt(2.0))
            else:
                fitted = dow_means[recent_days % self.season_period]
                scaled = recent_demand - fitted
            self._residuals[cat_id] = np.asarray(scaled, dtype=np.float64)

        return self

    def predict_draws(
        self,
        future_df: pd.DataFrame,
        n_draws: int = 4000,
        seed: int = 42,
    ) -> np.ndarray[Any, np.dtype[np.float64]]:
        """Sample predictive trajectories via empirical residual bootstrap."""
        if not self._dow_means:
            raise RuntimeError("SeasonalNaiveModel must be fit before predict_draws")

        rng = np.random.default_rng(seed)
        days = np.asarray(future_df["day"].to_numpy(), dtype=np.int64)
        cat_ids = np.asarray(future_df["category_id"].to_numpy(), dtype=np.int64)
        n_obs = len(future_df)
        draws = np.empty((n_draws, n_obs), dtype=np.float64)

        for idx in range(n_obs):
            cid = int(cat_ids[idx])
            phase = int(days[idx] % self.season_period)
            point = self._dow_means[cid][phase]
            resid_pool = self._residuals[cid]
            noise = rng.choice(resid_pool, size=n_draws, replace=True)
            draws[:, idx] = np.maximum(point + noise, 1.0)

        return draws
