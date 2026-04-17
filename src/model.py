"""PyMC hierarchical model for F1 finish residuals (see PLAN.md)."""

from __future__ import annotations

import logging
from typing import Any

import arviz as az
import numpy as np
import pandas as pd
import pymc as pm

from .features import build_features

logger = logging.getLogger(__name__)

_DEFAULT_DRAWS = 2000
_DEFAULT_TUNE = 1000
_DEFAULT_CHAINS = 2


def fit_hierarchical_model(
    model_df: pd.DataFrame | None = None,
    *,
    draws: int = _DEFAULT_DRAWS,
    tune: int = _DEFAULT_TUNE,
    chains: int = _DEFAULT_CHAINS,
    random_seed: int | None = 42,
) -> dict[str, Any]:
    """Student-t likelihood with driver and team-season ZeroSumNormal effects.

    Parameters
    ----------
    model_df
        Output of :func:`features.build_features` (main frame only). If ``None``,
        builds features from cached FastF1 data.

    Returns
    -------
    dict with keys ``model``, ``trace``, ``driver_coords``, ``team_season_coords``,
    ``model_df`` (the dataframe used for fitting, after dropping invalid rows).
    """
    if model_df is None:
        model_df, _ = build_features()

    df = model_df.copy()
    df = df[np.isfinite(df["finish_residual"])].copy()
    if df.empty:
        raise ValueError("No rows with finite finish_residual to fit.")

    driver_cat = pd.Categorical(df["driver_id"])
    team_cat = pd.Categorical(df["team_season_id"])
    driver_codes = np.asarray(driver_cat.codes, dtype=np.int32)
    team_codes = np.asarray(team_cat.codes, dtype=np.int32)

    driver_coords: dict[str, int] = {
        str(cat): i for i, cat in enumerate(driver_cat.categories)
    }
    team_season_coords: dict[str, int] = {
        str(cat): i for i, cat in enumerate(team_cat.categories)
    }

    drivers = [str(c) for c in driver_cat.categories]
    team_seasons = [str(c) for c in team_cat.categories]

    y = df["finish_residual"].to_numpy(dtype=np.float64)
    dnf = df["dnf_driver_fault"].to_numpy(dtype=np.float64)

    coords = {
        "driver": drivers,
        "team_season": team_seasons,
        "obs_id": np.arange(len(df)),
    }

    with pm.Model(coords=coords) as model:
        sigma_driver = pm.HalfNormal("sigma_driver", sigma=1.0)
        sigma_team = pm.HalfNormal("sigma_team", sigma=1.0)
        driver_effect = pm.ZeroSumNormal(
            "Driver_Effect",
            sigma=sigma_driver,
            dims="driver",
        )
        team_effect = pm.ZeroSumNormal(
            "TeamSeason_Effect",
            sigma=sigma_team,
            dims="team_season",
        )

        nu = pm.Gamma("nu", alpha=4.0, beta=0.5)
        beta_dnf = pm.Normal("beta_dnf", mu=3.0, sigma=1.0)
        alpha = pm.Normal("alpha", mu=0.0, sigma=1.0)
        sigma_obs = pm.HalfNormal("sigma", sigma=1.0)

        mu = (
            alpha
            + driver_effect[driver_codes]
            + team_effect[team_codes]
            + beta_dnf * dnf
        )

        pm.StudentT(
            "y",
            nu=nu,
            mu=mu,
            sigma=sigma_obs,
            observed=y,
            dims="obs_id",
        )

        trace = pm.sample(
            draws=draws,
            tune=tune,
            chains=chains,
            cores=chains,
            random_seed=random_seed,
            return_inferencedata=True,
        )

    return {
        "model": model,
        "trace": trace,
        "driver_coords": driver_coords,
        "team_season_coords": team_season_coords,
        "model_df": df.reset_index(drop=True),
    }


def _print_diagnostics(result: dict[str, Any]) -> None:
    trace = result["trace"]
    summ = az.summary(
        trace,
        var_names=["Driver_Effect", "TeamSeason_Effect"],
    )
    print(summ.to_string())
    print()

    full_summ = az.summary(trace)
    bad = full_summ[full_summ["r_hat"] > 1.05]
    if len(bad) > 0:
        print("R-hat values above 1.05 (all parameters):")
        print(bad[["r_hat"]].to_string())
    else:
        print("No R-hat values above 1.05 (all parameters).")
    print()

    de = trace.posterior["Driver_Effect"].mean(dim=("chain", "draw"))
    driver_names = de.coords["driver"].values
    vals = de.values
    order = np.argsort(vals)
    best_idx = order[:5]
    worst_idx = order[-5:][::-1]

    print("Best 5 drivers (lowest posterior mean Driver_Effect):")
    for i in best_idx:
        print(f"  {driver_names[i]}: {vals[i]:.4f}")
    print()
    print("Worst 5 drivers (highest posterior mean Driver_Effect):")
    for i in worst_idx:
        print(f"  {driver_names[i]}: {vals[i]:.4f}")


if __name__ == "__main__":
    import fastf1

    fastf1.set_log_level("ERROR")
    logging.basicConfig(level=logging.WARNING)
    out = fit_hierarchical_model()
    _print_diagnostics(out)
