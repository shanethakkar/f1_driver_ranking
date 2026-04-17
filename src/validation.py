"""Model validation: R-hat, posterior predictive checks, holdout RMSE (see PLAN.md).

Holdout predictions follow PLAN.md: posterior mean ``Driver_Effect`` + ``TeamSeason_Effect``
only, with 0 when a 2025 driver or team_season was not seen in training (global mean for
zero-sum effects).
"""

from __future__ import annotations

import logging
from pathlib import Path

import arviz as az
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
import pandas as pd
import pymc as pm
import seaborn as sns

from .features import build_features
from .model import fit_hierarchical_model

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

R_HAT_THRESHOLD = 1.05
HOLDOUT_TRAIN_MAX_SEASON = 2024
HOLDOUT_TEST_SEASON = 2025


def _ensure_outputs() -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)


def check_rhat(trace: az.InferenceData) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Full ``arviz.summary`` on the trace; return (full summary, rows with r_hat > 1.05)."""
    summ = az.summary(trace)
    bad = summ[summ["r_hat"] > R_HAT_THRESHOLD].copy()
    return summ, bad


def check_posterior_predictive(
    model: pm.Model,
    trace: az.InferenceData,
    y_obs: np.ndarray,
    path: Path,
) -> az.InferenceData:
    """Run PPC, overlay observed vs posterior predictive residual distributions, save figure."""
    with model:
        idata_pp = pm.sample_posterior_predictive(
            trace,
            model=model,
            random_seed=42,
            return_inferencedata=True,
            extend_inferencedata=False,
            progressbar=False,
        )

    y_obs = np.asarray(y_obs).ravel()
    y_pp = idata_pp.posterior_predictive["y"].values
    flat_pp = y_pp.reshape(-1)
    rng = np.random.default_rng(42)
    n_pp = flat_pp.size
    if n_pp > 5000:
        flat_pp = rng.choice(flat_pp, size=5000, replace=False)

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.kdeplot(y_obs, label="Observed finish_residual", lw=2, ax=ax)
    sns.kdeplot(
        flat_pp,
        label="Posterior predictive",
        lw=2,
        alpha=0.85,
        ax=ax,
        bw_adjust=1.5,
    )
    ax.set_xlim(-20.0, 20.0)
    ax.set_xlabel("finish_residual")
    ax.set_ylabel("Density")
    ax.set_title("Posterior predictive check: residual distribution")
    fig.text(
        0.5,
        0.02,
        "Tails beyond ±20 truncated for display",
        ha="center",
        fontsize=10,
        style="italic",
    )
    ax.legend()
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    fig.savefig(path, dpi=150)
    plt.close(fig)

    return idata_pp


def _holdout_predict_row_plan(
    row: pd.Series,
    trace: az.InferenceData,
) -> float:
    """PLAN.md holdout: posterior mean Driver_Effect + TeamSeason_Effect only; OOF → 0."""
    post = trace.posterior
    de = post["Driver_Effect"].mean(dim=("chain", "draw"))
    te = post["TeamSeason_Effect"].mean(dim=("chain", "draw"))

    did = str(row["driver_id"])
    tid = str(row["team_season_id"])

    if did not in de.coords["driver"].values:
        de_i = 0.0
    else:
        de_i = float(de.sel(driver=did).values)
    if tid not in te.coords["team_season"].values:
        te_i = 0.0
    else:
        te_i = float(te.sel(team_season=tid).values)

    return de_i + te_i


def check_holdout_rmse(
    train_trace: az.InferenceData,
    test_df: pd.DataFrame,
) -> tuple[float, float]:
    """RMSE of PLAN holdout predictor vs residuals; naive RMSE with prediction 0."""
    test_df = test_df[np.isfinite(test_df["finish_residual"])].copy()
    if test_df.empty:
        raise ValueError("No holdout rows with finite finish_residual.")

    pred = test_df.apply(
        lambda r: _holdout_predict_row_plan(r, train_trace),
        axis=1,
    ).to_numpy()
    actual = test_df["finish_residual"].to_numpy()
    rmse = float(np.sqrt(np.mean((actual - pred) ** 2)))
    naive = float(np.sqrt(np.mean(actual**2)))
    return rmse, naive


def run_validation() -> dict:
    """Run all three validation checks; write artifacts under ``outputs/``."""
    _ensure_outputs()

    model_df, _ = build_features()
    model_df = model_df[np.isfinite(model_df["finish_residual"])].copy()

    # --- Full fit: R-hat + PPC (same trace as production-style fit on all seasons) ---
    full_result = fit_hierarchical_model(model_df=model_df)
    full_trace = full_result["trace"]
    full_model = full_result["model"]

    summ, bad_rhat = check_rhat(full_trace)
    rhat_az = az.rhat(full_trace)
    summ_path = OUTPUTS_DIR / "arviz_summary_full.txt"
    summ_path.write_text(summ.to_string(), encoding="utf-8")
    (OUTPUTS_DIR / "arviz_rhat.txt").write_text(str(rhat_az), encoding="utf-8")

    bad_path = OUTPUTS_DIR / "r_hat_above_threshold.txt"
    if len(bad_rhat) > 0:
        bad_path.write_text(bad_rhat.to_string(), encoding="utf-8")
    else:
        bad_path.write_text(
            f"No parameters with r_hat > {R_HAT_THRESHOLD}.\n", encoding="utf-8"
        )

    ppc_path = OUTPUTS_DIR / "posterior_predictive_check.png"
    y_train_obs = full_result["model_df"]["finish_residual"].to_numpy()
    check_posterior_predictive(full_model, full_trace, y_train_obs, ppc_path)

    # --- Holdout: train ≤ 2024, test 2025 ---
    train_df = model_df[model_df["season"] <= HOLDOUT_TRAIN_MAX_SEASON].copy()
    test_df = model_df[model_df["season"] == HOLDOUT_TEST_SEASON].copy()

    train_result = fit_hierarchical_model(model_df=train_df)
    train_trace = train_result["trace"]

    holdout_rmse, naive_rmse = check_holdout_rmse(train_trace, test_df)
    holdout_path = OUTPUTS_DIR / "holdout_rmse.txt"
    beats = holdout_rmse < naive_rmse
    holdout_path.write_text(
        "\n".join(
            [
                f"Holdout season: {HOLDOUT_TEST_SEASON}",
                f"Train seasons: up to {HOLDOUT_TRAIN_MAX_SEASON}",
                f"Model RMSE: {holdout_rmse:.6f}",
                f"Naive RMSE (pred=0): {naive_rmse:.6f}",
                f"Model beats baseline: {beats}",
            ]
        ),
        encoding="utf-8",
    )

    return {
        "summary": summ,
        "bad_rhat": bad_rhat,
        "rhat_az": rhat_az,
        "ppc_path": ppc_path,
        "holdout_rmse": holdout_rmse,
        "naive_rmse": naive_rmse,
        "model_beats_baseline": beats,
    }


def _print_section(title: str) -> None:
    print()
    print("=" * 72)
    print(title)
    print("=" * 72)


if __name__ == "__main__":
    import fastf1

    fastf1.set_log_level("ERROR")
    logging.basicConfig(level=logging.WARNING)

    print("Running validation (loads data, two MCMC fits — may take several minutes)...")
    out = run_validation()

    _print_section("1. R-hat (arviz.summary + arviz.rhat on full trace)")
    bad = out["bad_rhat"]
    if len(bad) > 0:
        print(f"Flagged {len(bad)} parameter(s) with r_hat > {R_HAT_THRESHOLD}:")
        print(bad[["r_hat"]].to_string())
    else:
        print(f"No parameters with r_hat > {R_HAT_THRESHOLD}.")

    _print_section("2. Posterior predictive check")
    print(f"Saved: {out['ppc_path']}")

    _print_section("3. Holdout RMSE (train ≤ 2024, test 2025)")
    print(f"Model RMSE:   {out['holdout_rmse']:.6f}")
    print(f"Naive RMSE:   {out['naive_rmse']:.6f}")
    print(f"Model beats baseline: {out['model_beats_baseline']}")

    _print_section("Final summary")
    print(
        f"• R-hat: {len(bad)} parameter(s) above {R_HAT_THRESHOLD} "
        f"(see outputs/r_hat_above_threshold.txt, outputs/arviz_summary_full.txt, outputs/arviz_rhat.txt)"
    )
    print(f"• PPC figure: {out['ppc_path']}")
    print(
        f"• Holdout: model RMSE = {out['holdout_rmse']:.6f}, naive = {out['naive_rmse']:.6f}, "
        f"better than baseline = {out['model_beats_baseline']}"
    )
    print()
