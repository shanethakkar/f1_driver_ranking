"""Forest plot and team–season heatmap (see PLAN.md)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .model import fit_hierarchical_model

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

MIN_RACES_FOREST = 20
SEASONS = list(range(2014, 2026))


def _parse_team_season_id(team_season_id: str) -> tuple[str, int]:
    """Split ``constructor_id_season`` on the last underscore."""
    s = str(team_season_id)
    constructor, year_str = s.rsplit("_", 1)
    return constructor, int(year_str)


def _canonical_constructor(name: str) -> str:
    """Merge Red Bull–branded names for a single heatmap row."""
    if name == "Red Bull Racing":
        return "Red Bull"
    return name


def _driver_inclusion_lists(
    model_df: pd.DataFrame,
) -> tuple[list[str], list[str]]:
    """Drivers with >= MIN_RACES_FOREST races vs those below."""
    counts = model_df.groupby("driver_id").size()
    included = sorted(counts[counts >= MIN_RACES_FOREST].index.astype(str).tolist())
    excluded = sorted(counts[counts < MIN_RACES_FOREST].index.astype(str).tolist())
    return included, excluded


def plot_driver_rankings_forest(
    result: dict[str, Any],
    path: Path,
) -> None:
    """ArviZ forest plot for Driver_Effect (>= MIN_RACES_FOREST races), median sort, 94% HDI."""
    trace = result["trace"]
    model_df = result["model_df"]

    included, excluded = _driver_inclusion_lists(model_df)

    print("Drivers included in forest plot (>= {} races): {}".format(MIN_RACES_FOREST, included))
    print("Drivers excluded from forest plot (< {} races): {}".format(MIN_RACES_FOREST, excluded))

    if not included:
        raise ValueError("No drivers meet the minimum race count for the forest plot.")

    med = trace.posterior["Driver_Effect"].median(dim=("chain", "draw"))
    inc_set = set(included)
    on_trace = [str(d) for d in med.driver.values if str(d) in inc_set]
    med_inc = med.sel(driver=on_trace)
    sorted_drivers = [
        str(d) for d in med_inc.sortby(med_inc, ascending=True).driver.values
    ]

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    n = len(sorted_drivers)
    figsize = (10, max(6.0, 0.22 * n))

    axes = az.plot_forest(
        trace,
        var_names=["Driver_Effect"],
        kind="forestplot",
        coords={"driver": sorted_drivers},
        combined=True,
        hdi_prob=0.94,
        quartiles=True,
        figsize=figsize,
        legend=False,
    )
    for ax in np.atleast_1d(axes).ravel():
        ax.invert_yaxis()
        current_labels = [t.get_text() for t in ax.get_yticklabels()]
        new_labels = [t.split("[")[-1].rstrip("]") for t in current_labels]
        ax.set_yticklabels(new_labels)
        ax.set_xlabel(
            "Driver Effect (negative = better race performance vs grid expectation)"
        )
    fig = np.atleast_1d(axes).ravel()[0].figure
    fig.suptitle("F1 Driver Rankings: Hybrid Era (2014–2025)", fontsize=14, y=1.01)
    fig.text(
        0.5,
        0.01,
        "Drivers with fewer than 20 races excluded due to insufficient data",
        ha="center",
        fontsize=10,
        style="italic",
    )
    plt.tight_layout(rect=[0, 0.04, 1, 0.98])
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_team_season_heatmap(result: dict[str, Any], path: Path) -> None:
    """Heatmap of posterior mean TeamSeason_Effect by constructor × season."""
    trace = result["trace"]
    te_mean = trace.posterior["TeamSeason_Effect"].mean(dim=("chain", "draw"))

    constructors: set[str] = set()
    for ts in te_mean.coords["team_season"].values:
        c, _ = _parse_team_season_id(str(ts))
        constructors.add(_canonical_constructor(c))
    row_index = sorted(constructors)

    mat = pd.DataFrame(np.nan, index=row_index, columns=SEASONS, dtype=float)

    for ts in te_mean.coords["team_season"].values:
        ts_str = str(ts)
        c, y = _parse_team_season_id(ts_str)
        c = _canonical_constructor(c)
        if y not in SEASONS:
            continue
        val = float(te_mean.sel(team_season=ts_str).values)
        prev = mat.loc[c, y]
        if pd.isna(prev):
            mat.loc[c, y] = val
        else:
            mat.loc[c, y] = float(np.nanmean([prev, val]))

    def _fmt_cell(x: Any) -> str:
        return "" if pd.isna(x) else f"{float(x):.2f}"

    annot = mat.map(_fmt_cell)

    plt.figure(figsize=(16, max(8, 0.35 * len(row_index))))
    sns.heatmap(
        mat,
        mask=mat.isna(),
        annot=annot,
        fmt="",
        cmap="RdBu_r",
        center=0.0,
        linewidths=0.5,
        linecolor="white",
        cbar_kws={"label": "Posterior mean TeamSeason_Effect (negative = better)"},
    )
    plt.ylabel("Constructor")
    plt.xlabel("Season")
    plt.title("Team–season effect (posterior mean)")
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


def make_all_visualizations(
    result: dict[str, Any] | None = None,
) -> dict[str, Path]:
    """Fit model if needed; write ``driver_rankings.png`` and ``team_season_heatmap.png``."""
    if result is None:
        result = fit_hierarchical_model()

    out_forest = OUTPUTS_DIR / "driver_rankings.png"
    out_heat = OUTPUTS_DIR / "team_season_heatmap.png"

    plot_driver_rankings_forest(result, out_forest)
    plot_team_season_heatmap(result, out_heat)

    return {"driver_rankings": out_forest, "team_season_heatmap": out_heat}


if __name__ == "__main__":
    import fastf1

    fastf1.set_log_level("ERROR")
    logging.basicConfig(level=logging.WARNING)

    paths = make_all_visualizations()
    print()
    print("Saved:", paths["driver_rankings"])
    print("Saved:", paths["team_season_heatmap"])
