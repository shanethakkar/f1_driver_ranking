"""Interactive Plotly exports for driver rankings and team–season heatmap (see PLAN.md)."""

from __future__ import annotations

import io
import logging
from pathlib import Path
from typing import Any

import arviz as az
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
SEASONS = list(range(2014, 2026))
MIN_RACES_INTERACTIVE = 20


def _parse_team_season_id(team_season_id: str) -> tuple[str, int]:
    """Split ``constructor_id_season`` on the last underscore (same as visualizations)."""
    s = str(team_season_id)
    constructor, year_str = s.rsplit("_", 1)
    return constructor, int(year_str)


def _canonical_constructor(name: str) -> str:
    """Merge Red Bull–branded names for a single heatmap row (same as visualizations)."""
    if name == "Red Bull Racing":
        return "Red Bull"
    return name


def _driver_inclusion_lists(model_df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Drivers with >= MIN_RACES_INTERACTIVE races vs those below."""
    counts = model_df.groupby("driver_id").size()
    included = sorted(counts[counts >= MIN_RACES_INTERACTIVE].index.astype(str).tolist())
    excluded = sorted(counts[counts < MIN_RACES_INTERACTIVE].index.astype(str).tolist())
    return included, excluded

DRIVER_BAR_HEIGHT_PX = 28
TEAM_ROW_HEIGHT_PX = 45
FIG_WIDTH_DRIVER = 900
FIG_WIDTH_TEAM = 1100
MIN_FONT = 13

# Single blue palette: lighter = wider HDI, darker = 50% HDI
_COLOR_94 = "rgba(100, 180, 255, 0.45)"
_COLOR_50 = "rgba(25, 100, 200, 0.85)"
_COLOR_MED = "rgb(10, 60, 140)"


def _mean_finish_english(mean_resid: float) -> str:
    r = round(float(mean_resid), 3)
    if r < 0:
        return (
            f"Finishes {abs(r):.3f} positions better than grid "
            "expectation on average"
        )
    if r > 0:
        return (
            f"Finishes {abs(r):.3f} positions worse than grid "
            "expectation on average"
        )
    return "Matches grid expectation on average"


def _team_effect_english(mean_te: float) -> str:
    v = float(mean_te)
    a = abs(round(v, 2))
    if v < 0:
        return (
            f"Finished {a:.2f} positions better than grid expectation on average "
            "this season"
        )
    if v > 0:
        return (
            f"Finished {a:.2f} positions worse than grid expectation on average "
            "this season"
        )
    return "Matched grid expectation on average this season"


def _write_iframe_wrapper_html(fragment: str, path: Path) -> None:
    html = f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <style>
      body {{ margin: 0; padding: 0; background: white; }}
    </style>
</head>
<body>
{fragment}
</body>
</html>
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")


def _driver_effect_intervals(trace: Any, driver: str) -> tuple[float, float, float, float, float]:
    """Return (median, h94_lo, h94_hi, h50_lo, h50_hi) for Driver_Effect."""
    samples = np.asarray(
        trace.posterior["Driver_Effect"].sel(driver=driver).stack(sample=("chain", "draw")).values
    ).ravel()
    med = float(np.median(samples))
    h94 = az.hdi(samples, hdi_prob=0.94)
    h50 = az.hdi(samples, hdi_prob=0.50)
    return (
        med,
        float(h94[0]),
        float(h94[1]),
        float(h50[0]),
        float(h50[1]),
    )


def plot_driver_rankings_interactive(result: dict[str, Any], path: Path) -> None:
    """Horizontal HDI bars + median for drivers with >= 20 races."""
    trace = result["trace"]
    model_df = result["model_df"]

    included, _excluded = _driver_inclusion_lists(model_df)
    if not included:
        raise ValueError("No drivers meet the minimum race count.")

    stats = model_df.groupby("driver_id").agg(
        race_count=("finish_residual", "size"),
        mean_finish_residual=("finish_residual", "mean"),
    )

    intervals: dict[str, tuple[float, float, float, float, float]] = {}
    medians: list[tuple[str, float]] = []
    for d in included:
        t = _driver_effect_intervals(trace, d)
        intervals[d] = t
        medians.append((d, t[0]))
    medians.sort(key=lambda x: x[1])

    sorted_drivers = [d for d, _ in medians]
    n = len(sorted_drivers)

    h94_lo: list[float] = []
    h94_hi: list[float] = []
    h50_lo: list[float] = []
    h50_hi: list[float] = []
    med_list: list[float] = []
    customdata: list[tuple[Any, ...]] = []

    for d in sorted_drivers:
        med, a, b, c, e = intervals[d]
        med_list.append(med)
        h94_lo.append(a)
        h94_hi.append(b)
        h50_lo.append(c)
        h50_hi.append(e)
        rc = int(stats.loc[d, "race_count"])
        mfr = float(stats.loc[d, "mean_finish_residual"])
        customdata.append(
            (
                d,
                med,
                a,
                b,
                rc,
                mfr,
                _mean_finish_english(mfr),
            )
        )

    hover = (
        "<b>%{customdata[0]}</b><br>"
        "Posterior median: %{customdata[1]:.3f}<br>"
        "94% HDI: [%{customdata[2]:.3f}, %{customdata[3]:.3f}]<br>"
        "Race count: %{customdata[4]}<br>"
        "Mean finish_residual: %{customdata[5]:.3f}<br>"
        "%{customdata[6]}<extra></extra>"
    )

    w94 = [h94_hi[i] - h94_lo[i] for i in range(n)]
    w50 = [h50_hi[i] - h50_lo[i] for i in range(n)]

    all_x_vals: list[float] = []
    all_x_vals.extend(h94_lo)
    all_x_vals.extend(h94_hi)
    all_x_vals.extend(h50_lo)
    all_x_vals.extend(h50_hi)
    all_x_vals.extend(med_list)
    _xmin = min(all_x_vals)
    _xmax = max(all_x_vals)
    _span = _xmax - _xmin if _xmax > _xmin else 1.0
    # Extra room on the right so right-side points are not flush against the plot edge;
    # Plotly otherwise flips hover labels to the left of the anchor (covers bars).
    _pad_l = max(_span * 0.05, 0.03)
    # Generous right padding in *data* space so rightmost drivers (e.g. KUB) sit
    # away from the plot edge — Plotly flips hover labels left when anchors are flush right.
    _pad_r = max(_span * 0.38, 0.14)
    _lo = _xmin - _pad_l
    _hi = _xmax + _pad_r
    # Keep x=0 reference line inside the axis range whenever effects straddle or sit on one side.
    _x_range = [min(_lo, 0.0), max(_hi, 0.0)]

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            y=sorted_drivers,
            x=w94,
            base=h94_lo,
            orientation="h",
            marker=dict(color=_COLOR_94, line=dict(width=0)),
            width=0.88,
            customdata=customdata,
            hovertemplate=hover,
            name="94% HDI",
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Bar(
            y=sorted_drivers,
            x=w50,
            base=h50_lo,
            orientation="h",
            marker=dict(color=_COLOR_50, line=dict(width=0)),
            width=0.52,
            customdata=customdata,
            hovertemplate=hover,
            name="50% HDI",
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=med_list,
            y=sorted_drivers,
            mode="markers",
            marker=dict(size=11, color=_COLOR_MED, line=dict(width=1, color="white")),
            customdata=customdata,
            hovertemplate=hover,
            name="Median",
            showlegend=False,
        )
    )

    fig.update_traces(hoverlabel=dict(namelength=0, align="right"))

    height = max(DRIVER_BAR_HEIGHT_PX * n, 320)

    fig.update_layout(
        barmode="overlay",
        bargap=0.25,
        hovermode="closest",
        hoverdistance=8,
        title=dict(
            text="<b>F1 Driver Rankings: Hybrid Era (2014-2025)</b>",
            x=0.5,
            xanchor="center",
            # "paper" = plotting area only; default is container (full figure), which
            # mis-centers when margins are asymmetric (wide y-label band vs right margin).
            xref="paper",
            font=dict(size=16),
        ),
        xaxis=dict(
            title=dict(
                text="Driver Effect (negative = better performance vs grid expectation)",
                font=dict(size=MIN_FONT),
            ),
            tickfont=dict(size=MIN_FONT),
            zeroline=False,
            showgrid=True,
            gridcolor="rgba(0,0,0,0.08)",
            range=_x_range,
            autorange=False,
        ),
        yaxis=dict(
            tickfont=dict(size=MIN_FONT),
            categoryorder="array",
            categoryarray=sorted_drivers,
            autorange="reversed",
        ),
        font=dict(size=MIN_FONT),
        plot_bgcolor="white",
        paper_bgcolor="white",
        # Balanced margins: plot uses most of the figure width; tooltip room is from x-axis range padding.
        margin=dict(l=108, r=96, t=132, b=72),
        width=FIG_WIDTH_DRIVER,
        height=height,
        hoverlabel=dict(
            font=dict(size=MIN_FONT),
            align="right",
            namelength=0,
        ),
    )

    fig.add_vline(
        x=0,
        line=dict(color="rgba(0,0,0,0.45)", width=1, dash="dash"),
        layer="below",
    )

    fig.add_annotation(
        text=(
            "Drivers with fewer than 20 races excluded | "
            "94% and 50% credible intervals shown"
        ),
        xref="x domain",
        x=0.5,
        yref="paper",
        # Slightly below y=1.06 (original): small extra gap under title without a large band.
        y=1.038,
        yanchor="top",
        showarrow=False,
        font=dict(size=MIN_FONT, color="#333333"),
        xanchor="center",
    )

    buf = io.StringIO()
    pio.write_html(
        fig,
        buf,
        full_html=False,
        include_plotlyjs="cdn",
        config={"displayModeBar": True, "responsive": True},
    )
    _write_iframe_wrapper_html(buf.getvalue(), path)
    print(f"Saved interactive driver rankings: {path.resolve()}")


def plot_team_season_heatmap_interactive(result: dict[str, Any], path: Path) -> None:
    """RdBu_r heatmap of posterior mean TeamSeason_Effect."""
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

    z = mat.to_numpy(dtype=float)
    text_ann = np.empty(mat.shape, dtype=object)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat.iloc[i, j]
            if pd.isna(v):
                text_ann[i, j] = ""
            else:
                text_ann[i, j] = f"{float(v):.2f}"

    n_rows, n_cols = z.shape
    hover_text = np.empty(mat.shape, dtype=object)
    for i in range(n_rows):
        for j in range(n_cols):
            v = z[i, j]
            cname = mat.index[i]
            season = mat.columns[j]
            if np.isnan(v):
                hover_text[i, j] = ""
            else:
                hover_text[i, j] = (
                    f"<b>{cname}</b><br>Season: {int(season)}<br>"
                    f"Posterior mean: {float(v):.2f}<br>"
                    f"{_team_effect_english(float(v))}"
                )

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=list(mat.columns),
            y=list(mat.index),
            colorscale="RdBu_r",
            zmid=0.0,
            hoverinfo="text",
            hovertext=hover_text.tolist(),
            showscale=True,
            colorbar=dict(
                title=dict(
                    text="Posterior mean<br>TeamSeason Effect",
                    font=dict(size=MIN_FONT),
                ),
                tickfont=dict(size=MIN_FONT),
            ),
            connectgaps=False,
        )
    )

    annotations: list[dict[str, Any]] = []
    for i, cname in enumerate(mat.index):
        for j, season in enumerate(mat.columns):
            v = z[i, j]
            if np.isnan(v):
                continue
            txt = text_ann[i, j]
            tcol = "white" if abs(float(v)) > 1.0 else "#333333"
            annotations.append(
                dict(
                    x=season,
                    y=cname,
                    text=txt,
                    showarrow=False,
                    font=dict(color=tcol, size=MIN_FONT),
                    xref="x",
                    yref="y",
                )
            )

    height = max(TEAM_ROW_HEIGHT_PX * n_rows, 360)

    fig.update_layout(
        title=dict(
            text="<b>Constructor Performance: Hybrid Era (2014-2025)</b>",
            x=0.5,
            xanchor="center",
            font=dict(size=16),
        ),
        xaxis=dict(
            title=dict(text="Season", font=dict(size=MIN_FONT)),
            tickmode="array",
            tickvals=list(SEASONS),
            ticktext=[str(s) for s in SEASONS],
            tickfont=dict(size=MIN_FONT),
            showgrid=False,
            type="linear",
        ),
        yaxis=dict(
            title=dict(text="Constructor", font=dict(size=MIN_FONT)),
            tickfont=dict(size=MIN_FONT),
            autorange="reversed",
        ),
        font=dict(size=MIN_FONT),
        plot_bgcolor="white",
        paper_bgcolor="white",
        margin=dict(l=120, r=80, t=120, b=72),
        width=FIG_WIDTH_TEAM,
        height=height,
        annotations=annotations,
        hoverlabel=dict(font=dict(size=MIN_FONT)),
    )

    fig.add_annotation(
        text=(
            "Posterior mean TeamSeason Effect | "
            "Blue = finishing better than grid position predicts | "
            "Red = finishing worse"
        ),
        xref="paper",
        yref="paper",
        x=0.5,
        y=1.05,
        showarrow=False,
        font=dict(size=MIN_FONT, color="#333333"),
        xanchor="center",
    )

    buf = io.StringIO()
    pio.write_html(
        fig,
        buf,
        full_html=False,
        include_plotlyjs="cdn",
        config={"displayModeBar": True, "responsive": True},
    )
    _write_iframe_wrapper_html(buf.getvalue(), path)
    print(f"Saved interactive team–season heatmap: {path.resolve()}")


def make_interactive_visualizations(
    result: dict[str, Any] | None = None,
) -> dict[str, Path]:
    """Fit model if needed; write both interactive HTML files."""
    if result is None:
        from .model import fit_hierarchical_model

        result = fit_hierarchical_model()

    out_driver = OUTPUTS_DIR / "driver_rankings_interactive.html"
    out_team = OUTPUTS_DIR / "team_season_heatmap_interactive.html"

    plot_driver_rankings_interactive(result, out_driver)
    plot_team_season_heatmap_interactive(result, out_team)

    return {"driver_rankings_interactive": out_driver, "team_season_heatmap_interactive": out_team}


if __name__ == "__main__":
    import fastf1

    fastf1.set_log_level("ERROR")
    logging.basicConfig(level=logging.WARNING)

    paths = make_interactive_visualizations()
    print()
    for _key, p in paths.items():
        sz = p.stat().st_size
        print(f"Size ({p.name}): {sz:,} bytes ({sz / 1024:.1f} KB)")
