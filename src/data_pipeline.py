"""Raw F1 race results extraction via FastF1 (Hybrid Era 2014–2025).

Loads per-driver race results only — no feature engineering.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import fastf1
import pandas as pd
from fastf1.exceptions import RateLimitExceededError

logger = logging.getLogger(__name__)

SEASON_START = 2014
SEASON_END = 2025

# Initial request plus retries (exponential backoff between attempts)
_DEFAULT_MAX_LOAD_ATTEMPTS = 4
_RETRY_BASE_DELAY_SEC = 2.0
# FastF1 hard-caps at 500 HTTP calls/hour; wait until the rolling window clears.
_RATE_LIMIT_COOLDOWN_SEC = 3660

_OUTPUT_COLUMNS = [
    "grid_position",
    "finishing_position",
    "driver_id",
    "constructor_id",
    "season",
    "round",
    "status",
]


def _project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _default_cache_dir() -> Path:
    return _project_root() / "data" / "raw"


def _ensure_cache(cache_dir: Path) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    fastf1.Cache.enable_cache(str(cache_dir))


def _sleep_for_api_rate_limit() -> None:
    logger.warning(
        "API rate limit reached; sleeping %.0f s so the hourly window can reset",
        _RATE_LIMIT_COOLDOWN_SEC,
    )
    time.sleep(_RATE_LIMIT_COOLDOWN_SEC)


def _load_race_session(
    year: int,
    round_num: int,
    *,
    max_attempts: int = _DEFAULT_MAX_LOAD_ATTEMPTS,
) -> fastf1.core.Session | None:
    """Load the race session, retrying transient FastF1 / network failures."""
    last_error: Exception | None = None
    attempt = 0
    while attempt < max_attempts:
        attempt += 1
        try:
            session = fastf1.get_session(year, round_num, "R")
            session.load(laps=False, telemetry=False, weather=False, messages=False)
            return session
        except RateLimitExceededError:
            logger.warning(
                "Rate limit while loading %s round %s; will retry after cooldown",
                year,
                round_num,
            )
            _sleep_for_api_rate_limit()
            attempt -= 1
        except Exception as exc:
            last_error = exc
            logger.warning(
                "Failed to load race session %s round %s (attempt %s/%s): %s",
                year,
                round_num,
                attempt,
                max_attempts,
                exc,
            )
            if attempt < max_attempts:
                delay = _RETRY_BASE_DELAY_SEC * (2 ** (attempt - 1))
                time.sleep(delay)
    logger.error(
        "Giving up on %s round %s after %s attempts; last error: %s",
        year,
        round_num,
        max_attempts,
        last_error,
    )
    return None


def _session_results_to_dataframe(
    session: fastf1.core.Session,
    season: int,
    round_num: int,
) -> pd.DataFrame:
    """Map FastF1 ``Session.results`` to our canonical column names."""
    res = session.results
    if res is None or len(res) == 0:
        return pd.DataFrame(columns=_OUTPUT_COLUMNS)

    grid = pd.to_numeric(res["GridPosition"], errors="coerce")
    finish = pd.to_numeric(res["Position"], errors="coerce")

    if "Abbreviation" in res.columns:
        driver_id = res["Abbreviation"].astype(str)
    else:
        driver_id = res.get("DriverId", pd.Series(index=res.index, dtype="object")).astype(
            str
        )

    team = res["TeamName"] if "TeamName" in res.columns else pd.Series(
        "", index=res.index
    )
    status = res["Status"] if "Status" in res.columns else pd.Series("", index=res.index)

    out = pd.DataFrame(
        {
            "grid_position": grid.astype("Int64"),
            "finishing_position": finish.astype("Int64"),
            "driver_id": driver_id,
            "constructor_id": team.fillna("").astype(str),
            "season": season,
            "round": round_num,
            "status": status.fillna("").astype(str),
        }
    )
    return out[_OUTPUT_COLUMNS]


def load_race_results(
    *,
    season_start: int = SEASON_START,
    season_end: int = SEASON_END,
    cache_dir: Path | None = None,
    max_load_attempts: int = _DEFAULT_MAX_LOAD_ATTEMPTS,
) -> pd.DataFrame:
    """Download and concatenate race results for each GP in ``season_start``…``season_end``.

    FastF1 session data is written under ``cache_dir`` (default: ``data/raw/``).

    Parameters
    ----------
    season_start, season_end
        Inclusive championship years (default 2014–2025).
    cache_dir
        Directory for FastF1's on-disk cache. Created if missing.
    max_load_attempts
        Retries (with backoff) per session when ``Session.load`` fails.

    Returns
    -------
    pandas.DataFrame
        Columns: ``grid_position``, ``finishing_position``, ``driver_id``,
        ``constructor_id``, ``season``, ``round``, ``status``.
    """
    cdir = cache_dir if cache_dir is not None else _default_cache_dir()
    _ensure_cache(cdir)

    frames: list[pd.DataFrame] = []

    for season in range(season_start, season_end + 1):
        while True:
            try:
                schedule = fastf1.get_event_schedule(season, include_testing=False)
                break
            except RateLimitExceededError:
                logger.warning(
                    "Rate limit while fetching event schedule for %s; cooling down",
                    season,
                )
                _sleep_for_api_rate_limit()
            except Exception as exc:
                logger.error("Could not load event schedule for %s: %s", season, exc)
                schedule = None
                break
        if schedule is None:
            continue

        for _, event in schedule.iterrows():
            round_num = int(event["RoundNumber"])
            if round_num < 1:
                continue

            session = _load_race_session(
                season, round_num, max_attempts=max_load_attempts
            )
            if session is None:
                continue

            part = _session_results_to_dataframe(session, season, round_num)
            if not part.empty:
                frames.append(part)

    if not frames:
        return pd.DataFrame(columns=_OUTPUT_COLUMNS)

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.sort_values(
        ["season", "round", "finishing_position", "driver_id"],
        na_position="last",
    ).reset_index(drop=True)
    return combined


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    fastf1.set_log_level("ERROR")

    df = load_race_results()
    print(df.head(5).to_string())
    print("shape:", df.shape)
    print()
    print("Season breakdown (rows per season, max round):")
    br = df.groupby("season").agg(
        rows=("driver_id", "size"),
        max_round=("round", "max"),
    )
    print(br.to_string())
    print()
    print("status value_counts (full):")
    print(df["status"].value_counts().to_string())
