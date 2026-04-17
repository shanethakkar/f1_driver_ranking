"""Feature engineering for F1 driver ranking (see PLAN.md)."""

from __future__ import annotations

import logging
from typing import Tuple

import pandas as pd

from .data_pipeline import load_race_results

logger = logging.getLogger(__name__)

FINISHED = [
    "Finished",
    "+1 Lap",
    "+2 Laps",
    "+3 Laps",
    "+4 Laps",
    "+5 Laps",
    "+6 Laps",
    "+8 Laps",
    "Lapped",
]

DRIVER_FAULT = [
    "Collision",
    "Accident",
    "Collision damage",
    "Spun off",
    "Puncture",
    "Front wing",
    "Debris",
    "Rear wing",
]

MECHANICAL = [
    "Engine",
    "Power Unit",
    "Gearbox",
    "Hydraulics",
    "Electrical",
    "Suspension",
    "Brakes",
    "Power loss",
    "Wheel",
    "Oil leak",
    "Turbo",
    "Water pressure",
    "Battery",
    "Overheating",
    "Fuel pressure",
    "ERS",
    "Exhaust",
    "Water leak",
    "Electronics",
    "Tyre",
    "Undertray",
    "Wheel nut",
    "Transmission",
    "Clutch",
    "Oil pressure",
    "Throttle",
    "Damage",
    "Driveshaft",
    "Vibrations",
    "Technical",
    "Fuel system",
    "Drivetrain",
    "Brake duct",
    "Steering",
    "Spark plugs",
    "Radiator",
    "Cooling system",
    "Fuel pump",
    "Fuel leak",
    "Water pump",
    "Differential",
    "Mechanical",
]

AMBIGUOUS = [
    "Retired",
    "Withdrew",
    "Did not start",
    "Disqualified",
    "Excluded",
    "Illness",
    "Seat",
    "Out of fuel",
]

STATUS_MAP = {
    "FINISHED": FINISHED,
    "DRIVER_FAULT": DRIVER_FAULT,
    "MECHANICAL": MECHANICAL,
    "AMBIGUOUS": AMBIGUOUS,
}

_STATUS_KNOWN = set(FINISHED) | set(DRIVER_FAULT) | set(MECHANICAL) | set(AMBIGUOUS)

_MODEL_COLUMNS = [
    "driver_id",
    "constructor_id",
    "season",
    "round",
    "grid_position",
    "finishing_position",
    "finish_residual",
    "dnf_driver_fault",
    "dnf_mechanical",
    "team_season_id",
]


def build_features(
    raw_df: pd.DataFrame | None = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Build modeling features and isolate ambiguous-status rows.

    Parameters
    ----------
    raw_df
        Output of :func:`load_race_results`. If ``None``, loads via FastF1 cache.

    Returns
    -------
    model_df
        Rows with resolved status (finished, driver-fault DNF, or mechanical DNF).
        Columns per PLAN.md. ``status`` is not included.
    ambiguous_df
        Rows whose ``status`` is in ``AMBIGUOUS`` or not present in ``STATUS_MAP``,
        with ``is_ambiguous == 1`` for inspection.
    """
    if raw_df is None:
        raw_df = load_race_results()

    ambiguous_mask = raw_df["status"].isin(AMBIGUOUS) | ~raw_df["status"].isin(
        _STATUS_KNOWN
    )
    ambiguous_df = raw_df.loc[ambiguous_mask].copy()
    ambiguous_df["is_ambiguous"] = 1

    main = raw_df.loc[~ambiguous_mask].copy()

    main["dnf_driver_fault"] = main["status"].isin(DRIVER_FAULT).astype("int8")
    main["dnf_mechanical"] = main["status"].isin(MECHANICAL).astype("int8")

    expected_finish = (
        main.groupby(["season", "grid_position"], dropna=False)["finishing_position"]
        .mean()
        .reset_index()
        .rename(columns={"finishing_position": "expected_finish"})
    )
    main = main.merge(expected_finish, on=["season", "grid_position"], how="left")
    main["finish_residual"] = main["finishing_position"] - main["expected_finish"]

    main["team_season_id"] = (
        main["constructor_id"].astype(str) + "_" + main["season"].astype(str)
    )

    model_df = main[_MODEL_COLUMNS].copy()
    return model_df, ambiguous_df


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    df, ambiguous_df = build_features()
    print("main (model) shape:", df.shape)
    print("ambiguous shape:", ambiguous_df.shape)
    print()
    print("finish_residual describe:")
    print(df["finish_residual"].describe().to_string())
    print()
    print("dnf_driver_fault value_counts:")
    print(df["dnf_driver_fault"].value_counts().to_string())
    print()
    print("dnf_mechanical value_counts:")
    print(df["dnf_mechanical"].value_counts().to_string())
