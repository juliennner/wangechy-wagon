"""
V7 synthetic mission dataset generator.

Produces aircraft-level rows for many simulated missions using the same
deterministic engineering engine as the live recommendation path.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.economics import calculate_total_annual_cost
from src.mission_analysis import evaluate_aircraft_mission
from src.schema import V7_DATASET_COLUMNS, validate_columns
from src.scoring import calculate_weighted_score, normalize_cost


# Realistic mission parameter ranges (covers all MISSION_PROFILES envelopes).
MISSION_HOURS_RANGE = (100.0, 750.0)
MISSION_DISTANCE_RANGE = (400.0, 6000.0)
MISSION_PASSENGERS_RANGE = (2, 12)


def generate_mission_dataset(
    aircraft_df: pd.DataFrame,
    n_missions: int = 5000,
    range_weight: float = 0.40,
    capacity_weight: float = 0.20,
    cost_weight: float = 0.25,
    utilization_weight: float = 0.15,
    fuel_price: float = 6.0,
    maintenance_cost_per_hour: float = 700.0,
    fixed_costs: float = 550_000.0,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Generate the canonical V7 training dataset.

    For each simulated mission, every aircraft in ``aircraft_df`` is evaluated
    with the deterministic scoring engine. The highest Mission Fit aircraft
    within each mission receives ``is_best = 1``.

    Returns a dataframe with ``V7_DATASET_COLUMNS`` plus component score columns.
    Mission Fit is on the 0–1 scale used by the engineering engine.
    """
    if aircraft_df.empty:
        raise ValueError("Cannot generate missions: aircraft dataframe is empty.")

    if n_missions < 1:
        raise ValueError("n_missions must be at least 1.")

    rng = np.random.default_rng(int(seed))

    hours = rng.uniform(
        MISSION_HOURS_RANGE[0],
        MISSION_HOURS_RANGE[1],
        size=n_missions,
    )
    distances = rng.uniform(
        MISSION_DISTANCE_RANGE[0],
        MISSION_DISTANCE_RANGE[1],
        size=n_missions,
    )
    passengers = rng.integers(
        MISSION_PASSENGERS_RANGE[0],
        MISSION_PASSENGERS_RANGE[1] + 1,
        size=n_missions,
    )

    rows: list[dict] = []

    for mission_idx in range(n_missions):
        mission_id = mission_idx + 1
        mission_hours = float(hours[mission_idx])
        mission_distance = float(distances[mission_idx])
        mission_passengers = int(passengers[mission_idx])

        mission = {
            "annual_flight_hours": mission_hours,
            "average_trip_distance_nm": mission_distance,
            "average_passengers": mission_passengers,
        }

        mission_rows: list[dict] = []

        for _, aircraft in aircraft_df.iterrows():
            mission_result = evaluate_aircraft_mission(aircraft, mission)

            annual_cost = calculate_total_annual_cost(
                fixed_costs=float(fixed_costs),
                fuel_burn_gph=float(aircraft["fuel_burn_gph"]),
                maintenance_cost_per_hour=float(maintenance_cost_per_hour),
                annual_flight_hours=mission_hours,
                fuel_price_per_gallon=float(fuel_price),
            )

            mission_rows.append(
                {
                    "Mission ID": mission_id,
                    "Aircraft": aircraft["aircraft"],
                    "Annual Flight Hours": mission_hours,
                    "Trip Distance": mission_distance,
                    "Passengers": mission_passengers,
                    "Aircraft Range": float(aircraft["max_range_nm"]),
                    "Max Passengers": int(aircraft["max_passengers"]),
                    "Fuel Burn": float(aircraft["fuel_burn_gph"]),
                    "Annual Operating Cost": float(annual_cost),
                    "Purchase Price": float(aircraft["purchase_price_usd"]),
                    "Range Score": float(mission_result["range_score"]),
                    "Capacity Score": float(mission_result["capacity_score"]),
                    "Utilization Score": float(mission_result["utilization_score"]),
                }
            )

        frame = pd.DataFrame(mission_rows)
        min_cost = frame["Annual Operating Cost"].min()
        max_cost = frame["Annual Operating Cost"].max()

        if max_cost == min_cost:
            frame["Cost Score"] = 1.0
        else:
            frame["Cost Score"] = frame["Annual Operating Cost"].apply(
                lambda cost: normalize_cost(cost, min_cost, max_cost)
            )

        frame["Mission Fit"] = frame.apply(
            lambda row: calculate_weighted_score(
                range_score=row["Range Score"],
                capacity_score=row["Capacity Score"],
                cost_score=row["Cost Score"],
                utilization_score=row["Utilization Score"],
                range_weight=range_weight,
                capacity_weight=capacity_weight,
                cost_weight=cost_weight,
                utilization_weight=utilization_weight,
            ),
            axis=1,
        )

        frame["Rank"] = (
            frame["Mission Fit"]
            .rank(method="first", ascending=False)
            .astype(int)
        )
        frame["is_best"] = (frame["Rank"] == 1).astype(int)
        rows.extend(frame.to_dict("records"))

    dataset = pd.DataFrame(rows)
    validate_columns(dataset, V7_DATASET_COLUMNS, "V7 dataset")
    return dataset
