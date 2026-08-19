"""Dataframe contracts for the Wangechy Wagon pipeline."""

from __future__ import annotations

import pandas as pd


# Master aircraft data produced by prepare_aircraft_data()
AIRCRAFT_MASTER_COLUMNS = [
    "aircraft",
    "manufacturer",
    "category",
    "status",
    "purchase_price_usd",
    "fuel_burn_gph",
    "fuel_burn_basis",
    "max_range_nm",
    "max_passengers",
    "source_price",
    "source_technical",
    "notes",
]

# V7 synthetic training dataset — one row per (mission, aircraft).
V7_DATASET_COLUMNS = [
    "Mission ID",
    "Aircraft",
    "Annual Flight Hours",
    "Trip Distance",
    "Passengers",           # mission passenger requirement
    "Aircraft Range",
    "Max Passengers",       # aircraft capacity
    "Fuel Burn",
    "Annual Operating Cost",
    "Purchase Price",
    "Mission Fit",
    "Rank",
    "is_best",
]

# Engineering results shown in the UI — one row per aircraft for current mission.
ENGINEERING_RESULTS_COLUMNS = [
    "Aircraft",
    "Manufacturer",
    "Category",
    "Purchase Price",
    "Range",                # aircraft max range (nm)
    "Passengers",           # aircraft capacity (display name — see enrich_for_ml)
    "Fuel Burn",
    "Annual Fuel Cost",
    "Annual Operating Cost",
    "Cost / Hour",
    "Range Score",
    "Capacity Score",
    "Utilization Score",
    "Range Margin",
    "Data Confidence",
    "Cost Score",
    "Mission Fit",
    "Rank",
]

# Columns required before passing engineering results to V8 inference.
ML_INFERENCE_EXTRA_COLUMNS = [
    "Annual Flight Hours",
    "Trip Distance",
    "Mission Passengers",
    "Max Passengers",
    "Aircraft Range",
]


def validate_columns(df: pd.DataFrame, required: list[str], context: str) -> None:
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(
            f"{context} is missing required columns: {missing}. "
            f"Available: {list(df.columns)}"
        )


def enrich_engineering_results_for_ml(
    results_df: pd.DataFrame,
    mission_hours: float,
    mission_distance: float,
    mission_passengers: int,
    capacity_lookup: dict[str, float] | None = None,
) -> pd.DataFrame:
    """
    Add mission-level columns required by ml_engine.prepare_ml_features().

    Semantic mapping:
    - ``Passengers`` in results_df = aircraft capacity (display column)
    - ``Mission Passengers`` = mission requirement (V8 mission_passengers)
    - ``Max Passengers`` = aircraft capacity (V8 max_passengers)
    """
    enriched = results_df.copy()
    enriched["Annual Flight Hours"] = float(mission_hours)
    enriched["Trip Distance"] = float(mission_distance)
    enriched["Mission Passengers"] = int(mission_passengers)
    enriched["Aircraft Range"] = enriched["Range"]

    if capacity_lookup is not None:
        enriched["Max Passengers"] = enriched["Aircraft"].map(capacity_lookup)
    else:
        enriched["Max Passengers"] = enriched["Passengers"]

    # ml_engine resolves mission_passengers from "Mission Passengers" first.
    return enriched
