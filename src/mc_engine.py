"""
Monte Carlo engine for Wangechy V25.

Provides a reusable Monte Carlo runner that samples mission variability, executes the
engineering evaluation per-aircraft, and aggregates win-frequency, mission success
probability, and distributions of key metrics.

Design principles:
- Keep the engineering simulator (src.mission_analysis.evaluate_aircraft_mission) as the
  canonical evaluator.
- Provide three fidelity modes: FAST (deterministic), STANDARD (light MC), DEEP (larger MC).
- Respect reproducible seeds; return a metadata dict containing seed and parameters.
- Return results as pandas DataFrames for downstream plotting/analysis.
"""
from typing import Dict, Any, List, Tuple
import pandas as pd
import numpy as np

from src.mission_analysis import evaluate_aircraft_mission
from src.economics import calculate_total_annual_cost, calculate_annual_fuel_cost
from src.contracts import validate_inference_df


FIDELITY = {
    "FAST": 1,
    "STANDARD": 200,
    "DEEP": 2000,
}


def _sample_once(base_mission: Dict[str, Any], fidelity_params: Dict[str, Any], rng: np.random.Generator) -> Dict[str, Any]:
    """Return a single sampled mission dict derived from base_mission and fidelity parameters.
    fidelity_params may contain percent_variation keys for distance, passengers, fuel_price, degradation, etc.
    """
    m = base_mission.copy()

    # Distance variation (percent)
    dist_pct = fidelity_params.get("distance_pct", 0.05)
    m["average_trip_distance_nm"] = max(0.0, m["average_trip_distance_nm"] * (1.0 + rng.normal(0, dist_pct)))

    # Passenger variation (integer jitter)
    pax_jitter = fidelity_params.get("passenger_jitter", 0.1)
    base_pax = m.get("average_passengers", 1)
    jitter = int(rng.normal(0, pax_jitter * max(1, base_pax)))
    m["average_passengers"] = max(0, int(base_pax + jitter))

    # Fuel price variation
    fuel_pct = fidelity_params.get("fuel_price_pct", 0.05)
    if "fuel_price" in m:
        m["fuel_price"] = max(0.0, m["fuel_price"] * (1.0 + rng.normal(0, fuel_pct)))

    # Performance degradation (e.g., range reduction percent)
    degradation_pct = fidelity_params.get("performance_degradation_pct", 0.03)
    m["performance_degradation_pct"] = max(0.0, rng.normal(0, degradation_pct))

    # Simple availability/failure probability
    avail_mean = fidelity_params.get("availability_mean", 0.995)
    m["available"] = rng.random() < avail_mean

    return m


def _evaluate_aircraft_row(aircraft_row: pd.Series, mission: Dict[str, Any], mission_hours: float, fuel_price: float, maintenance_cost_per_hour: float, fixed_costs: float) -> Dict[str, Any]:
    """Evaluate an aircraft for one mission draw; returns a dict of metrics including success flag."""
    # call existing deterministic evaluator for key performance scores
    mission_input = {
        "annual_flight_hours": mission_hours,
        "average_trip_distance_nm": mission["average_trip_distance_nm"],
        "average_passengers": mission["average_passengers"],
    }

    perf = evaluate_aircraft_mission(aircraft_row, mission_input)

    # compute costs using economics helpers (best-effort)
    annual_fuel_cost = calculate_annual_fuel_cost(aircraft_row["fuel_burn_gph"], mission_hours, fuel_price)
    annual_cost = calculate_total_annual_cost(
        fixed_costs=fixed_costs,
        fuel_burn_gph=aircraft_row["fuel_burn_gph"],
        maintenance_cost_per_hour=maintenance_cost_per_hour,
        annual_flight_hours=mission_hours,
        fuel_price_per_gallon=fuel_price,
    )

    # success definition: aircraft Range (possibly degraded) >= trip distance and available
    perf_deg = mission.get("performance_degradation_pct", 0.0)
    effective_range = aircraft_row.get("max_range_nm", aircraft_row.get("Range", np.nan)) * (1.0 - perf_deg)
    success = (effective_range >= mission["average_trip_distance_nm"]) and mission.get("available", True)

    return {
        "Aircraft": aircraft_row.get("aircraft", aircraft_row.get("Aircraft", aircraft_row.get("name", "unknown"))),
        "Manufacturer": aircraft_row.get("manufacturer", None),
        "Mission Distance": mission["average_trip_distance_nm"],
        "Mission Passengers": mission["average_passengers"],
        "Effective Range": effective_range,
        "Range Margin": effective_range - mission["average_trip_distance_nm"],
        "Fuel Burn": aircraft_row.get("fuel_burn_gph"),
        "Annual Fuel Cost": annual_fuel_cost,
        "Annual Operating Cost": annual_cost,
        "Range Score": perf["range_score"],
        "Capacity Score": perf["capacity_score"],
        "Utilization Score": perf["utilization_score"],
        "Range Margin (nm)": perf.get("range_margin_nm", effective_range - mission["average_trip_distance_nm"]),
        "Success": bool(success),
    }


def run_monte_carlo(
    aircraft_df: pd.DataFrame,
    base_mission: Dict[str, Any],
    mission_hours: float,
    fuel_price: float,
    maintenance_cost_per_hour: float,
    fixed_costs: float,
    fidelity: str = "STANDARD",
    fidelity_params: Dict[str, Any] = None,
    seed: int = 42,
    return_draws: bool = False,
    cost_weight: float = 0.25,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Run Monte Carlo simulation and return aggregated results and metadata.

    Returns (aggregated_df, metadata)
    - aggregated_df has per-aircraft aggregated statistics (win_freq, success_prob, median cost, quantiles)
    - metadata contains seed, fidelity, n_draws, fidelity_params
    """
    if fidelity_params is None:
        fidelity_params = {}

    if fidelity not in FIDELITY:
        raise ValueError(f"Unknown fidelity: {fidelity}. Choose one of {list(FIDELITY.keys())}")

    n_draws = FIDELITY[fidelity]
    rng = np.random.default_rng(seed)

    draws_results = []

    # iterate draws; for FAST (1) we will run deterministic evaluation once
    for i in range(n_draws):
        if n_draws == 1:
            mission = base_mission.copy()
            mission.update({"available": True})
            mission["performance_degradation_pct"] = 0.0
        else:
            mission = _sample_once(base_mission, fidelity_params, rng)

        per_draw = []
        for _, ac in aircraft_df.iterrows():
            row = _evaluate_aircraft_row(ac, mission, mission_hours, fuel_price, maintenance_cost_per_hour, fixed_costs)
            per_draw.append(row)

        draw_df = pd.DataFrame(per_draw)

        # compute per-draw cost normalization: lower cost -> higher score in [0,1]
        cost_min = draw_df["Annual Operating Cost"].min()
        cost_max = draw_df["Annual Operating Cost"].max()
        cost_span = max(1e-6, cost_max - cost_min)
        draw_df["Cost Score"] = 1.0 - ((draw_df["Annual Operating Cost"] - cost_min) / cost_span)
        draw_df["Cost Score"] = draw_df["Cost Score"].clip(0.0, 1.0)

        # For MC winner, compute Mission Fit using user-adjustable cost_weight
        factor = max(0.0, 1.0 - cost_weight)
        w_range = 0.4 * factor
        w_capacity = 0.3 * factor
        w_util = 0.3 * factor

        draw_df["Mission Fit MC"] = (
            w_range * draw_df["Range Score"] +
            w_capacity * draw_df["Capacity Score"] +
            w_util * draw_df["Utilization Score"] +
            cost_weight * draw_df["Cost Score"]
        )

        # rank by mission fit descending then cost ascending
        draw_df = draw_df.sort_values(["Mission Fit MC", "Annual Operating Cost"], ascending=[False, True]).reset_index(drop=True)
        draw_df["Rank MC"] = draw_df.index + 1
        draw_df["Draw"] = i

        draws_results.append(draw_df)

    all_draws = pd.concat(draws_results, ignore_index=True)

    # per-aircraft aggregations
    group = all_draws.groupby("Aircraft")

    agg = group.agg(
        draws_total=("Draw", "nunique"),
        success_rate=("Success", "mean"),
        median_cost=("Annual Operating Cost", "median"),
        cost_p10=("Annual Operating Cost", lambda s: s.quantile(0.1)),
        cost_p90=("Annual Operating Cost", lambda s: s.quantile(0.9)),
        median_fit=("Mission Fit MC", "median"),
        fit_p10=("Mission Fit MC", lambda s: s.quantile(0.1)),
        fit_p90=("Mission Fit MC", lambda s: s.quantile(0.9)),
        median_range_margin=("Range Margin", "median"),
    ).reset_index()

    # wins and success_count computed separately
    wins = group.apply(lambda g: int((g["Rank MC"] == 1).sum())).reset_index(name="wins")
    success_count = group.apply(lambda g: int(g["Success"].sum())).reset_index(name="success_count")

    agg = (
        agg.merge(wins, on="Aircraft")
        .merge(success_count, on="Aircraft")
    )

    agg["win_frequency"] = agg["wins"] / n_draws
    agg["success_probability"] = agg["success_rate"]

    metadata = {
        "seed": int(seed),
        "fidelity": fidelity,
        "n_draws": int(n_draws),
        "fidelity_params": fidelity_params,
    }

    if return_draws:
        return agg, metadata, all_draws
    return agg, metadata
