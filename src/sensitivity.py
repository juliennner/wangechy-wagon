"""
Sensitivity and break-even utilities: compute threshold values for mission parameters
that change the engineering winner. Uses the deterministic engineering evaluator for speed.
"""
from typing import Dict, Any, Tuple
import numpy as np
import pandas as pd
from src.mission_analysis import evaluate_aircraft_mission
from src.economics import calculate_total_annual_cost


def _compute_engineering_winner(aircraft_df: pd.DataFrame, mission: Dict[str, Any], cost_weight: float = 0.25, fixed_costs: float = 550000.0, maintenance_cost_per_hour: float = 700.0) -> str:
    """
    Compute engineering winner with an optional cost-aware mission fit.

    cost_weight: fraction of the mission fit that should be influenced by annual operating cost (0..1).
    The remaining weight is distributed across range/capacity/utilization in the original ratios (0.4:0.3:0.3).
    """

    rows = []

    # precompute annual costs for normalization
    costs = []
    for _, ac in aircraft_df.iterrows():
        annual_cost = calculate_total_annual_cost(
            fixed_costs=fixed_costs,
            fuel_burn_gph=ac.get("fuel_burn_gph", 0),
            maintenance_cost_per_hour=maintenance_cost_per_hour,
            annual_flight_hours=mission.get("annual_flight_hours", 300),
            fuel_price_per_gallon=mission.get("fuel_price", mission.get("fuel_price_per_gallon", 6.0))
        )
        costs.append(annual_cost)

    cost_min = min(costs) if costs else 0.0
    cost_max = max(costs) if costs else 1.0
    cost_span = max(1e-6, cost_max - cost_min)

    # compute weights
    factor = max(0.0, 1.0 - cost_weight)
    w_range = 0.4 * factor
    w_capacity = 0.3 * factor
    w_util = 0.3 * factor

    for idx, ac in aircraft_df.iterrows():
        perf = evaluate_aircraft_mission(ac, {"annual_flight_hours": mission.get("annual_flight_hours", 300),
                                             "average_trip_distance_nm": mission["average_trip_distance_nm"],
                                             "average_passengers": mission["average_passengers"]})

        annual_cost = calculate_total_annual_cost(
            fixed_costs=fixed_costs,
            fuel_burn_gph=ac.get("fuel_burn_gph", 0),
            maintenance_cost_per_hour=maintenance_cost_per_hour,
            annual_flight_hours=mission.get("annual_flight_hours", 300),
            fuel_price_per_gallon=mission.get("fuel_price", mission.get("fuel_price_per_gallon", 6.0))
        )

        # normalized cost score: lower cost -> higher score in [0,1]
        cost_score = 1.0 - ((annual_cost - cost_min) / cost_span)
        cost_score = float(max(0.0, min(1.0, cost_score)))

        mission_fit = (
            w_range * perf["range_score"] +
            w_capacity * perf["capacity_score"] +
            w_util * perf["utilization_score"] +
            cost_weight * cost_score
        )

        rows.append({"Aircraft": ac.get("aircraft", ac.get("Aircraft", "unknown")), "Mission Fit": mission_fit, "Annual Operating Cost": annual_cost})

    df = pd.DataFrame(rows)
    df = df.sort_values(["Mission Fit", "Annual Operating Cost"], ascending=[False, True]).reset_index(drop=True)
    return df.loc[0, "Aircraft"]


def find_break_even_threshold(
    aircraft_df: pd.DataFrame,
    base_mission: Dict[str, Any],
    param: str,
    low: float,
    high: float,
    tol: float = 0.01,
    max_iter: int = 30,
    cost_weight: float = 0.25,
    fixed_costs: float = 550000.0,
    maintenance_cost_per_hour: float = 700.0,
) -> Tuple[float, str]:
    """Binary-search for the threshold in param where the engineering winner changes.
    param is a top-level key in base_mission such as 'average_trip_distance_nm' or 'average_passengers'.

    This version includes an optional cost-aware mission fit: cost_weight controls the
    contribution of normalized annual operating cost to the mission fit.

    Returns (threshold_value, new_winner). If no change within [low, high], returns (None, current_winner).
    """
    current_winner = _compute_engineering_winner(aircraft_df, base_mission, cost_weight=cost_weight, fixed_costs=fixed_costs, maintenance_cost_per_hour=maintenance_cost_per_hour)

    left = float(low)
    right = float(high)

    for i in range(max_iter):
        mid = (left + right) / 2.0
        mission = base_mission.copy()
        mission[param] = mid
        winner = _compute_engineering_winner(aircraft_df, mission, cost_weight=cost_weight, fixed_costs=fixed_costs, maintenance_cost_per_hour=maintenance_cost_per_hour)
        if winner != current_winner:
            # winner flip occurs at or below mid; move right to mid
            right = mid
        else:
            # no flip yet; move left up
            left = mid
        if abs(right - left) <= tol:
            break

    mission = base_mission.copy()
    mission[param] = right
    final_winner = _compute_engineering_winner(aircraft_df, mission, cost_weight=cost_weight, fixed_costs=fixed_costs, maintenance_cost_per_hour=maintenance_cost_per_hour)
    if final_winner == current_winner:
        return None, current_winner
    return right, final_winner
