import pandas as pd
from src.mc_engine import run_monte_carlo


def make_aircraft_df():
    return pd.DataFrame([
        {"aircraft": "A1", "manufacturer": "M1", "fuel_burn_gph": 100.0, "max_range_nm": 1000.0, "max_passengers": 6},
        {"aircraft": "A2", "manufacturer": "M2", "fuel_burn_gph": 150.0, "max_range_nm": 600.0, "max_passengers": 4},
    ])


def test_mc_fast():
    aircraft_df = make_aircraft_df()
    base_mission = {"average_trip_distance_nm": 500.0, "average_passengers": 2, "fuel_price": 6.0}
    agg, meta = run_monte_carlo(aircraft_df, base_mission, mission_hours=300.0, fuel_price=6.0, maintenance_cost_per_hour=700.0, fixed_costs=100000.0, fidelity="FAST", seed=1)
    assert "win_frequency" in agg.columns
    assert meta["n_draws"] == 1
