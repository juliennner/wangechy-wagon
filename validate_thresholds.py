from src.data_pipeline import prepare_aircraft_data
from src.sensitivity import find_break_even_threshold
from src.mc_engine import run_monte_carlo

if __name__ == '__main__':
    aircraft_df = prepare_aircraft_data()

    base_mission = {
        'average_trip_distance_nm': 750.0,
        'average_passengers': 6,
        'annual_flight_hours': 300,
        'fuel_price': 6.0
    }

    print('Base mission:', base_mission)

    # Find deterministic thresholds (cost-aware)
    dist_thresh, dist_new = find_break_even_threshold(aircraft_df, base_mission, 'average_trip_distance_nm', 200.0, 2000.0, tol=1.0, max_iter=40)
    pax_thresh, pax_new = find_break_even_threshold(aircraft_df, base_mission, 'average_passengers', 1, 20, tol=1.0, max_iter=40)
    fuel_thresh, fuel_new = find_break_even_threshold(aircraft_df, base_mission, 'fuel_price', 2.0, 20.0, tol=0.5, max_iter=40)

    print('Deterministic thresholds found:')
    print(' Distance:', dist_thresh, dist_new)
    print(' Passengers:', pax_thresh, pax_new)
    print(' Fuel price:', fuel_thresh, fuel_new)

    # Define MC validation helper
    def mc_validate(mission_param, value, delta_fraction=0.1):
        mission_low = base_mission.copy()
        mission_mid = base_mission.copy()
        mission_high = base_mission.copy()

        mission_low[mission_param] = max(0.0, value * (1.0 - delta_fraction))
        mission_mid[mission_param] = value
        mission_high[mission_param] = value * (1.0 + delta_fraction)

        for label, m in [('low', mission_low), ('mid', mission_mid), ('high', mission_high)]:
            print(f"\nRunning MC for {mission_param}={m[mission_param]} ({label})")
            agg, meta = run_monte_carlo(aircraft_df, m, mission_hours=m['annual_flight_hours'], fuel_price=m.get('fuel_price', 6.0), maintenance_cost_per_hour=700.0, fixed_costs=550000.0, fidelity='STANDARD', fidelity_params=None, seed=42)
            top = agg.sort_values('win_frequency', ascending=False).head(5)
            print('Top winners (win_frequency, success_probability, median_cost):')
            print(top[['Aircraft','win_frequency','success_probability','median_cost']])

    # Validate passenger threshold if found
    if pax_thresh is not None:
        mc_validate('average_passengers', pax_thresh)

    if fuel_thresh is not None:
        mc_validate('fuel_price', fuel_thresh)

    if dist_thresh is not None:
        mc_validate('average_trip_distance_nm', dist_thresh)

    print('\nValidation complete')
