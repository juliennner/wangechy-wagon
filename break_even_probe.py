from src.data_pipeline import prepare_aircraft_data
from src.sensitivity import find_break_even_threshold

if __name__ == '__main__':
    aircraft_df = prepare_aircraft_data()

    base_mission = {
        'average_trip_distance_nm': 750.0,
        'average_passengers': 6,
        'annual_flight_hours': 300
    }

    print('Current mission:', base_mission)

    res = find_break_even_threshold(aircraft_df, base_mission, 'average_trip_distance_nm', 200.0, 2000.0, tol=1.0, max_iter=40)
    print('Distance break-even result:', res)

    res2 = find_break_even_threshold(aircraft_df, base_mission, 'average_passengers', 1, 20, tol=1.0, max_iter=40)
    print('Passenger break-even result:', res2)
