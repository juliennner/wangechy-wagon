import pandas as pd
from src.data_pipeline import prepare_aircraft_data
from src.mission_profiles import MISSION_PROFILES
from src.mission_analysis import evaluate_aircraft_mission
from src.economics import calculate_annual_fuel_cost, calculate_total_annual_cost, calculate_cost_per_hour
from src.confidence import calculate_data_confidence
from src.mission_dataset_v7 import generate_mission_dataset
from src.ml_engine import train_wangechy_model, predict_current_mission, save_training_result, load_training_result
from src.schema import enrich_engineering_results_for_ml

# Load master data
aircraft_df = prepare_aircraft_data()

# Choose a profile
profile = MISSION_PROFILES['Weekend Explorer']
mission_hours = float(profile['annual_flight_hours'])
mission_distance = float(profile['average_trip_distance_nm'])
mission_passengers = int(profile['average_passengers'])

# Evaluate each aircraft (engineering pipeline)
evaluation_results = []
for _, aircraft in aircraft_df.iterrows():
    mission = {
        'annual_flight_hours': mission_hours,
        'average_trip_distance_nm': mission_distance,
        'average_passengers': mission_passengers,
    }
    mission_result = evaluate_aircraft_mission(aircraft, mission)
    annual_fuel_cost = calculate_annual_fuel_cost(aircraft['fuel_burn_gph'], mission_hours, 6.0)
    annual_cost = calculate_total_annual_cost(
        fixed_costs=150000+100000+300000,
        fuel_burn_gph=aircraft['fuel_burn_gph'],
        maintenance_cost_per_hour=700.0,
        annual_flight_hours=mission_hours,
        fuel_price_per_gallon=6.0,
    )
    cost_per_hour = calculate_cost_per_hour(annual_cost, mission_hours)
    confidence_score = calculate_data_confidence(aircraft['fuel_burn_basis'], aircraft['source_price'], aircraft['source_technical'])
    evaluation_results.append({
        'Aircraft': aircraft['aircraft'],
        'Manufacturer': aircraft['manufacturer'],
        'Category': aircraft['category'],
        'Purchase Price': aircraft['purchase_price_usd'],
        'Range': aircraft['max_range_nm'],
        'Passengers': aircraft['max_passengers'],
        'Fuel Burn': aircraft['fuel_burn_gph'],
        'Annual Fuel Cost': annual_fuel_cost,
        'Annual Operating Cost': annual_cost,
        'Cost / Hour': cost_per_hour,
        'Range Score': mission_result['range_score'],
        'Capacity Score': mission_result['capacity_score'],
        'Utilization Score': mission_result['utilization_score'],
        'Range Margin': mission_result['range_margin_nm'],
        'Data Confidence': confidence_score,
    })
results_df = pd.DataFrame(evaluation_results)

# Generate a small V7 dataset for smoke test
v7 = generate_mission_dataset(aircraft_df, n_missions=200, range_weight=0.4, capacity_weight=0.2, cost_weight=0.25, utilization_weight=0.15, fuel_price=6.0, maintenance_cost_per_hour=700.0, fixed_costs=550000.0, seed=42)
print('V7 rows:', len(v7))

# Train model
training = train_wangechy_model(v7, random_state=42)
print('Training accuracy:', training.accuracy)

# Persist and reload model to verify persistence
from pathlib import Path
model_path = Path('models')
model_path.mkdir(exist_ok=True)
model_file = model_path / 'wangechy_test_model.joblib'
save_training_result(training, str(model_file))
print(f'Saved model to {model_file}')
loaded = load_training_result(str(model_file))
print('Loaded model accuracy:', loaded.accuracy)

# Enrich and predict on current mission
capacity_lookup = aircraft_df.set_index('aircraft')['max_passengers'].to_dict()
enriched = enrich_engineering_results_for_ml(results_df, mission_hours, mission_distance, mission_passengers, capacity_lookup=capacity_lookup)
ml_ranking = predict_current_mission(loaded.model, enriched)
print('\nML ranking preview:')
print(ml_ranking[['Aircraft','ML Win Probability','ML Rank']].head())
print('\nSmoke test completed successfully')
