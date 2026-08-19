from src.data_pipeline import prepare_aircraft_data
from src.mission_profiles import MISSION_PROFILES
from src.mission_dataset_v7 import generate_mission_dataset
from src.ml_engine import resolve_feature_aliases
from src.schema import enrich_engineering_results_for_ml, ML_INFERENCE_EXTRA_COLUMNS

print('Running unit checks...')

aircraft_df = prepare_aircraft_data()

# Build a small V7 dataset
v7 = generate_mission_dataset(aircraft_df, n_missions=10)
print('V7 columns:', list(v7.columns))

# Check that feature alias resolution finds all features on V7
resolved = resolve_feature_aliases(v7)
missing = [k for k,v in resolved.items() if v is None]
if missing:
    raise AssertionError(f"Feature alias resolution failed, missing: {missing}")
print('resolve_feature_aliases OK')

# Enrich engineering results for ML and check expected columns
# Create a simple engineering results dataframe from the first mission aggregation
mission_rows = v7[v7['Mission ID'] == 1]
# aggregate per-aircraft engineering-style results
eng_results = mission_rows.groupby('Aircraft').agg({
    'Annual Operating Cost':'first',
    'Fuel Burn':'first',
    'Max Passengers':'first',
    'Aircraft Range':'first',
}).reset_index()
eng_results = eng_results.rename(columns={'Max Passengers':'Passengers','Annual Operating Cost':'Annual Operating Cost','Fuel Burn':'Fuel Burn','Aircraft Range':'Range'})

enriched = enrich_engineering_results_for_ml(eng_results, mission_hours=200, mission_distance=800, mission_passengers=4, capacity_lookup=None)
print('Enriched columns:', list(enriched.columns))

missing_inference_cols = [c for c in ML_INFERENCE_EXTRA_COLUMNS if c not in enriched.columns]
if missing_inference_cols:
    raise AssertionError(f"Enrichment failed — missing ML inference columns: {missing_inference_cols}")

print('enrich_engineering_results_for_ml OK')
print('All unit checks passed.')
