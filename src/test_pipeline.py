from src.data_pipeline import (
    prepare_aircraft_data,
    generate_data_quality_report
)


aircraft_df = prepare_aircraft_data()

report = generate_data_quality_report(
    aircraft_df
)


print("\nDATA QUALITY REPORT")
print("====================")

for key, value in report.items():

    print(f"{key}: {value}")