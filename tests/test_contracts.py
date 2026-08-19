import pandas as pd
from src.contracts import validate_v7_dataset


def make_minimal_v7():
    rows = [
        {
            "Mission ID": "m1",
            "Aircraft": "A1",
            "Annual Flight Hours": 400.0,
            "Trip Distance": 500.0,
            "Passengers": 4,
            "Aircraft Range": 1200.0,
            "Max Passengers": 6,
            "Fuel Burn": 200.0,
            "Annual Operating Cost": 1_000_000.0,
            "Mission Fit": 0.8,
            "Rank": 1,
            "is_best": 1,
        }
    ]
    return pd.DataFrame(rows)


def test_validate_v7_passes():
    df = make_minimal_v7()
    validate_v7_dataset(df)


def test_validate_v7_missing_raises():
    df = make_minimal_v7()
    df = df.drop(columns=["Trip Distance"])
    try:
        validate_v7_dataset(df)
        assert False, "Expected ValueError"
    except ValueError:
        assert True
