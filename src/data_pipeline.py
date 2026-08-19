from pathlib import Path
import pandas as pd


# ==========================================
# CONFIGURATION
# ==========================================

DATA_PATH = Path("data/aircraft.csv")


REQUIRED_COLUMNS = [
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
    "notes"
]


NUMERIC_COLUMNS = [
    "purchase_price_usd",
    "fuel_burn_gph",
    "max_range_nm",
    "max_passengers"
]


# ==========================================
# LOAD DATA
# ==========================================

def load_aircraft_data(path=DATA_PATH):

    df = pd.read_csv(path)

    return df


# ==========================================
# VALIDATE SCHEMA
# ==========================================

def validate_schema(df):

    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    return True


# ==========================================
# CLEAN DATA TYPES
# ==========================================

def clean_data_types(df):

    df = df.copy()

    for column in NUMERIC_COLUMNS:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    return df


# ==========================================
# VALIDATE NUMERIC VALUES
# ==========================================

def validate_numeric_values(df):

    for column in NUMERIC_COLUMNS:

        if df[column].isna().any():

            bad_rows = df[
                df[column].isna()
            ]

            raise ValueError(
                f"Invalid or missing numeric values "
                f"in '{column}' at rows "
                f"{bad_rows.index.tolist()}"
            )

    if (df["purchase_price_usd"] <= 0).any():
        raise ValueError(
            "Aircraft purchase prices must be greater than zero."
        )

    if (df["fuel_burn_gph"] <= 0).any():
        raise ValueError(
            "Fuel burn must be greater than zero."
        )

    if (df["max_range_nm"] <= 0).any():
        raise ValueError(
            "Aircraft range must be greater than zero."
        )

    if (df["max_passengers"] <= 0).any():
        raise ValueError(
            "Passenger capacity must be greater than zero."
        )

    return True


# ==========================================
# VALIDATE DUPLICATES
# ==========================================

def validate_duplicates(df):

    duplicates = df[
        df["aircraft"].duplicated(keep=False)
    ]

    if not duplicates.empty:

        raise ValueError(
            "Duplicate aircraft detected: "
            f"{duplicates['aircraft'].tolist()}"
        )

    return True


# ==========================================
# MASTER PIPELINE
# ==========================================

def prepare_aircraft_data(path=DATA_PATH):

    df = load_aircraft_data(path)

    validate_schema(df)

    df = clean_data_types(df)

    validate_numeric_values(df)

    validate_duplicates(df)

    return df

def generate_data_quality_report(df):

    report = {
        "rows": len(df),
        "columns": len(df.columns),
        "missing_values": int(
            df.isna().sum().sum()
        ),
        "duplicate_aircraft": int(
            df["aircraft"].duplicated().sum()
        ),
        "numeric_columns": NUMERIC_COLUMNS
    }

    return report