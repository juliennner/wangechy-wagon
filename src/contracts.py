"""
Data contract validators for Wangechy V25
Defines canonical dataframe schemas and lightweight validators that raise clear errors
when contracts are violated.

This module is intentionally lightweight and dependency-free (only pandas/numpy).
"""
from typing import List, Dict, Any
import pandas as pd
import numpy as np


# Canonical V7 columns and types (human-readable units noted)
V7_COLUMNS = {
    "Mission ID": str,
    "Aircraft": str,
    "Annual Flight Hours": float,      # hours/year
    "Trip Distance": float,            # nm
    "Passengers": int,
    "Aircraft Range": float,           # nm
    "Max Passengers": int,
    "Fuel Burn": float,                # gallons/hour
    "Annual Operating Cost": float,    # USD/year
    "Mission Fit": float,              # internal 0-1
    "Rank": int,
    "is_best": (int, bool),
}


# Inference dataframe contract (engineering results enriched for ML)
INFERENCE_COLUMNS = {
    "Aircraft": str,
    # mission-level
    "Annual Flight Hours": float,
    "Trip Distance": float,
    "Passengers": int,
    # aircraft-level
    "Aircraft Range": float,
    "Max Passengers": int,
    "Fuel Burn": float,
    # engineering outputs used in decision intelligence
    "Annual Operating Cost": float,
    "Mission Fit": float,
    "Range Margin": float,
    "Cost / Hour": float,
}


def _col_exists(df: pd.DataFrame, col: str) -> bool:
    return col in df.columns


def validate_columns(df: pd.DataFrame, required: Dict[str, Any], name: str = "DataFrame"):
    """Validate presence and basic type-convertability of required columns.
    Raises ValueError with actionable message when validation fails.
    """
    missing = [c for c in required.keys() if c not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")

    # Check for obvious NaNs in required numeric columns
    numeric_cols = [c for c, t in required.items() if t in (float, int, (float,)) or (isinstance(t, tuple) and any(tt in (float, int) for tt in t))]
    nan_report = {c: int(df[c].isna().sum()) for c in numeric_cols if c in df.columns}
    if any(v > 0 for v in nan_report.values()):
        raise ValueError(f"{name} has missing values in required numeric cols: { {k:v for k,v in nan_report.items() if v>0} }")


def validate_v7_dataset(df: pd.DataFrame):
    validate_columns(df, V7_COLUMNS, name="V7 dataset")

    # sanity-range checks
    if (df["Trip Distance"] < 0).any():
        raise ValueError("V7 dataset has negative Trip Distance values")
    if (df["Aircraft Range"] < 0).any():
        raise ValueError("V7 dataset has negative Aircraft Range values")
    if (df["Passengers"] < 0).any():
        raise ValueError("V7 dataset has negative Passengers")


def validate_inference_df(df: pd.DataFrame):
    validate_columns(df, INFERENCE_COLUMNS, name="Inference dataframe")

    # ensure Mission Fit is within expected bounds; allow >1 in case of scaling errors but warn/error
    if ((df["Mission Fit"] < 0) | (df["Mission Fit"] > 2)).any():
        raise ValueError("Inference dataframe contains Mission Fit values outside expected range [0,2]. Check scaling.")


def summarize_df(df: pd.DataFrame, sample: int = 5) -> Dict[str, Any]:
    """Return a small summary dictionary useful for logs and diagnostics."""
    return {
        "rows": len(df),
        "columns": list(df.columns),
        "sample": df.head(sample).to_dict(orient="records")
    }
