import pandas as pd
import numpy as np

from dataclasses import dataclass
import joblib
from pathlib import Path
import logging

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
)
from sklearn.model_selection import GroupShuffleSplit

# Set up a simple module logger
LOGS_DIR = Path("logs")
LOGS_DIR.mkdir(exist_ok=True)
logging.basicConfig(
    filename=LOGS_DIR / "ml_engine.log",
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)


# ============================================================
# V8 FEATURE CONTRACT
# ============================================================

FEATURES = [
    "annual_flight_hours",
    "trip_distance_nm",
    "mission_passengers",
    "aircraft_range_nm",
    "max_passengers",
    "fuel_burn_gph",
    "annual_operating_cost",
    "purchase_price_usd",
]


# ============================================================
# TRAINING RESULT
# ============================================================

@dataclass
class MLTrainingResult:

    model: object

    features: list

    accuracy: float

    macro_f1: float

    feature_importance: pd.DataFrame

    classification_report_text: str

    train_missions: int

    test_missions: int

    train_rows: int

    test_rows: int

    # Optionally store test set labels and predicted probabilities for diagnostics/calibration
    test_y: list | None = None

    test_probabilities: list | None = None

    def __getitem__(self, key):

        return getattr(
            self,
            key
        )

    def get(
        self,
        key,
        default=None
    ):

        return getattr(
            self,
            key,
            default
        )


# ============================================================
# COLUMN RESOLUTION
# ============================================================

def resolve_column(
    df,
    aliases
):

    normalized = {
        str(column).strip().lower(): column
        for column in df.columns
    }

    for alias in aliases:

        key = str(
            alias
        ).strip().lower()

        if key in normalized:

            return normalized[key]

    return None


# ============================================================
# PREPARE FEATURES
# ============================================================

def resolve_feature_aliases(df):
    """Return a dict mapping canonical feature names to resolved dataframe columns.

    Also logs the mapping for diagnostics.
    """
    column_map = {
        "annual_flight_hours": [
            "Annual Flight Hours",
            "Flight Hours",
        ],
        "trip_distance_nm": [
            "Trip Distance",
            "Trip Distance (nm)",
        ],
        "mission_passengers": [
            "Mission Passengers",
            "Passengers",
        ],
        "aircraft_range_nm": [
            "Aircraft Range",
            "Range",
            "Max Range",
        ],
        "max_passengers": [
            "Max Passengers",
            "Capacity",
        ],
        "fuel_burn_gph": [
            "Fuel Burn",
            "Fuel Burn (gph)",
        ],
        "annual_operating_cost": [
            "Annual Operating Cost",
            "Annual Cost",
        ],
        "purchase_price_usd": [
            "Purchase Price",
            "Purchase Price ($)",
        ],
    }

    resolved = {}
    for canonical_name, aliases in column_map.items():
        col = resolve_column(df, aliases)
        resolved[canonical_name] = col

    # Log mapping for diagnostics
    try:
        logging.info("Resolved feature aliases: %s", resolved)
    except Exception:
        pass

    return resolved


def prepare_ml_features(df):

    # Use the resolver to find source columns
    resolved = resolve_feature_aliases(df)

    prepared = pd.DataFrame(index=df.index)

    missing = []

    for canonical_name in resolved:
        source_column = resolved[canonical_name]
        if source_column is None:
            missing.append(canonical_name)
            continue
        prepared[canonical_name] = pd.to_numeric(df[source_column], errors="coerce")

    if missing:
        raise ValueError(
            "Could not resolve the following ML features: "
            f"{missing}\n\n"
            f"Available columns are:\n"
            f"{list(df.columns)}"
        )

    return prepared[FEATURES]


# ============================================================
# TARGET
# ============================================================

def prepare_target(df):

    target_column = resolve_column(
        df,
        [
            "is_best",
            "Is Best",
            "Winner",
            "winner",
            "Best",
        ]
    )

    if target_column is None:

        raise ValueError(
            "V8 requires the V7 target column "
            "'is_best'.\n\n"
            f"Available columns:\n"
            f"{list(df.columns)}"
        )

    target = df[
        target_column
    ]

    if target.dtype == bool:

        return target.astype(int)

    if target.dtype == object:

        return (
            target
            .astype(str)
            .str.strip()
            .str.lower()
            .map(
                {
                    "true": 1,
                    "false": 0,
                    "yes": 1,
                    "no": 0,
                    "winner": 1,
                    "best": 1,
                    "1": 1,
                    "0": 0,
                }
            )
            .fillna(0)
            .astype(int)
        )

    return (
        pd.to_numeric(
            target,
            errors="coerce"
        )
        .fillna(0)
        .astype(int)
    )


# ============================================================
# MISSION GROUPS
# ============================================================

def prepare_groups(df):

    mission_column = resolve_column(
        df,
        [
            "Mission ID",
            "mission_id",
            "Mission",
            "mission",
        ]
    )

    if mission_column is not None:

        return (
            df[
                mission_column
            ]
            .astype(str)
        )

    fallback_columns = [

        resolve_column(
            df,
            ["Annual Flight Hours"]
        ),

        resolve_column(
            df,
            ["Trip Distance"]
        ),

        resolve_column(
            df,
            ["Passengers"]
        ),
    ]

    fallback_columns = [
        column
        for column in fallback_columns
        if column is not None
    ]

    if fallback_columns:

        return (
            df[
                fallback_columns
            ]
            .astype(str)
            .agg(
                "|".join,
                axis=1
            )
        )

    raise ValueError(
        "V8 could not identify mission groups."
    )


# ============================================================
# TRAINING SCHEMA VALIDATION
# ============================================================

def validate_training_dataset(df):

    required_columns = [

        "Annual Flight Hours",
        "Trip Distance",
        "Passengers",
        "Aircraft Range",
        "Max Passengers",
        "Fuel Burn",
        "Annual Operating Cost",
        "Purchase Price",
        "is_best",
    ]

    missing = [
        column
        for column in required_columns
        if resolve_column(
            df,
            [column]
        ) is None
    ]

    if missing:

        raise ValueError(
            "V8 received the wrong dataframe.\n\n"
            "V8 training must receive the V7 "
            "mission dataset.\n\n"
            f"Missing columns: {missing}\n\n"
            f"Received columns:\n{list(df.columns)}"
        )


# ============================================================
# TRAIN MODEL
# ============================================================

def train_model(
    mission_dataset,
    random_state=42,
    model_params: dict | None = None,
):

    if not isinstance(
        mission_dataset,
        pd.DataFrame
    ):

        raise TypeError(
            "V8 training input must be a pandas DataFrame."
        )

    validate_training_dataset(
        mission_dataset
    )

    X = prepare_ml_features(
        mission_dataset
    )

    y = prepare_target(
        mission_dataset
    )

    groups = prepare_groups(
        mission_dataset
    )

    valid_rows = (
        X.notna().all(axis=1)
        & y.notna()
    )

    X = X.loc[
        valid_rows
    ]

    y = y.loc[
        valid_rows
    ]

    groups = groups.loc[
        valid_rows
    ]

    if len(X) < 20:

        raise ValueError(
            "Not enough valid training rows. "
            f"Only {len(X)} rows remain."
        )

    if y.nunique() < 2:

        raise ValueError(
            "V8 training data contains only one "
            "target class. The dataset needs both "
            "winning and non-winning aircraft."
        )

    # --------------------------------------------------------
    # GROUPED TRAIN / TEST SPLIT
    # --------------------------------------------------------

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=int(
            random_state
        )
    )

    train_idx, test_idx = next(
        splitter.split(
            X,
            y,
            groups=groups
        )
    )

    X_train = X.iloc[
        train_idx
    ]

    X_test = X.iloc[
        test_idx
    ]

    y_train = y.iloc[
        train_idx
    ]

    y_test = y.iloc[
        test_idx
    ]

    train_groups = groups.iloc[
        train_idx
    ]

    test_groups = groups.iloc[
        test_idx
    ]

    # --------------------------------------------------------
    # RANDOM FOREST
    # --------------------------------------------------------

    # Default model parameters
    rf_params = {
        "n_estimators": 300,
        "max_depth": 12,
        "min_samples_leaf": 2,
        "class_weight": "balanced",
        "random_state": int(random_state),
        "n_jobs": -1,
    }

    if model_params:
        # allow overriding defaults
        rf_params.update(model_params)

    model = RandomForestClassifier(**rf_params)

    model.fit(
        X_train,
        y_train
    )

    predictions = model.predict(
        X_test
    )

    # predicted probabilities for positive class if available
    probas = None
    classes = list(getattr(model, "classes_", []))
    if hasattr(model, "predict_proba") and 1 in classes:
        probas = model.predict_proba(X_test)
        winner_index = classes.index(1)
        win_probability_test = probas[:, winner_index]
    elif hasattr(model, "predict_proba"):
        probas = model.predict_proba(X_test)
        # fallback: take probability of last class
        win_probability_test = probas[:, -1]
    else:
        import numpy as _np
        win_probability_test = _np.zeros(len(X_test))

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    macro_f1 = f1_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    report = classification_report(
        y_test,
        predictions,
        zero_division=0
    )

    feature_importance = (
        pd.DataFrame(
            {
                "Feature": FEATURES,

                "Importance":
                    model.feature_importances_,
            }
        )
        .sort_values(
            "Importance",
            ascending=False
        )
        .reset_index(
            drop=True
        )
    )

    return MLTrainingResult(

        model=model,

        features=FEATURES.copy(),

        accuracy=float(
            accuracy
        ),

        macro_f1=float(
            macro_f1
        ),

        feature_importance=
            feature_importance,

        classification_report_text=
            report,

        train_missions=int(
            train_groups.nunique()
        ),

        test_missions=int(
            test_groups.nunique()
        ),

        train_rows=len(
            X_train
        ),

        test_rows=len(
            X_test
        ),

        test_y=y_test.tolist(),
        test_probabilities=win_probability_test.tolist(),
    )


# ============================================================
# PUBLIC TRAINING API
# ============================================================

def train_wangechy_model(
    mission_dataset,
    random_state=42,
    model_params: dict | None = None,
):

    return train_model(
        mission_dataset,
        random_state=random_state,
        model_params=model_params,
    )


# ============================================================
# LIVE PREDICTION
# ============================================================

def predict_current_mission(
    model,
    current_results_df
):

    X_live = prepare_ml_features(
        current_results_df
    )

    probabilities = model.predict_proba(
        X_live
    )

    classes = list(
        model.classes_
    )

    if 1 in classes:

        winner_index = classes.index(
            1
        )

        win_probability = (
            probabilities[
                :,
                winner_index
            ]
        )

    else:

        win_probability = np.zeros(
            len(X_live)
        )

    output = (
        current_results_df
        .copy()
    )

    # IMPORTANT:
    # Keep this as 0–1 internally.
    # app.py converts it to percentage.
    output[
        "ML Win Probability"
    ] = win_probability

    output[
        "ML Rank"
    ] = (
        output[
            "ML Win Probability"
        ]
        .rank(
            ascending=False,
            method="min"
        )
        .astype(int)
    )

    return (
        output
        .sort_values(
            "ML Win Probability",
            ascending=False
        )
        .reset_index(
            drop=True
        )
    )


# ============================================================
# COMPATIBILITY WRAPPER
# ============================================================

def predict_wangechy_model(
    model,
    current_results_df
):

    return predict_current_mission(
        model,
        current_results_df
    )


# ============================================================
# FEATURE IMPORTANCE
# ============================================================

def feature_importance_table(
    model_result
):

    table = (
        model_result
        .feature_importance
        .copy()
    )

    table[
        "Importance"
    ] = (
        table[
            "Importance"
        ] * 100
    )

    return table


# ============================================================
# MODEL PERSISTENCE
# ============================================================

MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)


def _write_metadata(path: Path, metadata: dict):
    try:
        meta_path = path.with_suffix(path.suffix + ".meta.json")
        import json
        meta_path.write_text(json.dumps(metadata, indent=2))
        logging.info("Wrote metadata to %s", str(meta_path))
    except Exception as e:
        logging.exception("Failed to write metadata: %s", e)


def save_training_result(training_result: MLTrainingResult, path: str | Path, metadata: dict | None = None):
    """Persist the MLTrainingResult to disk using joblib and write metadata JSON."""
    dest = Path(path)
    joblib.dump(training_result, dest)
    logging.info("Saved training result to %s", str(dest))
    if metadata is None:
        metadata = {}
    # Add minimal metadata
    metadata.setdefault("accuracy", float(training_result.accuracy))
    metadata.setdefault("macro_f1", float(training_result.macro_f1))
    metadata.setdefault("train_missions", int(training_result.train_missions))
    metadata.setdefault("test_missions", int(training_result.test_missions))
    metadata.setdefault("trained_at", pd.Timestamp.now().isoformat())
    _write_metadata(dest, metadata)


def load_training_result(path: str | Path) -> MLTrainingResult:
    dest = Path(path)
    if not dest.exists():
        raise FileNotFoundError(f"Model file not found: {dest}")
    training_result = joblib.load(dest)
    logging.info("Loaded training result from %s", str(dest))
    return training_result


def load_model_metadata(path: str | Path) -> dict | None:
    """Load metadata JSON for a persisted model file if available."""
    dest = Path(path)
    meta_path = dest.with_suffix(dest.suffix + ".meta.json")
    if meta_path.exists():
        import json
        try:
            return json.loads(meta_path.read_text())
        except Exception:
            logging.exception("Failed to read metadata %s", meta_path)
            return None
    return None


# ============================================================
# CALIBRATION & DIAGNOSTICS
# ============================================================

def compute_brier_score(y_true, y_prob):
    """Compute the Brier score for binary predictions.
    y_true: array-like of {0,1}
    y_prob: array-like of probabilities for class 1
    """
    import numpy as _np
    y_true_arr = _np.asarray(y_true).astype(float)
    y_prob_arr = _np.asarray(y_prob).astype(float)
    return float((_np.square(y_prob_arr - y_true_arr)).mean())


def calibration_curve_points(y_true, y_prob, n_bins=10):
    """Return points for a reliability diagram (bin centers, observed prob).
    Returns dict: {"prob_true":[...], "prob_pred":[...], "counts":[...]}
    """
    import numpy as _np
    y_true_arr = _np.asarray(y_true).astype(float)
    y_prob_arr = _np.asarray(y_prob).astype(float)

    bins = _np.linspace(0.0, 1.0, n_bins + 1)
    inds = _np.digitize(y_prob_arr, bins) - 1
    prob_true = []
    prob_pred = []
    counts = []
    bin_centers = []
    for i in range(n_bins):
        mask = inds == i
        count = int(mask.sum())
        counts.append(count)
        if count == 0:
            prob_true.append(None)
            prob_pred.append((bins[i] + bins[i+1]) / 2.0)
        else:
            prob_true.append(float(y_true_arr[mask].mean()))
            prob_pred.append(float(y_prob_arr[mask].mean()))
        bin_centers.append((bins[i] + bins[i+1]) / 2.0)

    return {"prob_true": prob_true, "prob_pred": prob_pred, "counts": counts, "bin_centers": bin_centers}
