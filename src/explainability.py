"""
Explainability helpers: SHAP wrappers for tree models and graceful degradation
if shap is not installed.

Contains:
- compute_shap_values(model, X): returns (shap_values, expected_value) or (None, None) if shap not available
- format_shap_contributions(shap_values, X, feature_names, top_k=8): returns a list of top contributors

These helpers keep domain code out of app.py and centralize shap usage.
"""
from typing import Optional, Tuple, List, Dict
import numpy as np
import pandas as pd
import logging


def compute_shap_values(model, X: pd.DataFrame) -> Tuple[Optional[np.ndarray], Optional[float]]:
    try:
        import shap
    except Exception as e:
        logging.warning("shap is not available: %s", e)
        return None, None

    try:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X)
        expected_value = explainer.expected_value
        return shap_values, expected_value
    except Exception as e:
        logging.exception("Failed computing shap values: %s", e)
        return None, None


def compute_fallback_contributions(model, X: pd.DataFrame, row_idx: int = 0, top_k: int = 8) -> List[Dict[str, object]]:
    """Approximate per-feature local contributions when SHAP is unavailable.

    Approach (heuristic):
    - Use model.feature_importances_ (tree models) as global importance weights.
    - Compute standardized deviation of the target row from the column mean: (x - mean)/std
    - Contribution = feature_importance * standardized_deviation

    Returns a list of dicts with keys: feature, value, contribution (float).
    This is a heuristic fallback and should be presented as such in the UI.
    """
    try:
        import numpy as _np
    except Exception:
        _np = np

    contributions = []

    # Try to get feature importances
    importances = getattr(model, "feature_importances_", None)
    if importances is None:
        # No sensible fallback for non-tree models
        return []

    # Align lengths
    feature_names = list(X.columns)
    if len(importances) != len(feature_names):
        # try to truncate or pad importances
        imp = list(importances)[: len(feature_names)]
        if len(imp) < len(feature_names):
            imp = imp + [0.0] * (len(feature_names) - len(imp))
        importances = _np.array(imp)

    # compute column means and stds
    means = X.mean(axis=0)
    stds = X.std(axis=0).replace({0: _np.nan})
    stds = stds.fillna(1.0)

    row = X.iloc[row_idx]

    for i, fname in enumerate(feature_names):
        val = float(row.iloc[i]) if not _np.isnan(row.iloc[i]) else 0.0
        mean = float(means.iloc[i])
        std = float(stds.iloc[i]) if not _np.isnan(stds.iloc[i]) else 1.0
        z = (val - mean) / std if std > 0 else (val - mean)
        contrib = float(importances[i] * z)
        contributions.append({"feature": fname, "value": val, "shap": contrib})

    contributions = sorted(contributions, key=lambda x: abs(x["shap"]), reverse=True)
    return contributions[:top_k]


def summarize_shap_for_row(shap_values: np.ndarray, X: pd.DataFrame, feature_names: List[str], row_idx: int = 0, top_k: int = 8) -> List[Dict[str, object]]:
    """Return ordered list of top_k contributors for a single row.
    shap_values expected shape: list-of-arrays (for classification) or 2D array (regression/binary) depending on model.
    For tree classifiers shap_values may be list for each class; we pick class=1 if available.
    If shap_values is None, callers should invoke compute_fallback_contributions instead.
    """
    if shap_values is None:
        return []

    # If shap_values is a list (classes), pick the last class if present (often class index 1)
    if isinstance(shap_values, list):
        # Try to select class 1 if exists
        try:
            arr = shap_values[1]
        except Exception:
            arr = shap_values[-1]
    else:
        arr = shap_values

    if arr.ndim == 2:
        row_values = arr[row_idx]
    else:
        # fallback
        row_values = np.ravel(arr)[: len(feature_names)]

    contributions = []
    for i, fname in enumerate(feature_names):
        contributions.append({"feature": fname, "value": X.iloc[row_idx, i], "shap": float(row_values[i])})

    contributions = sorted(contributions, key=lambda x: abs(x["shap"]), reverse=True)
    return contributions[:top_k]
