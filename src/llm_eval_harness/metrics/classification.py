from typing import Any, Dict, Optional

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
)


def _expected_calibration_error(
    probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10
) -> float:
    # Simple ECE: equally spaced bins over [0,1]
    # Use max confidence as confidence proxy for multi-class;
    # here we assume binary (proba of class 1)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        idx = (probs >= lo) & (probs < hi)
        if not np.any(idx):
            continue
        conf = probs[idx].mean()
        acc = (y_true[idx] == (probs[idx] >= 0.5)).mean()
        ece += (idx.mean()) * abs(conf - acc)
    return float(ece)


def classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "f1": float(f1_score(y_true, y_pred)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred)),
        "recall": float(recall_score(y_true, y_pred)),
    }
    if y_proba is not None and y_proba.ndim == 1:
        out["brier"] = float(brier_score_loss(y_true, y_proba))
        out["ece_10bin"] = _expected_calibration_error(y_proba, y_true, n_bins=10)
    return out
