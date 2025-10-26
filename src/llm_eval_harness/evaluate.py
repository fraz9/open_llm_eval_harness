import json
import os
import time
from typing import Any, Dict, Literal, Optional

import numpy as np
from sklearn.model_selection import train_test_split

from .datasets import load_tabular_dataset
from .metrics import classification_metrics, regression_metrics
from .models import get_model

Task = Literal["classification", "regression"]


def _ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def _save_json(path: str, obj: Dict[str, Any]):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True)


def _save_predictions(
    path: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None,
):
    import pandas as pd

    df = {"y_true": y_true, "y_pred": y_pred}
    if y_proba is not None:
        df["y_proba"] = y_proba
    pd.DataFrame(df).to_csv(path, index=False)


def run_evaluation(
    task: Task,
    dataset_name: str,
    model_name: str,
    test_size: float = 0.2,
    seed: int = 42,
    calibrate: str = "none",
    output_dir: str = "outputs/run",
    verbosity: int = 1,
) -> Dict[str, Any]:
    _ensure_dir(output_dir)

    # Load data (tabular baseline for now)
    X, y, meta = load_tabular_dataset(dataset_name)
    assert meta["task"] == task, (
        f"Dataset task mismatch. Got {meta['task']} but CLI requested {task}."
    )
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=seed,
        stratify=y if task == "classification" else None,
    )

    # Build model
    model = get_model(model_name, task=task, calibrate=calibrate)

    # Fit + time
    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    fit_s = time.perf_counter() - t0

    # Predict + time
    t1 = time.perf_counter()
    y_pred = model.predict(X_test)
    pred_s = time.perf_counter() - t1

    # Probas for classification
    y_proba = None
    if task == "classification":
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(X_test)
            if proba.ndim == 2 and proba.shape[1] == 2:
                y_proba = proba[:, 1]  # positive class prob

    # Metrics
    if task == "classification":
        metrics = classification_metrics(y_test, y_pred, y_proba)
    else:
        metrics = regression_metrics(y_test, y_pred)

    # Timing
    timing = {"fit_seconds": fit_s, "predict_seconds": pred_s}

    # Save artifacts
    _save_json(os.path.join(output_dir, "metrics.json"), metrics)
    _save_json(os.path.join(output_dir, "timing.json"), timing)
    _save_predictions(
        os.path.join(output_dir, "predictions.csv"), y_test, y_pred, y_proba
    )

    if verbosity:
        print(f"[ok] metrics: {metrics}")
        print(f"[ok] timing: {timing}")
        print(f"[ok] saved to: {output_dir}")

    return {"metrics": metrics, "timing": timing, "output_dir": output_dir}

