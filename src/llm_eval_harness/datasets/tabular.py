from typing import Any, Dict, Tuple

import numpy as np
from sklearn.datasets import load_breast_cancer, load_diabetes


def load_tabular_dataset(name: str) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Return (X, y, meta) for simple tabular datasets.

    Supported:
      - breast_cancer (classification)
      - diabetes (regression)
    """
    if name == "breast_cancer":
        data = load_breast_cancer()
        return (
            data.data,
            data.target,
            {"task": "classification", "feature_names": list(data.feature_names)},
        )
    elif name == "diabetes":
        data = load_diabetes()
        return data.data, data.target, {"task": "regression", "feature_names": None}
    else:
        raise ValueError(f"Unknown tabular dataset: {name}")
