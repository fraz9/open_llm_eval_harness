from typing import Any

from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_tabular_model(name: str, task: str, calibrate: str = "none") -> Any:
    if task == "classification":
        if name == "logistic":
            base = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("clf", LogisticRegression(max_iter=200)),
                ]
            )
        elif name == "random_forest":
            base = RandomForestClassifier(n_estimators=300, random_state=0)
        else:
            raise ValueError(f"Unknown classification model: {name}")
        if calibrate in ("sigmoid", "isotonic"):
            method = "sigmoid" if calibrate == "sigmoid" else "isotonic"
            return CalibratedClassifierCV(base, cv=5, method=method)
        return base
    elif task == "regression":
        if name == "linear":
            return Pipeline([("scaler", StandardScaler()), ("reg", LinearRegression())])
        else:
            raise ValueError(f"Unknown regression model: {name}")
    else:
        raise ValueError(f"Unsupported task: {task}")
