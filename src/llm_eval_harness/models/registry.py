from typing import Any

from .tabular import build_tabular_model


def get_model(name: str, task: str, calibrate: str = "none") -> Any:
    if task in ("classification", "regression"):
        return build_tabular_model(name=name, task=task, calibrate=calibrate)
    raise ValueError(f"Unsupported task: {task}")
