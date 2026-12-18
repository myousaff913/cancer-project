from pathlib import Path

import joblib
import pandas as pd


def load_pipeline(path: str | Path):
    """Load a persisted pipeline artifact without training it."""
    model_path = Path(path)
    if not model_path.exists():
        raise FileNotFoundError(f"Model artifact not found: {model_path}")
    return joblib.load(model_path)


def predict_probability(pipeline, frame: pd.DataFrame) -> float:
    """Return the model probability for the positive lung-cancer class."""
    if not hasattr(pipeline, "predict_proba"):
        raise TypeError("Loaded model does not support probability prediction")

    probability = pipeline.predict_proba(frame)
    if probability.shape[1] != 2:
        raise ValueError("Expected a binary classifier with two probability columns")
    return float(probability[0, 1])
