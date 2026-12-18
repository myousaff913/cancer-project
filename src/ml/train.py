from pathlib import Path
from typing import Dict, Tuple

import joblib
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from config import MODELS_DIR, RANDOM_STATE
from src.preprocessing.pipeline import create_preprocessor


def train_logistic_baseline(
    train_x,
    train_y,
) -> Pipeline:
    """Train the logistic-regression baseline on training data only."""
    pipeline = Pipeline(
        steps=[
            ("preprocessor", create_preprocessor()),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=RANDOM_STATE,
                    solver="lbfgs",
                ),
            ),
        ]
    )
    pipeline.fit(train_x, train_y)
    return pipeline


def save_baseline(
    pipeline: Pipeline,
    metadata: Dict,
    model_dir: str | Path = MODELS_DIR,
) -> Tuple[Path, Path]:
    """Save the complete pipeline and JSON-compatible metadata."""
    directory = Path(model_dir)
    directory.mkdir(parents=True, exist_ok=True)

    model_path = directory / "baseline_pipeline.joblib"
    metadata_path = directory / "baseline_metadata.json"

    joblib.dump(pipeline, model_path)

    import json

    metadata = dict(metadata)
    metadata["sklearn_version"] = sklearn.__version__
    with metadata_path.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)

    return model_path, metadata_path
