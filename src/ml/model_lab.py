import json
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from config import MODELS_DIR, RANDOM_STATE
from src.preprocessing.pipeline import create_preprocessor


def specificity_score(y_true, y_pred) -> float:
    """Calculate specificity for a binary classifier."""
    from sklearn.metrics import confusion_matrix

    tn, fp, _, _ = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return float(tn / (tn + fp)) if (tn + fp) else 0.0


def candidate_pipelines() -> Dict[str, Pipeline]:
    """Build justified candidate pipelines for the actual tabular dataset."""
    return {
        "logistic_regression": Pipeline([
            ("preprocessor", create_preprocessor()),
            ("classifier", LogisticRegression(
                class_weight="balanced",
                max_iter=1000,
                random_state=RANDOM_STATE,
            )),
        ]),
        "random_forest": Pipeline([
            ("preprocessor", create_preprocessor()),
            ("classifier", RandomForestClassifier(
                n_estimators=100,
                class_weight="balanced",
                min_samples_leaf=2,
                n_jobs=-1,
                random_state=RANDOM_STATE,
            )),
        ]),
        "extra_trees": Pipeline([
            ("preprocessor", create_preprocessor()),
            ("classifier", ExtraTreesClassifier(
                n_estimators=100,
                class_weight="balanced",
                min_samples_leaf=2,
                n_jobs=-1,
                random_state=RANDOM_STATE,
            )),
        ]),
    }


def compare_candidates(
    train_x: pd.DataFrame,
    train_y: pd.Series,
    folds: int = 3,
) -> pd.DataFrame:
    """Compare candidates using stratified cross-validation on training data only."""
    from sklearn.metrics import make_scorer

    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "specificity": make_scorer(specificity_score),
        "f1": "f1",
        "roc_auc": "roc_auc",
    }

    rows = []
    for name, pipeline in candidate_pipelines().items():
        result = cross_validate(
            pipeline,
            train_x,
            train_y,
            cv=cv,
            scoring=scoring,
            n_jobs=-1,
            return_train_score=False,
        )
        row = {"model": name}
        for metric in scoring:
            values = result[f"test_{metric}"]
            row[f"{metric}_mean"] = float(np.mean(values))
            row[f"{metric}_std"] = float(np.std(values))
        rows.append(row)

    return pd.DataFrame(rows).sort_values("roc_auc_mean", ascending=False)


def save_model_comparison(comparison: pd.DataFrame, output_dir: str | Path = MODELS_DIR) -> Path:
    """Save model comparison in JSON and CSV formats."""
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)

    csv_path = directory / "model_comparison.csv"
    json_path = directory / "model_comparison.json"
    comparison.to_csv(csv_path, index=False)

    payload = {
        "comparison": comparison.to_dict(orient="records"),
        "selection_metric": "roc_auc_mean",
        "data_leakage_guard": "Cross-validation used only on the training partition.",
    }
    with json_path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)

    return json_path
