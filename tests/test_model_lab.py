from src.ml.model_lab import candidate_pipelines, compare_candidates
from src.data.loader import load_dataset
from src.preprocessing.pipeline import create_splits


def test_candidate_pipeline_registry():
    candidates = candidate_pipelines()

    assert set(candidates) == {
        "logistic_regression",
        "random_forest",
        "extra_trees",
    }


def test_model_comparison_returns_real_metrics():
    frame = load_dataset()
    train_x, _, _, train_y, _, _ = create_splits(frame)

    comparison = compare_candidates(train_x, train_y, folds=2)

    assert len(comparison) == 3
    assert set(comparison["model"]) == {
        "logistic_regression",
        "random_forest",
        "extra_trees",
    }
    assert comparison["roc_auc_mean"].between(0.0, 1.0).all()
