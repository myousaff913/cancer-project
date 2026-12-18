import pandas as pd

from src.data.batch import batch_probabilities, validate_batch
from src.data.loader import load_dataset
from src.ml.explain import global_feature_importance, individual_contributions
from src.ml.predict import load_pipeline
from src.ml.explain import shap_status
from src.preprocessing.pipeline import create_splits


def test_individual_and_global_explanations_are_available():
    frame = load_dataset()
    train_x, _, _, train_y, _, _ = create_splits(frame)

    from src.ml.train import train_logistic_baseline

    pipeline = train_logistic_baseline(train_x, train_y)
    sample = train_x.iloc[[0]]

    global_rows = global_feature_importance(pipeline)
    individual_rows = individual_contributions(pipeline, sample)

    assert not global_rows.empty
    assert individual_rows
    assert list(individual_rows[0]) == [
        "feature",
        "transformed_value",
        "coefficient",
        "contribution",
        "direction",
    ]


def test_loaded_baseline_probability_is_valid():
    pipeline = load_pipeline("models/baseline_pipeline.joblib")
    frame = load_dataset()
    sample = frame.iloc[[0]][list(frame.columns) if False else [
        "age", "gender", "pack_years", "radon_exposure", "asbestos_exposure",
        "secondhand_smoke_exposure", "copd_diagnosis", "alcohol_consumption",
        "family_history",
    ]]

    probability = pipeline.predict_proba(sample)[0, 1]

    assert 0.0 <= float(probability) <= 1.0


def test_batch_validation_separates_valid_and_invalid_rows():
    columns = [
        "age", "gender", "pack_years", "radon_exposure", "asbestos_exposure",
        "secondhand_smoke_exposure", "copd_diagnosis", "alcohol_consumption",
        "family_history",
    ]
    frame = pd.DataFrame(
        [
            [45, "Female", 12.5, "Medium", "No", "Yes", "No", "Moderate", "Yes"],
            [200, "Other", 12.5, "Medium", "No", "Yes", "No", "Moderate", "Yes"],
        ],
        columns=columns,
    )

    valid, errors = validate_batch(frame)

    assert len(valid) == 1
    assert len(errors) == 1
    assert errors[0]["row_number"] == 3


def test_batch_probabilities_and_optional_shap_status():
    frame = load_dataset()
    train_x, _, _, train_y, _, _ = create_splits(frame)

    from src.ml.train import train_logistic_baseline

    pipeline = train_logistic_baseline(train_x, train_y)
    probabilities = batch_probabilities(pipeline, train_x.iloc[[0, 1]])
    status = shap_status(pipeline)

    assert len(probabilities) == 2
    assert all(0.0 <= probability <= 1.0 for probability in probabilities)
    assert isinstance(status["available"], bool)
