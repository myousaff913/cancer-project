from src.data.loader import load_dataset
from src.ml.evaluate import binary_metrics, choose_threshold
from src.ml.predict import predict_probability
from src.ml.train import save_baseline, train_logistic_baseline
from src.preprocessing.pipeline import create_splits


def test_baseline_pipeline_metrics_and_save(tmp_path):
    frame = load_dataset()
    train_x, validation_x, test_x, train_y, validation_y, test_y = create_splits(frame)

    pipeline = train_logistic_baseline(train_x, train_y)

    validation_probability = pipeline.predict_proba(validation_x)[:, 1]
    threshold = choose_threshold(validation_y, validation_probability)
    test_probability = pipeline.predict_proba(test_x)[:, 1]
    metrics = binary_metrics(test_y, test_probability, threshold)

    assert 0.0 <= threshold <= 1.0
    assert set(metrics) == {
        "accuracy",
        "precision",
        "recall_sensitivity",
        "specificity",
        "f1",
        "roc_auc",
        "threshold",
        "true_negative",
        "false_positive",
        "false_negative",
        "true_positive",
    }

    model_path, metadata_path = save_baseline(
        pipeline,
        {"model_name": "logistic_baseline", "threshold": threshold},
        model_dir=tmp_path,
    )
    assert model_path.exists()
    assert metadata_path.exists()


def test_probability_prediction_returns_binary_positive_probability():
    frame = load_dataset()
    train_x, _, _, train_y, _, _ = create_splits(frame)
    pipeline = train_logistic_baseline(train_x, train_y)

    probability = predict_probability(pipeline, train_x.iloc[[0]])

    assert isinstance(probability, float)
    assert 0.0 <= probability <= 1.0
