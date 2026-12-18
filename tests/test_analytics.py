from src.analytics.analysis import (
    categorical_cardinality,
    correlation_matrix,
    numeric_quality,
    quality_summary,
    target_feature_counts,
)
from src.data.loader import load_dataset


def test_quality_summary_uses_real_dataset():
    frame = load_dataset()
    summary = quality_summary(frame)

    assert summary["row_count"] == 50000
    assert summary["missing_values"] == {"alcohol_consumption": 16662}
    assert summary["duplicate_rows"] == 0
    assert summary["target_counts"] == {"Yes": 34364, "No": 15636}


def test_numeric_quality_reports_real_ranges():
    frame = load_dataset()
    numeric = numeric_quality(frame).set_index("feature")

    assert numeric.loc["age", "minimum"] == 18.0
    assert numeric.loc["age", "maximum"] == 100.0
    assert numeric.loc["pack_years", "minimum"] >= 0.0
    assert "outlier_count" in numeric.columns


def test_categorical_cardinality_and_target_counts_are_complete():
    frame = load_dataset()
    cardinality = categorical_cardinality(frame)
    relationships = target_feature_counts(frame)

    assert len(cardinality) == 7
    assert set(cardinality["feature"]) == {
        "gender",
        "radon_exposure",
        "asbestos_exposure",
        "secondhand_smoke_exposure",
        "copd_diagnosis",
        "alcohol_consumption",
        "family_history",
    }
    assert set(relationships["lung_cancer"]) == {"No", "Yes"}


def test_correlation_matrix_is_bounded_and_named():
    frame = load_dataset()
    correlation = correlation_matrix(frame)

    assert set(correlation.columns) == {"age", "pack_years", "lung_cancer"}
    assert set(correlation.index) == {"age", "pack_years", "lung_cancer"}
    assert correlation.abs().max().max() <= 1.0
