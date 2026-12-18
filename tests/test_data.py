import pandas as pd
import pytest

from src.data.loader import load_dataset, load_dataset_quality
from src.data.validation import (
    DatasetValidationError,
    validate_dataset,
    validate_dataset_schema,
    validate_prediction_input,
)


def test_real_dataset_loads_and_has_expected_shape():
    frame = load_dataset()

    assert frame.shape == (50_000, 11)
    assert "patient_id" in frame.columns
    assert "lung_cancer" in frame.columns


def test_real_dataset_quality_summary_is_source_backed():
    summary = load_dataset_quality()

    assert summary["row_count"] == 50_000
    assert summary["column_count"] == 11
    assert summary["missing_values"] == {"alcohol_consumption": 16662}
    assert summary["duplicate_rows"] == 0
    assert set(summary["target_counts"] ) == {"No", "Yes"}


def test_target_and_schema_validation_reject_bad_columns():
    frame = pd.DataFrame(
        {
            "patient_id": [1],
            "age": [40],
            "gender": ["Male"],
            "pack_years": [10],
            "radon_exposure": ["Low"],
            "asbestos_exposure": ["No"],
            "secondhand_smoke_exposure": ["No"],
            "copd_diagnosis": ["No"],
            "alcohol_consumption": ["None"],
            "family_history": ["No"],
            "lung_cancer": ["Maybe"],
        }
    )

    with pytest.raises(DatasetValidationError, match="lung_cancer"):
        validate_dataset(frame)


def test_missing_required_column_is_rejected():
    frame = pd.DataFrame({"patient_id": [1], "lung_cancer": ["Yes"]})

    with pytest.raises(DatasetValidationError, match="Missing required columns"):
        validate_dataset_schema(frame)


def test_prediction_input_requires_canonical_feature_values():
    values = {
        "age": 45,
        "gender": "Female",
        "pack_years": 12.5,
        "radon_exposure": "Medium",
        "asbestos_exposure": "No",
        "secondhand_smoke_exposure": "Yes",
        "copd_diagnosis": "No",
        "alcohol_consumption": "Moderate",
        "family_history": "Yes",
    }

    row = validate_prediction_input(values)

    assert list(row.columns) == [
        "age",
        "gender",
        "pack_years",
        "radon_exposure",
        "asbestos_exposure",
        "secondhand_smoke_exposure",
        "copd_diagnosis",
        "alcohol_consumption",
        "family_history",
    ]


def test_prediction_input_rejects_invalid_category():
    values = {
        "age": 45,
        "gender": "Other",
        "pack_years": 12.5,
        "radon_exposure": "Medium",
        "asbestos_exposure": "No",
        "secondhand_smoke_exposure": "Yes",
        "copd_diagnosis": "No",
        "alcohol_consumption": "Moderate",
        "family_history": "Yes",
    }

    with pytest.raises(DatasetValidationError, match="gender"):
        validate_prediction_input(values)
