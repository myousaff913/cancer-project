import pandas as pd
import pytest

from src.data.loader import load_dataset
from src.preprocessing.pipeline import create_preprocessor, create_splits


def test_splits_are_stratified_reproducible_and_disjoint():
    frame = load_dataset()

    first = create_splits(frame)
    second = create_splits(frame)

    train_x, validation_x, test_x, train_y, validation_y, test_y = first

    assert len(train_x) == 35000
    assert len(validation_x) == 7500
    assert len(test_x) == 7500
    assert set(train_x.index).isdisjoint(set(validation_x.index))
    assert set(train_x.index).isdisjoint(set(test_x.index))
    assert set(validation_x.index).isdisjoint(set(test_x.index))
    assert train_y.mean() == pytest.approx(0.68728, abs=0.001)

    for left, right in zip(first, second):
        if isinstance(left, pd.DataFrame):
            pd.testing.assert_frame_equal(left, right)
        else:
            pd.testing.assert_series_equal(left, right)


def test_preprocessor_fits_without_identifier_or_target():
    frame = load_dataset()
    train_x, _, _, _, _, _ = create_splits(frame)

    preprocessor = create_preprocessor()
    transformed = preprocessor.fit_transform(train_x)

    assert transformed.shape[0] == len(train_x)
    assert transformed.shape[1] > len(train_x.columns)
    assert "patient_id" not in train_x.columns
    assert "lung_cancer" not in train_x.columns


def test_preprocessor_handles_unseen_category():
    train = pd.DataFrame(
        {
            "age": [40, 50],
            "gender": ["Female", "Male"],
            "pack_years": [10.0, 20.0],
            "radon_exposure": ["Low", "High"],
            "asbestos_exposure": ["No", "Yes"],
            "secondhand_smoke_exposure": ["No", "Yes"],
            "copd_diagnosis": ["No", "Yes"],
            "alcohol_consumption": ["None", "Heavy"],
            "family_history": ["No", "Yes"],
        }
    )

    preprocessor = create_preprocessor()
    preprocessor.fit(train)

    unseen = train.copy()
    unseen.loc[0, "radon_exposure"] = "Unseen"
    transformed = preprocessor.transform(unseen)

    assert transformed.shape[0] == len(unseen)
