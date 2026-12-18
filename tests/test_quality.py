from pathlib import Path

import pandas as pd
import pytest

from src.data.batch import validate_batch
from src.data.validation import DatasetValidationError
from src.ml.predict import load_pipeline


def test_missing_model_artifact_has_explicit_error(tmp_path):
    missing = tmp_path / "missing.joblib"

    with pytest.raises(FileNotFoundError, match="Model artifact not found"):
        load_pipeline(missing)


def test_malformed_batch_schema_has_explicit_error():
    malformed = pd.DataFrame({"patient_id": [100000], "age": [45]})

    with pytest.raises(DatasetValidationError, match="Missing batch columns"):
        validate_batch(malformed)


def test_required_phase_files_exist():
    root = Path(".")

    assert (root / "app.py").exists()
    assert (root / "requirements.txt").exists()
    assert (root / "models" / "baseline_pipeline.joblib").exists()
    assert (root / "models" / "baseline_metadata.json").exists()
