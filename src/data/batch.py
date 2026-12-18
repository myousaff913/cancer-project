from typing import Dict, List, Tuple

import pandas as pd

from config import PREDICTOR_COLUMNS
from src.data.validation import DatasetValidationError, validate_prediction_input


def validate_batch(frame: pd.DataFrame) -> Tuple[pd.DataFrame, List[Dict]]:
    """Validate each uploaded row and separate valid rows from row-level errors."""
    missing = [column for column in PREDICTOR_COLUMNS if column not in frame.columns]
    if missing:
        raise DatasetValidationError(
            f"Missing batch columns: {', '.join(missing)}"
        )

    unexpected = [column for column in frame.columns if column not in PREDICTOR_COLUMNS]
    if unexpected:
        raise DatasetValidationError(
            f"Unexpected batch columns: {', '.join(unexpected)}"
        )

    valid_rows = []
    errors = []

    for row_number, (_, row) in enumerate(frame.iterrows(), start=2):
        values = row.to_dict()
        try:
            valid_rows.append(validate_prediction_input(values))
        except DatasetValidationError as error:
            errors.append({"row_number": row_number, "error": str(error)})

    if valid_rows:
        valid_frame = pd.concat(valid_rows, ignore_index=True)
    else:
        valid_frame = pd.DataFrame(columns=PREDICTOR_COLUMNS)

    return valid_frame, errors


def batch_probabilities(pipeline, valid_frame: pd.DataFrame) -> List[float]:
    """Return positive-class probabilities for validated batch rows."""
    if valid_frame.empty:
        return []

    probabilities = pipeline.predict_proba(valid_frame)[:, 1]
    return [float(probability) for probability in probabilities]
