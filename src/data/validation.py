from numbers import Real

import pandas as pd

from config import (
    AGE_MAX,
    AGE_MIN,
    ALLOWED_CATEGORIES,
    CATEGORICAL_COLUMNS,
    ID_COLUMN,
    NUMERIC_COLUMNS,
    PACK_YEARS_MAX,
    PACK_YEARS_MIN,
    PREDICTOR_COLUMNS,
    TARGET_COLUMN,
    TARGET_LABELS,
)


class DatasetValidationError(ValueError):
    """Raised when a dataset or prediction input fails validation."""


def validate_dataset_schema(frame: pd.DataFrame) -> None:
    """Validate required columns and reject schema mismatches."""
    required = {ID_COLUMN, TARGET_COLUMN, *PREDICTOR_COLUMNS}
    missing = sorted(required.difference(frame.columns))
    unexpected = sorted(set(frame.columns).difference(required))

    if missing:
        raise DatasetValidationError(
            f"Missing required columns: {', '.join(missing)}"
        )
    if unexpected:
        raise DatasetValidationError(
            f"Unexpected columns are not supported: {', '.join(unexpected)}"
        )


def validate_dataset(frame: pd.DataFrame) -> dict:
    """Validate source data and return a concise quality summary."""
    validate_dataset_schema(frame)

    for column in NUMERIC_COLUMNS:
        if not pd.api.types.is_numeric_dtype(frame[column]):
            raise DatasetValidationError(f"{column} must contain numeric values")

    age_outside = frame["age"][(frame["age"] < AGE_MIN) | (frame["age"] > AGE_MAX)]
    pack_outside = frame["pack_years"][
        (frame["pack_years"] < PACK_YEARS_MIN)
        | (frame["pack_years"] > PACK_YEARS_MAX)
    ]

    if not age_outside.empty:
        raise DatasetValidationError(
            f"age contains {len(age_outside)} values outside {AGE_MIN}-{AGE_MAX}"
        )
    if not pack_outside.empty:
        raise DatasetValidationError(
            f"pack_years contains {len(pack_outside)} values outside "
            f"{PACK_YEARS_MIN}-{PACK_YEARS_MAX}"
        )

    for column, allowed in ALLOWED_CATEGORIES.items():
        observed = set(frame[column].dropna().unique())
        invalid = sorted(observed.difference(allowed))
        if invalid:
            raise DatasetValidationError(
                f"{column} contains unsupported values: {', '.join(map(str, invalid))}"
            )

    target_observed = set(frame[TARGET_COLUMN].dropna().unique())
    invalid_target = sorted(target_observed.difference(TARGET_LABELS))
    if invalid_target:
        raise DatasetValidationError(
            f"lung_cancer contains unsupported values: {', '.join(map(str, invalid_target))}"
        )

    missing = frame.isna().sum()
    missing_columns = missing[missing > 0].to_dict()
    duplicate_count = int(frame.duplicated().sum())

    return {
        "row_count": len(frame),
        "column_count": len(frame.columns),
        "missing_values": missing_columns,
        "duplicate_rows": duplicate_count,
        "target_counts": frame[TARGET_COLUMN].value_counts().to_dict(),
        "predictor_count": len(PREDICTOR_COLUMNS),
        "identifier_excluded": ID_COLUMN,
    }


def validate_prediction_input(values: dict) -> pd.DataFrame:
    """Validate and return one prediction row in the canonical feature order."""
    missing = [column for column in PREDICTOR_COLUMNS if column not in values]
    if missing:
        raise DatasetValidationError(
            f"Missing prediction fields: {', '.join(missing)}"
        )

    row = pd.DataFrame([{column: values[column] for column in PREDICTOR_COLUMNS}])

    age = row.loc[0, "age"]
    pack_years = row.loc[0, "pack_years"]
    if not isinstance(age, Real) or not AGE_MIN <= float(age) <= AGE_MAX:
        raise DatasetValidationError(f"age must be between {AGE_MIN} and {AGE_MAX}")
    if (
        not isinstance(pack_years, Real)
        or not PACK_YEARS_MIN <= float(pack_years) <= PACK_YEARS_MAX
    ):
        raise DatasetValidationError(
            f"pack_years must be between {PACK_YEARS_MIN} and {PACK_YEARS_MAX}"
        )

    for column in CATEGORICAL_COLUMNS:
        value = row.loc[0, column]
        if value not in ALLOWED_CATEGORIES[column]:
            raise DatasetValidationError(
                f"{column} must be one of: {', '.join(sorted(ALLOWED_CATEGORIES[column]))}"
            )

    return row
