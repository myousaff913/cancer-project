from typing import Tuple

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import (
    CATEGORICAL_COLUMNS,
    NUMERIC_COLUMNS,
    PREDICTOR_COLUMNS,
    RANDOM_STATE,
    TARGET_COLUMN,
    TEST_SIZE,
    VALIDATION_SIZE,
)


def create_splits(
    frame: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """Create reproducible stratified train, validation, and test partitions."""
    predictors = frame[list(PREDICTOR_COLUMNS)].copy()
    target = frame[TARGET_COLUMN].map({"No": 0, "Yes": 1})

    if target.isna().any():
        raise ValueError("Target mapping produced missing values")

    train_predictors, holdout_predictors, train_target, holdout_target = train_test_split(
        predictors,
        target,
        test_size=TEST_SIZE + VALIDATION_SIZE,
        random_state=RANDOM_STATE,
        stratify=target,
    )

    validation_fraction = VALIDATION_SIZE / (TEST_SIZE + VALIDATION_SIZE)
    validation_predictors, test_predictors, validation_target, test_target = train_test_split(
        holdout_predictors,
        holdout_target,
        test_size=1.0 - validation_fraction,
        random_state=RANDOM_STATE,
        stratify=holdout_target,
    )

    return (
        train_predictors,
        validation_predictors,
        test_predictors,
        train_target,
        validation_target,
        test_target,
    )


def create_preprocessor() -> ColumnTransformer:
    """Create numeric and categorical preprocessing fitted only on training folds."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, list(NUMERIC_COLUMNS)),
            ("categorical", categorical_pipeline, list(CATEGORICAL_COLUMNS)),
        ],
        remainder="drop",
    )
