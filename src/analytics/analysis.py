from typing import Dict, List

import pandas as pd

from config import NUMERIC_COLUMNS, PREDICTOR_COLUMNS, TARGET_COLUMN


def quality_summary(frame: pd.DataFrame) -> Dict:
    """Summarize missing values, duplicates, and target balance."""
    missing = frame.isna().sum()
    target_counts = frame[TARGET_COLUMN].value_counts()

    return {
        "row_count": len(frame),
        "column_count": len(frame.columns),
        "missing_values": missing[missing > 0].to_dict(),
        "duplicate_rows": int(frame.duplicated().sum()),
        "target_counts": target_counts.to_dict(),
        "target_percentages": (
            target_counts.div(len(frame)).mul(100).round(2).to_dict()
        ),
    }


def numeric_quality(frame: pd.DataFrame) -> pd.DataFrame:
    """Summarize numeric ranges and IQR-based outlier counts."""
    rows: List[Dict] = []
    for column in NUMERIC_COLUMNS:
        series = frame[column].dropna()
        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outlier_count = int(((series < lower) | (series > upper)).sum())
        rows.append(
            {
                "feature": column,
                "minimum": float(series.min()),
                "q1": q1,
                "median": float(series.median()),
                "q3": q3,
                "maximum": float(series.max()),
                "outlier_count": outlier_count,
            }
        )
    return pd.DataFrame(rows)


def categorical_cardinality(frame: pd.DataFrame) -> pd.DataFrame:
    """Summarize categorical cardinality and observed values."""
    rows: List[Dict] = []
    for column in PREDICTOR_COLUMNS:
        if column in NUMERIC_COLUMNS:
            continue
        counts = frame[column].value_counts(dropna=False)
        rows.append(
            {
                "feature": column,
                "unique_count": int(frame[column].nunique(dropna=True)),
                "missing_count": int(frame[column].isna().sum()),
                "most_common": str(counts.index[0]) if len(counts) else None,
                "most_common_count": int(counts.iloc[0]) if len(counts) else 0,
            }
        )
    return pd.DataFrame(rows)


def correlation_matrix(frame: pd.DataFrame) -> pd.DataFrame:
    """Build correlations for numeric predictors and binary encoded target."""
    encoded = frame[list(NUMERIC_COLUMNS)].copy()
    encoded["lung_cancer"] = frame[TARGET_COLUMN].map({"No": 0, "Yes": 1})
    return encoded.corr(numeric_only=True)


def target_feature_counts(frame: pd.DataFrame) -> pd.DataFrame:
    """Calculate observed feature counts by target label."""
    rows: List[Dict] = []
    for column in PREDICTOR_COLUMNS:
        counts = (
            frame.groupby([column, TARGET_COLUMN], dropna=False)
            .size()
            .rename("count")
            .reset_index()
        )
        counts.insert(0, "feature", column)
        counts.rename(columns={column: "value"}, inplace=True)
        rows.append(counts)
    return pd.concat(rows, ignore_index=True)
