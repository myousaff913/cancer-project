from typing import Dict, List

import numpy as np
import pandas as pd


def global_feature_importance(pipeline) -> pd.DataFrame:
    """Return logistic coefficient-based global feature importance."""
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]

    if not hasattr(classifier, "coef_"):
        raise TypeError("The selected model does not provide coefficient-based importances")

    names = preprocessor.get_feature_names_out()
    coefficients = np.asarray(classifier.coef_[0], dtype=float)

    rows = []
    for name, coefficient in zip(names, coefficients):
        rows.append(
            {
                "feature": str(name),
                "coefficient": float(coefficient),
                "absolute_importance": float(abs(coefficient)),
            }
        )

    return pd.DataFrame(rows).sort_values("absolute_importance", ascending=False)


def shap_status(pipeline) -> Dict:
    """Report whether SHAP can be used for a pipeline without requiring it."""
    try:
        import shap
    except ImportError:
        return {"available": False, "reason": "SHAP is not installed"}

    classifier = pipeline.named_steps["classifier"]
    if not hasattr(classifier, "coef_"):
        return {"available": False, "reason": "SHAP fallback not implemented for this estimator"}

    return {
        "available": True,
        "reason": "Linear coefficient SHAP explainer can be constructed",
        "shap_version": getattr(shap, "__version__", "unknown"),
    }


def individual_contributions(pipeline, frame: pd.DataFrame) -> List[Dict]:
    """Explain one row using transformed values multiplied by model coefficients."""
    if len(frame) != 1:
        raise ValueError("Individual explanations require exactly one row")

    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]

    if not hasattr(classifier, "coef_"):
        raise TypeError("The selected model does not provide individual coefficients")

    transformed = preprocessor.transform(frame)
    coefficients = np.asarray(classifier.coef_[0], dtype=float)
    names = preprocessor.get_feature_names_out()
    values = np.asarray(transformed).reshape(-1)
    contributions = values * coefficients

    rows = []
    for name, value, coefficient, contribution in zip(
        names, values, coefficients, contributions
    ):
        rows.append(
            {
                "feature": str(name),
                "transformed_value": float(value),
                "coefficient": float(coefficient),
                "contribution": float(contribution),
                "direction": "positive" if contribution > 0 else "negative",
            }
        )

    rows.sort(key=lambda row: abs(row["contribution"]), reverse=True)
    return rows
