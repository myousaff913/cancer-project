from typing import Dict

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def binary_metrics(y_true, y_probability, threshold: float = 0.5) -> Dict[str, float]:
    """Calculate binary classification metrics at a fixed decision threshold."""
    y_true_array = np.asarray(y_true)
    y_probability_array = np.asarray(y_probability)
    y_predicted = (y_probability_array >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true_array, y_predicted, labels=[0, 1]).ravel()
    specificity = tn / (tn + fp) if (tn + fp) else 0.0

    return {
        "accuracy": float(accuracy_score(y_true_array, y_predicted)),
        "precision": float(precision_score(y_true_array, y_predicted, zero_division=0)),
        "recall_sensitivity": float(recall_score(y_true_array, y_predicted, zero_division=0)),
        "specificity": float(specificity),
        "f1": float(f1_score(y_true_array, y_predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true_array, y_probability_array)),
        "threshold": float(threshold),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
    }


def choose_threshold(y_true, y_probability) -> float:
    """Choose a threshold with Youden's J on validation data only."""
    from sklearn.metrics import roc_curve

    fpr, tpr, thresholds = roc_curve(y_true, y_probability)
    youden_j = tpr - fpr
    index = int(np.argmax(youden_j))
    return float(thresholds[index])
