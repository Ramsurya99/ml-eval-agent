"""Metric computation for multi-class classification results."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
    class_names: list[str] | None = None,
) -> dict:
    """Compute the standard suite of classification metrics.

    Args:
        y_true: Ground-truth integer labels.
        y_pred: Predicted integer labels.
        y_proba: (N, C) predicted class probabilities.
        class_names: Optional list of human-readable class names.

    Returns:
        Dict with keys: accuracy, balanced_accuracy, auc_roc, per_class_f1.
    """
    classes = np.unique(y_true)
    n_classes = len(classes)

    accuracy = float(accuracy_score(y_true, y_pred))
    balanced_acc = float(balanced_accuracy_score(y_true, y_pred))

    if n_classes == 2:
        auc_roc = float(roc_auc_score(y_true, y_proba[:, 1]))
    else:
        # One-vs-rest macro AUC; binarize to handle potentially missing classes
        y_bin = label_binarize(y_true, classes=np.arange(y_proba.shape[1]))
        try:
            auc_roc = float(
                roc_auc_score(y_bin, y_proba, multi_class="ovr", average="macro")
            )
        except ValueError:
            # Fallback if a class has zero support in the test fold
            auc_roc = float("nan")

    f1_per_class = f1_score(y_true, y_pred, labels=classes, average=None, zero_division=0)
    if class_names is None:
        class_names = [str(c) for c in classes]

    per_class_f1 = {
        class_names[i]: float(f1_per_class[i]) for i in range(len(classes))
    }

    return {
        "accuracy": accuracy,
        "balanced_accuracy": balanced_acc,
        "auc_roc": auc_roc,
        "per_class_f1": per_class_f1,
    }
