import numpy as np

from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    get_scorer,
)


class _ThresholdClassifier(ClassifierMixin, BaseEstimator):
    def __init__(self, threshold: float):
        self.threshold = threshold
        self.classes_ = np.array([0, 1])

    def predict(self, X):
        return (np.asarray(X).reshape(-1) >= self.threshold).astype(int)

    def predict_proba(self, X):
        positive_probability = np.asarray(X).reshape(-1)
        return np.column_stack((1 - positive_probability, positive_probability))


def find_best_threshold(y_true, y_proba, scoring: str) -> float:
    scorer = get_scorer(scoring)
    probabilities = np.asarray(y_proba)
    thresholds = np.unique(np.append(probabilities, 0.5))

    best_threshold = 0.5
    best_score = float("-inf")
    for threshold in thresholds:
        estimator = _ThresholdClassifier(threshold)
        score = scorer(estimator, probabilities.reshape(-1, 1), y_true)
        if score > best_score or (
            score == best_score
            and abs(threshold - 0.5) < abs(best_threshold - 0.5)
        ):
            best_score = score
            best_threshold = threshold

    return float(best_threshold)


def evaluate_model(y_test, y_pred, y_proba=None):

    accuracy = accuracy_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred, average="macro")
    precision = precision_score(y_test, y_pred, average="macro")
    f1_macro = f1_score(y_test, y_pred, average="macro")
    f1_weighted = f1_score(y_test, y_pred, average="weighted")
    cm = confusion_matrix(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_proba) if y_proba is not None else None

    metrics = {
        "accuracy": accuracy,
        "recall": recall,
        "precision": precision,
        "f1_macro": f1_macro,
        "f1_weighted": f1_weighted,
        "roc_auc": roc_auc,
        "confusion_matrix": cm.tolist(),
    }
    return metrics
