"""Multiclass batch baselines evaluated on identical features as LaRank."""
from typing import Dict

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC


class _ScaledEstimator:
    """StandardScaler + scikit-learn classifier with a unified fit/predict interface."""

    def __init__(self, estimator):
        self.estimator = estimator
        self.scaler = StandardScaler()

    def fit(self, X, y):
        self.scaler.fit(X)
        self.estimator.fit(self.scaler.transform(X), y)
        return self

    def predict(self, X):
        return self.estimator.predict(self.scaler.transform(X))

    def decision_scores(self, X):
        Xs = self.scaler.transform(X)
        if hasattr(self.estimator, "decision_function"):
            return self.estimator.decision_function(Xs)
        return self.estimator.predict_proba(Xs)


def make_baseline(name: str, C: float = 1.0, knn_k: int = 15, seed: int = 0):
    if name == "linear_svm":
        return _ScaledEstimator(LinearSVC(C=C, dual="auto", multi_class="ovr", random_state=seed))
    if name == "svm_cs":
        # Objective-matched batch counterpart optimizing the Crammer-Singer multiclass dual.
        return _ScaledEstimator(
            LinearSVC(C=C, multi_class="crammer_singer", random_state=seed, max_iter=5000)
        )
    if name == "rbf_svm":
        return _ScaledEstimator(SVC(C=C, kernel="rbf", gamma="scale", random_state=seed))
    if name == "logistic":
        return _ScaledEstimator(LogisticRegression(C=C, max_iter=2000, multi_class="multinomial"))
    if name == "knn":
        return _ScaledEstimator(KNeighborsClassifier(n_neighbors=knn_k))
    raise ValueError(f"Unknown baseline: {name}")


BASELINE_NAMES = ["linear_svm", "svm_cs", "rbf_svm", "logistic", "knn"]


def multiclass_metrics(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> Dict:
    from sklearn.metrics import (
        accuracy_score,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
    )

    labels = list(range(n_classes))
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "precision_macro": float(precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "f1_per_class": f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0).tolist(),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }
