"""
model.py
--------
Thin wrapper around a TF-IDF + Logistic Regression pipeline.
Keeps vectorizer and classifier together so callers never have to
manage them separately.
"""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score, confusion_matrix
)
from typing import Dict, List, Tuple


class SpamClassifier:
    """
    TF-IDF + Logistic Regression spam classifier.

    Usage
    -----
    clf = SpamClassifier()
    clf.fit(train_texts, train_labels)
    metrics = clf.evaluate(test_texts, test_labels)
    predictions = clf.predict(new_texts)
    probs = clf.predict_proba(new_texts)   # shape (n, 2)
    """

    def __init__(self, max_features: int = 3000, C: float = 1.0):
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            sublinear_tf=True,
            strip_accents="unicode",
            analyzer="word",
            ngram_range=(1, 2),
        )
        self.classifier = LogisticRegression(
            C=C, max_iter=1000, solver="lbfgs", class_weight="balanced"
        )
        self._fitted = False

    # ── training ─────────────────────────────────────────────────────────────

    def fit(self, texts: List[str], labels: List[int]) -> "SpamClassifier":
        """Train on a list of texts and integer labels (0=ham, 1=spam)."""
        X = self.vectorizer.fit_transform(texts)
        self.classifier.fit(X, labels)
        self._fitted = True
        return self

    # ── inference ────────────────────────────────────────────────────────────

    def predict(self, texts: List[str]) -> np.ndarray:
        self._check_fitted()
        X = self.vectorizer.transform(texts)
        return self.classifier.predict(X)

    def predict_proba(self, texts: List[str]) -> np.ndarray:
        """Returns probability array of shape (n_samples, 2)."""
        self._check_fitted()
        X = self.vectorizer.transform(texts)
        return self.classifier.predict_proba(X)

    def uncertainty(self, texts: List[str]) -> np.ndarray:
        """
        Returns an uncertainty score per sample in [0, 0.5].
        Score = 1 - max(P(ham), P(spam)).
        Higher = model is more confused → better candidate for human labeling.
        """
        probs = self.predict_proba(texts)
        return 1.0 - np.max(probs, axis=1)

    # ── evaluation ───────────────────────────────────────────────────────────

    def evaluate(self, texts: List[str], labels: List[int]) -> Dict[str, float]:
        """Return a dict with accuracy, f1, precision, recall."""
        self._check_fitted()
        y_pred = self.predict(texts)
        return {
            "accuracy":  round(float(accuracy_score(labels, y_pred)),  4),
            "f1":        round(float(f1_score(labels, y_pred, zero_division=0)), 4),
            "precision": round(float(precision_score(labels, y_pred, zero_division=0)), 4),
            "recall":    round(float(recall_score(labels, y_pred, zero_division=0)), 4),
        }

    def confusion(self, texts: List[str], labels: List[int]) -> np.ndarray:
        y_pred = self.predict(texts)
        return confusion_matrix(labels, y_pred)

    # ── helpers ──────────────────────────────────────────────────────────────

    def _check_fitted(self):
        if not self._fitted:
            raise RuntimeError("SpamClassifier has not been fitted yet. Call fit() first.")

    def clone(self) -> "SpamClassifier":
        """Return a fresh, unfitted copy with the same hyperparameters."""
        return SpamClassifier(
            max_features=self.vectorizer.max_features,
            C=self.classifier.C,
        )
