"""
active_learning.py
------------------
Implements the HITL (Human-in-the-Loop) active learning loop.

Key concepts
------------
- Uncertainty sampling: the model picks the k examples it is LEAST confident
  about and asks the human to label them.
- After each human labeling round, the model is retrained on the expanded
  labeled set and its metrics are recorded.
- This is compared against the "random" (no-HITL) baseline in baseline.py.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple

from src.model import SpamClassifier


# ── uncertainty sampler ───────────────────────────────────────────────────────

class UncertaintySampler:
    """
    Selects the k unlabeled examples the current model is most uncertain about.
    """

    def __init__(self, clf: SpamClassifier):
        self.clf = clf

    def select(
        self,
        df: pd.DataFrame,
        unlabeled_idx: List[int],
        k: int = 10,
    ) -> List[int]:
        """
        Parameters
        ----------
        df            : full dataset DataFrame (columns: text, label)
        unlabeled_idx : indices of examples NOT yet labeled
        k             : how many to return for human review

        Returns
        -------
        List of k indices from unlabeled_idx ordered by descending uncertainty.
        """
        if not unlabeled_idx:
            return []

        texts = df.loc[unlabeled_idx, "text"].tolist()
        scores = self.clf.uncertainty(texts)                  # higher = more uncertain
        top_k = np.argsort(-scores)[:k]                       # descending
        return [unlabeled_idx[i] for i in top_k]


# ── HITL session state ────────────────────────────────────────────────────────

class HITLSession:
    """
    Manages state for one active-learning session.

    Attributes
    ----------
    labels        : dict[int, int] – all human-confirmed labels {row_idx: 0/1}
    history       : list of metric dicts, one per training round
    label_changes : list of (row_idx, old_label, new_label) tuples
    """

    def __init__(
        self,
        df: pd.DataFrame,
        seed_idx: List[int],
        unlabeled_idx: List[int],
        test_idx: List[int],
    ):
        self.df = df
        self.test_idx = test_idx

        # Start with ground-truth seed labels
        self.labels: Dict[int, int] = {i: int(df.loc[i, "label"]) for i in seed_idx}
        self.unlabeled_idx: List[int] = list(unlabeled_idx)

        self.history: List[Dict] = []
        self.label_changes: List[Tuple[int, int, int]] = []  # (idx, old, new)

        # Train on seed
        self.clf = SpamClassifier()
        self._retrain()

    # ── public API ────────────────────────────────────────────────────────────

    def get_candidates(self, k: int = 10) -> List[int]:
        """Return k uncertain examples for human review."""
        sampler = UncertaintySampler(self.clf)
        return sampler.select(self.df, self.unlabeled_idx, k=k)

    def submit_labels(self, new_labels: Dict[int, int]):
        """
        Accept human labels for the given indices, update state, retrain.

        Parameters
        ----------
        new_labels : {row_idx: label}  – the human's responses
        """
        for idx, lbl in new_labels.items():
            old = self.labels.get(idx)
            if old is not None and old != lbl:
                self.label_changes.append((idx, old, lbl))
            self.labels[idx] = lbl
            if idx in self.unlabeled_idx:
                self.unlabeled_idx.remove(idx)

        self._retrain()

    def current_metrics(self) -> Dict:
        """Latest metrics from the most recent training round."""
        return self.history[-1] if self.history else {}

    def n_labeled(self) -> int:
        return len(self.labels)

    # ── internal ─────────────────────────────────────────────────────────────

    def _retrain(self):
        labeled_idx = list(self.labels.keys())
        texts  = self.df.loc[labeled_idx, "text"].tolist()
        labels = [self.labels[i] for i in labeled_idx]

        self.clf = SpamClassifier()
        self.clf.fit(texts, labels)

        test_texts  = self.df.loc[self.test_idx, "text"].tolist()
        test_labels = self.df.loc[self.test_idx, "label"].tolist()
        metrics = self.clf.evaluate(test_texts, test_labels)
        metrics["n_labeled"] = len(labeled_idx)
        metrics["method"] = "HITL (uncertainty)"
        self.history.append(metrics)

    def history_df(self) -> pd.DataFrame:
        return pd.DataFrame(self.history)
