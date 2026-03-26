"""
baseline.py
-----------
Simulates the NO-HITL baseline: random sampling.

Instead of picking uncertain examples, the baseline picks examples at random.
This mimics a scenario where labels are collected without any intelligent
selection — e.g., annotating the dataset in the order it arrived.

Both HITL and baseline start from the SAME seed set so the comparison is fair.
The only difference is HOW new examples are selected each round.
"""

import numpy as np
import pandas as pd
from typing import Dict, List

from src.model import SpamClassifier


class BaselineSession:
    """
    Random-sampling (no HITL) session.

    API mirrors HITLSession so the Streamlit app can treat both uniformly.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        seed_idx: List[int],
        unlabeled_idx: List[int],
        test_idx: List[int],
        random_state: int = 42,
        noise: float = 0.0,
    ):
        self.df = df
        self.test_idx = test_idx
        self.rng = np.random.default_rng(random_state)
        self.noise = noise  # fraction of labels to randomly flip [0.0 – 1.0]

        # Same seed labels as HITL session
        self.labels: Dict[int, int] = {i: int(df.loc[i, "label"]) for i in seed_idx}
        self.unlabeled_idx: List[int] = list(unlabeled_idx)

        self.history: List[Dict] = []

        # Train on seed
        self.clf = SpamClassifier()
        self._retrain()

    # ── public API ────────────────────────────────────────────────────────────

    def add_random_labels(self, k: int = 10):
        """
        Pick k random unlabeled examples, label them with ground truth
        (simulating a human annotator who picks randomly), and retrain.
        """
        k = min(k, len(self.unlabeled_idx))
        if k == 0:
            return

        chosen = self.rng.choice(self.unlabeled_idx, size=k, replace=False).tolist()
        for idx in chosen:
            true_label = int(self.df.loc[idx, "label"])
            # inject label noise: flip the label with probability `noise`
            if self.noise > 0.0 and self.rng.random() < self.noise:
                noisy_label = 1 - true_label
            else:
                noisy_label = true_label
            self.labels[idx] = noisy_label
            self.unlabeled_idx.remove(idx)

        self._retrain()

    def run_full_simulation(self, k_per_round: int = 10, max_rounds: int = 50):
        """
        Auto-run the full random-sampling simulation up to `max_rounds` rounds.
        Useful for generating the comparison curve upfront.
        """
        for _ in range(max_rounds):
            if not self.unlabeled_idx:
                break
            self.add_random_labels(k=k_per_round)

    def current_metrics(self) -> Dict:
        return self.history[-1] if self.history else {}

    def n_labeled(self) -> int:
        return len(self.labels)

    def history_df(self) -> pd.DataFrame:
        return pd.DataFrame(self.history)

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
        metrics["method"] = "Baseline (random)"
        self.history.append(metrics)
