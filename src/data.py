"""
data.py
-------
Loads and preprocesses the SMS Spam Collection dataset.

Expected file: data/sms_spam.csv  (tab-separated, columns: label, text)
Download from: https://archive.ics.uci.edu/ml/datasets/SMS+Spam+Collection
  or: https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset (spam.csv)
"""

import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

# ── paths ────────────────────────────────────────────────────────────────────
_BASE = os.path.join(os.path.dirname(__file__), "..", "data")
CSV_PATHS = [
    os.path.join(_BASE, "sms_spam.csv"),
    os.path.join(_BASE, "spam.csv"),
    os.path.join(_BASE, "SMSSpamCollection"),
]


def load_dataset() -> pd.DataFrame:
    """
    Try every known path/format and return a clean DataFrame with columns:
        text  (str)
        label (int: 0=ham, 1=spam)
    Raises FileNotFoundError with a helpful message if nothing is found.
    """
    for path in CSV_PATHS:
        if not os.path.exists(path):
            continue

        # ── tab-separated plain file (SMSSpamCollection) ─────────────────────
        if path.endswith("SMSSpamCollection"):
            df = pd.read_csv(path, sep="\t", header=None, names=["label", "text"],
                             encoding="utf-8")
            df["label"] = df["label"].map({"ham": 0, "spam": 1})
            return df.dropna().reset_index(drop=True)

        # ── generic CSV (first two usable columns are label & text) ───────────
        raw = pd.read_csv(path, encoding="latin-1")

        # Kaggle spam.csv has columns: v1, v2, (unnamed extras)
        if "v1" in raw.columns and "v2" in raw.columns:
            df = raw[["v1", "v2"]].copy()
            df.columns = ["label", "text"]
        elif raw.shape[1] >= 2:
            df = raw.iloc[:, :2].copy()
            df.columns = ["label", "text"]
        else:
            continue

        df["label"] = df["label"].astype(str).str.lower().str.strip()
        df["label"] = df["label"].map({"ham": 0, "spam": 1})
        return df.dropna().reset_index(drop=True)

    raise FileNotFoundError(
        "Dataset not found. Please place one of the following files inside the "
        f"'data/' folder:\n"
        "  • sms_spam.csv  (two columns: label, text)\n"
        "  • spam.csv      (Kaggle format: v1, v2)\n"
        "  • SMSSpamCollection  (tab-separated, no header)\n\n"
        "Download: https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset"
    )


def get_splits(df: pd.DataFrame, seed_size: int = 50, test_size: float = 0.2,
               random_state: int = 42):
    """
    Split the dataset into:
        seed_idx   – indices used as the initial labeled pool (both HITL & baseline)
        unlabeled_idx – indices available for querying
        test_idx   – held-out evaluation set (never touched during training)

    Returns:
        seed_idx (list[int]),
        unlabeled_idx (list[int]),
        test_idx (list[int])
    """
    all_idx = np.arange(len(df))

    # stratified test split
    trainval_idx, test_idx = train_test_split(
        all_idx, test_size=test_size, stratify=df["label"].values,
        random_state=random_state
    )

    # seed from trainval (stratified so both classes are represented)
    rng = np.random.default_rng(random_state)
    ham_idx  = [i for i in trainval_idx if df.loc[i, "label"] == 0]
    spam_idx = [i for i in trainval_idx if df.loc[i, "label"] == 1]

    n_spam = max(1, seed_size // 2)
    n_ham  = seed_size - n_spam

    seed = (
        rng.choice(ham_idx,  size=min(n_ham,  len(ham_idx)),  replace=False).tolist() +
        rng.choice(spam_idx, size=min(n_spam, len(spam_idx)), replace=False).tolist()
    )
    seed_set = set(seed)
    unlabeled = [i for i in trainval_idx if i not in seed_set]

    return seed, unlabeled, test_idx.tolist()
