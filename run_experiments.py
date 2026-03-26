"""
run_experiments.py
------------------
Run repeated simulations comparing HITL (uncertainty sampling) vs a random baseline.

This script is intended to be run on the SMS Spam demo (text). It runs multiple
trials with different random seeds, records F1 / Accuracy as the labeled set
grows, and writes a CSV with averaged learning curves.

Usage:
    python run_experiments.py --trials 5 --rounds 30 --k 10 --seed-size 50

The script assumes the dataset is available in `data/` (spam.csv or SMS collection).
"""

import argparse
import os
import json
import numpy as np
import pandas as pd
from collections import defaultdict

from src.data import load_dataset, get_splits
from src.active_learning import HITLSession
from src.baseline import BaselineSession


def one_trial(seed_size=50, k=10, baseline_rounds=60, random_state=0, noise=0.0):
    df = load_dataset()
    seed_idx, unlabeled_idx, test_idx = get_splits(df, seed_size=seed_size, random_state=random_state)

    # Baseline: pre-run random-sampling simulation
    bl = BaselineSession(df, seed_idx, list(unlabeled_idx), test_idx, random_state=random_state)
    bl.run_full_simulation(k_per_round=k, max_rounds=baseline_rounds)

    # HITL: simulate a human who always returns the ground-truth label (with optional noise)
    hitl = HITLSession(df, seed_idx, list(unlabeled_idx), test_idx)

    # Record metrics by labeled count for both methods
    bl_df = bl.history_df()
    hitl_history = []

    # For a fair comparison, we will run several simulated rounds for HITL selecting k each round
    for r in range(baseline_rounds):
        # pick uncertain candidates
        cands = hitl.get_candidates(k=k)
        if not cands:
            break
        # simulate human labels (introduce label noise if requested)
        new_labels = {}
        for idx in cands:
            true = int(df.loc[idx, 'label'])
            if noise > 0.0 and np.random.random() < noise:
                new = 1 - true
            else:
                new = true
            new_labels[idx] = new
        hitl.submit_labels(new_labels)

    hit_df = hitl.history_df()

    return bl_df, hit_df


def average_curves(trial_results, metric='f1'):
    # trial_results is list of DataFrames (history) for each trial
    # We align by labeled count by interpolating
    all_x = sorted(set().union(*(df['n_labeled'].tolist() for df in trial_results)))
    all_x = np.array(all_x)

    interp_vals = []
    for df in trial_results:
        interp = np.interp(all_x, df['n_labeled'].values, df[metric].values, left=np.nan, right=np.nan)
        interp_vals.append(interp)
    arr = np.vstack(interp_vals)
    mean = np.nanmean(arr, axis=0)
    std  = np.nanstd(arr, axis=0)
    return all_x, mean, std


def main(args):
    trials = args.trials
    k = args.k
    seed_size = args.seed_size
    rounds = args.rounds
    noise = args.noise

    baseline_histories = []
    hitl_histories = []

    for t in range(trials):
        rs = args.random_state + t
        print(f"Running trial {t+1}/{trials} (seed={rs})")
        bl_df, hit_df = one_trial(seed_size=seed_size, k=k, baseline_rounds=rounds, random_state=rs, noise=noise)
        baseline_histories.append(bl_df)
        hitl_histories.append(hit_df)

    # Average F1 curves
    bx, bmean, bstd = average_curves(baseline_histories, metric='f1')
    hx, hmean, hstd = average_curves(hitl_histories, metric='f1')

    out = {
        'baseline': {'x': bx.tolist(), 'mean': bmean.tolist(), 'std': bstd.tolist()},
        'hitl':     {'x': hx.tolist(), 'mean': hmean.tolist(), 'std': hstd.tolist()},
        'meta': {'trials': trials, 'k': k, 'seed_size': seed_size, 'rounds': rounds, 'noise': noise}
    }

    out_path = args.output or 'experiment_results.json'
    with open(out_path, 'w') as f:
        json.dump(out, f, indent=2)

    print(f"Wrote results to {out_path}")


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--trials', type=int, default=3)
    p.add_argument('--rounds', type=int, default=50)
    p.add_argument('--k', type=int, default=10)
    p.add_argument('--seed-size', type=int, default=50)
    p.add_argument('--random-state', type=int, default=42)
    p.add_argument('--noise', type=float, default=0.0, help='Simulated label noise fraction [0-1]')
    p.add_argument('--output', type=str, default='experiment_results.json')
    args = p.parse_args()
    main(args)
