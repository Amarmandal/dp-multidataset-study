"""Implementation-cost control for the forest.

The private forest (diffprivlib) differs from the conventional sklearn forest
in two ways at once:

  1. structure -- random split features / thresholds drawn inside the [-1, 1]
     bounds, and each tree fitted on a *disjoint* subset of the training rows
     (no learned splits, no bootstrap);
  2. noise     -- each leaf label is chosen by the PermuteAndFlip mechanism
     instead of the majority class.

The ACL reported in the paper mixes both. This script adds a control: a
forest with *exactly the same random tree structure and
partitioning* as the DP forest (same ``random_state`` -> same trees, because
diffprivlib builds every tree before it labels its leaves) but with ordinary,
noise-free majority-vote leaf labels. Then, per seed and epsilon,

  ACL_total     = 1 - acc(DP-RF)      / acc(standard RF)
  ACL_structure = 1 - acc(control)    / acc(standard RF)   (implementation cost)
  ACL_noise     = 1 - acc(DP-RF)      / acc(control)       (cost of the noise)

with (1 - ACL_total) = (1 - ACL_structure) * (1 - ACL_noise) exactly.

Nothing is attacked and no exported model is touched. Seeds follow the
notebooks (seed = 10 * run + 42, 30 runs); "exported" columns use run 0 (seed
42), the seed of the exported DP target, for pairing with ACL_exported.

Outputs
  controls/results/rf_random_split_control_runs.csv   one row per dataset x eps x seed
  controls/results/rf_random_split_control.csv        summary per dataset x eps
  controls/results/rf_random_split_control_splits.csv with --splits only: the
      splits x target seeds of multitarget/ (the two files above are not touched)

Usage:  uv run python controls/rf_random_split_control.py [--datasets GALLSTONE ...]
        uv run python controls/rf_random_split_control.py --splits
"""

from __future__ import annotations

import argparse
import os
import pickle
import sys
import threading
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, ".."))
OUT = os.path.join(HERE, "results")

DATASETS = ["GALLSTONE", "KIDNEY_STONE", "LUNG_CANCER", "BCP", "CANCER_RISK", "DIABETES"]
EPSILONS = [0.1, 0.2, 0.4, 0.8, 1.0, 2.0, 4.0, 8.0, 10.0]
N_RUNS = 30

import diffprivlib.models.forest as _dpf  # noqa: E402
from diffprivlib.accountant import BudgetAccountant  # noqa: E402
from diffprivlib.models import RandomForestClassifier as DPRandomForest  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402


class _NoiselessFittingTree(_dpf._FittingTree):
    """diffprivlib's random tree with majority-vote (noise-free) leaf labels.

    ``build()`` (random features / thresholds) is inherited unchanged; only the
    leaf-labelling step in ``fit()`` replaces PermuteAndFlip with the argmax of
    the class counts (ties broken at random, as PermuteAndFlip would among equal
    utilities). Empty leaves get a random class, exactly as in diffprivlib.
    """

    def fit(self, X, y):
        if not self.nodes:
            raise ValueError("Fitting Tree must be built before calling fit().")
        leaves = self.apply(X)
        values = np.zeros(shape=(self.node_count, 1, len(self.classes)))
        for leaf in np.unique(leaves):
            leaf_y = y[leaves == leaf]
            counts = np.array([np.sum(leaf_y == cls) for cls in self.classes])
            best = np.flatnonzero(counts == counts.max())
            values[leaf, 0, best[self.random_state.randint(len(best))]] = 1
        for node in self.nodes:
            if values[node.node_id].sum() or node.left_child != self._TREE_LEAF:
                continue
            values[node.node_id, 0, self.random_state.randint(len(self.classes))] = 1
        self.values_ = values
        return self


_PATCH_LOCK = threading.Lock()


class RandomSplitForestControl(DPRandomForest):
    """Same trees and partitioning as ``diffprivlib`` RF, noise-free leaves.

    Not differentially private. ``epsilon`` is accepted only so the constructor
    matches the DP forest; it has no effect on the fitted model.
    """

    def fit(self, X, y, sample_weight=None):
        with _PATCH_LOCK:
            original = _dpf._FittingTree
            _dpf._FittingTree = _NoiselessFittingTree
            try:
                return super().fit(X, y, sample_weight=sample_weight)
            finally:
                _dpf._FittingTree = original


def _forest(kind, seed, eps, bounds):
    if kind == "standard":
        return RandomForestClassifier(n_estimators=20, max_depth=4, random_state=seed, n_jobs=1)
    cls = DPRandomForest if kind == "dp" else RandomSplitForestControl
    return cls(n_estimators=20, epsilon=eps if eps else 1.0, random_state=seed, n_jobs=1,
               max_depth=4, bounds=bounds, accountant=BudgetAccountant())


def run_dataset(ds):
    with open(os.path.join(REPO, ds, "data", "processed_data.pkl"), "rb") as f:
        d = pickle.load(f)
    Xtr, Xte = np.asarray(d["X_train"], float), np.asarray(d["X_test"], float)
    ytr = np.asarray(d["y_train"]).ravel().astype(int)
    yte = np.asarray(d["y_test"]).ravel().astype(int)
    bounds = (np.full(Xtr.shape[1], -1.0), np.full(Xtr.shape[1], 1.0))

    def acc(m):
        return float(np.mean(m.fit(Xtr, ytr).predict(Xte) == yte))

    rows = []
    for run in range(N_RUNS):
        seed = 10 * run + 42
        a_std = acc(_forest("standard", seed, None, bounds))
        a_ctl = acc(_forest("control", seed, None, bounds))   # independent of epsilon
        for eps in EPSILONS:
            a_dp = acc(_forest("dp", seed, eps, bounds))
            rows.append({"dataset": ds, "epsilon": eps, "run": run, "seed": seed,
                         "acc_standard": a_std, "acc_control": a_ctl, "acc_dp": a_dp})
    return pd.DataFrame(rows)


def run_splits(ds, split_seeds=(42, 43, 44, 45, 46), target_seeds=(42, 52, 62, 72, 82),
               epsilons=(1.0, 8.0)):
    """The same three forests on the splits and seeds of the multi-target audit."""
    sys.path.insert(0, os.path.join(REPO, "replication"))
    import rep_common as rc

    rows = []
    for s in split_seeds:
        d = rc.make_split(ds, s)

        def acc(m):
            return float(np.mean(m.fit(d["X_train"], d["y_train"]).predict(d["X_test"])
                                 == d["y_test"]))

        for seed in target_seeds:
            a_std = acc(_forest("standard", seed, None, d["bounds"]))
            a_ctl = acc(_forest("control", seed, None, d["bounds"]))
            for eps in epsilons:
                a_dp = acc(_forest("dp", seed, eps, d["bounds"]))
                rows.append({"dataset": ds, "split_seed": s, "epsilon": eps, "target_seed": seed,
                             "acc_standard": a_std, "acc_control": a_ctl, "acc_dp": a_dp,
                             "ACL_total": 1 - a_dp / a_std, "ACL_structure": 1 - a_ctl / a_std,
                             "ACL_noise": 1 - a_dp / a_ctl})
    return pd.DataFrame(rows)


def summarise(runs):
    out = []
    for (ds, eps), g in runs.groupby(["dataset", "epsilon"]):
        m = g[["acc_standard", "acc_control", "acc_dp"]].mean()
        r0 = g[g.run == 0].iloc[0]
        row = {"dataset": ds, "epsilon": eps, "n_runs": len(g),
               "acc_standard_mean": m.acc_standard, "acc_control_mean": m.acc_control,
               "acc_dp_mean": m.acc_dp,
               "ACL_total": 1 - m.acc_dp / m.acc_standard,
               "ACL_structure": 1 - m.acc_control / m.acc_standard,
               "ACL_noise": 1 - m.acc_dp / m.acc_control,
               "ACL_total_exported": 1 - r0.acc_dp / r0.acc_standard,
               "ACL_structure_exported": 1 - r0.acc_control / r0.acc_standard,
               "ACL_noise_exported": 1 - r0.acc_dp / r0.acc_control}
        row["share_of_total_from_structure"] = (
            row["ACL_structure"] / row["ACL_total"] if row["ACL_total"] else np.nan)
        out.append(row)
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser(description="Random-split RF implementation control")
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    ap.add_argument("--splits", action="store_true",
                    help="run the splits x target seeds of multitarget/ instead")
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    os.makedirs(OUT, exist_ok=True)
    if args.splits:
        out = os.path.join(OUT, "rf_random_split_control_splits.csv")
        pd.concat([run_splits(ds) for ds in args.datasets], ignore_index=True).to_csv(
            out, index=False)
        print(f"wrote {os.path.relpath(out, REPO)}")
        return
    runs = pd.concat([run_dataset(ds) for ds in args.datasets], ignore_index=True)
    runs.to_csv(os.path.join(OUT, "rf_random_split_control_runs.csv"), index=False)
    summ = summarise(runs)
    summ.to_csv(os.path.join(OUT, "rf_random_split_control.csv"), index=False)
    pd.set_option("display.width", 200)
    print(summ[summ.epsilon == 1.0][["dataset", "acc_standard_mean", "acc_control_mean",
                                     "acc_dp_mean", "ACL_total", "ACL_structure",
                                     "ACL_noise"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
