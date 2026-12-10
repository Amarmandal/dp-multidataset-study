"""Duplicate / membership-definability audit (Lung Cancer duplicates).

Membership inference asks "was this *record* in the training set?". When a test
record has an exact feature-vector copy in the training set, the attack sees
the same input for a "non-member" as for a member, so its membership label is
not identifiable from the model's behaviour on that input. This script counts,
for every dataset's benchmark split:

  * unique feature vectors overall and per partition;
  * test rows whose exact feature vector also occurs in the training set
    ("shadowed non-members"), and how many of those also share the label;
  * feature vectors that occur with more than one label (label conflicts, a
    quick check for features that cannot determine the target).

Output: controls/results/duplicate_audit.csv. Read-only; nothing is retrained.

Usage:  uv run python controls/duplicate_audit.py
"""

from __future__ import annotations

import os
import pickle

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, ".."))
DATASETS = ["GALLSTONE", "KIDNEY_STONE", "LUNG_CANCER", "BCP", "CANCER_RISK", "DIABETES"]


def _keys(X):
    X = np.ascontiguousarray(np.round(np.asarray(X, float), 12))
    return [row.tobytes() for row in X]


def audit(ds):
    with open(os.path.join(REPO, ds, "data", "processed_data.pkl"), "rb") as f:
        d = pickle.load(f)
    ktr, kte = _keys(d["X_train"]), _keys(d["X_test"])
    ytr = np.asarray(d["y_train"]).ravel().astype(int)
    yte = np.asarray(d["y_test"]).ravel().astype(int)

    train_labels = {}
    for k, y in zip(ktr, ytr):
        train_labels.setdefault(k, set()).add(int(y))
    in_train = np.array([k in train_labels for k in kte])
    same_label = np.array([k in train_labels and int(y) in train_labels[k]
                           for k, y in zip(kte, yte)])

    all_labels = {}
    for k, y in zip(ktr + kte, np.concatenate([ytr, yte])):
        all_labels.setdefault(k, set()).add(int(y))
    n_conflict_vectors = sum(len(v) > 1 for v in all_labels.values())

    n_tr, n_te = len(ktr), len(kte)
    return {
        "dataset": ds,
        "n_train": n_tr,
        "n_test": n_te,
        "unique_vectors_all": len(all_labels),
        "unique_vectors_train": len(set(ktr)),
        "unique_vectors_test": len(set(kte)),
        "duplicate_rows_within_train": n_tr - len(set(ktr)),
        "test_rows_with_exact_copy_in_train": int(in_train.sum()),
        "share_test_rows_with_copy_in_train": float(in_train.mean()),
        "test_rows_with_copy_and_same_label": int(same_label.sum()),
        "identifiable_nonmembers": int((~in_train).sum()),
        "vectors_with_conflicting_labels": int(n_conflict_vectors),
    }


def main():
    out = pd.DataFrame([audit(ds) for ds in DATASETS])
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    out.to_csv(os.path.join(HERE, "results", "duplicate_audit.csv"), index=False)
    pd.set_option("display.width", 200)
    print(out[["dataset", "n_train", "n_test", "unique_vectors_all",
               "test_rows_with_exact_copy_in_train", "share_test_rows_with_copy_in_train",
               "identifiable_nonmembers", "vectors_with_conflicting_labels"]].to_string(index=False))


if __name__ == "__main__":
    main()
