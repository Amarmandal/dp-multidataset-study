"""Shared definitions of the multi-target audit.

The main benchmark audits one exported target per configuration. Here every one
of the 30 configurations (6 datasets x 5 families) is retrained on several
stratified splits and target seeds, and every target is attacked. Targets,
splits and preprocessing come from ``replication/rep_common.py``.

Shadow bank
-----------
Shadow models depend on the records, family, variant and budget, but never on
the target. All targets of one split can therefore be scored against the same
shadows. For each (configuration, variant, split) the bank stores the true-class
probability of every shadow on every pooled record, plus the inclusion masks.
Shadows come in independent groups of 64, the number used by the main LiRA runs;
one group is exactly what ``lira.run_lira(seed=group_seed(...))`` would train.
"""

from __future__ import annotations

import os

# One BLAS / OpenMP thread per process: parallelism comes from --workers.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")

import sys
from functools import lru_cache

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(REPO, "replication"))

import rep_common as rc  # noqa: E402

em = rc.em

# Shadow bank and targets (gitignored); the variable moves them to another disk.
ARTIFACTS = os.environ.get("MULTITARGET_ARTIFACTS", os.path.join(HERE, "artifacts"))
RESULTS = os.path.join(HERE, "results")       # CSV outputs (tracked)

DATASETS = ("GALLSTONE", "BCP", "CANCER_RISK", "KIDNEY_STONE", "LUNG_CANCER", "DIABETES")
FAMILIES = ("LR", "RF", "GNB", "SVM", "DNN")
SPLIT_SEEDS = (42, 43, 44, 45, 46)            # 42 is the benchmark split
TARGET_SEEDS = (42, 52, 62, 72, 82)           # runs 0-4 under seed = 10 * run + 42
GROUP_SIZE = 64
N_GROUPS = 4

# Standard LR, GNB and SVM have no randomness in training: every target seed
# gives the same model, so one target per split is trained.
DETERMINISTIC_STANDARD = ("LR", "GNB", "SVM")


def n_groups(dataset, family, variant):
    """Shadow groups per split. RBF-SVM fits on Diabetes take over a minute."""
    if (dataset, family, variant) == ("DIABETES", "SVM", "standard"):
        return 1
    return N_GROUPS


def target_seeds(family, variant):
    if variant == "standard" and family in DETERMINISTIC_STANDARD:
        return TARGET_SEEDS[:1]
    return TARGET_SEEDS


def group_seed(split_seed, group):
    """Seed of one shadow group.

    ``make_shadow_factory`` gives shadow i of a group the seed
    ``100 * group_seed + i`` and one-vs-rest DP-SVM adds 100 per class. Groups are
    10 apart, so seeds never overlap between groups or splits, and all of them
    are far above the target seeds.
    """
    return 100_000 + 1_000 * int(split_seed) + 10 * int(group)


def shadow_seeds(split_seed, group, n_classes=2, size=GROUP_SIZE):
    """Every random_state used by one group (class offsets included)."""
    base = 100 * group_seed(split_seed, group)
    return [base + i + 100 * c for i in range(1, size + 1) for c in range(n_classes)]


@lru_cache(maxsize=2)
def load_split(dataset, split_seed):
    return rc.make_split(dataset, split_seed)


def pooled(dataset, family, split_seed):
    """(X, y, n_train, view, bounds, n_classes); members are the first n_train rows."""
    split = load_split(dataset, split_seed)
    view, lo, hi = em.family_dataview(family, split, *split["bounds"])
    X = np.vstack([view["X_train"], view["X_test"]]).astype(float)
    y = np.concatenate([view["y_train"], view["y_test"]]).astype(int)
    return X, y, len(view["y_train"]), view, (lo, hi), split["n_classes"]


def true_class_proba(model, X, y):
    proba = np.asarray(model.predict_proba(X), float)
    return proba, proba[np.arange(len(y)), y]


def unit_dir(dataset, family, split_seed, variant, epsilon):
    return os.path.join(ARTIFACTS, f"{dataset}_{family}", f"split{split_seed}",
                        rc.eps_tag(variant, epsilon))


def target_path(dataset, family, split_seed, variant, epsilon, seed):
    return os.path.join(unit_dir(dataset, family, split_seed, variant, epsilon),
                        f"target_seed{seed}.npz")


def shadow_path(dataset, family, split_seed, variant, epsilon, group, start, stop):
    return os.path.join(unit_dir(dataset, family, split_seed, variant, epsilon),
                        f"shadows_g{group}_{start:02d}-{stop:02d}.npz")


def save_npz(path, **arrays):
    """Write atomically: an interrupted run never leaves a truncated file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".part"
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
    os.replace(tmp, path)


def worker_init():
    import logging
    import warnings

    import torch

    torch.set_num_threads(1)
    warnings.filterwarnings("ignore")
    logging.disable(logging.WARNING)
