"""Does the small RMIA signal of private models come from duplicate records?

In Lung Cancer every test record has an identical copy in the training data, so
no attack can tell a member from its copy. A random split can still place a few
more copies of one feature vector in the training part than of another. If the
model is a little more confident on those vectors, the overall AUC exceeds 0.5
without identifying any record. The AUC inside groups of identical records
(weighted by the number of member/non-member pairs) removes that effect.

In Diabetes only a small part of the records is duplicated, so the attack is
repeated on the records whose feature vector occurs once.

Reads the shadow bank in ``multitarget/artifacts/``. Output:
multitarget/results/duplicate_check.csv, one row per dataset, family and attack:
means over targets and shadow groups, with a t-test over the five split means.

Usage:  uv run python multitarget/duplicate_check.py --workers 6
"""

from __future__ import annotations

import mt_common as mt  # noqa: I001

import argparse
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.stats import rankdata, ttest_1samp

import attacks as A
from lira import calibrate_shadows, lira_score

EPS = 1.0
WHAT = {"LUNG_CANCER": "inside groups of identical records",
        "DIABETES": "records that occur once"}


def auc(member, score):
    r = rankdata(score)
    a = int(member.sum())
    b = len(member) - a
    return (r[member == 1].sum() - a * (a + 1) / 2) / (a * b)


def within_group_auc(member, score, group):
    """AUC over pairs of the same group only."""
    order = np.argsort(group, kind="stable")
    pairs = total = 0.0
    for ix in np.split(order, np.flatnonzero(np.diff(group[order])) + 1):
        w = member[ix].sum() * (len(ix) - member[ix].sum())
        if w:
            pairs, total = pairs + w, total + w * auc(member[ix], score[ix])
    return total / pairs


def one_split(job):
    ds, fam, split = job
    X, y, n_train, *_ = mt.pooled(ds, fam, split)
    raw = mt.load_split(ds, split)
    _, vector, count = np.unique(np.round(np.vstack([raw["X_train"], raw["X_test"]]), 9),
                                 axis=0, return_inverse=True, return_counts=True)
    vector = vector.ravel()
    single = count[vector] == 1
    member = (np.arange(len(y)) < n_train).astype(int)
    group = vector * (int(y.max()) + 1) + y
    rows = []
    for g in range(mt.n_groups(ds, fam, "dp")):
        p, incl = A.load_group(ds, fam, split, "dp", EPS, g)
        normal, means = calibrate_shadows(A.logit(p), incl), A.reference_means(p, incl)
        for seed in mt.target_seeds(fam, "dp"):
            with np.load(mt.target_path(ds, fam, split, "dp", EPS, seed)) as d:
                pt = d["p_true"]
            for attack, s in (("RMIA", A.rmia_score(pt, *means)),
                              ("LiRA", lira_score(A.logit(pt), *normal))):
                clean = (within_group_auc(member, s, group) if ds == "LUNG_CANCER"
                         else auc(member[single], s[single]))
                rows.append((ds, fam, attack, split, auc(member, s), clean))
    return rows


def main():
    ap = argparse.ArgumentParser(description="Attack AUC without the effect of duplicates")
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    jobs = [(d, f, s) for d in WHAT for f in mt.FAMILIES for s in mt.SPLIT_SEEDS]
    with ProcessPoolExecutor(args.workers, initializer=mt.worker_init) as pool:
        rows = [r for part in pool.map(one_split, jobs) for r in part]
    d = pd.DataFrame(rows, columns=["dataset", "model", "attack", "split_seed", "auc_all",
                                    "auc_without_duplicates"])
    s = d.groupby(["dataset", "model", "attack", "split_seed"]).mean()
    out = []
    for key, v in s.groupby(level=[0, 1, 2]):
        row = dict(zip(("dataset", "model", "attack"), key), comparison=WHAT[key[0]])
        for column in v:
            test = ttest_1samp(v[column], 0.5)
            row.update({column: v[column].mean(), f"{column}_p": test.pvalue})
        out.append(row)
    out = pd.DataFrame(out)
    out.to_csv(os.path.join(mt.RESULTS, "duplicate_check.csv"), index=False)
    print(out.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
