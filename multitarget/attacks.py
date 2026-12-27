"""Step 2 -- attack every target from the saved predictions.

For each target and each group of 64 shadows:

  LiRA   the same calibration, score, operating points and permutation reference
         as ``Attack/LiRA/lira.py``;
  RMIA   Zarifzadeh et al. (ICML 2024), online form. With
         r(x) = p(x | target) / p(x) and p(x) = w * mean IN + (1 - w) * mean OUT,
         the score of x is the share of other records z with r(x) >= gamma * r(z).
         Main setting: w = 0.5, gamma = 1;
  Yeom   loss threshold. The calibrated threshold is the mean loss of the shadows
         on their own training records, so the target's training losses are not
         needed. The original threshold (mean training loss of the target) and
         the threshold-free AUC are reported next to it.

All three use the true label of every record.

Output: multitarget/results/attack_runs.csv, one row per target x shadow group.

Usage (from the repository root)
  uv run python -u multitarget/attacks.py --workers 8
  uv run python -u multitarget/attacks.py --workers 8 --epsilons 1 8

The output is rewritten with the budgets of the call, so name every budget that
should stay in it.
"""

from __future__ import annotations

import mt_common as mt  # noqa: I001  (sets thread limits before NumPy is imported)

import argparse
import glob
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from lira import attack_metrics, calibrate_shadows, lira_score, permutation_null

P_FLOOR = 1e-6      # same clip as lira.logit_conf
LOSS_FLOOR = 1e-15  # same clip as MIA_YEOM/mia.py
KEEP = ("attack_auc", "advantage", "tpr_at_10pct", "tpr_at_1pct", "tpr_at_0p1pct")


def logit(p):
    p = np.clip(p, P_FLOOR, 1.0 - P_FLOOR)
    return np.log(p) - np.log1p(-p)


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load_group(ds, fam, split_seed, variant, eps, group):
    """(p_true, incl) of one complete shadow group; failed fits are dropped."""
    folder = mt.unit_dir(ds, fam, split_seed, variant, eps)
    parts = {}
    for path in glob.glob(os.path.join(folder, f"shadows_g{group}_*.npz")):
        a, b = map(int, re.search(r"_(\d+)-(\d+)\.npz$", path).groups())
        parts[a] = (b, path)
    p, incl, expected = [], [], 0
    for a in sorted(parts):
        b, path = parts[a]
        if a != expected:
            break
        with np.load(path) as d:
            p.append(d["p_true"])
            incl.append(np.unpackbits(d["incl"], axis=1, count=int(d["n_records"])).astype(bool))
        expected = b
    if expected != mt.GROUP_SIZE:
        raise FileNotFoundError(f"{folder}: shadow group {group} is incomplete")
    p, incl = np.vstack(p), np.vstack(incl)
    ok = np.isfinite(p).all(axis=1)
    if ok.sum() < 2:
        raise ValueError(f"{folder}: shadow group {group} has {ok.sum()} usable shadow(s)")
    return p[ok], incl[ok]


# --------------------------------------------------------------------------- #
# RMIA
# --------------------------------------------------------------------------- #
def reference_means(p, incl):
    """Mean IN and mean OUT probability per record (NaN if a side is empty)."""
    p = np.clip(p, P_FLOOR, 1.0)
    n_in = incl.sum(0)
    n_out = len(p) - n_in
    with np.errstate(invalid="ignore", divide="ignore"):
        return (np.where(incl, p, 0.0).sum(0) / n_in,
                np.where(incl, 0.0, p).sum(0) / n_out)


def rmia_score(p_target, mean_in, mean_out, *, gamma=1.0, weight_in=0.5):
    """Share of the other records z with r(x) >= gamma * r(z), by sorting."""
    r = np.clip(p_target, P_FLOOR, 1.0) / (weight_in * mean_in + (1 - weight_in) * mean_out)
    ok = np.isfinite(r)
    if ok.sum() < 2:
        raise ValueError("RMIA needs at least two records with IN and OUT shadows")
    scaled = np.sort(gamma * r[ok])
    count = np.searchsorted(scaled, r[ok], side="right").astype(float)
    count -= r[ok] >= gamma * r[ok]            # x is not compared with itself
    score = np.full(len(r), np.nan)
    score[ok] = count / (ok.sum() - 1)
    score[~ok] = np.median(score[ok])          # no IN or no OUT shadow: neutral
    return score


# --------------------------------------------------------------------------- #
# Yeom
# --------------------------------------------------------------------------- #
def loss(p):
    return -np.log(np.clip(p, LOSS_FLOOR, 1.0))


def calibrated_threshold(p, incl):
    """Mean over shadows of each shadow's mean loss on its own training records."""
    return float(np.mean([loss(row[m]).mean() for row, m in zip(p, incl)]))


def threshold_attack(losses, member, tau):
    tpr = float(np.mean(losses[member == 1] <= tau))
    fpr = float(np.mean(losses[member == 0] <= tau))
    return tpr, fpr, tpr - fpr


# --------------------------------------------------------------------------- #
# One (configuration, variant, split)
# --------------------------------------------------------------------------- #
def _low_fpr(member, score, prefix, null_perms, seed):
    m = attack_metrics(member, score)
    out = {f"{prefix}_{k}": m[k] for k in KEEP}
    if null_perms:
        null = permutation_null(member, score, n_perm=null_perms, seed=seed)
        for label in ("10pct", "1pct", "0p1pct"):
            out[f"{prefix}_tpr_at_{label}_null_mean"] = null[f"tpr_at_{label}_null_mean"]
            out[f"{prefix}_tpr_at_{label}_excess"] = (
                m[f"tpr_at_{label}"] - null[f"tpr_at_{label}_null_mean"])
    return out


def attack_unit(ds, fam, split_seed, variant, eps, group, null_perms):
    """All targets of one split against one shadow group."""
    p, incl = load_group(ds, fam, split_seed, variant, eps, group)
    mu_in, mu_out, sd_in, sd_out = calibrate_shadows(logit(p), incl)
    mean_in, mean_out = reference_means(p, incl)
    tau_shadow = calibrated_threshold(p, incl)
    seed = mt.group_seed(split_seed, group)
    n_in = incl.sum(0)

    rows = []
    for t in mt.target_seeds(fam, variant):
        with np.load(mt.target_path(ds, fam, split_seed, variant, eps, t)) as d:
            p_t, n_train = d["p_true"], int(d["n_train"])
            acc_train, acc_test = float(d["acc_train"]), float(d["acc_test"])
        member = (np.arange(len(p_t)) < n_train).astype(int)
        row = {"dataset": ds, "model": fam, "variant": variant, "epsilon": eps,
               "split_seed": split_seed, "target_seed": t, "shadow_group": group,
               "n_shadow_trained": len(p), "n_members": n_train,
               "n_nonmembers": len(p_t) - n_train,
               "n_records_no_out": int((n_in == len(p)).sum()),
               "n_records_no_in": int((n_in == 0).sum()),
               "acc_train": acc_train, "acc_test": acc_test,
               "gen_gap": acc_train - acc_test}
        row.update(_low_fpr(member, lira_score(logit(p_t), mu_in, mu_out, sd_in, sd_out),
                            "lira", null_perms, seed))
        row.update(_low_fpr(member, rmia_score(p_t, mean_in, mean_out),
                            "rmia", null_perms, seed))
        row.update(_low_fpr(member, rmia_score(p_t, mean_in, mean_out, gamma=2.0),
                            "rmia_gamma2", 0, seed))
        row.update(_low_fpr(member, rmia_score(p_t, mean_in, mean_out, weight_in=0.8),
                            "rmia_w80", 0, seed))
        losses = loss(p_t)
        tau_oracle = float(losses[:n_train].mean())
        for name, tau in (("calibrated", tau_shadow), ("oracle", tau_oracle)):
            tpr, fpr, adv = threshold_attack(losses, member, tau)
            row.update({f"yeom_{name}_threshold": tau, f"yeom_{name}_tpr": tpr,
                        f"yeom_{name}_fpr": fpr, f"yeom_{name}_advantage": adv})
        row["yeom_auc"] = float(roc_auc_score(member, -losses))
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser(description="LiRA, RMIA and Yeom from the shadow bank")
    ap.add_argument("--datasets", nargs="+", default=list(mt.DATASETS), choices=mt.DATASETS)
    ap.add_argument("--models", nargs="+", default=list(mt.FAMILIES), choices=mt.FAMILIES)
    ap.add_argument("--epsilons", nargs="+", type=float, default=[1.0])
    ap.add_argument("--split-seeds", nargs="+", type=int, default=list(mt.SPLIT_SEEDS))
    ap.add_argument("--null-perms", type=int, default=200)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", default=os.path.join(mt.RESULTS, "attack_runs.csv"))
    args = ap.parse_args()
    if os.path.exists(args.out):
        old = set(pd.read_csv(args.out, usecols=["epsilon"]).epsilon.dropna())
        if old - set(args.epsilons):
            ap.error(f"{args.out} also holds epsilon {sorted(old - set(args.epsilons))}; "
                     "add it to --epsilons or choose another --out")

    variants = [("standard", None)] + [("dp", e) for e in args.epsilons]
    jobs = [(ds, fam, s, v, e, g, args.null_perms)
            for ds in args.datasets for fam in args.models for v, e in variants
            for s in args.split_seeds for g in range(mt.n_groups(ds, fam, v))]
    order = {d: i for i, d in enumerate(mt.DATASETS)}
    jobs.sort(key=lambda j: -order[j[0]])      # large datasets first
    t0, rows = time.time(), []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=mt.worker_init) as pool:
        futures = [pool.submit(attack_unit, *j) for j in jobs]
        for i, fut in enumerate(as_completed(futures), 1):
            rows.extend(fut.result())
            if i % 50 == 0 or i == len(jobs):
                print(f"  [{i}/{len(jobs)}] {(time.time() - t0) / 60:.1f} min", flush=True)
    df = pd.DataFrame(rows).sort_values(
        ["dataset", "model", "variant", "epsilon", "split_seed", "target_seed", "shadow_group"])
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    df.to_csv(args.out + ".part", index=False)
    os.replace(args.out + ".part", args.out)
    print(f"{len(df)} rows -> {os.path.relpath(args.out, mt.REPO)}")


if __name__ == "__main__":
    main()
