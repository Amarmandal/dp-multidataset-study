"""Step 1 -- train the targets and the shadow bank of the multi-target audit.

Every job writes one file under ``multitarget/artifacts/`` and finished files are
skipped, so an interrupted run continues where it stopped. Results do not depend
on the number of workers.

Usage (from the repository root)
  uv run python -u multitarget/train_bank.py --workers 8                 # eps = 1 + standard
  uv run python -u multitarget/train_bank.py --workers 8 --epsilons 8    # add eps = 8
  uv run python -u multitarget/train_bank.py --datasets GALLSTONE BCP    # subset
"""

from __future__ import annotations

import mt_common as mt  # noqa: I001  (sets thread limits before NumPy is imported)

import argparse
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

import rep_common as rc
from lira import resolve_shadow_frac, stratified_mask

# Approximate seconds per fit (standard, DP). They only set job sizes, job order
# and the time estimate; results do not depend on them.
FIT_SECONDS = {
    ("GALLSTONE", "DNN"): (0.1, 0.4), ("BCP", "DNN"): (0.2, 0.4),
    ("CANCER_RISK", "DNN"): (0.4, 0.5), ("KIDNEY_STONE", "DNN"): (0.9, 0.8),
    ("LUNG_CANCER", "DNN"): (5.0, 19.0), ("DIABETES", "DNN"): (6.0, 20.0),
    ("DIABETES", "SVM"): (90.0, 0.2),
}
JOB_SECONDS = 150.0


def fit_seconds(ds, fam, variant):
    return FIT_SECONDS.get((ds, fam), (0.15, 0.15))[variant != "standard"]


def chunk_size(ds, fam, variant):
    """Shadows per job: a divisor of the group size worth about JOB_SECONDS."""
    size = mt.GROUP_SIZE
    while size > 1 and size * fit_seconds(ds, fam, variant) > JOB_SECONDS:
        size //= 2
    return size


def train_targets(ds, fam, split_seed, variant, epsilon, seed):
    path = mt.target_path(ds, fam, split_seed, variant, epsilon, seed)
    split = mt.load_split(ds, split_seed)
    X, y, n_train, _, _, n_classes = mt.pooled(ds, fam, split_seed)
    t0 = time.time()
    model = rc.wrap_target(
        fam, rc.train_target(ds, fam, variant, split, seed, epsilon), n_classes)
    seconds = time.time() - t0
    proba, p_true = mt.true_class_proba(model, X, y)
    correct = proba.argmax(1) == y
    mt.save_npz(path, p_true=p_true, acc_train=correct[:n_train].mean(),
                acc_test=correct[n_train:].mean(), n_train=n_train, seconds=seconds)
    return 0


def train_shadows(ds, fam, split_seed, variant, epsilon, group, start, stop):
    """Shadows start..stop-1 of one group, as ``lira.run_lira`` would train them."""
    X, y, n_train, _, bounds, n_classes = mt.pooled(ds, fam, split_seed)
    seed = mt.group_seed(split_seed, group)
    rng = np.random.default_rng(seed)
    frac = resolve_shadow_frac("match", n_train, len(y))
    factory = mt.em.make_shadow_factory(
        fam, variant, epsilon=epsilon, bounds=bounds, n_features=X.shape[1],
        n_classes=n_classes, base_seed=seed, dataset=ds, dp_dnn_shadow=True)

    p_true = np.full((stop - start, len(y)), np.nan)
    incl = np.zeros((stop - start, len(y)), dtype=bool)
    failed = 0
    t0 = time.time()
    for i in range(stop):
        # Masks and seeds advance through the whole group, so a chunk is the same
        # wherever it is cut.
        mask = stratified_mask(y, frac, rng)
        shadow = factory()
        if i < start:
            continue
        try:
            shadow.fit(X[mask], y[mask])
            p_true[i - start] = mt.true_class_proba(shadow, X, y)[1]
            incl[i - start] = mask
        except Exception as exc:  # one failed fit must not end a long run
            failed += 1
            print(f"  WARNING {ds}:{fam} split{split_seed} {variant} g{group} "
                  f"shadow {i} failed: {exc!r}", flush=True)
    if failed == stop - start:
        return failed      # nothing usable: leave the job open for the next run
    mt.save_npz(
        mt.shadow_path(ds, fam, split_seed, variant, epsilon, group, start, stop),
        p_true=p_true, incl=np.packbits(incl, axis=1), n_records=len(y),
        failed=failed, seconds=time.time() - t0)
    return failed


def plan(datasets, families, split_seeds, variants):
    """All jobs as (cost, path, function, args), longest first."""
    jobs = []
    for ds in datasets:
        for fam in families:
            for variant, eps in variants:
                cost = fit_seconds(ds, fam, variant)
                size = chunk_size(ds, fam, variant)
                for s in split_seeds:
                    for t in mt.target_seeds(fam, variant):
                        jobs.append((cost, mt.target_path(ds, fam, s, variant, eps, t),
                                     train_targets, (ds, fam, s, variant, eps, t)))
                    for g in range(mt.n_groups(ds, fam, variant)):
                        for a in range(0, mt.GROUP_SIZE, size):
                            b = a + size
                            jobs.append((
                                cost * size,
                                mt.shadow_path(ds, fam, s, variant, eps, g, a, b),
                                train_shadows, (ds, fam, s, variant, eps, g, a, b)))
    return sorted(jobs, key=lambda j: -j[0])


def run_jobs(jobs, workers):
    total = sum(j[0] for j in jobs)
    done, failed, t0, last = 0.0, 0, time.time(), 0.0
    with ProcessPoolExecutor(max_workers=workers, initializer=mt.worker_init) as pool:
        futures = {pool.submit(fn, *args): cost for cost, _, fn, args in jobs}
        for i, fut in enumerate(as_completed(futures), 1):
            failed += fut.result()
            done += futures[fut]
            if time.time() - last > 30 or i == len(jobs):
                last = time.time()
                spent = last - t0
                left = spent * (total - done) / done if done else float("nan")
                print(f"  [{i}/{len(jobs)}] {100 * done / total:5.1f}% of the work, "
                      f"{spent / 60:.1f} min spent, about {left / 60:.0f} min left", flush=True)
    return failed


def main():
    ap = argparse.ArgumentParser(description="Train targets and the shadow bank")
    ap.add_argument("--datasets", nargs="+", default=list(mt.DATASETS), choices=mt.DATASETS)
    ap.add_argument("--models", nargs="+", default=list(mt.FAMILIES), choices=mt.FAMILIES)
    ap.add_argument("--epsilons", nargs="+", type=float, default=[1.0])
    ap.add_argument("--split-seeds", nargs="+", type=int, default=list(mt.SPLIT_SEEDS))
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--min-free-gb", type=float, default=30.0)
    ap.add_argument("--dry-run", action="store_true", help="print the plan and stop")
    args = ap.parse_args()

    variants = [("standard", None)] + [("dp", e) for e in args.epsilons]
    jobs = plan(args.datasets, args.models, args.split_seeds, variants)
    todo = [j for j in jobs if not os.path.exists(j[1])]
    hours = sum(j[0] for j in todo) / 3600
    print(f"{len(jobs)} jobs, {len(jobs) - len(todo)} already done, {len(todo)} to run "
          f"(about {hours:.1f} CPU hours) on {args.workers} worker(s)", flush=True)
    if args.dry_run or not todo:
        return
    os.makedirs(mt.ARTIFACTS, exist_ok=True)
    free = shutil.disk_usage(mt.ARTIFACTS).free / 1e9
    if free < args.min_free_gb:
        raise SystemExit(f"only {free:.0f} GB of free disk; {args.min_free_gb:.0f} GB needed")
    t0 = time.time()
    failed = run_jobs(todo, args.workers)
    print(f"done in {(time.time() - t0) / 60:.1f} min; {failed} shadow fit(s) failed", flush=True)
    missing = sum(not os.path.exists(j[1]) for j in todo)
    if missing:
        raise SystemExit(f"{missing} job(s) left no file; run the same command again")


if __name__ == "__main__":
    main()
