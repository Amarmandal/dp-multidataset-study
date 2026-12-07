"""Step R2 -- audit every replication target with matched-design LiRA.

Each target trained by ``train_targets.py`` is attacked with the same LiRA as
the main benchmark, using the revised audit design:

  * shadows drawn from *that split's* records, each trained on a stratified
    sample the size of the target's training set (shadow_frac="match");
  * DP-DNN targets calibrated with DP-SGD shadows at the target's epsilon;
  * a tie-conditional permutation null per run, so every TPR is also reported
    as excess over the dataset-specific chance level.

Several LiRA runs (shadow reseeds) per target give the uncertainty
*conditional on that target*; the spread across target seeds and splits is the
retraining variation being tested.

Outputs
  replication/results/<DS>_<FAM>/lira/<split>_<seed>_<variant>.csv  one row per LiRA run
  replication/results/<DS>_<FAM>/lira_runs.csv                         all runs, combined
  replication/results/<DS>_<FAM>/scores/*.npz   per-record scores, first run of each target

Finished targets are skipped on restart (delete the per-target CSV or pass
--force to redo one), so a long DIABETES:SVM job can be resumed.

Usage (from the repository root)
  uv run python -u replication/attack_targets.py --cases GALLSTONE:RF BCP:SVM
  uv run python -u replication/attack_targets.py --cases DIABETES:SVM --workers 3
"""

from __future__ import annotations

import argparse
import glob
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

import rep_common as rc
from lira import run_lira


def _target_csv(ds, fam, s, variant, t):
    return os.path.join(rc.RESULTS, f"{ds}_{fam}", "lira", f"split{s}_seed{t}_{variant}.csv")


def attack_one(case, s, t, variant, epsilon, runs, n_shadow, null_perms):
    """Run ``runs`` LiRA repetitions against one replication target."""
    ds, fam = rc.parse_case(case)
    split = rc.load_pickle(rc.split_path(ds, fam, s))
    eps = None if variant == "standard" else epsilon
    model = rc.load_pickle(rc.model_file(ds, fam, s, variant, eps, t))
    n_classes = split["n_classes"]
    target = rc.wrap_target(fam, model, n_classes)
    view, lo, hi = rc.em.family_dataview(fam, split, *split["bounds"])
    acc = rc.test_accuracy(fam, target, split)

    records = []
    for r in range(runs):
        # Shadow seeds are offset by the target seed so two targets never share
        # shadow draws; the scheme is fixed, so every run is reproducible.
        run_seed = 1000 * int(t) + r
        factory = rc.em.make_shadow_factory(
            fam, variant, epsilon=eps, bounds=(lo, hi),
            n_features=view["X_train"].shape[1], n_classes=n_classes,
            base_seed=run_seed, dataset=ds, dp_dnn_shadow=True,
        )
        t0 = time.time()
        m = run_lira(
            target, factory, view, n_classes, n_shadow=n_shadow, online=True,
            seed=run_seed, balance=False, shadow_frac="match",
            null_perms=null_perms, return_scores=(r == 0),
        )
        scores = m.pop("_scores", None)
        for k in [k for k in m if k.startswith("_roc")]:
            m.pop(k)
        if scores is not None:
            p = os.path.join(rc.RESULTS, f"{ds}_{fam}", "scores",
                             f"split{s}_seed{t}_{rc.eps_tag(variant, eps)}_run{run_seed}.npz")
            os.makedirs(os.path.dirname(p), exist_ok=True)
            np.savez_compressed(p, **scores)
        m.update({
            "dataset": ds, "model": fam, "split_seed": s, "target_seed": t,
            "variant": variant, "epsilon": eps, "lira_run": r, "run_seed": run_seed,
            "n_shadow": n_shadow, "test_acc": acc, "seconds": time.time() - t0,
        })
        records.append(m)
    out = _target_csv(ds, fam, s, variant, t)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    pd.DataFrame(records).to_csv(out + ".part", index=False)
    os.replace(out + ".part", out)
    return case, s, t, variant


def combine(case):
    ds, fam = rc.parse_case(case)
    files = sorted(glob.glob(os.path.join(rc.RESULTS, f"{ds}_{fam}", "lira", "*.csv")))
    if not files:
        return None
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df = df.sort_values(["split_seed", "target_seed", "variant", "lira_run"])
    df.to_csv(os.path.join(rc.RESULTS, f"{ds}_{fam}", "lira_runs.csv"), index=False)
    return df


def main():
    ap = argparse.ArgumentParser(description="LiRA audit of replication targets")
    ap.add_argument("--cases", nargs="+", default=list(rc.CASES))
    ap.add_argument("--split-seeds", nargs="+", type=int, default=list(rc.DEFAULT_SPLIT_SEEDS))
    ap.add_argument("--target-seeds", nargs="+", type=int, default=list(rc.DEFAULT_TARGET_SEEDS))
    ap.add_argument("--epsilon", type=float, default=rc.DEFAULT_EPSILON)
    ap.add_argument("--runs", type=int, default=None, help="override the per-case LiRA run count")
    ap.add_argument("--n-shadow", type=int, default=None, help="override the per-case shadow count")
    ap.add_argument("--null-perms", type=int, default=200)
    ap.add_argument("--workers", type=int, default=1, help="targets attacked in parallel")
    ap.add_argument("--force", action="store_true", help="redo targets that already have results")
    args = ap.parse_args()

    jobs = []
    for case in args.cases:
        ds, fam = rc.parse_case(case)
        cfg = rc.CASES.get(case, {"runs": 5, "n_shadow": 64})
        runs = args.runs or cfg["runs"]
        n_shadow = args.n_shadow or cfg["n_shadow"]
        for s in args.split_seeds:
            for t in args.target_seeds:
                for variant in ("standard", "dp"):
                    eps = None if variant == "standard" else args.epsilon
                    if not os.path.exists(rc.model_file(ds, fam, s, variant, eps, t)):
                        raise FileNotFoundError(
                            f"{case} split={s} seed={t} {variant}: run train_targets.py first")
                    if os.path.exists(_target_csv(ds, fam, s, variant, t)) and not args.force:
                        continue
                    jobs.append((case, s, t, variant, args.epsilon, runs, n_shadow, args.null_perms))
    print(f"{len(jobs)} target(s) to attack with {args.workers} worker(s)", flush=True)

    t0 = time.time()
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = {pool.submit(attack_one, *j): j for j in jobs}
            for i, f in enumerate(as_completed(futs), 1):
                case, s, t, variant = f.result()
                print(f"  [{i}/{len(jobs)}] {case} split={s} seed={t} {variant} done "
                      f"({time.time() - t0:.0f}s)", flush=True)
    else:
        for i, j in enumerate(jobs, 1):
            attack_one(*j)
            print(f"  [{i}/{len(jobs)}] {j[0]} split={j[1]} seed={j[2]} {j[3]} done "
                  f"({time.time() - t0:.0f}s)", flush=True)

    for case in args.cases:
        combine(case)
    print(f"done in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
