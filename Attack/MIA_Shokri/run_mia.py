"""
Driver: run the Shokri shadow-model MIA against Standard vs DP targets across
the six study datasets (GALLSTONE, KIDNEY_STONE, LUNG_CANCER, BCP, CANCER_RISK
and DIABETES).

For every (dataset, model family):
  * one Standard (non-private) target
  * one DP target per epsilon

Every target is the **exported** artifact (``std_<fam>_model.pkl`` /
``dp_<fam>_model_eps_<eps>.pkl``) — the same file whose accuracy produced the ACL
number in the utility pipeline. It is loaded once per target and never retrained
or overwritten. The only randomness in a run is the reseeding of the shadow
models and the Algorithm-1 synthesis RNG, so ``*_std`` reports shadow-calibration
noise around one fixed target.

Outputs (under Attack/MIA_Shokri/results/):
  * results/<dataset>/<dataset>_results.csv   authoritative per-dataset data
  No JSON is written.

Shadow size (updated Dec 2026, see REPRODUCIBILITY.md):
  --shadow-size match (default) trains every shadow on as many synthetic records
  as the target's training set (capped at --shadow-size-cap, default 10000, for
  DIABETES and LUNG_CANCER), and grows the synthetic pool to twice that size.
  --shadow-size legacy restores the original 200-records-per-class pool with
  half of it (200 records for binary tasks) per shadow.
  --dnn-shadow dp (default) uses DP-SGD shadows for DP-DNN targets.

Input projection:
  --input-projection unit-ball (default) sends every record, synthetic or real,
  through the unit-L2 projection the LR and SVM targets were trained with, before
  it reaches the target or a shadow. --input-projection none queries LR and SVM
  with unprojected synthetic records, as in the first release. RF, GNB and DNN
  use the box-scaled features directly and are unaffected.

Usage:
    python run_mia.py                         # all datasets, default config
    python run_mia.py --datasets GALLSTONE    # subset
    python run_mia.py --epsilons 0.1 1.0 10.0 --dp-runs 30 --n-per-class 200
    python run_mia.py --dp-runs 30 --dnn-runs 5   # per-family run counts
    python run_mia.py --quick                 # fast smoke test
"""

import os

# One BLAS / OpenMP thread per process: parallelism comes from --workers.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
from concurrent.futures import ProcessPoolExecutor
import pickle
import sys
import time
import warnings

import exported_models as em
import numpy as np
import pandas as pd
from shokri_mia import aligned_proba, run_shokri_attack

warnings.filterwarnings("ignore")  # diffprivlib privacy/convergence chatter

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
# The SVM notebooks import their DP estimator from ``common_svm`` at the repo
# root, so exported targets pickle as ``common_svm.DifferentiallyPrivateSVM``
# and pickle.load has to be able to import that module.
sys.path.insert(0, REPO)

DATASETS = [
    "GALLSTONE",
    "KIDNEY_STONE",
    "LUNG_CANCER",
    "BCP",
    "CANCER_RISK",
    "DIABETES",
]
DEFAULT_EPSILONS = [0.1, 0.2, 0.4, 0.8, 1.0, 2.0, 4.0, 8.0, 10.0]
OUT_DIR = os.path.join(os.path.dirname(__file__), "results")


def load_dataset(name):
    path = os.path.join(REPO, name, "data", "processed_data.pkl")
    with open(path, "rb") as f:
        d = pickle.load(f)
    data = {
        "X_train": np.asarray(d["X_train"], dtype=float),
        "X_test": np.asarray(d["X_test"], dtype=float),
        "y_train": np.asarray(d["y_train"]).ravel().astype(int),
        "y_test": np.asarray(d["y_test"]).ravel().astype(int),
    }
    n_classes = int(d.get("n_classes", len(np.unique(data["y_train"]))))
    low, high = d["bounds"]
    return data, n_classes, np.asarray(low, float), np.asarray(high, float)


def family_runs(fam, args):
    """Run count for a family: classical families and the DNN differ by cost.

    Each run retrains ``--n-shadow`` shadows from scratch, so the DNN is far more
    expensive than LR/RF/GNB/SVM. Both counts are CLI flags, so classical and DNN
    launches need no source edit between them.
    """
    return args.dnn_runs if fam == "DNN" else args.dp_runs


def shadow_plan(n_train, n_classes, args):
    """Return (n_per_class, shadow_train_size, n_chains) for one dataset.

    legacy: the original fixed pool (``--n-per-class``, half of it per shadow).
    match:  shadow_train_size = min(n_train, cap); the class-balanced synthetic
            pool holds 2 x that, so each shadow gets disjoint train/test halves of
            the target's training-set size. Synthesis chains scale with the pool
            so the hill-climbing budget is not the bottleneck.
    """
    if args.shadow_size == "legacy":
        return args.n_per_class, None, 64
    size = int(min(n_train, args.shadow_size_cap))
    n_per_class = int(np.ceil(2 * size / n_classes))
    n_chains = int(np.clip((n_per_class * n_classes) // 16, 64, 1024))
    return n_per_class, size, n_chains


def target_utility(model, data):
    def acc(X, y):
        return float((model.predict(X) == y).mean())

    tr = acc(data["X_train"], data["y_train"])
    te = acc(data["X_test"], data["y_test"])
    return {"train_acc": tr, "test_acc": te, "gen_gap": tr - te}


def uses_projection(family, args):
    return family in em.UNIT_BALL_FAMILIES and args.input_projection == "unit-ball"


def load_attack_target(repo, dataset, family, variant, epsilon, n_classes, args):
    target = em.load_target(repo, dataset, family, variant, epsilon, n_classes)
    return em.UnitBallInput(target) if uses_projection(family, args) else target


def prepare_target(family, variant, data, n_classes, low, high, args, repo, dataset,
                   epsilon=None):
    """Seed-independent work for one target: its utility and its posteriors.

    Returns ``(utility, target_probs)``. The posteriors on the real records are
    the same for every attack seed, so they are computed once and shared.
    """
    view, _, _ = em.family_dataview(family, data, low, high)
    target = load_attack_target(repo, dataset, family, variant, epsilon, n_classes, args)
    probs = aligned_proba(target, np.vstack([view["X_train"], view["X_test"]]), n_classes)
    return target_utility(target, view), probs


def attack_seeds(family, variant, data, n_classes, low, high, args, repo, dataset,
                 util, target_probs, epsilon=None, seeds=(0,)):
    """One metrics dict per attack seed against an *exported* target.

    The target is loaded from <dataset>/.../output/model/; it is never retrained
    and never written back. Shadows of the same kind are trained fresh per seed
    (inherent to the shadow-model attack) and are the only source of run-to-run
    variation. LR and SVM are attacked in their ||x||<=1 row-clipped feature
    space (``em.family_dataview``, ``em.UnitBallInput``).
    """
    view, lo, hi = em.family_dataview(family, data, low, high)
    n_features = view["X_train"].shape[1]
    n_per_class, shadow_size, n_chains = shadow_plan(
        len(view["y_train"]), n_classes, args
    )
    target = load_attack_target(repo, dataset, family, variant, epsilon, n_classes, args)
    project = uses_projection(family, args)

    runs = []
    for seed in seeds:
        make_shadow = em.make_shadow_factory(
            family,
            variant,
            epsilon=epsilon,
            bounds=(lo, hi),
            n_features=n_features,
            n_classes=n_classes,
            base_seed=seed,
            dataset=dataset,
            dp_dnn_shadow=args.dnn_shadow == "dp",
        )
        if project:
            make_shadow = (lambda make=make_shadow: em.UnitBallInput(make()))
        metrics = run_shokri_attack(
            target,
            make_shadow,
            view,
            n_classes,
            lo,
            hi,
            n_per_class=n_per_class,
            n_shadow=args.n_shadow,
            conf_min=args.conf_min,
            shadow_train_size=shadow_size,
            n_chains=n_chains,
            seed=seed * 7 + 1,
            target_probs=target_probs,
        )
        metrics["shadow_size_mode"] = args.shadow_size
        metrics["target_train_size"] = int(len(view["y_train"]))
        metrics["dnn_shadow"] = (
            ("dp" if args.dnn_shadow == "dp" and variant != "standard" else "nonprivate")
            if family == "DNN" else "not_applicable"
        )
        metrics["input_projection"] = (
            args.input_projection if family in em.UNIT_BALL_FAMILIES else "not_applicable"
        )
        metrics.update(util)
        runs.append(metrics)
    return runs


def attack_disk(family, variant, data, n_classes, low, high, args, repo, dataset,
                epsilon=None, seeds=(0,)):
    """Attack one exported target with every seed; returns the aggregated row."""
    util, probs = prepare_target(
        family, variant, data, n_classes, low, high, args, repo, dataset, epsilon)
    runs = attack_seeds(
        family, variant, data, n_classes, low, high, args, repo, dataset,
        util, probs, epsilon=epsilon, seeds=seeds)
    return aggregate(runs, family, variant, epsilon)


def aggregate(runs, family, variant, epsilon):
    keys = [
        "advantage",
        "attack_accuracy",
        "attack_auc",
        "attack_precision",
        "tpr",
        "fpr",
        "train_acc",
        "test_acc",
        "gen_gap",
    ]
    ok = [r for r in runs if "error" not in r]
    row = {"model": family, "variant": variant, "epsilon": epsilon, "n_runs": len(runs)}
    if not ok:
        row["error"] = runs[0].get("error", "unknown")
        return row
    for k in keys:
        vals = [r[k] for r in ok if k in r]
        row[f"{k}_mean"] = float(np.mean(vals)) if vals else None
        row[f"{k}_std"] = float(np.std(vals)) if vals else None
    # Audit-design metadata (constant across seeds).
    for k in ("shadow_size_mode", "target_train_size", "shadow_train_size",
              "synth_pool_size", "dnn_shadow", "input_projection"):
        if k in ok[0]:
            row[k] = ok[0][k]
    return row


def _prepare_worker(ds, family, variant, epsilon, args):
    data, n_classes, low, high = load_dataset(ds)
    return prepare_target(
        family, variant, data, n_classes, low, high, args, REPO, ds, epsilon)


def _seed_worker(ds, family, variant, epsilon, args, util, probs, seed):
    """One attack seed against one exported target in a child process.

    Every target is loaded from disk and every random draw is seeded from
    ``seed`` alone, so the result is identical to the sequential path; only the
    scheduling changes. Results are put back in canonical order by the caller.
    """
    data, n_classes, low, high = load_dataset(ds)
    return attack_seeds(
        family, variant, data, n_classes, low, high, args, REPO, ds,
        util, probs, epsilon=epsilon, seeds=(seed,),
    )[0]


def _print_shokri_row(fam, variant, eps, row):
    if variant == "standard":
        print(
            f"  [{fam}] STD       adv={row.get('advantage_mean'):.3f} "
            f"auc={row.get('attack_auc_mean'):.3f} "
            f"gap={row.get('gen_gap_mean'):.3f}"
        )
    elif "error" in row:
        print(f"  [{fam}] DP eps={eps:<5} ERROR: {row['error']}")
    else:
        print(
            f"  [{fam}] DP eps={eps:<5} adv={row['advantage_mean']:.3f} "
            f"auc={row['attack_auc_mean']:.3f} "
            f"gap={row['gen_gap_mean']:.3f}"
        )


def _run_dataset_parallel(ds, args):
    """All (family, variant, epsilon, seed) attacks of one dataset on a pool.

    The unit of work is one seed, so a slow target is spread over all workers.

    Rows are returned in the same order as the sequential loop: families in
    ``args.models`` order, standard first, then epsilons in ``args.epsilons``
    order.
    """
    jobs = []
    for fam in args.models:
        if fam not in em.MODEL_FAMILIES:
            print(f"  [{fam}] skipped (unknown family)")
            continue
        if not em.model_exists(REPO, ds, fam, "standard"):
            print(f"  [{fam}] skipped (no exported model for this dataset)")
            continue
        fam_seeds = tuple(range(family_runs(fam, args)))
        print(
            f"  [{fam}] {len(fam_seeds)} run(s), shadow seeds "
            f"{fam_seeds[0]}..{fam_seeds[-1]}"
        )
        jobs.append((fam, "standard", None, fam_seeds))
        for eps in args.epsilons:
            if not em.model_exists(REPO, ds, fam, "dp", eps):
                print(f"  [{fam}] DP eps={eps:<5} skipped (not exported)")
                continue
            jobs.append((fam, "dp", eps, fam_seeds))
    print(f"  {len(jobs)} targets on {args.workers} workers", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        prepared = [
            pool.submit(_prepare_worker, ds, fam, variant, eps, args)
            for fam, variant, eps, _ in jobs
        ]
        futures = []
        for (fam, variant, eps, seeds), prep in zip(jobs, prepared):
            util, probs = prep.result()
            futures.append([
                pool.submit(_seed_worker, ds, fam, variant, eps, args, util, probs, seed)
                for seed in seeds
            ])
        rows = []
        for (fam, variant, eps, _), per_seed in zip(jobs, futures):
            row = aggregate([f.result() for f in per_seed], fam, variant, eps)
            _print_shokri_row(fam, variant, eps, row)
            rows.append({"dataset": ds, **row})
    print(f"  all families done in {time.time() - t0:.1f}s")
    return rows


def run_dataset_disk(ds, args):
    """Attack every exported target for one dataset."""
    repo = REPO
    data, n_classes, low, high = load_dataset(ds)
    print(
        f"\n{'=' * 72}\n{ds}  (classes={n_classes}, n_train={len(data['y_train'])}, "
        f"n_features={data['X_train'].shape[1]})  [exported targets]\n{'=' * 72}"
    )
    if getattr(args, "workers", 1) > 1:
        ds_rows = _run_dataset_parallel(ds, args)
        _write_dataset_csv(ds, args, ds_rows)
        return
    ds_rows = []

    for fam in args.models:
        if fam not in em.MODEL_FAMILIES:
            print(f"  [{fam}] skipped (unknown family)")
            continue
        if not em.model_exists(repo, ds, fam, "standard"):
            print(f"  [{fam}] skipped (no exported model for this dataset)")
            continue

        t0 = time.time()
        fam_seeds = tuple(range(family_runs(fam, args)))
        print(
            f"  [{fam}] {len(fam_seeds)} run(s), shadow seeds "
            f"{fam_seeds[0]}..{fam_seeds[-1]}"
        )
        # Standard target
        row = attack_disk(
            fam,
            "standard",
            data,
            n_classes,
            low,
            high,
            args,
            repo,
            ds,
            epsilon=None,
            # Same seed count as the DP rows: the standard target is loaded once
            # from disk, but its shadows are reseeded per run, so the baseline
            # gets a real error bar instead of a lone n_runs=1.
            seeds=fam_seeds,
        )
        ds_rows.append({"dataset": ds, **row})
        print(
            f"  [{fam}] STD       adv={row.get('advantage_mean'):.3f} "
            f"auc={row.get('attack_auc_mean'):.3f} "
            f"gap={row.get('gen_gap_mean'):.3f}"
        )

        # DP targets (only epsilons actually exported for this family)
        for eps in args.epsilons:
            if not em.model_exists(repo, ds, fam, "dp", eps):
                print(f"  [{fam}] DP eps={eps:<5} skipped (not exported)")
                continue
            seeds = fam_seeds
            row = attack_disk(
                fam,
                "dp",
                data,
                n_classes,
                low,
                high,
                args,
                repo,
                ds,
                epsilon=eps,
                seeds=seeds,
            )
            ds_rows.append({"dataset": ds, **row})
            if "error" in row:
                print(f"  [{fam}] DP eps={eps:<5} ERROR: {row['error']}")
            else:
                print(
                    f"  [{fam}] DP eps={eps:<5} adv={row['advantage_mean']:.3f} "
                    f"auc={row['attack_auc_mean']:.3f} "
                    f"gap={row['gen_gap_mean']:.3f}"
                )
        print(f"  [{fam}] done in {time.time() - t0:.1f}s")

    _write_dataset_csv(ds, args, ds_rows)


def _write_dataset_csv(ds, args, ds_rows):
    out_dir = os.path.join(args.out_dir or OUT_DIR, ds)
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, f"{ds}_results.csv")
    pd.DataFrame(ds_rows).to_csv(csv_path, index=False)
    print(f"  -> CSV written to {csv_path}")


def main():
    ap = argparse.ArgumentParser(description="Shokri MIA: Standard vs DP")
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    ap.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="default: all exported families",
    )
    ap.add_argument("--epsilons", nargs="+", type=float, default=DEFAULT_EPSILONS)
    ap.add_argument(
        "--dp-runs",
        type=int,
        default=30,
        help="shadow-model reseeds per target for LR/RF/GNB/SVM (target is fixed)",
    )
    ap.add_argument(
        "--dnn-runs",
        type=int,
        default=5,
        help="shadow-model reseeds per DNN target (retraining shadows is costly)",
    )
    ap.add_argument(
        "--n-per-class", type=int, default=200, help="synthetic records/class"
    )
    ap.add_argument("--n-shadow", type=int, default=5)
    ap.add_argument(
        "--shadow-size",
        choices=["match", "legacy"],
        default="match",
        help="match (default): each shadow trains on as many synthetic records as "
        "the target's training set (capped); legacy: original 200/class pool",
    )
    ap.add_argument(
        "--shadow-size-cap",
        type=int,
        default=10000,
        help="upper limit on the matched shadow training size (DIABETES, LUNG)",
    )
    ap.add_argument(
        "--dnn-shadow",
        choices=["dp", "nonprivate"],
        default="dp",
        help="DP-DNN targets: DP-SGD shadows (default) or original non-private",
    )
    ap.add_argument(
        "--input-projection",
        choices=["unit-ball", "none"],
        default="unit-ball",
        help="LR/SVM: project every queried record onto the unit L2 ball, as in "
        "target training (default), or leave synthetic records unprojected",
    )
    ap.add_argument(
        "--out-dir",
        default=None,
        help="results root (default Attack/MIA_Shokri/results)",
    )
    ap.add_argument("--conf-min", type=float, default=0.4)
    ap.add_argument(
        "--workers",
        type=int,
        default=1,
        help="run independent attacks (family x variant x epsilon x seed) of a "
        "dataset in parallel processes; rows are identical (default: 1)",
    )
    ap.add_argument("--quick", action="store_true", help="tiny config for smoke test")
    args = ap.parse_args()

    if args.dp_runs < 1 or args.dnn_runs < 1:
        ap.error("--dp-runs and --dnn-runs must each be at least 1")
    if args.workers < 1:
        ap.error("--workers must be at least 1")

    if args.models is None:
        args.models = em.MODEL_FAMILIES

    if args.quick:
        args.epsilons = [0.1, 1.0]
        args.dp_runs = 2
        args.dnn_runs = 2
        args.n_per_class = 60
        args.n_shadow = 3
        args.shadow_size_cap = min(args.shadow_size_cap, 300)

    if args.out_dir:
        args.out_dir = os.path.abspath(args.out_dir)
    os.makedirs(args.out_dir or OUT_DIR, exist_ok=True)
    print(
        f"Shokri design: shadow_size={args.shadow_size} "
        f"(cap {args.shadow_size_cap})  n_shadow={args.n_shadow}  "
        f"dnn_shadow={args.dnn_shadow}",
        flush=True,
    )
    for ds in args.datasets:
        run_dataset_disk(ds, args)


if __name__ == "__main__":
    main()
