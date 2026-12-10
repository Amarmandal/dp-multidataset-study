"""Step R1 -- train the replication targets.

For every pre-specified case (dataset:family), split seed and target seed this
trains the matched non-private target and the DP target at epsilon = 1, exactly
as the STD_/DP_ notebooks do, and records their paired test accuracy.

Outputs
  replication/artifacts/<DS>_<FAM>/split<S>/split.pkl              (gitignored)
  replication/artifacts/<DS>_<FAM>/split<S>/{std,dp_eps1}_seed<T>.pkl
  replication/results/<DS>_<FAM>/utility.csv     one row per (split, target seed)

Usage (from the repository root)
  uv run python -u replication/train_targets.py                     # all cases
  uv run python -u replication/train_targets.py --cases GALLSTONE:RF
  uv run python -u replication/train_targets.py --check-exports     # see below

--check-exports retrains split 42 at the seed each exported notebook model was
trained with and compares predictions with that exported file. Agreement shows
the harness reproduces the notebooks (expect exact agreement for LR / RF / GNB /
SVM on the machine that produced the exports; DNN agreement can differ slightly
across hardware because floating-point summation order differs).
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np
import pandas as pd

import rep_common as rc


def train_case(case, split_seeds, target_seeds, epsilon, force=False):
    ds, fam = rc.parse_case(case)
    rows = []
    for s in split_seeds:
        sp_path = rc.split_path(ds, fam, s)
        if os.path.exists(sp_path) and not force:
            split = rc.load_pickle(sp_path)
        else:
            split = rc.make_split(ds, s)
            rc.save_pickle(split, sp_path)
        for t in target_seeds:
            row = {"dataset": ds, "model": fam, "split_seed": s, "target_seed": t,
                   "epsilon": epsilon, "n_train": len(split["y_train"]),
                   "n_test": len(split["y_test"])}
            for variant, eps in (("standard", None), ("dp", epsilon)):
                path = rc.model_file(ds, fam, s, variant, eps, t)
                t0 = time.time()
                if os.path.exists(path) and not force:
                    model = rc.load_pickle(path)
                    took = np.nan
                else:
                    model = rc.train_target(ds, fam, variant, split, t, eps)
                    rc.save_pickle(model, path)
                    took = time.time() - t0
                acc = rc.test_accuracy(fam, rc.wrap_target(fam, model, split["n_classes"]), split)
                key = "std" if variant == "standard" else "dp"
                row[f"acc_{key}"] = acc
                row[f"train_seconds_{key}"] = took
                row[f"model_file_{key}"] = os.path.relpath(path, rc.REPO)
            row["ACL"] = 1.0 - row["acc_dp"] / row["acc_std"] if row["acc_std"] else np.nan
            rows.append(row)
            print(f"  [{case}] split={s} seed={t}  acc_std={row['acc_std']:.4f}  "
                  f"acc_dp={row['acc_dp']:.4f}  ACL={row['ACL']:.4f}", flush=True)
    out = os.path.join(rc.RESULTS, f"{ds}_{fam}")
    os.makedirs(out, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "utility.csv"), index=False)
    return df


def check_exports(cases):
    """Compare split-42 retraining with the exported notebook models."""
    rows = []
    for case in cases:
        ds, fam = rc.parse_case(case)
        split = rc.make_split(ds, rc.ORIGINAL_SPLIT_SEED)
        view, _, _ = rc.em.family_dataview(fam, split, *split["bounds"])
        n_classes = split["n_classes"]
        for variant, eps in (("standard", None), ("dp", rc.DEFAULT_EPSILON)):
            if not rc.em.model_exists(rc.REPO, ds, fam, variant, eps):
                rows.append({"case": case, "variant": variant, "note": "no exported model"})
                continue
            seed = rc.exported_standard_seed(ds, fam) if variant == "standard" else 42
            exported = rc.em.load_target(rc.REPO, ds, fam, variant, eps, n_classes)
            retrained = rc.wrap_target(fam, rc.train_target(ds, fam, variant, split, seed, eps), n_classes)
            pe = np.asarray(exported.predict_proba(view["X_test"]))
            pr = np.asarray(retrained.predict_proba(view["X_test"]))
            rows.append({
                "case": case, "variant": variant, "epsilon": eps, "seed": seed,
                "prediction_agreement": float(np.mean(pe.argmax(1) == pr.argmax(1))),
                "max_abs_proba_diff": float(np.max(np.abs(pe - pr))),
                "acc_exported": float(np.mean(pe.argmax(1) == view["y_test"])),
                "acc_retrained": float(np.mean(pr.argmax(1) == view["y_test"])),
            })
            print(f"  [{case}] {variant:8s} seed={seed}: agreement="
                  f"{rows[-1]['prediction_agreement']:.4f} "
                  f"max|dp|={rows[-1]['max_abs_proba_diff']:.2e}", flush=True)
    os.makedirs(rc.RESULTS, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(rc.RESULTS, "export_conformance.csv"), index=False)
    return df


def main():
    ap = argparse.ArgumentParser(description="Train replication targets")
    ap.add_argument("--cases", nargs="+", default=list(rc.CASES))
    ap.add_argument("--split-seeds", nargs="+", type=int, default=list(rc.DEFAULT_SPLIT_SEEDS))
    ap.add_argument("--target-seeds", nargs="+", type=int, default=list(rc.DEFAULT_TARGET_SEEDS))
    ap.add_argument("--epsilon", type=float, default=rc.DEFAULT_EPSILON)
    ap.add_argument("--force", action="store_true", help="retrain even if a model file exists")
    ap.add_argument("--check-exports", action="store_true",
                    help="only compare split-42 retraining with the exported models")
    args = ap.parse_args()

    if args.check_exports:
        check_exports(args.cases)
        return
    for case in args.cases:
        print(f"\n=== {case}: splits {args.split_seeds} x seeds {args.target_seeds}, "
              f"eps={args.epsilon} ===", flush=True)
        t0 = time.time()
        train_case(case, args.split_seeds, args.target_seeds, args.epsilon, args.force)
        print(f"  [{case}] done in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
