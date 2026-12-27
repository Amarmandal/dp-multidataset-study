"""Chance-adjusted LiRA comparison at epsilon = 1.

Uses the tie-conditional permutation null that ``Attack/LiRA/run_lira.py``
now stores for every run (``--null-perms``, default 200):

  tpr_at_1pct_null_mean  expected TPR of the "max TPR with empirical FPR <= 1 %"
                         rule when member labels are permuted among the
                         observed scores (ties and class counts preserved);
  tpr_at_1pct_excess     observed TPR minus that chance level.

It re-states the principal comparison -- Spearman between the exported
model's accuracy loss (``ACL_exported``) and residual LiRA TPR@1 % FPR at
epsilon = 1 -- on the raw and the chance-adjusted scale, for the full set and
the pre-declared sensitivity subsets, with the same dataset-cluster inference
used everywhere else (``common.clustered_spearman_with_ci``; exact
observation-level permutation for single-family subsets).

Outputs
  analysis/tables/csv/chance_adjusted_residual_eps1.csv   one row per pair
  analysis/stats/correlation_stats/chance_adjusted_primary.csv

Run after ``correlation_statistics.py`` (it only needs the consolidated
utility CSV and the six per-dataset LiRA result CSVs).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import config as C
import loaders as L
from common import (
    MODEL_MAP,
    clustered_spearman_with_ci,
    exact_spearman_with_ci,
    load_utility,
)

OUT_TABLE = C.TABLES_CSV / "chance_adjusted_residual_eps1.csv"
OUT_STATS = C.CORRELATION_STATS / "chance_adjusted_primary.csv"
EPS = C.EPS_TARGET
NEEDED = ["tpr_at_1pct", "tpr_at_1pct_null_mean", "tpr_at_1pct_excess"]

DOCUMENTED = {"GALLSTONE", "BCP", "DIABETES"}   # clinical / public-health origin


def _lira():
    frames = []
    for ds in L.active_dataset_dirs():
        df = L.load_attack_csv("lira", ds)
        missing = [c for c in NEEDED if c not in df]
        if missing:
            raise SystemExit(
                f"{ds}: LiRA results lack {missing}. Re-run Attack/LiRA/run_lira.py "
                "with the revised defaults (--null-perms > 0) before this step.")
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def pair_table(eps=EPS):
    lira = _lira()
    keep = ["dataset_dir", "model", "variant", "epsilon", "tpr_at_1pct",
            "tpr_at_1pct_null_mean", "tpr_at_1pct_excess", "op_1pct_fp", "op_1pct_fpr",
            "attack_auc", "n_nonmembers", "shadow_design", "n_shadow_trained"]
    lira = lira[[c for c in keep if c in lira]]
    base = lira[lira.variant == "standard"].drop(columns=["variant", "epsilon"])
    res = lira[(lira.variant == "dp") & np.isclose(lira.epsilon.astype(float), eps)]
    res = res.drop(columns=["variant", "epsilon"])

    u = load_utility()
    u = u[(u.variant == "dp") & np.isclose(u.epsilon.astype(float), eps)].copy()
    u["model_key"] = u["model"].map(MODEL_MAP)
    u = u[["dataset", "dataset_dir", "model_key", "ACL_exported"]]

    t = u.merge(base.add_prefix("baseline_").rename(
        columns={"baseline_dataset_dir": "dataset_dir", "baseline_model": "model_key"}),
        on=["dataset_dir", "model_key"], how="left")
    t = t.merge(res.add_prefix("residual_").rename(
        columns={"residual_dataset_dir": "dataset_dir", "residual_model": "model_key"}),
        on=["dataset_dir", "model_key"], how="left")
    t["reduction_tpr_at_1pct"] = t.baseline_tpr_at_1pct - t.residual_tpr_at_1pct
    t["reduction_tpr_at_1pct_excess"] = (
        t.baseline_tpr_at_1pct_excess - t.residual_tpr_at_1pct_excess)
    t = L.filter_datasets(t, "dataset_dir")
    return t.sort_values(["dataset_dir", "model_key"]).reset_index(drop=True)


SUBSETS = {
    "all pairs": lambda t: t,
    "without Gallstone": lambda t: t[t.dataset_dir != "GALLSTONE"],
    "without Lung Cancer (no identifiable non-members)": lambda t: t[t.dataset_dir != "LUNG_CANCER"],
    "classical families only (LR, RF, GNB, SVM)": lambda t: t[t.model_key != "DNN"],
    "DP-DNN only": lambda t: t[t.model_key == "DNN"],
    "documented datasets (Gallstone, Breast Cancer, Diabetes)": lambda t: t[t.dataset_dir.isin(DOCUMENTED)],
}

COMPARISONS = [
    ("ACL_exported", "residual_tpr_at_1pct", "ACL vs residual TPR@1% (raw)"),
    ("ACL_exported", "residual_tpr_at_1pct_excess", "ACL vs residual TPR@1% (excess over chance)"),
    ("baseline_tpr_at_1pct_excess", "residual_tpr_at_1pct_excess",
     "baseline vs residual TPR@1% (both excess) [RQ2, uncoupled]"),
]


def stats_table(t):
    rows = []
    for name, f in SUBSETS.items():
        s = f(t)
        for x, y, label in COMPARISONS:
            single_family = s.model_key.nunique() == 1
            fn = exact_spearman_with_ci if single_family else clustered_spearman_with_ci
            if single_family:
                r = fn(s[x], s[y])
            else:
                r = fn(s[x], s[y], s["dataset_dir"], s["model_key"])
            rows.append({"subset": name, "comparison": label, "x": x, "y": y,
                         "epsilon": EPS, **{k: r.get(k) for k in (
                             "rho", "n", "n_clusters", "p", "ci_low", "ci_high",
                             "p_method", "ci_method", "note")}})
    # Distribution of residual leakage on both scales (RQ2 framing).
    for col in ("residual_tpr_at_1pct", "residual_tpr_at_1pct_excess",
                "reduction_tpr_at_1pct", "reduction_tpr_at_1pct_excess"):
        v = t[col].astype(float)
        rows.append({"subset": "all pairs", "comparison": f"distribution of {col}",
                     "x": col, "epsilon": EPS, "n": int(v.notna().sum()),
                     "rho": float(v.median()), "ci_low": float(v.quantile(0.25)),
                     "ci_high": float(v.quantile(0.75)),
                     "p_method": "median [IQR]; p = share of values below 0",
                     "p": float((v < 0).mean())})
    return pd.DataFrame(rows)


def main():
    t = pair_table()
    C.TABLES_CSV.mkdir(parents=True, exist_ok=True)
    C.CORRELATION_STATS.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT_TABLE, index=False)
    st = stats_table(t)
    st.to_csv(OUT_STATS, index=False)
    pd.set_option("display.width", 220)
    print(st[["subset", "comparison", "rho", "n", "p", "ci_low", "ci_high"]]
          .round(4).to_string(index=False))
    print(f"\nwrote {L.rel(OUT_TABLE)} and {L.rel(OUT_STATS)}")


if __name__ == "__main__":
    main()
