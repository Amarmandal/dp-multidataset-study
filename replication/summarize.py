"""Step R3 -- summarise the replication study.

Reads replication/results/<DS>_<FAM>/{utility.csv, lira_runs.csv} and writes

  replication/results/replication_targets.csv
      one row per (case, split, target seed): paired accuracy loss, baseline
      leakage, residual leakage at epsilon = 1, their difference, the same on the
      chance-adjusted (excess) scale, and a 95 % interval *conditional on that
      target* (t-interval over its LiRA reruns; rates clipped to [0, 1]; use
      >= 3 reruns -- with 2 the t multiplier is 12.7 and the interval is
      uninformative).
  replication/results/replication_summary.csv
      one row per case and metric: mean over targets, total SD, between-split
      SD, within-split SD, min / max, and sign consistency.
  replication/figures/replication_targets.{png,pdf}
      individual target estimates grouped by split, baseline vs residual.

These cases test the *stability* of the benchmark's ordering under
retraining; the six-dataset benchmark itself remains descriptive.

Usage:  uv run python replication/summarize.py
"""

from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd
from scipy import stats

import rep_common as rc

METRICS = {
    "tpr1": "tpr_at_1pct",
    "tpr1_excess": "tpr_at_1pct_excess",
    "tpr1_null": "tpr_at_1pct_null_mean",
    "auc": "attack_auc",
}


def _ci(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return (np.nan, np.nan)
    h = stats.t.ppf(0.975, len(x) - 1) * np.std(x, ddof=1) / np.sqrt(len(x))
    return (float(np.mean(x) - h), float(np.mean(x) + h))


def target_table():
    rows = []
    for d in sorted(glob.glob(os.path.join(rc.RESULTS, "*_*"))):
        util_p = os.path.join(d, "utility.csv")
        runs_p = os.path.join(d, "lira_runs.csv")
        if not (os.path.exists(util_p) and os.path.exists(runs_p)):
            continue
        util = pd.read_csv(util_p)
        runs = pd.read_csv(runs_p)
        for _, u in util.iterrows():
            key = (runs.split_seed == u.split_seed) & (runs.target_seed == u.target_seed)
            row = {
                "case": f"{u.dataset}:{u.model}", "dataset": u.dataset, "model": u.model,
                "split_seed": int(u.split_seed), "target_seed": int(u.target_seed),
                "acc_std": u.acc_std, "acc_dp": u.acc_dp, "ACL": u.ACL,
            }
            for variant, tag in (("standard", "baseline"), ("dp", "residual")):
                r = runs[key & (runs.variant == variant)]
                row[f"n_lira_runs_{tag}"] = len(r)
                for short, col in METRICS.items():
                    if col not in r:
                        continue
                    row[f"{tag}_{short}"] = float(r[col].mean()) if len(r) else np.nan
                    lo, hi = _ci(r[col])
                    if short in ("tpr1", "tpr1_null", "auc"):   # rates live in [0, 1]
                        lo, hi = max(lo, 0.0), min(hi, 1.0)
                    row[f"{tag}_{short}_ci_low"] = lo
                    row[f"{tag}_{short}_ci_high"] = hi
                if "op_1pct_fp" in r:
                    row[f"{tag}_selected_fp_1pct"] = float(r["op_1pct_fp"].mean())
                    row[f"{tag}_achieved_fpr_1pct"] = float(r["op_1pct_fpr"].mean())
            for short in ("tpr1", "tpr1_excess", "auc"):
                b, res = row.get(f"baseline_{short}"), row.get(f"residual_{short}")
                row[f"reduction_{short}"] = (b - res) if b is not None and res is not None else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def case_summary(tt):
    out = []
    cols = ["ACL", "baseline_tpr1", "residual_tpr1", "reduction_tpr1",
            "baseline_tpr1_excess", "residual_tpr1_excess", "reduction_tpr1_excess",
            "baseline_auc", "residual_auc"]
    for case, g in tt.groupby("case"):
        for c in cols:
            if c not in g:
                continue
            x = g[c].astype(float)
            split_means = g.groupby("split_seed")[c].mean()
            within = g.groupby("split_seed")[c].var(ddof=1)
            out.append({
                "case": case, "metric": c, "n_targets": int(x.notna().sum()),
                "n_splits": int(g.split_seed.nunique()),
                "mean": x.mean(), "sd_total": x.std(ddof=1),
                "sd_between_splits": split_means.std(ddof=1),
                "sd_within_split": float(np.sqrt(within.mean())) if within.notna().any() else np.nan,
                "min": x.min(), "max": x.max(),
                "share_positive": float((x > 0).mean()),
            })
        # Within-case ordering: does a larger accuracy loss go with less residual?
        if {"ACL", "residual_tpr1_excess"} <= set(g) and len(g) >= 4:
            rho, p = stats.spearmanr(g["ACL"], g["residual_tpr1_excess"])
            out.append({"case": case, "metric": "spearman_ACL_vs_residual_excess (descriptive)",
                        "n_targets": len(g), "mean": rho, "share_positive": np.nan,
                        "sd_total": np.nan, "min": p, "max": np.nan})
    return pd.DataFrame(out)


def figure(tt):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cases = sorted(tt.case.unique())
    if not cases:
        return
    fig, axes = plt.subplots(1, len(cases), figsize=(3.6 * len(cases), 3.4), squeeze=False)
    for ax, case in zip(axes[0], cases):
        g = tt[tt.case == case].sort_values(["split_seed", "target_seed"])
        splits = sorted(g.split_seed.unique())
        for i, s in enumerate(splits):
            gs = g[g.split_seed == s]
            off = np.linspace(-0.15, 0.15, len(gs))
            for tag, color, dx in (("baseline", "#4C72B0", -0.05), ("residual", "#DD8452", 0.05)):
                y = gs[f"{tag}_tpr1"].to_numpy()
                lo = y - gs[f"{tag}_tpr1_ci_low"].to_numpy()
                hi = gs[f"{tag}_tpr1_ci_high"].to_numpy() - y
                ax.errorbar(i + off + dx, y, yerr=[np.nan_to_num(lo), np.nan_to_num(hi)],
                            fmt="o", ms=4, color=color, capsize=2,
                            label=(f"{'non-private' if tag == 'baseline' else 'DP, ε = 1'}"
                                   if i == 0 else None))
        null = g[["baseline_tpr1_null", "residual_tpr1_null"]].to_numpy().mean()
        ax.axhline(null, ls="--", lw=1, color="grey", label="chance (permutation null)")
        ax.set_xticks(range(len(splits)), [f"split {s}" for s in splits])
        ax.set_title(case.replace(":", " "), fontsize=10)
        ax.set_ylabel("LiRA TPR at ≤1 % FPR")
    axes[0][0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    os.makedirs(rc.FIGURES, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(rc.FIGURES, f"replication_targets.{ext}"), dpi=300)


def main():
    tt = target_table()
    if tt.empty:
        raise SystemExit("no replication results yet: run train_targets.py and attack_targets.py")
    tt.to_csv(os.path.join(rc.RESULTS, "replication_targets.csv"), index=False)
    cs = case_summary(tt)
    cs.to_csv(os.path.join(rc.RESULTS, "replication_summary.csv"), index=False)
    figure(tt)
    pd.set_option("display.width", 200)
    print(cs[cs.metric.isin(["ACL", "baseline_tpr1", "residual_tpr1", "reduction_tpr1",
                             "residual_tpr1_excess"])]
          .round(4).to_string(index=False))


if __name__ == "__main__":
    main()
