"""Checks that help to read the main result of the multi-target audit.

They were chosen after the main result was known, so they explain it and do not
replace the comparison defined in ``summarize_targets.py``.

  chance level    How much of the raw correlation comes from the dataset-specific
                  chance level? ACL against that level alone, and the raw
                  correlation with the level partialled out (ranks).
  exact chance    The main analysis estimates the chance level with 200 label
                  permutations per attack. For scores without ties its exact value
                  is (k + 1) / (n_nonmembers + 1), with k false positives allowed.
  repeatability   Do configurations keep their rank when the splits are divided
                  into two and three? Mean Spearman correlation of the ten divisions.
  one split out   The excess correlation without one of the five splits.
  residual signal Is the mean attack AUC of a private configuration above 0.5?
                  t-test over the five split means, because targets of one split
                  share data and shadow models. Benjamini-Hochberg correction over
                  the 25 configurations without Lung Cancer, whose test records all
                  have a copy in the training data (see ``duplicate_check.py``).

Outputs (multitarget/results/)
  followup_checks.csv   one row per number
  residual_signal.csv   one row per private configuration and attack

Usage:  uv run python multitarget/followup_checks.py
"""

from __future__ import annotations

import mt_common as mt  # noqa: I001

import os
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr, ttest_1samp

from summarize_targets import EXCESS, RAW, correlate

CHANCE = "lira_tpr_at_1pct_null_mean"
AUCS = {"LiRA": "lira_attack_auc", "RMIA": "rmia_attack_auc", "Yeom": "yeom_auc"}
BY = ["dataset", "model"]
NO_LUNG = "without Lung Cancer"


def spearman(a, b):
    return float(spearmanr(a, b)[0])


def exact_chance(n_nonmembers, fpr=0.01):
    """Expected TPR at the largest threshold with FPR <= ``fpr``, without ties."""
    k = np.floor(fpr * np.asarray(n_nonmembers) + 1e-9)
    return (k + 1) / (np.asarray(n_nonmembers) + 1)


def partial_spearman(x, y, z):
    rx, ry, rz = (rankdata(v) for v in (x, y, z))
    a, b = (r - np.polyval(np.polyfit(rz, r, 1), rz) for r in (rx, ry))
    return float(np.corrcoef(a, b)[0, 1])


def benjamini_hochberg(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    q = p[order] * len(p) / np.arange(1, len(p) + 1)
    out = np.empty_like(q)
    out[order] = np.minimum(np.minimum.accumulate(q[::-1])[::-1], 1.0)
    return out


def configuration_means(t, columns):
    # Rounding keeps equal averages tied, as in summarize_targets.py.
    return t.groupby(BY)[columns].mean().round(12).reset_index()


def split_half(t, metric):
    splits = sorted(t.split_seed.unique())
    values = []
    for part in combinations(splits, 2):
        a = configuration_means(t[t.split_seed.isin(part)], [metric])[metric]
        b = configuration_means(t[~t.split_seed.isin(part)], [metric])[metric]
        values.append(spearman(a, b))
    return float(np.mean(values))


def residual_signal(dp):
    rows = []
    for attack, metric in AUCS.items():
        means = dp.groupby([*BY, "split_seed"])[metric].mean().unstack()
        test = ttest_1samp(means.to_numpy(), 0.5, axis=1)
        d = pd.DataFrame({"attack": attack, "mean_auc": means.mean(axis=1).to_numpy(),
                          "min_split": means.min(axis=1).to_numpy(),
                          "max_split": means.max(axis=1).to_numpy(),
                          "t": test.statistic, "p": test.pvalue}, index=means.index).reset_index()
        keep = d.dataset != "LUNG_CANCER"
        d["q_without_lung_cancer"] = np.nan
        d.loc[keep, "q_without_lung_cancer"] = benjamini_hochberg(d.p[keep])
        rows.append(d)
    return pd.concat(rows, ignore_index=True)


def main():
    t = pd.read_csv(os.path.join(mt.RESULTS, "targets.csv"))
    dp = t[(t.variant == "dp") & np.isclose(t.epsilon, 1.0)]
    std = t[t.variant == "standard"]
    sizes = pd.read_csv(os.path.join(mt.RESULTS, "attack_runs.csv"),
                        usecols=["dataset", "n_nonmembers"]).drop_duplicates()
    sizes = sizes.set_index("dataset").n_nonmembers
    c = configuration_means(dp, ["ACL", RAW, EXCESS, CHANCE])
    c["exact_chance"] = exact_chance(c.dataset.map(sizes))
    c["exact_excess"] = (c[RAW] - c.exact_chance).round(12)
    rows = []

    def add(check, quantity, r):
        r = r if isinstance(r, dict) else {"rho": r}
        rows.append({"check": check, "quantity": quantity,
                     **{k: r.get(k, np.nan) for k in ("rho", "p", "ci_low", "ci_high", "n")}})

    add("chance level", "ACL vs chance level", correlate(c, "ACL", CHANCE))
    add("chance level", "raw leakage vs chance level", spearman(c[RAW], c[CHANCE]))
    add("chance level", "ACL vs raw leakage, chance level partialled out",
        partial_spearman(c.ACL, c[RAW], c[CHANCE]))
    add("exact chance", "ACL vs excess, 200 permutations (main analysis)",
        correlate(c, "ACL", EXCESS))
    add("exact chance", "ACL vs excess, exact chance level", correlate(c, "ACL", "exact_excess"))
    for label, d in (("private", dp), ("non-private", std)):
        for metric in (EXCESS, "lira_attack_auc", "rmia_attack_auc"):
            add("repeatability", f"{label} targets, {metric}", split_half(d, metric))
    for s in mt.SPLIT_SEEDS:
        d = configuration_means(dp[dp.split_seed != s], ["ACL", EXCESS])
        add("one split out", f"ACL vs excess without split {s}", spearman(d.ACL, d[EXCESS]))
    signal = residual_signal(dp)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(mt.RESULTS, "followup_checks.csv"), index=False)
    signal.to_csv(os.path.join(mt.RESULTS, "residual_signal.csv"), index=False)
    print(out.round(4).to_string(index=False))
    s = signal[signal.dataset != "LUNG_CANCER"]
    s = s.assign(above=(s.mean_auc > 0.5) & (s.p < 0.05),
                 above_bh=(s.mean_auc > 0.5) & (s.q_without_lung_cancer < 0.05))
    print("\nprivate configurations with AUC above 0.5, " + NO_LUNG + " (of 25)")
    print(s.groupby("attack")[["above", "above_bh"]].sum().to_string())


if __name__ == "__main__":
    main()
