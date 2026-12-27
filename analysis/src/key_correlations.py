"""Key correlations on the raw and the excess scale, with every sensitivity subset.

One row per correlation. Inference is the one used everywhere else
(``common.clustered_spearman_with_ci``). ``p_min`` is the smallest p-value the
exact test can return (1/720 with six dataset blocks, 1/120 with five, 1/6 with
three), and ``at_p_min`` marks results that sit on it: such a p-value says that no
other assignment of the blocks is as extreme, not how strong the association is.

Three versions of the accuracy loss are used:
  ACL_exported  loss of the exported model that is attacked (main analysis)
  ACL_mean      loss averaged over the training runs
  ACL_balanced  loss in balanced accuracy, averaged over the training runs

Shokri AUC appears twice. ``shokri_auc`` is the benchmark run;
``shokri_auc_unit_ball`` replaces its LR and SVM rows by the run in which every
record passes the unit-L2-ball projection of those two families.

Bootstrap limits depend slightly on the order of the datasets, so they can differ
in the third decimal from tables that list the datasets in another order.

Outputs
  analysis/stats/correlation_stats/key_correlations.csv              epsilon = 1
  analysis/stats/correlation_stats/key_correlations_all_budgets.csv  nine budgets
  analysis/tables/csv/leakage_raw_chance_excess_eps1.csv             30 configurations

Run after ``chance_adjusted_lira.py`` and ``multitarget/summarize_targets.py``.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

import config as C
import loaders as L
from chance_adjusted_lira import DOCUMENTED, EPS, pair_table
from common import (
    EPSILONS,
    clustered_spearman_with_ci,
    exact_spearman_with_ci,
    load_mia,
    load_utility,
)

OUT = C.CORRELATION_STATS / "key_correlations.csv"
OUT_BUDGETS = C.CORRELATION_STATS / "key_correlations_all_budgets.csv"
OUT_TABLE = C.TABLES_CSV / "leakage_raw_chance_excess_eps1.csv"
MULTITARGET = C.REPO / "multitarget" / "results"
UNIT_BALL = "Attack/MIA_Shokri/results_unit_ball/{ds}/{ds}_results.csv"
KEYS = ["dataset_dir", "model_key"]
RAW, EXCESS = "residual_tpr_at_1pct", "residual_tpr_at_1pct_excess"
B_RAW, B_EXCESS = "baseline_tpr_at_1pct", "baseline_tpr_at_1pct_excess"


# --------------------------------------------------------------------------- #
# One row per configuration
# --------------------------------------------------------------------------- #
def utility_columns(eps):
    u = load_utility()
    u["model_key"] = u.model.map(L.DP_TO_SHORT)
    std = u[u.variant == "standard"].set_index(KEYS)
    dp = u[(u.variant == "dp") & np.isclose(u.epsilon.astype(float), eps)].set_index(KEYS)
    out = pd.DataFrame({"ACL_mean": dp.ACL.astype(float), "n_samples": dp.n_samples})
    out["ACL_balanced"] = 1.0 - dp.balanced_accuracy_mean / std.balanced_accuracy_mean
    out["baseline_gap"] = std.train_accuracy_mean - std.accuracy_mean
    return out


def shokri_unit_ball(variant, eps=None):
    """Attack AUC of LR and SVM from the run with projected inputs."""
    r = pd.concat([pd.read_csv(C.REPO / UNIT_BALL.format(ds=d)) for d in L.active_dataset_dirs()])
    r = r[r.variant == variant]
    if eps is not None:
        r = r[np.isclose(r.epsilon.astype(float), eps)]
    return r.set_index(["dataset", "model"]).attack_auc_mean.rename_axis(KEYS)


def configurations(eps=EPS):
    t = pair_table(eps).merge(utility_columns(eps).reset_index(), on=KEYS,
                              validate="one_to_one").set_index(KEYS)
    m = load_mia()
    m["dataset_dir"] = m.dataset.map(L.DISPLAY_TO_DIR)
    m = m.rename(columns={"model": "model_key"})
    dp = m[(m.variant == "dp") & np.isclose(m.epsilon.astype(float), eps)]
    std = m[m.variant == "standard"]
    for prefix, d in (("", dp), ("baseline_", std)):
        for attack, column, name in (("yeom", "advantage_mean", "yeom_advantage"),
                                     ("shokri", "attack_auc_mean", "shokri_auc"),
                                     ("lira", "attack_auc_mean", "lira_auc")):
            t[prefix + name] = d[d.attack == attack].set_index(KEYS)[column]
    for prefix, variant, e in (("", "dp", eps), ("baseline_", "standard", None)):
        new = shokri_unit_ball(variant, e)
        t[prefix + "shokri_auc_unit_ball"] = new.reindex(t.index).fillna(t[prefix + "shokri_auc"])
    return t.reset_index()


# --------------------------------------------------------------------------- #
# Subsets and comparisons
# --------------------------------------------------------------------------- #
ALL, NO_LUNG, DOC = "all configurations", "without Lung Cancer", "documented datasets"


def near_majority():
    """(dataset display name, DP model name) of baselines near majority accuracy."""
    r = pd.read_csv(C.CORRELATION_STATS / "robustness_excluded.csv")
    r = r[r.excluded]
    return set(zip(r.dataset.map(L.DISPLAY_TO_DIR), r.model.map(L.DP_TO_SHORT)))


def subsets(t):
    out = {ALL: t}
    for ds in L.DATASET_DIRS:
        out[f"without {L.DIR_TO_DISPLAY[ds]}"] = t[t.dataset_dir != ds]
    out[DOC] = t[t.dataset_dir.isin(DOCUMENTED)]
    out["classical families (LR, RF, GNB, SVM)"] = t[t.model_key != "DNN"]
    out["DP-DNN only"] = t[t.model_key == "DNN"]
    near = near_majority()
    out["without near-majority baselines"] = t[
        [k not in near for k in zip(t.dataset_dir, t.model_key)]]
    return out


MAIN_SUBSETS = (ALL, NO_LUNG, DOC)

# (research question, x, y, subsets; None = every subset)
COMPARISONS = [
    ("RQ1", "ACL_exported", RAW, None),
    ("RQ1", "ACL_exported", EXCESS, None),
    ("RQ1", "ACL_mean", RAW, MAIN_SUBSETS),
    ("RQ1", "ACL_mean", EXCESS, MAIN_SUBSETS),
    ("RQ1", "ACL_balanced", RAW, MAIN_SUBSETS),
    ("RQ1", "ACL_balanced", EXCESS, MAIN_SUBSETS),
    ("RQ1", "ACL_exported", "lira_auc", MAIN_SUBSETS),
    ("RQ1", "ACL_exported", "yeom_advantage", MAIN_SUBSETS),
    ("RQ1", "ACL_exported", "shokri_auc", MAIN_SUBSETS),
    ("RQ1", "ACL_exported", "shokri_auc_unit_ball", MAIN_SUBSETS),
    ("RQ2", B_RAW, RAW, MAIN_SUBSETS),
    ("RQ2", B_EXCESS, EXCESS, MAIN_SUBSETS),
    ("RQ2", B_RAW, "reduction_tpr_at_1pct", MAIN_SUBSETS),
    ("baseline leakage", "baseline_gap", B_RAW, MAIN_SUBSETS),
    ("baseline leakage", "baseline_gap", B_EXCESS, MAIN_SUBSETS),
    ("baseline leakage", "baseline_gap", "baseline_lira_auc", MAIN_SUBSETS),
    ("baseline leakage", "n_samples", B_RAW, MAIN_SUBSETS),
    ("baseline leakage", "baseline_yeom_advantage", "baseline_lira_auc", MAIN_SUBSETS),
]


def smallest_p(p_method, n_clusters):
    """Smallest p-value of the exact test; undefined for the regression test."""
    if not str(p_method).startswith("exact"):
        return np.nan
    return 1.0 / math.factorial(int(n_clusters))


def correlate(d, x, y):
    if d.model_key.nunique() == 1:
        r = exact_spearman_with_ci(d[x], d[y])
    else:
        r = clustered_spearman_with_ci(d[x], d[y], d.dataset_dir, d.model_key)
    r = {k: r[k] for k in ("rho", "n", "n_clusters", "p", "ci_low", "ci_high",
                           "p_method", "note")}
    return mark(r)


def mark(r):
    r["p_min"] = smallest_p(r["p_method"], r["n_clusters"])
    r["at_p_min"] = bool(np.isfinite(r["p_min"]) and r["p"] <= r["p_min"] + 1e-12)
    return r


# --------------------------------------------------------------------------- #
# Tables
# --------------------------------------------------------------------------- #
def exported_rows(t):
    parts = subsets(t)
    rows = []
    for question, x, y, names in COMPARISONS:
        for name in names or parts:
            rows.append({"question": question, "targets": "exported model", "subset": name,
                         "x": x, "y": y, "epsilon": EPS, **correlate(parts[name], x, y)})
    return rows


def averaged_rows():
    """The same questions with the mean of 25 private targets per configuration."""
    k = pd.read_csv(MULTITARGET / "correlations.csv")
    k = k[np.isclose(k.epsilon, EPS)]
    rows = []
    for r in k.itertuples(index=False):
        question = ("RQ1" if r.x.startswith("ACL") else
                    "RQ2" if r.x.endswith("excess") else "baseline leakage")
        subset = DOC if r.subset.startswith(DOC) else r.subset
        note = "" if pd.isna(r.note) else r.note
        rows.append(mark({"question": question, "targets": "mean over retrained targets",
                          "subset": subset, "x": r.x, "y": r.y, "epsilon": r.epsilon,
                          "rho": r.rho, "n": r.n, "n_clusters": r.n_clusters, "p": r.p,
                          "ci_low": r.ci_low, "ci_high": r.ci_high, "p_method": r.p_method,
                          "note": note}))
    return rows


def budget_rows():
    rows = []
    for eps in EPSILONS:
        parts = subsets(configurations(eps))
        for x in ("ACL_exported", "ACL_mean"):
            for y in (RAW, EXCESS):
                for name in MAIN_SUBSETS:
                    rows.append({"epsilon": eps, "x": x, "y": y, "subset": name,
                                 **correlate(parts[name], x, y)})
    return rows


def leakage_table(t):
    """Raw leakage, chance level and excess of every configuration."""
    out = t[["dataset", *KEYS, "ACL_exported"]].copy()
    for side in ("baseline", "residual"):
        for new, old in (("raw", ""), ("chance", "_null_mean"), ("excess", "_excess")):
            out[f"{side}_{new}"] = t[f"{side}_tpr_at_1pct{old}"]
    m = pd.read_csv(MULTITARGET / "configurations.csv")
    m = m[np.isclose(m.epsilon, EPS)].rename(columns={"dataset": "dataset_dir",
                                                      "model": "model_key"})
    names = {"ACL": "mean_ACL", "n_targets": "mean_n_private_targets",
             "baseline_n_targets": "mean_n_baseline_targets"}
    for side, prefix in (("baseline", "baseline_"), ("residual", "")):
        for new, old in (("raw", ""), ("chance", "_null_mean"), ("excess", "_excess")):
            names[f"{prefix}lira_tpr_at_1pct{old}"] = f"mean_{side}_{new}"
    out = out.merge(m[[*KEYS, *names]].rename(columns=names), on=KEYS, validate="one_to_one")
    rank = {d: i for i, d in enumerate(L.DATASET_DIRS)}
    fam = {f: i for i, f in enumerate(L.FAMILIES)}
    order = sorted(out.index, key=lambda i: (rank[out.dataset_dir[i]], fam[out.model_key[i]]))
    return out.loc[order].reset_index(drop=True)


def main():
    t = configurations()
    key = pd.DataFrame(exported_rows(t) + averaged_rows())
    budgets = pd.DataFrame(budget_rows())
    key.to_csv(OUT, index=False)
    budgets.to_csv(OUT_BUDGETS, index=False)
    leakage_table(t).to_csv(OUT_TABLE, index=False)
    pd.set_option("display.width", 220)
    show = ["targets", "subset", "x", "y", "rho", "p", "at_p_min", "ci_low", "ci_high"]
    print(key[show].round(4).to_string(index=False))
    b = budgets[budgets.subset == ALL].pivot_table(index="epsilon", columns=["x", "y"],
                                                   values="rho")
    print("\nrho by budget, all configurations\n" + b.round(3).to_string())
    print("\nwrote " + ", ".join(L.rel(p) for p in (OUT, OUT_BUDGETS, OUT_TABLE)))


if __name__ == "__main__":
    main()
