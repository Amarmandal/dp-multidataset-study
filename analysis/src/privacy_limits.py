"""What the privacy guarantee allows, and how much of the budget becomes noise.

1. Ceiling on the attack. An (epsilon, delta) guarantee limits every test that
   separates two neighbouring training sets to

       TPR <= min( exp(eps) * FPR + delta,  1 - exp(-eps) * (1 - FPR - delta) ).

   The limit holds for the neighbouring relation of the guarantee. LR and SVM use
   replacement of one record, the DP-SGD accountant adding or removing one record.
   A guarantee for adding or removing a record gives (2 eps, (1 + exp(eps)) delta)
   for a replacement, so both readings are listed. The limit is a statement about
   true rates in a neighbouring-world experiment. The attacks of this study compare
   different records of one model and report estimates from finite samples, so an
   observed value above the limit does not contradict the guarantee.

2. Noise budget of objective perturbation (DP-LR, DP-SVM). Both mechanisms first
   subtract a correction from epsilon; the rest, eps', sets the noise scale. If
   nothing is left, eps' = eps / 2 is used, with extra regularization Delta where it
   is needed. eps' therefore falls when epsilon crosses the correction, and the
   accuracy can fall with it. The guarantee is epsilon in every case.

       DP-SVM  correction = 2 ln(1 + c / (n Lambda)),  c = 1, Lambda = 0.01
       DP-LR   correction = 2 ln(1 + 0.25 sqrt(2) C),  C = 1 (diffprivlib 0.6.6;
               the norm bound is sqrt(2) because the intercept adds a column of ones)

   Three classes are trained one-vs-rest with epsilon / 3 for each classifier.

Outputs
  analysis/tables/csv/dp_ceiling.csv     one row per budget
  analysis/tables/csv/noise_budget.csv   DP-LR and DP-SVM, dataset x budget
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import config as C
import loaders as L
from chance_adjusted_lira import pair_table
from common import EPSILONS, load_utility

OUT_CEILING = C.TABLES_CSV / "dp_ceiling.csv"
OUT_NOISE = C.TABLES_CSV / "noise_budget.csv"
FPR = C.RANDOM_FPR
DELTA_DNN = 1e-5

SVM_LAMBDA, SVM_C = 0.01, 1.0
LR_REGULARIZATION = 1.0                       # 1 / C of diffprivlib's LogisticRegression
LR_SENSITIVITY = 0.25 * np.sqrt(2.0)          # loss curvature x norm bound


def tpr_ceiling(eps, delta=0.0, fpr=FPR):
    upper = np.exp(eps) * fpr + delta
    lower = 1.0 - np.exp(-eps) * (1.0 - fpr - delta)
    return float(np.clip(min(upper, lower), 0.0, 1.0))


def ceiling_table():
    rows = []
    for eps in EPSILONS:
        t = pair_table(eps)
        raw, excess = t.residual_tpr_at_1pct, t.residual_tpr_at_1pct_excess
        chance = t.residual_tpr_at_1pct_null_mean
        rows.append({
            "epsilon": eps, "fpr": FPR,
            "ceiling_same_relation_delta_0": tpr_ceiling(eps),
            "ceiling_same_relation_delta_1e-5": tpr_ceiling(eps, DELTA_DNN),
            "ceiling_replacement_from_add_remove_delta_0": tpr_ceiling(2 * eps),
            "ceiling_replacement_from_add_remove_delta_1e-5":
                tpr_ceiling(2 * eps, (1 + np.exp(eps)) * DELTA_DNN),
            "chance_min": chance.min(), "chance_max": chance.max(),
            "raw_min": raw.min(), "raw_median": raw.median(), "raw_max": raw.max(),
            "raw_iqr": raw.quantile(0.75) - raw.quantile(0.25),
            "excess_min": excess.min(), "excess_median": excess.median(),
            "excess_max": excess.max(),
            "excess_iqr": excess.quantile(0.75) - excess.quantile(0.25),
            "n_configurations": len(t),
        })
    return pd.DataFrame(rows)


def objective_perturbation(family, eps, n):
    """(correction, eps', fallback, extra regularization) of one binary fit."""
    if family == "SVM":
        ratio, scale = SVM_C / (n * SVM_LAMBDA), SVM_C / n
        own = SVM_LAMBDA
    else:
        ratio, scale = LR_SENSITIVITY / LR_REGULARIZATION, LR_SENSITIVITY / n
        own = LR_REGULARIZATION / n
    correction = 2.0 * np.log1p(ratio)
    left = eps - correction
    if left > 0:
        return correction, left, False, 0.0
    return correction, eps / 2.0, True, max(scale / np.expm1(eps / 4.0) - own, 0.0)


def noise_table():
    u = load_utility()
    u = u[u.variant == "dp"]
    rows = []
    for family in ("LR", "SVM"):
        for ds in L.active_dataset_dirs():
            info = L.load_split_info(ds)
            n, classes = info["n_train"], info["n_classes"]
            parts = classes if classes > 2 else 1        # one-vs-rest
            d = u[(u.dataset_dir == ds) & (u.model == L.SHORT_TO_DP[family])].sort_values("epsilon")
            before = None
            for r in d.itertuples(index=False):
                eps = float(r.epsilon)
                corr, left, fallback, extra = objective_perturbation(family, eps / parts, n)
                row = {"dataset": r.dataset, "dataset_dir": ds, "model": r.model,
                       "n_train": n, "epsilon": eps, "n_classifiers": parts,
                       "epsilon_per_classifier": eps / parts, "correction": corr,
                       "noise_budget": left, "fallback": fallback,
                       "extra_regularization": extra, "ACL_mean": float(r.ACL)}
                row["noise_budget_falls"] = bool(before and left < before["noise_budget"])
                row["ACL_change"] = row["ACL_mean"] - before["ACL_mean"] if before else np.nan
                rows.append(row)
                before = row
    return pd.DataFrame(rows)


def main():
    ceiling, noise = ceiling_table(), noise_table()
    ceiling.to_csv(OUT_CEILING, index=False)
    noise.to_csv(OUT_NOISE, index=False)
    pd.set_option("display.width", 220)
    print(ceiling.round(4).T.to_string())
    falls = noise[noise.noise_budget_falls]
    print("\nbudgets at which eps' falls\n" + falls[
        ["dataset", "model", "epsilon", "correction", "noise_budget", "ACL_mean",
         "ACL_change"]].round(4).to_string(index=False))
    print("\nwrote " + ", ".join(L.rel(p) for p in (OUT_CEILING, OUT_NOISE)))


if __name__ == "__main__":
    main()
