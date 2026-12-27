"""Why do several private models reach the same accuracy on Kidney Stone?

The rule "predict a stone if hematuria is present" uses one binary feature. The
script compares the test predictions of every exported Kidney Stone model with it.
An agreement of 1 means that the model makes the same 800 predictions as the rule.

Read-only. Output: controls/results/kidney_stone_rule.csv

Usage:  uv run python controls/kidney_stone_rule.py
"""

from __future__ import annotations

import os
import sys
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, ".."))
OUT = os.path.join(HERE, "results", "kidney_stone_rule.csv")
sys.path.insert(0, os.path.join(REPO, "replication"))

import rep_common as rc  # noqa: E402

em = rc.em
DATASET, FEATURE = "KIDNEY_STONE", "hematuria"
EPSILONS = [0.1, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 4.0, 6.0, 8.0, 10.0]


def main():
    warnings.filterwarnings("ignore")
    split = rc.make_split(DATASET, rc.ORIGINAL_SPLIT_SEED)
    column = list(rc.load_processed(DATASET)["feature_names"]).index(FEATURE)
    values = split["X_test"][:, column]
    if len(np.unique(values)) != 2:
        raise SystemExit(f"{FEATURE} is not binary")
    rule = (values > values.mean()).astype(int)
    y = split["y_test"]
    rows = [{"model": "rule", "variant": f"{FEATURE} present", "accuracy": np.mean(rule == y),
             "agreement_with_rule": 1.0, "n_different_predictions": 0}]
    for family in em.MODEL_FAMILIES:
        view, _, _ = em.family_dataview(family, split, *split["bounds"])
        for variant, eps in [("standard", None)] + [("dp", e) for e in EPSILONS]:
            if not em.model_exists(REPO, DATASET, family, variant, eps):
                continue
            model = em.load_target(REPO, DATASET, family, variant, eps, split["n_classes"])
            pred = np.asarray(model.predict_proba(view["X_test"])).argmax(1)
            rows.append({"model": family, "variant": variant, "epsilon": eps,
                         "accuracy": np.mean(pred == y),
                         "agreement_with_rule": np.mean(pred == rule),
                         "n_different_predictions": int(np.sum(pred != rule))})
    out = pd.DataFrame(rows)[["model", "variant", "epsilon", "accuracy",
                              "agreement_with_rule", "n_different_predictions"]]
    out.to_csv(OUT, index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
