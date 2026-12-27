"""ACL--leakage correlation without the design cost of DP-RF and DP-SVM.

DP-RF and DP-SVM differ from their non-private baselines in design as well as in
the privacy mechanism. The controls in ``controls/`` keep the private design but
remove the mechanism. This script repeats the principal comparison (epsilon = 1,
exported targets, residual LiRA TPR@1 % FPR, raw and in excess of chance) with

  1. ACL as reported;
  2. ACL measured against the control for RF and SVM (cost of the mechanism only)
     and unchanged for LR, GNB and DNN, whose private and standard pipelines
     share one design;
  3. RF and SVM left out (18 configurations).

Output: analysis/stats/correlation_stats/design_cost_correlations.csv

Run after ``controls/rf_random_split_control.py`` and
``controls/svm_noiseless_control.py``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import config as C
import loaders as L
from chance_adjusted_lira import EPS, pair_table
from common import MODEL_MAP, clustered_spearman_with_ci, load_utility

OUT = C.CORRELATION_STATS / "design_cost_correlations.csv"
CONTROLS = C.REPO / "controls" / "results"
FILES = {"RF": "rf_random_split_control_runs.csv", "SVM": "svm_noiseless_control_runs.csv"}
OUTCOMES = {"residual_tpr_at_1pct": "raw", "residual_tpr_at_1pct_excess": "excess over chance"}
TOLERANCE = 1e-6


def with_mechanism_acl(t):
    """Add ``ACL_mechanism`` = 1 - acc(exported DP target) / acc(its control).

    Run 0 of the controls has the seed of the exported DP target, so its DP
    accuracy must equal the measured accuracy of the exported model.
    """
    exported = load_utility()
    exported = exported[(exported.variant == "dp") & np.isclose(exported.epsilon, EPS)]
    exported = exported.assign(model_key=exported.model.map(MODEL_MAP)).set_index(
        ["dataset_dir", "model_key"]).exported_model_accuracy
    t = t.copy()
    t["ACL_mechanism"] = t["ACL_exported"].astype(float)
    for fam, name in FILES.items():
        c = pd.read_csv(CONTROLS / name)
        c = c[np.isclose(c.epsilon, EPS) & (c.run == 0)].set_index("dataset")
        for i in t.index[t.model_key == fam]:
            ds = t.at[i, "dataset_dir"]
            if abs(c.acc_dp[ds] - exported[(ds, fam)]) > TOLERANCE:
                raise SystemExit(f"{ds} {fam}: the control run does not match the exported model")
            t.at[i, "ACL_mechanism"] = 1.0 - c.acc_dp[ds] / c.acc_control[ds]
    return t


def main():
    t = with_mechanism_acl(pair_table())
    same_design = t[~t.model_key.isin(FILES)]
    rows = []
    for label, d, x in (
        ("ACL as reported", t, "ACL_exported"),
        ("ACL of the mechanism only", t, "ACL_mechanism"),
        ("without RF and SVM", same_design, "ACL_exported"),
    ):
        for y, scale in OUTCOMES.items():
            r = clustered_spearman_with_ci(d[x], d[y], d.dataset_dir, d.model_key)
            rows.append({"analysis": label, "leakage": scale, "x": x, "y": y, "epsilon": EPS,
                         **{k: r[k] for k in ("rho", "n", "n_clusters", "p", "ci_low",
                                              "ci_high", "p_method", "ci_method")}})
    out = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    pd.set_option("display.width", 200)
    print(out[["analysis", "leakage", "rho", "n", "p", "ci_low", "ci_high"]]
          .round(4).to_string(index=False))
    print(f"\nwrote {L.rel(OUT)}")


if __name__ == "__main__":
    main()
