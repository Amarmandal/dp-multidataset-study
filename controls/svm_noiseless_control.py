"""Implementation-cost control for the SVM.

The private SVM differs from the conventional RBF-kernel SVM in its *design*
(linear boundary, stronger regularization, Huber loss, no intercept, and
one-vs-rest for three classes) and in its *privacy mechanism* (objective
perturbation). The ACL reported in the paper mixes both. The control is the DP-SVM
objective solved with zero noise. Per seed and epsilon,

  ACL_total     = 1 - acc(DP-SVM)  / acc(standard SVM)
  ACL_structure = 1 - acc(control) / acc(standard SVM)   (implementation cost)
  ACL_mechanism = 1 - acc(DP-SVM)  / acc(control)        (cost of the mechanism)

with (1 - ACL_total) = (1 - ACL_structure) * (1 - ACL_mechanism) exactly.

At small epsilon on small training sets, Algorithm 2 of Chaudhuri et al. also
adds a regularization term Delta. It is a deterministic part of the mechanism, so
it belongs to ACL_mechanism; ``acc_control_delta`` solves the noise-free
objective with that Delta to show how much it contributes. Delta = 0 on all six
datasets at epsilon = 1.

The staircase changes one design element at a time from the standard SVM to the
control. The size of a step can depend on the order of the steps.

Nothing is attacked and no exported model is touched. The control is not private.

Outputs (controls/results/)
  svm_noiseless_control_runs.csv    benchmark split, 9 budgets x 30 seeds
  svm_noiseless_control.csv         summary per dataset x epsilon
  svm_design_staircase.csv          accuracy after each design step, per split
  svm_noiseless_control_splits.csv  splits x target seeds of multitarget/

Usage:  uv run python controls/svm_noiseless_control.py --workers 8
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, ".."))
OUT = os.path.join(HERE, "results")
sys.path.insert(0, os.path.join(REPO, "replication"))

import rep_common as rc  # noqa: E402
from common_svm import DifferentiallyPrivateSVM  # noqa: E402
from sklearn.multiclass import OneVsRestClassifier  # noqa: E402
from sklearn.svm import SVC  # noqa: E402

DATASETS = ["GALLSTONE", "KIDNEY_STONE", "LUNG_CANCER", "BCP", "CANCER_RISK", "DIABETES"]
EPSILONS = [0.1, 0.2, 0.4, 0.8, 1.0, 2.0, 4.0, 8.0, 10.0]
N_RUNS = 30
SPLIT_SEEDS = (42, 43, 44, 45, 46)
TARGET_SEEDS = (42, 52, 62, 72, 82)
SPLIT_EPSILONS = (1.0, 8.0)
LAMBDA, H = 0.01, 0.5


class NoiselessHuberSVM(DifferentiallyPrivateSVM):
    """The DP-SVM objective with b = 0. Not differentially private.

    ``Delta`` is the extra regularization; the infinite budget keeps Algorithm 2
    out of its fallback branch, so only the value given here is used.
    """

    def __init__(self, Delta=0.0, fit_intercept=False):
        super().__init__(epsilon=np.inf, Lambda=LAMBDA + Delta, h=H,
                         fit_intercept=fit_intercept, normalize=True)

    def _draw_noise(self, d, eps_prime, rng):
        return np.zeros(d)


def fit_predict_control(X, y, Xt, Delta=0.0, fit_intercept=False):
    """Binary: one model. Three classes: one-vs-rest, as in DP-SVM."""
    classes = np.unique(y)
    if len(classes) == 2:
        m = NoiselessHuberSVM(Delta, fit_intercept).fit(X, np.where(y == classes[1], 1, -1))
        return classes[(m.decision_function(Xt) >= 0).astype(int)]
    scores = [NoiselessHuberSVM(Delta, fit_intercept).fit(X, np.where(y == c, 1, -1))
              .decision_function(Xt) for c in classes]
    return classes[np.argmax(np.column_stack(scores), axis=1)]


def fallback_delta(n, epsilon, n_classes):
    """Delta of Algorithm 2 for this training size (epsilon / m per class)."""
    eps = epsilon / n_classes if n_classes > 2 else epsilon
    c = 1.0 / (2.0 * H)
    if eps - np.log(1 + 2 * c / (n * LAMBDA) + c**2 / (n * LAMBDA) ** 2) > 0:
        return 0.0
    return max(c / (n * (np.exp(eps / 4.0) - 1.0)) - LAMBDA, 0.0)


def _view(ds, split_seed):
    split = rc.make_split(ds, split_seed)
    view, _, _ = rc.em.family_dataview("SVM", split, *split["bounds"])
    return split, view["X_train"], view["y_train"], view["X_test"], view["y_test"]


STEPS = ["standard", "linear_kernel", "matched_regularization", "one_vs_rest",
         "huber_loss", "no_intercept"]


def staircase_step(ds, split_seed, step):
    """Test accuracy after changing the design up to and including ``step``."""
    warnings.filterwarnings("ignore")
    _, X, y, Xt, yt = _view(ds, split_seed)
    C = 1.0 / (len(y) * LAMBDA)
    multiclass = len(np.unique(y)) > 2
    if step in ("huber_loss", "no_intercept"):
        pred = fit_predict_control(X, y, Xt, fit_intercept=step == "huber_loss")
    else:
        kw = {"standard": {"kernel": "rbf", "C": 1.0, "gamma": "scale"},
              "linear_kernel": {"kernel": "linear", "C": 1.0},
              "matched_regularization": {"kernel": "linear", "C": C},
              "one_vs_rest": {"kernel": "linear", "C": C}}[step]
        model = SVC(cache_size=1000, **kw)
        if step == "one_vs_rest" and multiclass:
            model = OneVsRestClassifier(model)
        pred = model.fit(X, y).predict(Xt)
    return {"dataset": ds, "split_seed": split_seed, "step": step,
            "acc_test": float(np.mean(pred == yt))}


def dp_accuracy(ds, split_seed, epsilon, seeds):
    warnings.filterwarnings("ignore")
    split, X, y, Xt, yt = _view(ds, split_seed)
    k = split["n_classes"]
    delta = fallback_delta(len(y), epsilon, k)
    acc_delta = float(np.mean(fit_predict_control(X, y, Xt, Delta=delta) == yt))
    rows = []
    for seed in seeds:
        m = rc.wrap_target("SVM", rc.train_target(ds, "SVM", "dp", split, seed, epsilon), k)
        rows.append({"dataset": ds, "split_seed": split_seed, "epsilon": epsilon, "seed": seed,
                     "acc_dp": rc.test_accuracy("SVM", m, split),
                     "acc_control_delta": acc_delta, "Delta": delta})
    return rows


def _add_acl(d):
    d["ACL_total"] = 1 - d.acc_dp / d.acc_standard
    d["ACL_structure"] = 1 - d.acc_control / d.acc_standard
    d["ACL_mechanism"] = 1 - d.acc_dp / d.acc_control
    return d


def summarise(runs):
    by = ["dataset", "epsilon"]
    cols = ["acc_standard", "acc_control", "acc_control_delta", "acc_dp", "Delta"]
    s = _add_acl(runs.groupby(by)[cols].mean())
    s["n_runs"] = runs.groupby(by).size()
    r0 = _add_acl(runs[runs.run == 0].set_index(by)[cols].copy())
    for c in ("ACL_total", "ACL_structure", "ACL_mechanism"):
        s[c + "_exported"] = r0[c]
    s["share_of_total_from_structure"] = (s.ACL_structure / s.ACL_total).where(s.ACL_total != 0)
    return s.reset_index()


def main():
    ap = argparse.ArgumentParser(description="Noise-free linear SVM control")
    ap.add_argument("--datasets", nargs="+", default=DATASETS, choices=DATASETS)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out-dir", default=OUT)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    seeds30 = [10 * r + 42 for r in range(N_RUNS)]
    big_first = sorted(args.datasets, key=lambda d: d not in ("DIABETES", "LUNG_CANCER"))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        stairs = [pool.submit(staircase_step, ds, s, step)
                  for ds in big_first for step in STEPS for s in SPLIT_SEEDS]
        bench = [pool.submit(dp_accuracy, ds, 42, e, seeds30)
                 for ds in big_first for e in EPSILONS]
        extra = [pool.submit(dp_accuracy, ds, s, e, TARGET_SEEDS)
                 for ds in big_first for s in SPLIT_SEEDS for e in SPLIT_EPSILONS]
        stairs = pd.DataFrame([f.result() for f in stairs])
        bench = pd.DataFrame([r for f in bench for r in f.result()])
        extra = pd.DataFrame([r for f in extra for r in f.result()])

    wide = stairs.pivot(index=["dataset", "split_seed"], columns="step", values="acc_test")[STEPS]
    ends = wide[["standard", "no_intercept"]].rename(
        columns={"standard": "acc_standard", "no_intercept": "acc_control"}).reset_index()
    bench = bench.merge(ends, on=["dataset", "split_seed"])
    bench["run"] = (bench.seed - 42) // 10
    extra = _add_acl(extra.merge(ends, on=["dataset", "split_seed"])).rename(
        columns={"seed": "target_seed"})
    summ = summarise(bench)
    for name, df in (("svm_design_staircase", wide.reset_index()),
                     ("svm_noiseless_control_runs", bench.drop(columns="split_seed")),
                     ("svm_noiseless_control", summ),
                     ("svm_noiseless_control_splits", extra)):
        df.to_csv(os.path.join(args.out_dir, name + ".csv"), index=False)
    pd.set_option("display.width", 200)
    print(summ[summ.epsilon == 1.0][["dataset", "acc_standard", "acc_control", "acc_dp",
                                     "ACL_total", "ACL_structure", "ACL_mechanism"]]
          .round(4).to_string(index=False))


if __name__ == "__main__":
    main()
