# Implementation and data controls

Four cheap checks. None attacks anything, and none changes an exported model or a
benchmark result file.

```bash
uv run python controls/rf_random_split_control.py   # ~minutes, all six datasets
uv run python controls/svm_noiseless_control.py --workers 8   # ~minutes
uv run python controls/duplicate_audit.py           # seconds
uv run python controls/kidney_stone_rule.py         # seconds, needs the exported models
```

## `rf_random_split_control.py`: forest implementation cost vs noise cost

The private forest differs from the conventional forest in **structure** (random
split features and thresholds, disjoint per-tree subsets) and in **noise**
(PermuteAndFlip leaf labels). The control uses diffprivlib's own tree builder
with the same `random_state`, which gives exactly the same trees and partitions
as the DP forest, and labels the leaves by plain majority vote. A test asserts
the trees are identical.

```
ACL_total     = 1 - acc(DP-RF)   / acc(standard RF)
ACL_structure = 1 - acc(control) / acc(standard RF)   # implementation cost
ACL_noise     = 1 - acc(DP-RF)   / acc(control)       # noise cost
(1 - ACL_total) = (1 - ACL_structure) * (1 - ACL_noise)
```

Outputs: `results/rf_random_split_control.csv` (per dataset × ε; 30-run means
plus run-0 "exported" versions) and `results/rf_random_split_control_runs.csv`.

`--splits` runs the same three forests on the splits and seeds of
[`multitarget/`](../multitarget/README.md) and writes
`results/rf_random_split_control_splits.csv` only.

## `svm_noiseless_control.py`: SVM implementation cost vs mechanism cost

The private SVM differs from the RBF-kernel baseline in **design** (linear
boundary, regularization, Huber loss, no intercept, one-vs-rest for three
classes) and in its **privacy mechanism** (objective perturbation). The control
solves the DP-SVM objective with zero noise. It is not differentially private.

```
ACL_total     = 1 - acc(DP-SVM)  / acc(standard SVM)
ACL_structure = 1 - acc(control) / acc(standard SVM)   # implementation cost
ACL_mechanism = 1 - acc(DP-SVM)  / acc(control)        # noise, plus Delta at small budgets
```

At small ε on small training sets, Algorithm 2 of Chaudhuri et al. adds a
regularization term Δ. It is counted in `ACL_mechanism`; `acc_control_delta` shows
its effect without noise. Δ = 0 on all six datasets at ε = 1.

The two SVMs also use different regularization: the baseline uses C = 1, while
Λ = 0.01 corresponds to C = 100 / n. `svm_design_staircase.csv` changes one design
element at a time. The size of a step can depend on the order of the steps.

Outputs: `results/svm_noiseless_control.csv`, `..._runs.csv`, `..._splits.csv` and
`svm_design_staircase.csv`. `analysis/src/design_cost_correlations.py` repeats the
ACL–leakage correlation with the design cost removed.

## `duplicate_audit.py`: is membership identifiable?

This counts test records whose exact feature vector also occurs in the training
set. For such a record, a "non-member" and a member give the model the same
input, so membership cannot be inferred from the model's behaviour. Output:
`results/duplicate_audit.csv`.

## `kidney_stone_rule.py`: one feature explains repeated accuracies

On Kidney Stone, several private models reach exactly 0.8900. The rule "predict a
stone if hematuria is present" also reaches 0.8900. The script counts how many of
the 800 test predictions of each exported model differ from this rule. Output:
`results/kidney_stone_rule.csv`.
