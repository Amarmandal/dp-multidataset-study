# Implementation and data controls

Two cheap, read-only checks. Neither attacks anything, and neither touches an
exported model or a benchmark result file.

```bash
uv run python controls/rf_random_split_control.py   # ~minutes, all six datasets
uv run python controls/duplicate_audit.py           # seconds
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

## `duplicate_audit.py`: is membership identifiable?

This counts test records whose exact feature vector also occurs in the training
set. For such a record, a "non-member" and a member give the model the same
input, so membership cannot be inferred from the model's behaviour. Output:
`results/duplicate_audit.csv`.
