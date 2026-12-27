# Replication across splits and target seeds

The benchmark audits one exported target per configuration on one fixed 80/20
split. These scripts test whether the observed ordering survives retraining.
They retrain a few pre-specified cases on several stratified splits × several
target seeds, at ε = 1 and the matched non-private baseline, and audit every
target with the matched-design LiRA.

The six-dataset benchmark stays descriptive. These cases test stability only.

## Cases (pre-specified; `rep_common.CASES`)

| Case | Why | LiRA runs × shadows per target |
|---|---|---|
| `GALLSTONE:RF` | largest reported baseline → residual reduction | 5 × 64 |
| `BCP:SVM` | Breast Cancer family with the highest baseline TPR@1 % FPR | 5 × 64 |
| `DIABETES:SVM` | largest non-member pool, detectable baseline | 3 × 32 (RBF shadows on 56k rows) |
| `GALLSTONE:DNN` | exercises the DP-matched DP-SGD shadows across splits | 5 × 64 |

Defaults: splits `42 43 44` × target seeds `42 52 62` (runs 0–2 under the
notebooks' `seed = 10 * run + 42`), ε = 1, so 9 targets per variant per case.
Split 42 *is* the benchmark split (`processed_data.pkl`, unchanged). Other
splits undo the stored MinMax scaling, re-split every record 80/20 stratified,
and refit `MinMaxScaler(feature_range=(-1, 1))` on the new training part only.

## Run (from the repository root)

```bash
# 0. optional: prove the harness reproduces the notebook exports (split 42)
uv run python -u replication/train_targets.py --check-exports

# 1. train targets (minutes; DIABETES:SVM standard fits take a few minutes each)
uv run python -u replication/train_targets.py

# 2. LiRA on every target (resumable: finished targets are skipped)
uv run python -u replication/attack_targets.py --cases GALLSTONE:RF BCP:SVM GALLSTONE:DNN --workers 3
uv run python -u replication/attack_targets.py --cases DIABETES:SVM --workers 3

# 3. tables + figure
uv run python replication/summarize.py
```

## Outputs

| Path | Contents |
|---|---|
| `results/export_conformance.csv` | split-42 retraining vs exported notebook models |
| `results/<DS>_<FAM>/utility.csv` | paired accuracy, ACL per (split, seed) |
| `results/<DS>_<FAM>/lira_runs.csv` | every LiRA run on every target |
| `results/replication_targets.csv` | per target: ACL, baseline / residual TPR@1 %, reduction, excess over chance, 95 % CI conditional on the target |
| `results/replication_summary.csv` | per case: mean, total SD, between-split SD, within-split SD, range, sign consistency |
| `figures/replication_targets.{png,pdf}` | individual target estimates grouped by split |
| `artifacts/` | trained models and splits (gitignored; regenerate with step 1) |

## Fidelity notes

- `--check-exports` on Gallstone and BCP (December 2026): RF, LR, SVM and DNN,
  standard and DP, gave identical test predictions to the exported notebook
  models. The exported *standard* DNN is the **last** run of the STD_DNN loop
  (seed 332, or 132 for the 10-run datasets), not run 0; `rep_common` accounts
  for this. DP-GNB is the exception: the notebooks construct it without
  `random_state`, so diffprivlib draws its noise from the operating system's
  secure generator and an exported DP-GNB model cannot be regenerated exactly.
  `rep_common` passes the seed, so targets trained here are reproducible. DP-GNB
  is not a replication case.
- The standard SVM is fitted with `probability=False`. The notebooks'
  `probability=True` adds only a Platt head that neither `predict` nor the
  attacks use, so the fitted decision function is the same.
