# LiRA rerun

## Audit design (revised December 2026)

The defaults now implement the matched audit design. See `REPRODUCIBILITY.md`
at the repository root for the recorded settings.

| Setting | Revised default | Original design | Flag |
|---|---|---|---|
| Shadow training-set size | stratified sample the size of the target's training set (80 %) | random half (coin flip, ~50 %) | `--shadow-frac match` / `0.5` |
| Shadows per run | 64 | 32 | `--n-shadow` |
| Shadows for DP-DNN targets | DP-SGD (Opacus) at the target's ε | non-private | `--dnn-shadow dp` / `nonprivate` |
| Chance level at 1 % / 0.1 % / 10 % FPR | tie-conditional label-permutation null, 200 permutations per run | none | `--null-perms` |
| Per-record scores | saved for the first run of every target (`scores/*.npz`) | not saved | `--save-scores first/all/none` |
| RF shadows | `n_jobs=1` (same trees, deterministic, far faster) | `n_jobs=-1` | — |

`--shadow-frac 0.5 --n-shadow 32 --dnn-shadow nonprivate --null-perms 0`
reproduces the original numbers exactly for LR, GNB, SVM and DP-RF. The
standard-RF AUC can differ in the 4th decimal, because with `n_jobs=-1` the
forest's probabilities were summed in thread order, which was never
deterministic.

## Protocol

- LR, RF, GNB and non-Diabetes SVM: 30 runs.
- DNN and Diabetes SVM: 5 runs.
- Each run uses 64 shadows (revised; was 32).
- Diabetes SVM uses 3 workers.

```bash
uv run python -u Attack/LiRA/run_lira.py \
  --datasets GALLSTONE KIDNEY_STONE LUNG_CANCER BCP CANCER_RISK \
  --runs 30 --svm-runs 30 --dnn-runs 5

uv run python -u Attack/LiRA/run_lira.py \
  --datasets DIABETES \
  --runs 30 --svm-runs 5 --dnn-runs 5 --workers 3
```

Always run all five model families together. A `--models` subset replaces that
dataset's CSVs with partial results.

To keep a legacy-design run next to the revised one (for a sensitivity
comparison), write it elsewhere:

```bash
uv run python -u Attack/LiRA/run_lira.py --datasets GALLSTONE \
  --shadow-frac 0.5 --n-shadow 32 --dnn-shadow nonprivate --null-perms 0 \
  --save-scores none --out-dir Attack/LiRA/results_legacy_design
```

## Outputs per dataset

`_lira_results.csv`, `_lira_runs.csv`, `_lira_roc.csv.gz`,
`_lira_runtimes.csv` and `scores/*.npz`. The runtime CSV records wall time for
every model family; use it to update `Attack/SVM_ATTACK_RUNTIMES.md` after a
complete rerun.

New columns in `_lira_results.csv` / `_lira_runs.csv`:

| Column | Meaning |
|---|---|
| `tpr_at_1pct_null_mean` (also `10pct`, `0p1pct`) | chance TPR of the same "max TPR with empirical FPR ≤ target" rule, with member labels permuted among the observed scores (ties and counts preserved) |
| `tpr_at_1pct_excess` | observed TPR minus that chance level |
| `tpr_at_1pct_null_p` | one-sided permutation p-value of the observed TPR |
| `op_1pct_fp`, `op_1pct_fpr` | false positives selected and FPR achieved at the 1 % operating point |
| `shadow_frac`, `shadow_design`, `shadow_train_size_mean`, `target_train_size` | the shadow design actually used |
| `min_out_shadows`, `median_out_shadows` | how many shadows excluded each record (OUT distribution size) |
| `dnn_shadow` | `dp`, `nonprivate` or `not_applicable` |
| `scores_file` (runs CSV) | path of the saved per-record scores, relative to the results root |

Score files are compressed NumPy archives with `record_index`, `member`, `y`,
`phi_target` and `score`. They are gitignored because DIABETES and LUNG_CANCER
reach tens of MB; archive them with the release instead.
