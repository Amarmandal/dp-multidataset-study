# Change notes: audit-design update (December 2026)

Merged to `main` from `fix/attack_training` (PR #7). These notes cover what
changed in the code and why. **How to run everything and in what order is in
[RUN_ORDER.md](RUN_ORDER.md).**

All results were regenerated in December 2026 by following RUN_ORDER.md
(steps 0–5); `analysis/src/verify.py` passes (2,462 checks, 0 failures).

---

## 1. Summary

| # | Problem in the old code | What changed |
|---|---|---|
| A | LiRA shadows trained on ~50 % of the data; targets on 80 % | Shadows now train on a stratified sample **the same size as the target's training set** |
| B | DP-DNN targets were calibrated with **non-private** shadows | DP-DNN targets now get **DP-SGD (Opacus) shadows** with the target's ε, δ, clipping norm, epochs and batch rule |
| C | No dataset-specific chance level; per-record LiRA scores were thrown away | Tie-conditional **permutation null** and **excess TPR** for every run; **per-record scores saved** |
| D | Only one fixed split and one target (run 0) audited per configuration | New **replication package**: 3 splits × 3 target seeds × {non-private, ε = 1} for 4 pre-specified cases |
| E | Forest ACL mixes "random-split design" with "noise" | New **random-split RF control**: same trees as DP-RF, noise-free leaves |
| F | Lung Cancer DP-DNN trained for 30 epochs, baseline for 50 | DP_DNN notebook set to **50 epochs**; recipe written to its report |
| G | Lung Cancer duplicates (152 unique rows in 50,000) | New **duplicate audit** for all six datasets |
| H | Shokri shadows trained on 200 synthetic rows regardless of target size | Shokri shadows now train on the **target's training-set size** (capped at 10,000) |
| I | Analysis had no chance-adjusted primary comparison | New `analysis/src/chance_adjusted_lira.py`, a verify check and manifest entries |
| J | RF shadows and loaded RF targets used `n_jobs=-1` (slow, and not exactly reproducible) | `n_jobs=1`: same trees, deterministic, much faster |
| K | Attacks ran one target configuration at a time | `--workers N` runs ε values and standard seeds in parallel processes; results unchanged |

---

## 2. Details

### A. LiRA shadows match the target's training-set size

**Files:** `Attack/LiRA/lira.py`, `Attack/LiRA/run_lira.py`

**Before.** `run_lira()` put each record into a shadow with a coin flip
(`rng.random(n) < 0.5`). Every shadow therefore trained on about half of the
pooled data, while the audited target trained on 80 %.

**Why it matters.** A model trained on more data overfits less. For DP models
the amount of noise also depends on the training-set size: objective
perturbation and Laplace noise scale with 1/n, and DP-SGD's noise is set from
the sampling rate, which depends on n. So the shadows' IN/OUT confidence
distributions described a different model from the target, a mismatch
between the audit design and the audited models.

**Now.**
- `shadow_frac="match"` (default) draws, for every shadow, a **stratified
  sample of exactly n_train records**. It mirrors `train_test_split(...,
  stratify=y)`, so class proportions are also identical.
- With 80 % inclusion a record is left out of only ~20 % of shadows, so the
  default number of shadows rises from **32 to 64**. That keeps ~13 OUT models
  per record. The run CSV records `min_out_shadows` / `median_out_shadows`.
- `--shadow-frac 0.5` keeps the original code path untouched. This was
  checked: it reproduces the published Gallstone LR, GNB, SVM and DP-RF LiRA
  runs bit-for-bit.
- Each run now records `shadow_frac`, `shadow_design`,
  `shadow_train_size_mean` and `target_train_size`, so the design is visible in
  every results file.

### B. DP-SGD shadows for DP-DNN targets

**Files:** `Attack/MIA_Shokri/exported_models.py` (used by LiRA and Shokri)

**Before.** `_TorchShadowDNN` was always non-private, even against DP-DNN
targets. The paper had to state this as a limitation and report the DNN
separately (n = 6).

**Now.**
- New `_TorchShadowDPDNN` repeats the DP_DNN notebook recipe exactly:
  `ModuleValidator.fix`, Adam (lr 1e-3), `PrivacyEngine().make_private_with_epsilon`
  with the target's ε, δ = 1e-5, `max_grad_norm = 1.0` and the epoch count,
  Poisson sampling, and the batch rule `min(256, max(16, n // 8))`.
- Because of change A the shadow's n equals the target's n. The sampling rate,
  and so the calibrated **noise multiplier, is identical to the target's**. A
  test checks this against Opacus' own calculation.
- Epochs, δ and clipping norm are read from `<DS>/DNN/output/dp_dnn_report.json`
  when present, so the Lung Cancer 30 → 50 change (F) is picked up
  automatically.
- On by default for both LiRA and Shokri. `--dnn-shadow nonprivate` restores
  the old behaviour.
- A new module-level `ShadowMLP` replaces the function-local class for
  shadows. Opacus must deep-copy the module, and a class defined inside a
  function cannot be copied that way. The architecture is the same.

### C. Dataset-specific chance level, and saved per-record scores

**Files:** `Attack/LiRA/lira.py`, `Attack/LiRA/run_lira.py`

**Before.** TPR at ≤ 1 % FPR was compared against an implicit "chance = 1 %".
With 64 non-members (Gallstone) the rule allows **zero** false positives, so
chance is about 1/65 ≈ 1.5 %, not 1 %. Ties make the attainable operating
points coarser still. The tracker deferred the tie-conditional null because the
per-record scores had not been saved.

**Now.**
- `permutation_null()` keeps the observed scores fixed (so every tie is
  preserved), permutes the member labels (keeping the member and non-member
  counts), and re-applies the same "max TPR with empirical FPR ≤ target" rule.
  The mean is the dataset-specific chance level.
- Every run reports `tpr_at_{10pct,1pct,0p1pct}_null_mean`, `..._excess`
  (observed minus chance) and `tpr_at_1pct_null_p`, from 200 permutations by
  default (`--null-perms`). The selected false positives and achieved FPR
  (`op_1pct_fp`, `op_1pct_fpr`) are now also aggregated into the summary CSV.
- **Per-record scores are saved** (`results/<DS>/scores/*.npz`: record index,
  member flag, label, target confidence, LiRA score) for the first run of every
  target (`--save-scores first`; `all` saves every run). The null can then be
  recomputed later without rerunning LiRA.
- Checks: with 64 non-members and continuous scores the null matches the
  theoretical 1/65 (unit test). On the real Gallstone LR target it gives 1.6 %,
  close to the theoretical 1/65 ≈ 1.54 %.

### D. Replication across splits and target seeds

**Files (new):** `replication/rep_common.py`, `train_targets.py`,
`attack_targets.py`, `summarize.py`, `README.md`

With one split and one exported target per configuration, the benchmark cannot
show whether the observed ordering survives retraining. This package tests that.

- **Cases**, chosen in advance from the *baseline* results only: Gallstone RF (largest reduction), BCP SVM (highest
  Breast Cancer baseline TPR@1 %), Diabetes SVM (large non-member pool), and
  Gallstone DNN (tests the new DP shadows across splits).
- **Design:** splits 42/43/44 × target seeds 42/52/62 × {non-private, ε = 1} =
  18 targets per case. Split 42 *is* the benchmark split. New splits undo the
  stored MinMax scaling, re-split 80/20 stratified, and refit the scaler on the
  new training rows only, so the preprocessing order is unchanged.
- **Training mirrors the notebooks.** `train_targets.py --check-exports`
  retrains split 42 and compares with the exported notebook models. For
  Gallstone and BCP, RF, LR, SVM and DNN (standard and DP) gave **identical
  predictions**.
- **Audit:** every target is attacked with the revised LiRA (A + B + C), with
  several LiRA reruns per target. That gives a 95 % interval *conditional on
  each target*.
- **Summary:** per target, the paired ACL, baseline leakage, residual leakage
  and their difference (raw and excess); per case, the mean and the SD across
  all targets, between splits and within splits, plus sign consistency and a
  figure of the individual targets.

### E. Random-split forest control

**File (new):** `controls/rf_random_split_control.py`

The control keeps the private forest's tree structure and partitioning but
labels the leaves normally, so the two sources of accuracy loss can be
reported separately.

- diffprivlib builds every tree (random features and thresholds) **before** it
  labels the leaves. Patching only the leaf-labelling step gives a forest with
  **exactly the same trees** as DP-RF for the same seed, but with majority-vote
  leaves. A test confirms the trees are identical and that DP fits are
  unaffected.
- Reported: `ACL_total = ACL(structure) ⊕ ACL(noise)`, where
  `(1 − total) = (1 − structure)(1 − noise)`.
- **Result** (regenerated December 2026, `controls/results/rf_random_split_control.csv`;
  30 runs, ε = 1). Almost all of DP-RF's accuracy loss is the cost of the
  random-split design, not the noise:

  | Dataset | ACL total | due to structure | due to noise |
  |---|---|---|---|
  | Gallstone | 0.296 | 0.272 | 0.033 |
  | Breast Cancer | 0.253 | 0.249 | 0.005 |
  | Cancer Risk | 0.192 | 0.186 | 0.008 |
  | Lung Cancer | 0.113 | 0.113 | 0.000 |
  | Diabetes | 0.051 | 0.051 | 0.001 |
  | Kidney Stone | 0.029 | 0.027 | 0.002 |

  At ε = 0.1 the noise share grows, but structure still dominates on every
  dataset except Kidney Stone (structure share 0.46; 0.83–0.96 elsewhere).
  These are 30-run means. The single exported forest is noisier (for
  Gallstone its structure-only ACL exceeds its total ACL), so quote the means.

### F. Lung Cancer DP-DNN: 50 epochs

**File:** `LUNG_CANCER/DNN/DP_DNN.ipynb` (two cells changed; outputs untouched)

- `num_epochs = 30` → `50`, matching STD_DNN.
- The report JSON now gets a `parameters` block (epochs, δ, clipping norm,
  batch size and so on), like the other five DP_DNN reports. The attack shadows
  read the epoch count from it, and the provenance table gains the Lung DP-DNN
  hyperparameters that were previously missing.
- `analysis/src/verify.py` no longer hard-codes "378 DP rows with n_runs = 30".
  Once Lung's DP-DNN report is rewritten that count changes. The real
  invariant, "every DP row is 30 or blank", is what it checks now.

### G. Duplicate audit

**File (new):** `controls/duplicate_audit.py`

Result on the benchmark split:

| Dataset | Test rows with an exact copy in training | Identifiable non-members |
|---|---|---|
| Lung Cancer | **10,000 of 10,000 (100 %)** | **0** |
| Diabetes | 564 of 14,139 (4.0 %) | 13,575 |
| all others | 0 | all |

In Lung Cancer every "non-member" has an identical twin among the members, so
membership is **not identifiable** there, by any attack. This is stronger than
the current wording ("152 unique vectors, split without deduplication"). It
justifies reporting the primary result without Lung Cancer as a declared
sensitivity check (now built into change I). Diabetes has 408 feature vectors
that occur with both labels; that is worth one sentence.

### H. Shokri shadow size

**Files:** `Attack/MIA_Shokri/run_mia.py`, `shokri_mia.py`

- Before: a 200-records-per-class synthetic pool, with 200 records per shadow
  for every dataset (target n_train from 255 to 56,553).
- Now (`--shadow-size match`, the default): shadow training size = target
  n_train, capped at 10,000 (only Diabetes and Lung Cancer hit the cap). The
  synthetic pool is 2× that size, and the number of synthesis chains scales
  with the pool.
- The CSV records `shadow_size_mode`, `target_train_size`,
  `shadow_train_size` and `synth_pool_size`. `--shadow-size legacy` restores
  the old run.
- DP-DNN Shokri shadows are DP-SGD too (change B).

### I. Analysis integration

- **New:** `analysis/src/chance_adjusted_lira.py` re-states the principal
  comparison (ACL_exported vs residual LiRA TPR@1 %, ε = 1) on the **raw** and
  **excess-over-chance** scales, plus baseline vs residual on the excess scale
  (the uncoupled RQ2 statistic). It covers all pairs and six pre-declared
  subsets: without Gallstone, without Lung Cancer, classical only, DP-DNN only,
  and the three documented datasets. It uses the same dataset-cluster inference
  as the rest of the paper. On the old results it reproduces Table 7's raw
  value exactly (ρ = 0.3108, p = 0.2569).
  - Writes `tables/csv/chance_adjusted_residual_eps1.csv` and
    `stats/correlation_stats/chance_adjusted_primary.csv`.
- **`verify.py`:** a new check re-derives all 180 raw / chance / excess cells of
  that table from the per-dataset LiRA CSVs (skipped, with a note, until the
  table exists). The n_runs check is relaxed as described in F.
- **`make_manifest.py`:** lists the new outputs and script.
- **`Results/attack_results/prepare_mia_data.py`:** carries the new LiRA
  columns (chance level, excess, operating point, shadow design) and the new
  Shokri size columns into `consolidated_mia_data.csv`, including the shadow
  type used against DNN targets (`dnn_shadow`), LiRA's `shadow_design` and
  Shokri's `shadow_size_mode` (900 rows, 84 columns). Previously, unknown
  columns were silently dropped; the script now lists any it drops.

### J. RF shadows: `n_jobs=1`

Tree seeds are drawn before the parallel loop, so the forest is the same for
any `n_jobs`. A thread pool per 20-tree shadow was why RF was the slowest
LiRA family (~25 min per dataset, even for Gallstone). With `n_jobs=-1`,
sklearn adds the per-tree probabilities in thread-completion order, which
changes scores in the last floating-point digit from run to run. Rerunning the
old Gallstone standard-RF LiRA with `n_jobs=1` gave identical TPR@1 % and an
AUC that differed only in the 4th decimal. DP-RF was unaffected and is
bit-identical.

**Targets too** (`exported_models.load_target`, used by LiRA, Shokri and Yeom).
The exported RF targets carry `n_jobs=-1`, so the same nondeterminism reached
the target's posteriors. Repeated Shokri attacks on the same Gallstone
standard RF gave advantages of 0.090, 0.104 and 0.050. `load_target` now sets
`n_jobs=1` (the trees are unchanged), and repeated attacks are bit-identical.
Effects on the regenerated results: Shokri Gallstone standard-RF advantage
0.116 → 0.082; Yeom BCP standard-RF AUC 0.538 → 0.562 (ties now preserved);
other datasets changed in the 3rd decimal or less. DP-RF rows are unchanged.

### K. Parallel attack runners

**Files:** `Attack/LiRA/run_lira.py`, `Attack/MIA_Shokri/run_mia.py`,
`Attack/MIA_Shokri/exported_models.py`

- `--workers N` (default 1) runs a dataset's target configurations (each ε and
  each standard seed) in parallel processes. LiRA previously allowed this only
  for Diabetes SVM; it now applies to every dataset and family. Shokri gains
  the same option.
- Every target is seeded independently, so only the scheduling changes.
  Conformance on Gallstone, all five families: sequential and 3-worker runs
  gave identical summary rows and byte-identical per-record score files.
- Two fixes found by that test: spawned workers re-register the notebook DNN
  classes before unpickling a DNN target, and a parallel standard-seed job saves
  scores only for the first seed (as the sequential run does).

---

## 3. Facts found along the way (no code change, but worth stating correctly)

1. **The exported standard DNN is the *last* training run, not run 0.** Every
   STD_DNN notebook calls `export_model` after the run loop, so the exported
   model is seed 332 (Gallstone, BCP, Cancer Risk; 30 runs) or seed 132
   (Diabetes, Kidney Stone, Lung Cancer; 10 runs). The BCP standard SVM is also
   the last of 30 runs, but SVC's seed only affects the unused Platt head, so
   the model is the same. `ACL_exported` is still artifact-matched, because it
   is measured on the exported file. Only the README/manuscript sentence
   "the export is always the run-0, seed-42 draw" needs correcting for the
   standard DNN.
2. **Gallstone DP-GNB** notebooks seed NumPy's global RNG rather than passing
   `random_state`. Retraining with the same seed reproduced 95 % of its
   predictions, not 100 %. This doesn't affect any result, but the exported
   DP-GNB targets are not exactly regenerable.

---

## 4. Tests

New `tests/test_audit_design.py` (13 tests): matched-size stratified sampling;
legacy coin-flip preserved; scores returned; null equals 1/65 for 64
non-members; null respects ties (all tied → 0); excess = observed − null; RF
shadows single-threaded; DP-DNN targets get DP shadows; DP shadow noise
multiplier equals Opacus' value for the target's recipe; Shokri shadow plan;
RF control shares the DP trees and leaves DP fits unchanged.

The whole suite, including the BCP sequential-vs-parallel LiRA conformance
test on the real exported models, passed in a clean Linux environment with the
project's pinned versions (`36 passed`). Run it once on your Mac as well
(RUN_ORDER.md, step 0).

---

## 5. What remains a limitation after these changes

- The full six-dataset benchmark still audits one target per configuration.
  The replication covers the four pre-specified cases only.
- The scaler's min/max values still come from the training data without DP,
  so ε covers model training only (already stated in the abstract).
- The Shokri shadow size is capped at 10,000 for Diabetes and Lung Cancer.
- Lung Cancer membership is not identifiable (G). Report Lung Cancer results as
  descriptive and use the "without Lung Cancer" subset as a sensitivity check.

---

## 6. Files

**Changed:** `Attack/SVM_ATTACK_RUNTIMES.md`, `Attack/LiRA/lira.py`, `Attack/LiRA/run_lira.py`,
`Attack/LiRA/README.md`, `Attack/MIA_Shokri/exported_models.py`,
`Attack/MIA_Shokri/run_mia.py`, `Attack/MIA_Shokri/shokri_mia.py`,
`Attack/MIA_Shokri/README.md`, `LUNG_CANCER/DNN/DP_DNN.ipynb`,
`Results/attack_results/prepare_mia_data.py`, `analysis/src/verify.py`,
`analysis/src/make_manifest.py`, `analysis/README.md`, `README.md`,
`REPRODUCIBILITY.md`, `.gitignore`.

**New:** `CHANGES.md`, `RUN_ORDER.md`,
`analysis/src/chance_adjusted_lira.py`, `replication/` (4 scripts + README),
`controls/` (2 scripts + README), `tests/test_audit_design.py`.
