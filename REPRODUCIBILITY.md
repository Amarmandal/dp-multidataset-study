# Reproducibility Record

This file preserves implementation and environment details moved out of the
main manuscript for readability. It does not change the experimental protocol
or reported results.

## Data splits and seeds

- Each dataset uses one stratified 80/20 train--test split with
  `random_state = 42`.
- The split is fixed across models, privacy budgets, and attacks.
- Training is repeated 30 times with model seed `10 * run + 42`, except the
  non-private DNN baseline on Diabetes, Kidney Stone and Lung Cancer, which
  uses 10 runs. DP-GNB is the exception: its notebooks do not pass the seed to
  diffprivlib, which then uses the operating system's secure generator. Its 30
  runs are independent draws, but they cannot be regenerated exactly. The
  exported DP-GNB models are fixed files, so attacks on them are reproducible.
- DP notebooks export run 0 (seed 42). The standard DNN notebooks export the
  last run (seed 332 for 30-run datasets, 132 for 10-run datasets).
- Features are transformed with a training-fitted `MinMaxScaler` to `[-1, 1]`.
- LR, SVM, and their non-private baselines additionally use the row-wise
  unit-L2-ball projection described in the manuscript.

## Repetitions and privacy-budget grids

- Classical DP configurations use 30 training runs.
- Yeom is deterministic given the target and is run once.
- Shokri and LiRA use 30 attack repetitions for classical targets and 5 for
  DNN targets; Diabetes SVM LiRA also uses 5.
- The RQ analyses use the shared nine-point epsilon grid
  `{0.1, 0.2, 0.4, 0.8, 1.0, 2.0, 4.0, 8.0, 10.0}`.
- The standalone classical-model utility landscape additionally includes
  `{0.6, 1.2, 1.4, 1.6, 1.8, 6.0}`.

## Membership-inference audit design (updated December 2026)

- LiRA: 64 shadows per run (previously 32); each shadow is trained on a
  stratified sample of the same size as the target's training set (80 % of the
  pooled records; previously a random half).
- LiRA and Shokri: DP-DNN targets are calibrated with DP-SGD (Opacus) shadows
  at the target's ε, δ = 1e-5, clipping norm 1.0, epoch count and batch rule
  (previously non-private shadows).
- Shokri: each shadow is trained on as many synthetic records as the target's
  training set, capped at 10,000 (previously 200 records for binary tasks).
- LiRA reports a tie-conditional label-permutation chance level (200
  permutations per run) and the excess TPR over it, and stores per-record
  scores for the first run of each target.
- Lung Cancer DP-DNN is trained for 50 epochs (previously 30), matching its
  non-private baseline.
- Replication: four pre-specified cases × 3 stratified splits × 3 target seeds
  at ε = 1 and the matched baseline (`replication/`).
- Shokri: 5 shadow models per run.
- Shokri on LR and SVM: every record, synthetic or real, passes through the
  unit-L2 projection of the target's training pipeline before it reaches a target
  or a shadow. Version 1.1.0 left synthetic records unprojected
  (`--input-projection none`).
- Every diffprivlib model gets its own budget accountant. The shared default
  accountant grows with every fit and slowed long DP-RF runs; fitted models are
  identical either way.
- Multi-target audit: all 30 configurations × 5 splits × 5 target seeds at ε = 1
  and the matched baseline, with LiRA, RMIA and a shadow-calibrated Yeom
  threshold (`multitarget/`).
- Design-cost controls: random-split forest and noise-free linear SVM
  (`controls/`).
- Random-forest targets are queried single-threaded (`n_jobs = 1`, set when the
  exported model is loaded; the trees are unchanged). scikit-learn's threaded
  `predict_proba` sums per-tree probabilities in thread-completion order, so
  repeated attacks on the same standard RF target could differ; with one thread
  they are bit-reproducible. RF shadows are also trained with `n_jobs = 1`.
- The LiRA and Shokri runners accept `--workers N`, which runs target
  configurations (each ε and each standard seed) in parallel processes. Every
  target is seeded independently, so results do not depend on N: sequential
  and 3-worker runs on Gallstone gave identical summaries and per-record score
  files.
- Replication LiRA: 5 runs × 64 shadows per target for Gallstone RF, BCP SVM
  and Gallstone DNN, and 3 × 32 for Diabetes SVM. The Gallstone DNN case was
  rerun with 5 runs on 13 December 2026 (previously 3 × 64).

## Lung Cancer negative control

The Lung Cancer file (`lung_cancer_clean_50k.csv`, Kaggle
`himabindumarpini/lung-cancer-datasets`, MIT license) contains 50,000 rows
but only 1,000 distinct patients and 152 unique feature vectors. All 10,000
test rows have an exact twin in the training split, so no non-member is
identifiable and membership attacks should sit at chance by construction.
The dataset is kept in the benchmark as a disclosed negative control, and key
analyses are also reported without it (n = 25). The listing's second file,
`lung_cancer_test_50k.csv`, is included for provenance only and is not used by
any code. Details: [LUNG_CANCER/DATA_PROVENANCE.md](LUNG_CANCER/DATA_PROVENANCE.md);
third-party licenses: [DATA_LICENSES.md](DATA_LICENSES.md).

## Software environment

- Python 3.13
- diffprivlib 0.6.6
- Opacus 1.6.0
- PyTorch 2.11.0
- scikit-learn 1.6.1
- NumPy 2.4.6
- SciPy 1.17.1
- pandas 3.0.3

The original environment used exact package pins in the committed `uv.lock`
file and was restored with `uv sync`.

## DP-SVM conformance checks

The focused Algorithm 2 test suite checks the Huber loss and analytic gradient,
`c = 1/(2h)`, both epsilon-prime branches and the Delta fallback, the
noise-radius distribution, row-wise unit-ball enforcement, independence from
other training records, consistent inference projection, and the no-intercept
configuration. All 13 focused tests passed. The six executed DP-SVM notebooks
exported 90 private models with `fit_intercept=False`, and their executed
outputs contained no errors.

## Hardware and runtime record

Experiments ran on one Apple M5 system with 24 GB unified memory under macOS
Tahoe 26.5.2. Mean per-fit training time for classical DP models remained below
0.11 s on every dataset. DP-DNN ranged from 0.30 s for Gallstone to 22.94 s for
Diabetes per fit. The largest non-private fit was the Diabetes SVM baseline at
140.3 s. Per-configuration means are recorded in all 444 aggregated
dataset--model--variant--budget rows of the consolidated utility table.
The December 2026 regeneration (Lung Cancer DP-DNN retraining, all attacks
and the replication package) ran on the same system under macOS 27.2.1
(26B131); attack runtimes are in `Attack/SVM_ATTACK_RUNTIMES.md` and the
per-family `Attack/LiRA/results/<DATASET>/<DATASET>_lira_runtimes.csv`.

## Attack-time settings and code

DP-DNN was placed in evaluation mode with gradient tracking disabled during
posterior queries. The attack implementations (`mia.py`, `shokri_mia.py`, and
`lira.py`) are documented in the
[project repository](https://github.com/Amarmandal/dp-multidataset-study).
