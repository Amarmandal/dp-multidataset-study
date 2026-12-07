# Run order: regenerating every result after the December 2026 update

Follow the steps in this order. Each step lists **what it regenerates**, the
**command**, a **rough time** on the M5 (extrapolated from your previous runtime
logs; every run prints and saves its real wall time), and the **cautions** that
apply. What changed and why is in [CHANGES.md](CHANGES.md).

All commands run from the **repository root** unless a step says `cd`.

---

## At a glance

| Step | What | Rough time | Can run in parallel with |
|---|---|---|---|
| 0 | Setup, tests, optional snapshot of old results | 15 min | — |
| 1 | Quick controls (duplicate audit, RF control, export check) | 10–20 min | anything |
| 2 | Retrain Lung Cancer DP-DNN (50 epochs) + exported accuracy | 1–3 h | 3b (Diabetes LiRA) |
| 3a | Yeom, Lung Cancer only | 1 min | — |
| 3b | LiRA, all datasets (Diabetes separately, 3 workers) | ~1–1.5 days total | step 2 |
| 3c | Shokri, all datasets | hours (Diabetes/Lung dominate) | — |
| 4 | Replication (train → attack → summarise) | ~0.5 day (Diabetes SVM dominates) | — |
| 5 | Consolidate + analysis tables / figures + verify | 15 min | — |
| 6 | Bookkeeping (runtime log, commit, archive scores) | 15 min | — |

**Dependencies that matter:**
- Step 2 must finish **before** any Lung Cancer attack (3a, the LUNG_CANCER
  part of 3b, 3c), because it replaces the Lung DP-DNN targets.
- Steps 3a–3c must **all** finish before step 5. The analysis checks the shape
  of its inputs, not whether they are current.
- Step 4 is independent of steps 2–3 (it trains its own targets) but feeds
  nothing in step 5, so it can run whenever the machine is free.

**Long jobs on macOS:** wrap them in `caffeinate -i` so the Mac doesn't sleep,
and log to a file (logs are gitignored):

```bash
caffeinate -i uv run python -u <script> <args> 2>&1 | tee logs/<name>.log
```

---

## Step 0. Setup and safety (15 min)

```bash
git status                                   # branch fix/attack_training
uv sync                                      # same pinned environment as before
mkdir -p logs

# All unit tests, including the BCP parallel-conformance test that needs the
# exported BCP SVM models (a few minutes):
MPLCONFIGDIR=/tmp/lira-test uv run pytest -q tests/
```

Expected: all tests pass (`test_audit_design.py` adds 13).

**Recommended:** commit the code changes before generating results, so the
result diffs stay separate from the code diffs:

```bash
git add -A && git commit -m "Matched-design MIA audit, replication, controls"
```

**Optional:** keep the current, legacy-design LiRA results for a side-by-side
sensitivity table (no recomputation; git history also keeps them):

```bash
cp -R Attack/LiRA/results Attack/LiRA/results_legacy_design
```

---

## Step 1. Quick, independent checks (10–20 min)

```bash
uv run python controls/duplicate_audit.py                 # seconds
uv run python controls/rf_random_split_control.py         # ~5–15 min
uv run python -u replication/train_targets.py --check-exports
```

| Regenerates | Used for |
|---|---|
| `controls/results/duplicate_audit.csv` | Lung Cancer statement (100 % of test rows have a training twin) |
| `controls/results/rf_random_split_control*.csv` | Forest ACL split into structure vs noise |
| `replication/results/export_conformance.csv` | Shows the replication harness reproduces the notebooks |

Caution: in `export_conformance.csv`, expect agreement = 1.0 for RF / LR / SVM
/ DNN. DP-GNB can be < 1 (global-RNG seeding in its notebook); that is known
and harmless.

---

## Step 2. Retrain Lung Cancer DP-DNN at 50 epochs (1–3 h)

Only the **DP** notebook changes. Do **not** rerun STD_DNN: the baseline is
unchanged, and the DP notebook reads it to compute ACL.

```bash
caffeinate -i uv run jupyter nbconvert --to notebook --execute --inplace \
    LUNG_CANCER/DNN/DP_DNN.ipynb

# exported-model accuracy (self-validates against the recorded run-0 values;
# exits non-zero rather than writing a wrong CSV)
uv run python Results/dataset_results/measure_exported_accuracy.py

# utility consolidation
cd Results/dataset_results && uv run python prepare_data.py && cd ../..
```

Regenerates: `LUNG_CANCER/DNN/output/{dp_dnn_results.csv, dp_dnn_report.json}`,
the nine `dp_dnn_model_eps_*.pt` exports,
`Results/dataset_results/exported_model_accuracy_measured.csv` and
`consolidated_data.csv`.

Cautions:
- Check that `dp_dnn_report.json` now contains a `"parameters"` block with
  `"epochs": 50`. The attack shadows read the epoch count from it.
- `consolidated_data.csv` should still have 444 rows.

---

## Step 3. Attacks on the main benchmark

The README's **scoped-output warning** still applies: each runner rebuilds a
dataset's CSV from only the families in that invocation. **Never pass
`--models`** for a production run. Always run all five families together.

### 3a. Yeom, Lung Cancer only (1 min)

Yeom has no shadows, so only the targets that changed (Lung DP-DNN) need it.
It still has to run for all Lung families because of the scoped-output rule.

```bash
uv run python -u Attack/MIA_YEOM/run_mia.py --datasets LUNG_CANCER
```

### 3b. LiRA, all datasets (longest step)

Revised defaults are on automatically: matched shadow size, 64 shadows, DP-SGD
shadows for DP-DNN, 200-permutation chance level, first-run scores saved.
**The run counts are unchanged from before** (README / REPRODUCIBILITY):
30 runs for LR / RF / GNB / SVM, 5 for DNN, and 5 for Diabetes SVM with
**3 workers**.

```bash
# Diabetes first (longest; independent of Lung, so it can start while Step 2 runs)
caffeinate -i uv run python -u Attack/LiRA/run_lira.py \
  --datasets DIABETES --runs 30 --svm-runs 5 --dnn-runs 5 --workers 3 \
  2>&1 | tee logs/lira_diabetes.log

# The other five (start LUNG_CANCER only after Step 2 has finished)
caffeinate -i uv run python -u Attack/LiRA/run_lira.py \
  --datasets GALLSTONE KIDNEY_STONE BCP CANCER_RISK LUNG_CANCER \
  --runs 30 --svm-runs 30 --dnn-runs 5 \
  2>&1 | tee logs/lira_others.log
```

Rough times (64 shadows on 80 % of the data is ~3× the old shadow work; RF is
now much faster; DP-SGD shadows are slower than plain ones):

| Dataset | Rough | Dominated by |
|---|---|---|
| Gallstone, BCP, Cancer Risk | < 1 h each | DNN |
| Kidney Stone | 1–2 h | DNN |
| Lung Cancer | 6–10 h | DNN (DP-SGD shadows on 40k rows) |
| Diabetes | 15–20 h | DNN, then SVM (3 workers) |

Cautions:
- The first line of the output prints the design (`shadow_frac=match
  n_shadow=64 dnn_shadow=dp null_perms=200 ...`). Check it before leaving the
  run unattended.
- Diabetes SVM **must** use `--workers 3`, as before. Workers are only used for
  DIABETES SVM; on other datasets the flag is ignored.
- If DNN time is prohibitive, `--dnn-runs 3` is an acceptable reduction for
  DNN only. Record it and update REPRODUCIBILITY.md accordingly. Do **not** mix
  shadow designs between datasets.
- Score files go to `Attack/LiRA/results/<DS>/scores/` (gitignored;
  Diabetes / Lung reach tens of MB).
- After Diabetes, run the README checks: 10 ordered SVM rows, 5 runs each,
  the complete ε grid, no `error` column values.

### 3c. Shokri, all datasets

Revised defaults: shadow size = target training size (cap 10,000), DP-SGD
shadows for DP-DNN. The run counts are the usual ones.

```bash
cd Attack/MIA_Shokri
caffeinate -i uv run python -u run_mia.py \
  --datasets GALLSTONE KIDNEY_STONE BCP CANCER_RISK LUNG_CANCER DIABETES \
  --dp-runs 30 --dnn-runs 5 2>&1 | tee ../../logs/shokri_all.log
cd ../..
```

Cautions:
- The four small datasets take minutes. Diabetes and Lung (10,000-row
  shadows, a 20,000-row synthetic pool, an RBF SVM target) can take many
  hours. If Diabetes is impractically slow, rerun just that dataset with a
  smaller cap, e.g. `--datasets DIABETES --shadow-size-cap 5000`, and state the
  cap in the paper. The CSV records `shadow_train_size`, so it stays
  transparent.
- Give `--datasets` explicitly, as above, to fix the order.

---

## Step 4. Replication across splits and seeds (~half a day)

```bash
uv run python -u replication/train_targets.py 2>&1 | tee logs/rep_train.log

caffeinate -i uv run python -u replication/attack_targets.py \
  --cases GALLSTONE:RF BCP:SVM GALLSTONE:DNN --workers 3 2>&1 | tee logs/rep_attack_small.log

caffeinate -i uv run python -u replication/attack_targets.py \
  --cases DIABETES:SVM --workers 3 2>&1 | tee logs/rep_attack_diabetes.log

uv run python replication/summarize.py
```

Regenerates: `replication/results/*` and `replication/figures/replication_targets.*`.

Cautions:
- `attack_targets.py` is **resumable**. A finished target is skipped on
  restart, so you can stop it and continue later. `--force` redoes everything.
- Diabetes SVM uses 3 LiRA runs × 32 shadows per target by default (RBF fits on
  56k rows). If time allows, `--runs 5 --n-shadow 64` matches the other cases.
- Interpret the results as a stability test of the selected cases only. The
  six-dataset benchmark stays descriptive.

---

## Step 5. Consolidate and rebuild the paper's tables and figures (15 min)

```bash
# privacy consolidation (now carries chance level / excess / shadow design)
cd Results/attack_results && uv run python prepare_mia_data.py && cd ../..

# exploratory plots (utility changed for Lung, privacy changed everywhere)
cd Results/dataset_results && uv run jupyter nbconvert --to notebook --execute --inplace graph_construction.ipynb && cd ../..
cd Results/attack_results  && uv run jupyter nbconvert --to notebook --execute --inplace mia_graph_construction.ipynb && cd ../..

# paper statistics, tables and figures
cd analysis/src
uv run python input_audit.py
uv run python within_pair_correlations.py
uv run python correlation_statistics.py
uv run python rq_figures.py
uv run python chance_adjusted_lira.py      # NEW: raw + excess primary comparison
uv run python build_tables.py
uv run python verify.py                     # gate: must exit 0
uv run python build_figures.py
uv run python make_roc_grid.py
uv run python verify.py                     # re-check after figures
uv run python make_manifest.py
cd ../..
```

Cautions:
- `consolidated_mia_data.csv` should still have **900 rows** (it now has more
  columns).
- `verify.py` is the gate. A failure means a table does not match its source.
  Fix it before using any number. Its log now also checks the 180 cells of
  `chance_adjusted_residual_eps1.csv`.
- `mia_graph_construction.ipynb` plots one attack at a time (`ATTACK` in its
  paths cell). Rerun it for `lira`, `shokri` and `yeom` if you use all three
  sets.

---

## Step 6. Bookkeeping (15 min)

1. Update `Attack/SVM_ATTACK_RUNTIMES.md` from
   `Attack/LiRA/results/*/<DS>_lira_runtimes.csv`.
2. Update `REPRODUCIBILITY.md` → "Repetitions" with the shadow count (64), the
   shadow size (matched), the DP-DNN shadows and any reduced run counts you
   used.
3. Correct the "export is always run 0" sentence for the standard DNN (see
   CHANGES §3).
4. Release: `CITATION.cff` and `pyproject.toml` are already set to **v1.1.0**
   (title = manuscript title; software authors unchanged). If the release date
   differs from 2026-12-07, update `date-released` in `CITATION.cff` first, then
   publish the new Zenodo version and cite its DOI in the manuscript's
   Reproducibility and Data Availability sections (they cite v1.0.0 today).
5. Commit the regenerated results. Archive the gitignored score files
   (`Attack/LiRA/results/*/scores/`, `replication/results/*/scores/`) with the
   release (e.g. Zenodo), since they make the chance-level analysis
   reproducible without rerunning LiRA.

---

## What will change in the manuscript once the numbers are in

| Place | Change | Source file |
|---|---|---|
| §4.6.3 (LiRA design) | shadows sized to the target's training set, 64 shadows, DP-SGD shadows for DP-DNN | CHANGES A, B |
| §4.6.2 (Shokri) | shadow size = target size (cap 10,000) | CHANGES H |
| Table 4 | selected FP and achieved FPR (now in the LiRA CSVs) | `*_lira_results.csv` `op_1pct_*` |
| Table 7 / §5.3 checks (iii)–(vii) | regenerated; add the excess-over-chance row with the **tie-conditional** null (computed from the saved scores) | `stats/correlation_stats/chance_adjusted_primary.csv` |
| §5.3 check (v) | DNN now has DP-matched shadows; the limitation becomes a result | same |
| §5.3 check (vi) | Lung Cancer DNN epochs now matched; keep the omission check or drop it | Step 2 |
| New subsection + figure | replication across splits / seeds | `replication/results/replication_summary.csv`, `figures/replication_targets.pdf` |
| §4.4 / §6.2 | forest ACL split into structure vs noise | `controls/results/rf_random_split_control.csv` |
| Table 1 / §5.1 / §6.5 | Lung Cancer: no identifiable non-members | `controls/results/duplicate_audit.csv` |
| §6.5 limitations | remove "non-private DNN shadows" and "single split / target" (partly); keep scaler and Shokri-cap notes | CHANGES §5 |
