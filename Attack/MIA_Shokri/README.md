# Shokri Shadow-Model Membership Inference Attack (Standard vs DP)

Implementation of the membership inference attack of **Shokri, Stronati, Song &
Shmatikov, *"Membership Inference Attacks Against Machine Learning Models"*,
IEEE S&P 2017** (arXiv:1610.05820 — see `paper/1610.05820v2 (1).pdf`), applied to
the six medical datasets in this repo:

`GALLSTONE`, `BCP`, `CANCER_RISK`, `KIDNEY_STONE`, `LUNG_CANCER`, `DIABETES`.

The goal is to quantify **how much harder Differential Privacy makes membership
inference** compared with the non-private ("Standard") models, for every model
family studied in the paper.

> This is a *different, stronger* attack than the loss-threshold (Yeom) attack in
> `Attack/MIA_YEOM/`. It trains shadow models and a learned attack classifier, exactly
> as in Shokri et al., including **Algorithm 1 (data synthesis using the target
> model)**.

---

## Attack pipeline

| Stage | File / function | What it does |
|-------|-----------------|--------------|
| 1. Synthesis | `shokri_mia.synthesize_pool` | **Algorithm 1**: black-box hill-climbing that queries the target's posteriors to grow records it classifies confidently. Run as parallel chains for speed. |
| 2. Shadow models | `shokri_mia.train_shadow_attack_data` | Trains *k* shadow models **of the same kind as the target** on disjoint slices of the synthetic pool; labels each query as `in` (member) / `out` (non-member). |
| 3. Attack model | `shokri_mia.train_attack_models` | One binary `in/out` classifier **per class**, taking the posterior vector as input. |
| 4. Evaluation | `shokri_mia.evaluate_attack` | Applies the attack to the target's **real** members (`X_train`) vs non-members (`X_test`). |

### Algorithm 1 details

`synthesize_pool` reproduces the paper's `SYNTHESIZE(class : c)` routine:
random initialisation (`RandRecord`), accept-if-improved hill climbing, sampling
on high confidence, and `k`-feature re-randomisation that halves `k` after
`rej_max` consecutive rejects. Because medical features here are continuous and
already scaled, `RandRecord` samples uniformly within the per-feature `bounds`
stored in each `processed_data.pkl`.

When a target is so noisy (typically DP at small ε) that hill-climbing cannot
reach `conf_min`, a **relaxed top-up** keeps random records whose target
*argmax* matches the needed class, and — as a last resort — the records with the
highest posterior for that class. This guarantees a usable, non-single-class
shadow pool while remaining "synthesis using the target model".

---

## Models (Standard vs DP)

**Targets** are the already-trained models exported by each dataset's notebook
into `<DATASET>/<Family>/output/model/`, loaded by `exported_models.load_target`
— the attack hits the exact artifacts the paper reports on, never a re-trained
stand-in. **Shadows** are fresh estimators of the same kind, built by
`exported_models.make_shadow_factory`:

| Family | Standard | DP |
|--------|----------|----|
| `LR`  | sklearn `LogisticRegression` | diffprivlib `LogisticRegression` |
| `RF`  | sklearn `RandomForestClassifier` | diffprivlib `RandomForestClassifier` (random splits, PermuteAndFlip leaf labels) |
| `GNB` | sklearn `GaussianNB` | diffprivlib `GaussianNB` |
| `SVM` | sklearn `SVC(kernel='rbf')` | `common_svm.DifferentiallyPrivateSVM` (Chaudhuri Alg. 2 objective perturbation), or `DPSVMOneVsRest` when multiclass |
| `DNN` | torch MLP | torch MLP trained with DP-SGD (Opacus) |

DP-SVM shadows come from the same `common_svm` module the notebooks train with,
at the same budget and with the same `normalize=True` / intercept settings, so a
shadow is distributed like the target it calibrates.

**Revised December 2026.** DP-DNN targets now get **DP-SGD shadows** (Opacus,
same ε, δ = 1e-5, clipping norm 1.0, epoch count and batch rule as the DP_DNN
notebooks; the epoch count is read from `dp_dnn_report.json`). Pass
`--dnn-shadow nonprivate` to reproduce the original non-private DNN shadows.

### Input projection for LR and SVM

LR and SVM targets are trained on records projected onto the unit L2 ball. The
synthetic records of Algorithm 1 are drawn from the [−1, 1] box and are usually
longer than 1. `--input-projection unit-ball` (the default) sends every record,
synthetic or real, through the same projection before it reaches a target or a
shadow, in training and in prediction. `--input-projection none` leaves the
synthetic records as they are, as in version 1.1.0 of this repository. DP-SVM is
identical under both settings, because the estimator projects its own inputs. RF,
GNB and DNN use the box-scaled features and are not affected.

### Shadow training-set size (revised December 2026)

Shokri et al. train each shadow on as many records as the target was trained
on. The original driver used a fixed synthetic pool of 200 records per class
and trained every shadow on half of it (200 records for binary tasks), whatever
the target's size (255 for Gallstone up to 56,553 for Diabetes).
`--shadow-size match` (now the default) sets the shadow training size to the
target's training-set size, capped at `--shadow-size-cap` (default 10,000; it
binds only for DIABETES and LUNG_CANCER). The synthetic pool is grown to twice
that size, and the number of hill-climbing chains scales with it.
`--shadow-size legacy` restores the original behaviour. The sizes actually used
are written to the results CSV (`shadow_size_mode`, `target_train_size`,
`shadow_train_size`, `synth_pool_size`).

---

## Metrics

| Metric | Meaning | Privacy reading |
|--------|---------|-----------------|
| **Membership advantage** = TPR − FPR | core MIA metric (Yeom def.) | 0 = no leakage, 1 = perfect inference |
| **Attack AUC** | ranking quality of the in/out score | 0.5 = random guessing |
| **Attack accuracy** | balanced member/non-member accuracy | 0.5 = no leakage |
| **Generalisation gap** = train acc − test acc | target overfitting | reported for context — MIA tracks it |

Lower advantage / AUC ⇒ stronger privacy.

---

## Usage

```bash
cd Attack/MIA_Shokri

# Full sweep: all datasets x {LR,RF,GNB,SVM,DNN} x {Standard, DP at 9 epsilons}
python run_mia.py

# Subsets / custom config
python run_mia.py --datasets GALLSTONE KIDNEY_STONE --models RF LR
python run_mia.py --epsilons 0.1 1.0 10.0 --dp-runs 5 --n-per-class 300
python run_mia.py --quick          # fast smoke test
```

### Outputs (`results/`)

- `<dataset>/<dataset>_results.csv` — authoritative tidy table containing the
  Standard and DP target configurations, with mean and standard deviation over
  the configured shadow-model repetitions.

### Key parameters

| Flag | Default | Notes |
|------|---------|-------|
| `--epsilons` | `0.1 0.2 0.4 0.8 1.0 2.0 4.0 8.0 10.0` | matches the paper's attack grid |
| `--dp-runs` | `30` | attack repetitions per LR/RF/GNB/SVM target (the target is fixed) |
| `--dnn-runs` | `5` | attack repetitions per DNN target |
| `--n-per-class` | `200` | synthetic records per class for the shadow pool |
| `--n-shadow` | `5` | number of shadow models |
| `--shadow-size` | `match` | shadow training size = target training size (`legacy` = 200/class pool) |
| `--shadow-size-cap` | `10000` | upper limit for the matched size |
| `--input-projection` | `unit-ball` | LR/SVM: project every queried record (`none` = version 1.1.0) |
| `--workers` | `1` | parallel processes; one job per target and repetition, identical results |
| `--dnn-shadow` | `dp` | DP-SGD shadows for DP-DNN targets (`nonprivate` = original) |
| `--out-dir` | `results/` | write somewhere else, e.g. to keep a legacy-design run |
| `--conf-min` | `0.4` | Algorithm 1 acceptance confidence |
