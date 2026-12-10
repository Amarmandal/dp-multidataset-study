# SVM attack runtimes (December 2026 rerun)

Wall-clock seconds for the SVM family on an Apple M5 MacBook (10 cores), from
the December 2026 regeneration (RUN_ORDER.md). Times depend on the machine,
the worker count and what else was running, so treat them as indicative.

# Yeom

From `logs/yeom_all_rf1thread.log` (sequential, no shadows).

| Dataset | Seconds |
|---|---:|
| GALLSTONE | 0.0 |
| KIDNEY_STONE | 0.1 |
| LUNG_CANCER | 0.3 |
| BCP | 0.0 |
| CANCER_RISK | 0.0 |
| DIABETES | 70.9 |

# Shokri

The December rerun used `--workers 3`, which spreads all of a dataset's targets
(every family, standard and each ε) over one pool. Per-family times are
therefore not recorded; the table gives the wall time for **all five families**
of each dataset (`logs/shokri_all_rf1thread.log`). Design: shadow size matched
to the target's training set (cap 10,000), 5 shadows, DP-SGD shadows for DP-DNN.

| Dataset | Seconds (all families, 3 workers) |
|---|---:|
| GALLSTONE | 157.5 |
| KIDNEY_STONE | 900.3 |
| LUNG_CANCER | 3084.6 |
| BCP | 169.0 |
| CANCER_RISK | 315.6 |
| DIABETES | 12595.5 |

# LiRA

From `Attack/LiRA/results/<DATASET>/<DATASET>_lira_runtimes.csv` (SVM row).
64 shadows per run, matched shadow size. `Workers` is the number of target
configurations (ε values and standard seeds) run in parallel.

| Dataset | Runs per target | Workers | Seconds |
|---|---:|---:|---:|
| GALLSTONE | 30 | 1 | 25.3 |
| KIDNEY_STONE | 30 | 1 | 253.7 |
| LUNG_CANCER | 30 | 3 | 807.2 |
| BCP | 30 | 1 | 28.1 |
| CANCER_RISK | 30 | 3 | 25.9 |
| DIABETES | 5 | 3 | 11588.6 |

Diabetes SVM used 5 LiRA runs per target instead of 30. Its non-private RBF
shadows each train on the target's training-set size (56,553 rows, about 80 %
of the 70,692 records), which dominates the cost.

# Replication (DIABETES:SVM)

`replication/attack_targets.py --workers 2`: 18 targets (3 splits × 3 target
seeds × {standard, ε = 1}), 3 LiRA runs × 32 shadows each, 42,408.6 s in
total. Each standard target took about 9,400 s; each DP target about 10 s.
