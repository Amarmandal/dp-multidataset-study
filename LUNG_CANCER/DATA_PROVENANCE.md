# Lung Cancer dataset: provenance and duplication (read before reusing these results)

*Written 13 December 2026. Findings are read-only checks; no data or code were changed.*

## What we use
- `LUNG_CANCER/data/lung_cancer_clean_50k.csv` from the Kaggle listing
  [himabindumarpini/lung-cancer-datasets](https://www.kaggle.com/datasets/himabindumarpini/lung-cancer-datasets)
  (version 1, created 20 May 2025; **license MIT**, not CC0).
- `data_preprocessor.ipynb` drops `index` and `Patient Id`, keeps 23 features + `Level`, and
  splits 80/20 with `train_test_split(test_size=0.2, random_state=42, stratify=y)`.
  No deduplication. Verified: re-running this split reproduces `processed_data.pkl`'s `y_test` exactly.

## What the data actually are
| Check | Result |
|---|---|
| Rows | 50,000 |
| Distinct patients (`index` 0–999, `Patient Id`) | **1,000**, each repeated 29–73 times (mean 50) |
| Unique 23-feature vectors | **152** (each mapped to one label) |
| Test rows with an exact twin in training (benchmark split) | **10,000 of 10,000** → 0 identifiable non-members |
| Same patient on both sides of the split | Yes (e.g. index 858 / P871: train row 21493, test row 39767) |

Example twins (all 23 features and the label identical): train 21493 ↔ test 39767 (same patient P871);
train 5837 (P598) ↔ test 21662 (P798); train 28627 (P72) ↔ test 4148 (P674);
train 26403 (P930) ↔ test 14793 (P630); train 35281 (P452) ↔ test 36682 (P50).

## The listing's second file, `lung_cancer_test_50k.csv` (never used by this code)
- 49,998 rows, only **15 features** + `Level` (no IDs; missing Age, Gender, Weight Loss, Wheezing,
  Snoring, Dry Cough and others), perfectly balanced labels (16,665 / 16,667 / 16,666).
- Only **53 unique vectors**; all 53 occur in `clean_50k` (projected to the same 15 features), so
  49,998 of 49,998 rows have a training twin. One vector carries two labels across the files.
- Using it as a held-out set would not remove the twins, and our 23-feature models cannot score it.

## Listing vs file
The Kaggle description claims "100,000 patient records … 15 features … clean, balanced" and gives no
collection or generation method. The likely upstream source is the 2020 Kaggle "Cancer Patients Data"
([rishidamarla/cancer-patients-data](https://www.kaggle.com/datasets/rishidamarla/cancer-patients-data), CC0,
crediting data.world `cancerdatahp/lung-cancer-data`; re-hosted as
[thedevastator/cancer-patients-and-air-pollution-a-new-link](https://www.kaggle.com/datasets/thedevastator/cancer-patients-and-air-pollution-a-new-link)),
which has the same column names and describes "hundreds of cancer patients". The exact 1,000-row match was
**not verified** (that file was not downloaded). Neither page documents clinical collection.

## Decision (13 Dec 2026)
Keep Lung Cancer in the benchmark as a **disclosed negative control**: membership is not identifiable by
construction, so attacks should sit at chance. Report every key result with and without Lung Cancer
(the n = 25 "without Lung Cancer" analyses already exist in
`analysis/stats/correlation_stats/chance_adjusted_primary.csv`).
Options rejected: deduplicating to the 1,000 patients (they still share 152 vectors, so twins remain)
and keeping only the 152 unique vectors (too small for the DNN and DP models).
