# Multi-target audit

The benchmark audits one exported target per configuration. Leakage can differ
between targets of the same configuration, so these scripts retrain **every**
configuration (6 datasets × 5 families) on several splits and seeds, attack every
target, and repeat the ACL–leakage analysis on the averages.

| Item | Setting |
|---|---|
| Budgets | ε = 1 and the non-private baseline; other budgets with `--epsilons` |
| Splits | 5 stratified 80/20 splits (seeds 42–46); 42 is the benchmark split |
| Target seeds | 42, 52, 62, 72, 82 (runs 0–4 of `seed = 10 * run + 42`) |
| Private targets | 25 per configuration |
| Non-private targets | RF, DNN: 25. LR, GNB, SVM: 5, because their training is deterministic |
| Shadows | 4 groups of 64 per split (1 group for the non-private SVM on Diabetes) |
| Attacks | LiRA, RMIA, and Yeom with a shadow-calibrated threshold |

## Shared shadow models

A LiRA shadow depends on the records, the family and the budget, but never on the
target. All targets of one split are therefore scored against the same shadows,
and only the shadows' true-class probabilities are stored. One group reproduces
`lira.run_lira` with the same seed exactly (`tests/test_multitarget.py`). Targets
of one split share the luck of their shadows; different splits use independent
shadows. Shadow seeds start above 14 million and never equal a target seed.

## Run (from the repository root)

```bash
uv run python -u multitarget/train_bank.py --dry-run          # size of the job
uv run python -u multitarget/train_bank.py --workers 8        # hours; resumable
uv run python -u multitarget/attacks.py --workers 8
uv run python controls/rf_random_split_control.py --splits
uv run python controls/svm_noiseless_control.py --workers 8
uv run python multitarget/summarize_targets.py
uv run python multitarget/followup_checks.py
uv run python multitarget/duplicate_check.py --workers 6      # needs the bank
```

For more budgets, add them to the bank (`train_bank.py --epsilons 8`) and then
name all of them for the attacks (`attacks.py --epsilons 1 8`), because
`attack_runs.csv` is rewritten.

The bank needs about 13 GB for ε = 1 and the baseline. It is written to
`multitarget/artifacts/` (gitignored); set `MULTITARGET_ARTIFACTS` to use another
folder. An interrupted run continues where it stopped, and results do not depend
on the number of workers.

## Outputs (`results/`)

| File | Contents |
|---|---|
| `attack_runs.csv` | one row per target × shadow group, all attacks |
| `targets.csv` | one row per target, averaged over shadow groups, with its ACL |
| `configurations.csv` | one row per configuration and budget |
| `correlations.csv` | ACL–leakage correlations with exact block permutation and cluster bootstrap |
| `single_target_draws.csv` | ρ when only one randomly drawn target per configuration is attacked |
| `variance_components.csv` | split, target-seed and shadow-group variance |
| `followup_checks.csv` | role of the chance level, exact chance level, repeatability between splits |
| `residual_signal.csv` | is the mean attack AUC of a private configuration above 0.5? |
| `duplicate_check.csv` | attack AUC without the effect of duplicate records |

The principal comparison, the limits for reading ρ and the averaging rules are
stated at the top of `summarize_targets.py`. They were fixed before any attack
result was computed. The last three files explain the result; their checks were
chosen after it was known.

## Attack details

- **RMIA** (Zarifzadeh et al., ICML 2024), online form. The score of a record is
  the share of other records whose ratio p(x | target) / p(x) is not larger, with
  p(x) the average of the mean IN and mean OUT shadow probabilities (weight ½
  each) and γ = 1. γ = 2 and IN weight 0.8 are reported as checks. With γ = 2 all
  records can receive the same score; that is a property of the setting and not
  evidence of no leakage.
- **Yeom.** The calibrated threshold is the mean loss of the shadows on their own
  training records, so the target's training losses are not needed. The attacker
  still needs similar data to train shadows. The original threshold and the
  threshold-free AUC are reported next to it.
- All three attacks use the true label of each record.
