"""Step 3 -- tables and correlations of the multi-target audit.

Definitions, fixed before any attack result was computed
  * A target's leakage is the mean over its shadow groups (4 x 64 shadows).
  * ACL is computed per DP target against the standard target of the same split
    and seed, then averaged over targets. Standard LR, GNB and SVM are
    deterministic, so one standard target per split serves all five seeds.
  * Principal comparison: Spearman correlation, over the 30 configurations at
    epsilon = 1, between mean ACL and mean residual LiRA TPR@1% FPR. Its excess
    over the permutation reference is always reported next to it. Every other
    correlation is secondary.
  * Reading of rho: above -0.30 weak; -0.50 to -0.30 mixed; at or below -0.50
    strong if p < 0.05, otherwise mixed. If raw and excess disagree, the more
    negative reading counts.
  * Single-target draws: 10,000 times, one target per configuration is drawn and
    rho recomputed. The main version draws one split per dataset for all its
    families, as in the benchmark; the check draws splits independently. The
    choice of target matters if the central 90% range is wider than 0.25.

Outputs (multitarget/results/)
  targets.csv        one row per target, averaged over shadow groups
  configurations.csv one row per configuration and budget
  correlations.csv   principal and secondary correlations
  single_target_draws.csv
  variance_components.csv

Usage:  uv run python multitarget/summarize_targets.py
"""

from __future__ import annotations

import mt_common as mt  # noqa: I001

import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.path.insert(0, os.path.join(mt.REPO, "analysis", "src"))
from common import clustered_spearman_with_ci, exact_spearman_with_ci  # noqa: E402

WEAK_ABOVE = -0.30
STRONG_AT = -0.50
WIDE_RANGE = 0.25
N_DRAWS = 10_000
DRAW_SEED = 20260901

DOCUMENTED = ("GALLSTONE", "BCP", "DIABETES")
KEYS = ["dataset", "model", "variant", "epsilon", "split_seed", "target_seed"]
METRICS = ["lira_tpr_at_1pct", "lira_tpr_at_1pct_excess", "lira_tpr_at_1pct_null_mean",
           "lira_attack_auc", "lira_tpr_at_0p1pct", "lira_tpr_at_10pct",
           "rmia_tpr_at_1pct", "rmia_tpr_at_1pct_excess", "rmia_attack_auc",
           "rmia_gamma2_tpr_at_1pct", "rmia_gamma2_attack_auc",
           "rmia_w80_tpr_at_1pct", "rmia_w80_attack_auc",
           "yeom_calibrated_advantage", "yeom_oracle_advantage", "yeom_auc"]
RAW, EXCESS = "lira_tpr_at_1pct", "lira_tpr_at_1pct_excess"
CONTROLS = os.path.join(mt.REPO, "controls", "results")


def reading(rho, p):
    if not np.isfinite(rho):
        return "undefined"
    if rho > WEAK_ABOVE:
        return "weak"
    return "strong" if rho <= STRONG_AT and p < 0.05 else "mixed"


def combined_reading(k):
    """The more negative reading of the two principal rows (raw and excess)."""
    order = ["undefined", "weak", "mixed", "strong"]
    return max(k[k.role != "secondary"].reading, key=order.index)


# --------------------------------------------------------------------------- #
# Targets and configurations
# --------------------------------------------------------------------------- #
def target_table(runs):
    """Mean over shadow groups, and ACL paired by split and seed."""
    t = (runs.groupby(KEYS, dropna=False)[METRICS + ["acc_train", "acc_test", "gen_gap"]]
         .mean().reset_index())
    n = runs.groupby(KEYS, dropna=False).size().rename("n_shadow_groups").reset_index()
    t = t.merge(n, on=KEYS)
    std = t[t.variant == "standard"]
    seeded = std.set_index(["dataset", "model", "split_seed", "target_seed"]).acc_test
    single = std[std.model.isin(mt.DETERMINISTIC_STANDARD)].set_index(
        ["dataset", "model", "split_seed"]).acc_test

    def paired(row):
        if row.variant == "standard":
            return np.nan
        if row.model in mt.DETERMINISTIC_STANDARD:
            return single.loc[(row.dataset, row.model, row.split_seed)]
        return seeded.loc[(row.dataset, row.model, row.split_seed, row.target_seed)]

    t["acc_test_standard"] = t.apply(paired, axis=1)
    t["ACL"] = 1.0 - t.acc_test / t.acc_test_standard
    return t


def configuration_table(t):
    """One row per (dataset, model, epsilon): DP means next to baseline means."""
    dp = t[t.variant == "dp"]
    std = t[t.variant == "standard"]
    by = ["dataset", "model"]
    value = METRICS + ["acc_test", "gen_gap"]
    c = dp.groupby(by + ["epsilon"])[value + ["ACL"]].mean()
    c = c.join(dp.groupby(by + ["epsilon"]).agg(
        n_targets=("ACL", "size"), ACL_sd=("ACL", "std"),
        lira_tpr_at_1pct_sd=(RAW, "std"), lira_tpr_at_1pct_min=(RAW, "min"),
        lira_tpr_at_1pct_max=(RAW, "max"))).reset_index()
    b = std.groupby(by)[value].mean().add_prefix("baseline_")
    b["baseline_n_targets"] = std.groupby(by).size()
    return c.merge(b.reset_index(), on=by)


# --------------------------------------------------------------------------- #
# Correlations
# --------------------------------------------------------------------------- #
SUBSETS = {
    "all configurations": lambda c: c,
    "without Lung Cancer": lambda c: c[c.dataset != "LUNG_CANCER"],
    "without Gallstone": lambda c: c[c.dataset != "GALLSTONE"],
    "documented datasets (Gallstone, Breast Cancer, Diabetes)":
        lambda c: c[c.dataset.isin(DOCUMENTED)],
    "without RF and SVM": lambda c: c[~c.model.isin(("RF", "SVM"))],
    "without DNN": lambda c: c[c.model != "DNN"],
}
COMPARISONS = [
    ("principal", "ACL", RAW), ("principal, excess", "ACL", EXCESS),
    ("secondary", "ACL", "lira_attack_auc"),
    ("secondary", "ACL", "rmia_tpr_at_1pct"), ("secondary", "ACL", "rmia_tpr_at_1pct_excess"),
    ("secondary", "ACL", "rmia_attack_auc"),
    ("secondary", "ACL", "yeom_calibrated_advantage"),
    ("secondary", "ACL", "yeom_oracle_advantage"), ("secondary", "ACL", "yeom_auc"),
    ("secondary", "baseline_" + EXCESS, EXCESS),
    ("secondary", "baseline_gen_gap", "baseline_" + RAW),
    ("secondary", "baseline_gen_gap", "baseline_" + EXCESS),
]
NOISE_ONLY = [("secondary", "ACL_mechanism", RAW), ("secondary", "ACL_mechanism", EXCESS)]


def correlate(d, x, y):
    if d.model.nunique() == 1:
        return exact_spearman_with_ci(d[x], d[y])
    return clustered_spearman_with_ci(d[x], d[y], d.dataset, d.model)


def correlation_table(c, principal_eps=1.0):
    rows = []
    for eps, ce in c.groupby("epsilon"):
        for name, f in SUBSETS.items():
            d = f(ce)
            controlled = "ACL_mechanism" in d and d.ACL_mechanism.notna().all()
            pairs = COMPARISONS + (NOISE_ONLY if controlled else [])
            for role, x, y in pairs:
                if d.dataset.nunique() < 3:
                    continue
                r = correlate(d, x, y)
                if name != "all configurations" or not np.isclose(eps, principal_eps):
                    role = "secondary"
                rows.append({"epsilon": eps, "subset": name, "role": role, "x": x, "y": y,
                             **{k: r[k] for k in ("rho", "n", "n_clusters", "p", "ci_low",
                                                  "ci_high", "p_method", "note")},
                             "reading": reading(r["rho"], r["p"]) if x.startswith("ACL") else ""})
    return pd.DataFrame(rows)


def add_mechanism_acl(c, t):
    """ACL without the design cost, where a noise-free control exists.

    RF and SVM use their controls on the same splits and seeds; for LR, GNB and
    DNN the private and standard pipelines share one design, so ACL is kept.
    Only controls of audited targets enter the average. A control must reproduce
    the target's accuracy and cover every audited target of a budget; a budget
    without any control is left empty.
    """
    parts = []
    key = ["dataset", "model", "epsilon", "split_seed", "target_seed"]
    for fam, name in (("RF", "rf_random_split_control_splits.csv"),
                      ("SVM", "svm_noiseless_control_splits.csv")):
        path = os.path.join(CONTROLS, name)
        if not os.path.exists(path):
            return c
        r = pd.read_csv(path)[key[:1] + key[2:] + ["acc_dp", "acc_control"]]
        r["model"] = fam
        both = t[(t.variant == "dp") & (t.model == fam)].merge(
            r, on=key, how="left", validate="one_to_one")
        covered = both.acc_control.notna()
        some = covered.groupby([both.dataset, both.epsilon]).transform("any")
        if (some & ~covered).any():
            raise SystemExit(f"{name}: no control for {int((some & ~covered).sum())} DP targets")
        if ((both.acc_test - both.acc_dp).abs() > 1e-9).any():
            raise SystemExit(f"{name}: DP accuracies differ from the audited targets")
        both["ACL_mechanism"] = 1.0 - both.acc_dp / both.acc_control
        parts.append(both.groupby(key[:3]).ACL_mechanism.mean())
    m = c.merge(pd.concat(parts).reset_index(), on=key[:3], how="left")
    own_design = ~m.model.isin(("RF", "SVM"))
    m.loc[own_design, "ACL_mechanism"] = m.ACL[own_design]
    return m


# --------------------------------------------------------------------------- #
# Dependence on the attacked target
# --------------------------------------------------------------------------- #
def _spearman_rows(x, y):
    rx, ry = rankdata(x, axis=1), rankdata(y, axis=1)
    rx -= rx.mean(1, keepdims=True)
    ry -= ry.mean(1, keepdims=True)
    with np.errstate(invalid="ignore"):
        return (rx * ry).sum(1) / np.sqrt((rx**2).sum(1) * (ry**2).sum(1))


def single_target_draws(t, n_draws=N_DRAWS, seed=DRAW_SEED):
    """Distribution of rho when only one target per configuration is attacked."""
    rows = []
    for eps, d in t[t.variant == "dp"].groupby("epsilon"):
        splits, seeds = sorted(d.split_seed.unique()), sorted(d.target_seed.unique())
        configs = sorted(set(zip(d.dataset, d.model)))
        datasets = sorted({c[0] for c in configs})
        cube = d.set_index(["dataset", "model", "split_seed", "target_seed"])
        for name, shared in (("one split per dataset", True), ("independent splits", False)):
            for metric in (RAW, EXCESS):
                rng = np.random.default_rng(seed)
                per_ds = rng.integers(len(splits), size=(n_draws, len(datasets)))
                x = np.empty((n_draws, len(configs)))
                y = np.empty_like(x)
                for j, (ds, fam) in enumerate(configs):
                    grid = cube.loc[(ds, fam)]
                    a = grid.ACL.unstack().loc[splits, seeds].to_numpy()
                    b = grid[metric].unstack().loc[splits, seeds].to_numpy()
                    s = per_ds[:, datasets.index(ds)] if shared else rng.integers(
                        len(splits), size=n_draws)
                    k = rng.integers(len(seeds), size=n_draws)
                    x[:, j], y[:, j] = a[s, k], b[s, k]
                # Rounding makes equal averages tie exactly.
                rho = _spearman_rows(x.round(12), y.round(12))
                rho = rho[np.isfinite(rho)]
                lo, med, hi = (np.quantile(rho, [0.05, 0.5, 0.95]) if len(rho)
                               else (np.nan,) * 3)      # rho is undefined in every draw
                rows.append({"epsilon": eps, "draw": name, "y": metric, "n_draws": len(rho),
                             "rho_median": med, "rho_q05": lo, "rho_q95": hi,
                             "range_90": hi - lo, "share_below_0": np.mean(rho < 0) if len(rho) else np.nan,
                             "share_at_or_below_strong":
                                 np.mean(rho <= STRONG_AT) if len(rho) else np.nan,
                             "target_choice_matters": bool(hi - lo > WIDE_RANGE)})
    return pd.DataFrame(rows)


def variance_components(runs, metric=RAW):
    """Split, target-seed and shadow-group variance of one attack run.

    Within a split every target meets every shadow group, so seeds and groups
    are crossed and nested in splits. Method-of-moments estimates, floored at 0.
    """
    rows = []
    for key, d in runs.groupby(["dataset", "model", "variant", "epsilon"], dropna=False):
        cube = d.pivot_table(index="split_seed", columns=["target_seed", "shadow_group"],
                             values=metric)
        a, b = d.target_seed.nunique(), d.shadow_group.nunique()
        y = cube.to_numpy().reshape(len(cube), a, b)
        ns = len(y)
        row = dict(zip(("dataset", "model", "variant", "epsilon"), key))
        row.update({"metric": metric, "n_splits": ns, "n_seeds": a, "n_groups": b, "note": ""})
        ms_s = a * b * y.mean((1, 2)).var(ddof=1) if ns > 1 else np.nan
        if a > 1 and b > 1:
            mt_, mg = y.mean(2), y.mean(1)
            m = y.mean((1, 2), keepdims=True)
            ms_t = b * ((mt_ - m[:, 0]) ** 2).sum() / (ns * (a - 1))
            ms_g = a * ((mg - m[:, 0]) ** 2).sum() / (ns * (b - 1))
            res = y - mt_[:, :, None] - mg[:, None, :] + m
            ms_e = (res**2).sum() / (ns * (a - 1) * (b - 1))
            row.update({"var_split": max((ms_s - ms_t - ms_g + ms_e) / (a * b), 0.0),
                        "var_target_seed": max((ms_t - ms_e) / b, 0.0),
                        "var_shadow_group": max((ms_g - ms_e) / a, 0.0),
                        "var_residual": ms_e})
        elif b > 1:
            ms_g = y[:, 0].var(axis=1, ddof=1).mean()
            row.update({"var_split": max((ms_s - ms_g) / b, 0.0), "var_target_seed": 0.0,
                        "var_shadow_group": ms_g, "var_residual": np.nan,
                        "note": "deterministic target: no seed variance"})
        else:
            row.update({"var_split": np.nan, "var_target_seed": 0.0,
                        "var_shadow_group": np.nan, "var_residual": np.nan,
                        "note": "one shadow group: split and shadow variance not separable"})
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description="Summaries of the multi-target audit")
    ap.add_argument("--runs", default=os.path.join(mt.RESULTS, "attack_runs.csv"))
    ap.add_argument("--out-dir", default=mt.RESULTS)
    args = ap.parse_args()

    runs = pd.read_csv(args.runs)
    t = target_table(runs)
    c = add_mechanism_acl(configuration_table(t), t)
    # Averages of identical values can differ in the last bit; rounding keeps ties.
    num = c.select_dtypes("number").columns
    c[num] = c[num].round(12)
    tables = {"targets": t, "configurations": c, "variance_components": pd.concat(
        [variance_components(runs, m) for m in (RAW, EXCESS)], ignore_index=True)}
    if c.dataset.nunique() >= 3:
        tables["correlations"] = correlation_table(c)
        tables["single_target_draws"] = single_target_draws(t)
    os.makedirs(args.out_dir, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(os.path.join(args.out_dir, f"{name}.csv"), index=False)
        print(f"{name}.csv: {len(df)} rows")
    if "correlations" in tables:
        k = tables["correlations"]
        print(k[k.role != "secondary"][["epsilon", "y", "rho", "p", "ci_low", "ci_high",
                                        "reading"]].round(4).to_string(index=False))
        if (k.role != "secondary").any():
            print(f"combined reading of the principal comparison: {combined_reading(k)}")


if __name__ == "__main__":
    main()
