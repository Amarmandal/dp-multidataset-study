"""Contracts of the multi-target audit, its attacks and the noise-free SVM control.

Everything runs on toy data or on the two smallest datasets and writes only to
pytest's temporary directory.
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
for p in ("multitarget", "replication", "Attack/LiRA", "Attack/MIA_Shokri",
          "controls", "analysis/src"):
    sys.path.insert(0, str(REPO / p))

import mt_common as mt  # noqa: E402
import attacks  # noqa: E402
import summarize_targets as summarize  # noqa: E402
import svm_noiseless_control as snc  # noqa: E402
import train_bank  # noqa: E402
import exported_models as em  # noqa: E402
import rep_common as rc  # noqa: E402
from lira import run_lira  # noqa: E402


@pytest.fixture
def bank(tmp_path, monkeypatch):
    folder = str(tmp_path / "artifacts")
    monkeypatch.setenv("MULTITARGET_ARTIFACTS", folder)   # seen by worker processes
    monkeypatch.setattr(mt, "ARTIFACTS", folder)
    return tmp_path


# --------------------------------------------------------------------------- #
# Seeds and job plan
# --------------------------------------------------------------------------- #
def test_shadow_seeds_are_disjoint_from_targets_groups_and_splits():
    seen = set()
    for split in mt.SPLIT_SEEDS:
        for group in range(mt.N_GROUPS):
            seeds = mt.shadow_seeds(split, group, n_classes=3)
            assert len(set(seeds)) == len(seeds) == 3 * mt.GROUP_SIZE
            assert not seen & set(seeds)
            seen |= set(seeds)
    targets = {t + 100 * c for t in mt.TARGET_SEEDS for c in range(3)}
    assert not seen & targets
    assert max(seen) < 2**32


def test_factory_uses_the_documented_shadow_seeds():
    bounds = (np.full(3, -1.0), np.full(3, 1.0))
    factory = em.make_shadow_factory(
        "RF", "dp", epsilon=1.0, bounds=bounds, n_features=3, n_classes=2,
        base_seed=mt.group_seed(43, 2))
    got = [factory().random_state for _ in range(mt.GROUP_SIZE)]
    assert got == mt.shadow_seeds(43, 2, n_classes=1)


def test_plan_covers_every_shadow_once():
    jobs = train_bank.plan(mt.DATASETS, mt.FAMILIES, mt.SPLIT_SEEDS,
                           [("standard", None), ("dp", 1.0)])
    paths = [j[1] for j in jobs]
    assert len(set(paths)) == len(paths)
    shadows, targets = {}, 0
    for _, _, fn, args in jobs:
        if fn is train_bank.train_targets:
            targets += 1
        else:
            shadows.setdefault(args[:6], []).append(args[6:])
    for parts in shadows.values():
        parts.sort()
        assert parts[0][0] == 0 and parts[-1][1] == mt.GROUP_SIZE
        assert all(a[1] == b[0] for a, b in zip(parts, parts[1:]))
    # DP: 30 x 25. Standard: LR/GNB/SVM one per split, RF/DNN five per split.
    assert targets == 30 * 25 + 18 * 5 + 12 * 25
    assert len(shadows) == 60 * 5 * 4 - 5 * 3   # Diabetes standard SVM: one group


# --------------------------------------------------------------------------- #
# The bank reproduces run_lira
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("ds,fam,variant,eps", [
    ("GALLSTONE", "RF", "dp", 1.0), ("BCP", "SVM", "standard", None),
    ("GALLSTONE", "GNB", "dp", 1.0)])
def test_bank_matches_run_lira_and_is_independent_of_chunks(bank, ds, fam, variant, eps):
    split, group, t = 43, 1, 42
    # Uneven chunks, written out of order.
    for a, b in ((40, 64), (0, 7), (7, 40)):
        assert train_bank.train_shadows(ds, fam, split, variant, eps, group, a, b) == 0
    train_bank.train_targets(ds, fam, split, variant, eps, t)
    p, incl = attacks.load_group(ds, fam, split, variant, eps, group)
    assert p.shape[0] == 64

    X, y, n_train, view, bounds, k = mt.pooled(ds, fam, split)
    seed = mt.group_seed(split, group)
    factory = em.make_shadow_factory(
        fam, variant, epsilon=eps, bounds=bounds, n_features=X.shape[1], n_classes=k,
        base_seed=seed, dataset=ds)
    target = rc.wrap_target(
        fam, rc.train_target(ds, fam, variant, mt.load_split(ds, split), t, eps), k)
    ref = run_lira(target, factory, view, k, n_shadow=64, seed=seed, shadow_frac="match",
                   null_perms=20)

    with np.load(mt.target_path(ds, fam, split, variant, eps, t)) as d:
        p_t = d["p_true"]
        assert float(d["acc_test"]) == rc.test_accuracy(fam, target, mt.load_split(ds, split))
    member = (np.arange(len(y)) < n_train).astype(int)
    cal = attacks.calibrate_shadows(attacks.logit(p), incl)
    got = attacks._low_fpr(member, attacks.lira_score(attacks.logit(p_t), *cal), "lira", 20, seed)
    for key in ("attack_auc", "advantage", "tpr_at_1pct", "tpr_at_1pct_excess",
                "tpr_at_1pct_null_mean", "tpr_at_0p1pct"):
        assert got[f"lira_{key}"] == ref[key], key


def test_parallel_and_resumed_runs_give_the_same_files(bank):
    variants = [("dp", 1.0)]
    jobs = train_bank.plan(["GALLSTONE"], ["LR"], [42], variants)
    assert train_bank.run_jobs(jobs, 3) == 0
    first = {j[1]: dict(np.load(j[1])) for j in jobs}
    for j in jobs[::2]:
        Path(j[1]).unlink()
    todo = [j for j in jobs if not Path(j[1]).exists()]
    assert 0 < len(todo) < len(jobs)
    for _, _, fn, args in reversed(todo):
        fn(*args)
    for path, ref in first.items():
        new = np.load(path)
        for key in ref:
            if key != "seconds":
                np.testing.assert_array_equal(ref[key], new[key])


def test_incomplete_group_is_refused(bank):
    train_bank.train_shadows("GALLSTONE", "LR", 42, "standard", None, 0, 0, 8)
    with pytest.raises(FileNotFoundError):
        attacks.load_group("GALLSTONE", "LR", 42, "standard", None, 0)


# --------------------------------------------------------------------------- #
# RMIA
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("gamma", [1.0, 2.0, 0.5])
@pytest.mark.parametrize("ties", [False, True])
def test_rmia_matches_the_pairwise_definition(gamma, ties):
    rng = np.random.default_rng(1)
    p, a, b = rng.uniform(0.05, 0.95, (3, 60))
    if ties:
        p, a, b = p.round(1) + 0.05, np.full(60, 0.5), np.full(60, 0.5)
    r = p / (0.5 * a + 0.5 * b)
    want = [np.mean([r[i] >= gamma * r[j] for j in range(60) if j != i]) for i in range(60)]
    np.testing.assert_allclose(attacks.rmia_score(p, a, b, gamma=gamma), want)


def test_rmia_gamma_one_ranks_like_the_probability_ratio():
    rng = np.random.default_rng(2)
    p, a, b = rng.uniform(0.05, 0.95, (3, 500))
    score = attacks.rmia_score(p, a, b)
    np.testing.assert_array_equal(np.argsort(score), np.argsort(p / (0.5 * a + 0.5 * b)))


def test_rmia_record_without_out_shadow_is_neutral():
    p = np.array([[0.9, 0.2, 0.6], [0.8, 0.4, 0.7]])
    incl = np.array([[True, True, False], [True, False, True]])
    mean_in, mean_out = attacks.reference_means(p, incl)
    np.testing.assert_allclose(mean_in, [0.85, 0.2, 0.7])
    assert np.isnan(mean_out[0])
    np.testing.assert_allclose(mean_out[1:], [0.4, 0.6])
    score = attacks.rmia_score(np.array([0.9, 0.5, 0.1]), mean_in, mean_out)
    assert score[0] == np.median(score[1:])


# --------------------------------------------------------------------------- #
# Yeom
# --------------------------------------------------------------------------- #
def test_calibrated_yeom_threshold_uses_only_shadow_members():
    p = np.array([[0.5, 0.25, 0.9], [0.1, 0.5, 0.5]])
    incl = np.array([[True, True, False], [False, True, True]])
    want = np.mean([-(np.log(0.5) + np.log(0.25)) / 2, -np.log(0.5)])
    assert attacks.calibrated_threshold(p, incl) == pytest.approx(want)


def test_oracle_yeom_matches_the_existing_attack():
    from importlib.util import module_from_spec, spec_from_file_location

    spec = spec_from_file_location("yeom_mia", REPO / "Attack" / "MIA_YEOM" / "mia.py")
    yeom = module_from_spec(spec)
    spec.loader.exec_module(yeom)
    X, y, n_train, view, _, k = mt.pooled("GALLSTONE", "RF", 42)
    target = rc.train_target("GALLSTONE", "RF", "standard", mt.load_split("GALLSTONE", 42), 42)
    ref = yeom.yeom_mia(target, view)
    losses = attacks.loss(mt.true_class_proba(target, X, y)[1])
    member = (np.arange(len(y)) < n_train).astype(int)
    assert losses[:n_train].mean() == pytest.approx(ref["threshold_tau"])
    assert attacks.threshold_attack(losses, member, ref["threshold_tau"])[2] == pytest.approx(
        ref["advantage"])


# --------------------------------------------------------------------------- #
# Summaries
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("rho,p,want", [
    (0.22, 0.34, "weak"), (-0.29, 0.01, "weak"), (-0.30, 0.01, "mixed"),
    (-0.49, 0.001, "mixed"), (-0.50, 0.049, "strong"), (-0.62, 0.05, "mixed"),
    (np.nan, np.nan, "undefined")])
def test_reading_limits(rho, p, want):
    assert summarize.reading(rho, p) == want


def _toy_runs(value):
    rows = []
    for ds in mt.DATASETS:
        for fam in mt.FAMILIES:
            for variant, eps in (("standard", np.nan), ("dp", 1.0)):
                for s in mt.SPLIT_SEEDS:
                    for t in mt.target_seeds(fam, variant):
                        for g in range(mt.n_groups(ds, fam, variant)):
                            rows.append({
                                "dataset": ds, "model": fam, "variant": variant, "epsilon": eps,
                                "split_seed": s, "target_seed": t, "shadow_group": g,
                                "acc_train": 0.9, "gen_gap": 0.1,
                                "acc_test": 0.8 if variant == "standard" else 0.6 + t / 1000,
                                **{m: value(ds, fam, s, t, g) for m in summarize.METRICS}})
    return pd.DataFrame(rows)


def test_acl_pairs_each_target_with_its_own_baseline():
    runs = _toy_runs(lambda *a: 0.0)
    sel = (runs.variant == "standard") & (runs.model == "LR") & (runs.split_seed == 44)
    runs.loc[sel, "acc_test"] = 0.75
    sel = (runs.variant == "standard") & (runs.model == "RF") & (runs.target_seed == 62)
    runs.loc[sel, "acc_test"] = 0.7
    t = summarize.target_table(runs)
    dp = t[t.variant == "dp"].set_index(["dataset", "model", "split_seed", "target_seed"])
    assert dp.ACL.loc[("BCP", "LR", 44, 72)] == pytest.approx(1 - 0.672 / 0.75)
    assert dp.ACL.loc[("BCP", "LR", 45, 72)] == pytest.approx(1 - 0.672 / 0.8)
    assert dp.ACL.loc[("BCP", "RF", 44, 62)] == pytest.approx(1 - 0.662 / 0.7)
    c = summarize.configuration_table(t)
    assert len(c) == 30 and (c.n_targets == 25).all()
    one = c.set_index(["dataset", "model"]).loc[("BCP", "LR")]
    assert one.ACL == pytest.approx(dp.ACL.loc[("BCP", "LR")].mean())


def test_variance_components_recover_known_sources():
    rng = np.random.default_rng(3)
    sd = {"split": 3.0, "seed": 2.0, "group": 1.0, "res": 0.5}
    eff = {}

    def draw(*key):
        return eff.setdefault(key, rng.normal())

    rows = [{"dataset": "D", "model": "M", "variant": "dp", "epsilon": 1.0, "split_seed": s,
             "target_seed": t, "shadow_group": g,
             summarize.RAW: sd["split"] * draw("s", s) + sd["seed"] * draw("t", s, t)
             + sd["group"] * draw("g", s, g) + sd["res"] * rng.normal()}
            for s in range(400) for t in range(5) for g in range(4)]
    v = summarize.variance_components(pd.DataFrame(rows)).iloc[0]
    for name, key in (("var_split", "split"), ("var_target_seed", "seed"),
                      ("var_shadow_group", "group"), ("var_residual", "res")):
        assert v[name] == pytest.approx(sd[key] ** 2, rel=0.2), name


def test_draws_are_constant_when_targets_do_not_differ():
    runs = _toy_runs(lambda ds, fam, *a: mt.DATASETS.index(ds) + mt.FAMILIES.index(fam) / 10)
    dp = runs.variant == "dp"
    runs.loc[dp, "acc_test"] = 0.8 - 0.01 * runs.loc[dp, summarize.RAW]
    t = summarize.target_table(runs)
    d = summarize.single_target_draws(t, n_draws=50)
    assert np.allclose(d.rho_median, 1.0) and np.allclose(d.range_90, 0.0)
    assert not d.target_choice_matters.any()


# --------------------------------------------------------------------------- #
# Unit-ball wrapper and noise-free SVM
# --------------------------------------------------------------------------- #
def test_unit_ball_wrapper_projects_fit_and_predictions():
    from sklearn.linear_model import LogisticRegression

    rng = np.random.default_rng(4)
    X = rng.uniform(-1, 1, (200, 6))
    y = (X[:, 0] > 0).astype(int)
    Z = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1.0)
    m, ref = em.UnitBallInput(LogisticRegression()).fit(X, y), LogisticRegression().fit(Z, y)
    np.testing.assert_allclose(m.predict_proba(X), ref.predict_proba(Z))
    np.testing.assert_array_equal(m.predict(X), ref.predict(Z))
    np.testing.assert_array_equal(m.classes_, [0, 1])


def test_noiseless_svm_is_the_limit_of_dp_svm():
    from common_svm import DifferentiallyPrivateSVM

    _, X, y, _, _ = snc._view("BCP", 42)
    s = 2 * y - 1
    ctl = snc.NoiselessHuberSVM().fit(X, s)
    dp = DifferentiallyPrivateSVM(epsilon=1e9, Lambda=0.01, h=0.5, normalize=True,
                                  random_state=0).fit(X, s)
    assert ctl.Delta_ == 0.0 and not ctl.fallback_triggered_
    np.testing.assert_allclose(ctl.w, dp.w, atol=1e-3)


@pytest.mark.parametrize("n,eps", [(255, 0.1), (255, 0.4), (255, 0.8), (455, 0.2), (56553, 0.1)])
def test_fallback_delta_matches_dp_svm(n, eps):
    from common_svm import DifferentiallyPrivateSVM

    rng = np.random.default_rng(5)
    X = rng.uniform(-1, 1, (n, 4))
    m = DifferentiallyPrivateSVM(epsilon=eps, Lambda=0.01, h=0.5, normalize=True,
                                 random_state=0).fit(X, np.where(X[:, 0] > 0, 1, -1))
    assert snc.fallback_delta(n, eps, 2) == pytest.approx(m.Delta_)


def test_dp_gnb_targets_are_reproducible():
    split = mt.load_split("GALLSTONE", 42)
    X, y, *_ = mt.pooled("GALLSTONE", "GNB", 42)
    p = [rc.train_target("GALLSTONE", "GNB", "dp", split, s, 1.0).predict_proba(X)
         for s in (42, 42, 52)]
    np.testing.assert_array_equal(p[0], p[1])
    assert not np.array_equal(p[0], p[2])


# --------------------------------------------------------------------------- #
# Failures, whole attack step, and mechanism-only ACL
# --------------------------------------------------------------------------- #
def test_fully_failed_chunk_is_left_open_and_partial_failure_is_counted(bank, monkeypatch):
    args = ("GALLSTONE", "LR", 42, "standard", None, 0)
    real = em.make_shadow_factory

    def breaking(bad):
        def make(*a, **kw):
            factory, count = real(*a, **kw), iter(range(10**6))

            def build():
                model, i = factory(), next(count)
                if i in bad:
                    def fail(X, y):
                        raise RuntimeError("no memory")
                    model.fit = fail
                return model
            return build
        return make

    path = Path(mt.shadow_path(*args, 0, 4))
    monkeypatch.setattr(em, "make_shadow_factory", breaking({0, 1, 2, 3}))
    assert train_bank.train_shadows(*args, 0, 4) == 4 and not path.exists()
    monkeypatch.setattr(em, "make_shadow_factory", breaking({2}))
    assert train_bank.train_shadows(*args, 0, 4) == 1 and path.exists()
    monkeypatch.setattr(em, "make_shadow_factory", real)
    train_bank.train_shadows(*args, 4, 64)
    p, incl = attacks.load_group(*args)
    assert p.shape == incl.shape and len(p) == 63


def test_groups_and_records_without_enough_shadows_are_refused(bank):
    args = ("GALLSTONE", "GNB", 46, "standard", None, 0)
    n, size = 319, train_bank.chunk_size("GALLSTONE", "GNB", "standard")
    incl = np.packbits(np.ones((size, n), dtype=bool), axis=1)
    for a in range(0, mt.GROUP_SIZE, size):
        p = np.full((size, n), np.nan)
        if a == 0:
            p[0] = 0.5                       # one usable shadow in the whole group
        mt.save_npz(mt.shadow_path(*args, a, a + size), p_true=p, incl=incl, n_records=n,
                    failed=0, seconds=0.0)
    with pytest.raises(ValueError, match="1 usable shadow"):
        attacks.load_group(*args)
    nan = np.full(3, np.nan)
    with pytest.raises(ValueError, match="at least two records"):
        attacks.rmia_score(np.array([0.2, 0.5, 0.9]), nan, nan)


def test_attack_unit_scores_every_target(bank):
    ds, fam, split, group = "GALLSTONE", "RF", 44, 2
    train_bank.train_shadows(ds, fam, split, "dp", 1.0, group, 0, 64)
    for t in mt.TARGET_SEEDS:
        train_bank.train_targets(ds, fam, split, "dp", 1.0, t)
    rows = pd.DataFrame(attacks.attack_unit(ds, fam, split, "dp", 1.0, group, 10))
    assert list(rows.target_seed) == list(mt.TARGET_SEEDS)
    assert (rows.n_shadow_trained == 64).all() and rows.lira_attack_auc.nunique() > 1
    assert set(summarize.METRICS) <= set(rows)
    assert rows[summarize.METRICS].notna().all().all()
    np.testing.assert_allclose(rows.lira_tpr_at_1pct_excess,
                               rows.lira_tpr_at_1pct - rows.lira_tpr_at_1pct_null_mean)

    # Independent recomputation of RMIA and calibrated Yeom for one target.
    from sklearn.metrics import roc_auc_score
    p, incl = attacks.load_group(ds, fam, split, "dp", 1.0, group)
    with np.load(mt.target_path(ds, fam, split, "dp", 1.0, 62)) as d:
        p_t, n = d["p_true"], int(d["n_train"])
    member = np.arange(len(p_t)) < n
    m_in = np.array([p[incl[:, j], j].mean() for j in range(len(p_t))])
    m_out = np.array([p[~incl[:, j], j].mean() for j in range(len(p_t))])
    row = rows[rows.target_seed == 62].iloc[0]
    for w, name in ((0.5, "rmia"), (0.8, "rmia_w80")):
        ratio = np.maximum(p_t, 1e-6) / (w * m_in + (1 - w) * m_out)
        assert row[f"{name}_attack_auc"] == pytest.approx(roc_auc_score(member, ratio), abs=1e-3)
    tau = np.mean([-np.log(p[i, incl[i]]).mean() for i in range(64)])
    hit = -np.log(p_t) <= tau
    assert row.yeom_calibrated_advantage == pytest.approx(hit[member].mean() - hit[~member].mean())


def test_rmia_gamma_two_can_collapse_and_weights_matter():
    p, a, b = np.array([0.50, 0.52, 0.55]), np.full(3, 0.5), np.array([0.5, 0.1, 0.5])
    assert set(attacks.rmia_score(p, np.full(3, 0.5), np.full(3, 0.5), gamma=2.0)) == {0.0}
    assert np.argmax(attacks.rmia_score(p, a, b, weight_in=0.5)) == 1
    np.testing.assert_allclose(attacks.rmia_score(p, a, b, weight_in=1.0), [0, 0.5, 1])


def _control_files(folder, t, shift=0.0):
    for fam, name in (("RF", "rf_random_split_control_splits.csv"),
                      ("SVM", "svm_noiseless_control_splits.csv")):
        d = t[(t.variant == "dp") & (t.model == fam)]
        pd.DataFrame({"dataset": d.dataset, "split_seed": d.split_seed, "epsilon": d.epsilon,
                      "target_seed": d.target_seed, "acc_dp": d.acc_test + shift,
                      "acc_control": 0.7 + (d.split_seed - 42) / 100}).to_csv(
                          folder / name, index=False)


def test_mechanism_acl_uses_only_audited_targets(tmp_path, monkeypatch):
    monkeypatch.setattr(summarize, "CONTROLS", str(tmp_path))
    t = summarize.target_table(_toy_runs(lambda *a: 0.0))
    _control_files(tmp_path, t)
    part = t[t.split_seed.isin((42, 43, 44))]
    c = summarize.add_mechanism_acl(summarize.configuration_table(part), part)
    c = c.set_index(["dataset", "model"])
    want = np.mean([1 - (0.6 + s / 1000) / (0.7 + k / 100)
                    for k in range(3) for s in mt.TARGET_SEEDS])
    assert c.ACL_mechanism[("BCP", "RF")] == pytest.approx(want)
    assert c.ACL_mechanism[("BCP", "LR")] == c.ACL[("BCP", "LR")]

    # Controls that miss a target, or belong to other targets, are refused.
    _control_files(tmp_path, part)
    with pytest.raises(SystemExit):
        summarize.add_mechanism_acl(summarize.configuration_table(t), t)
    _control_files(tmp_path, t, shift=0.01)
    with pytest.raises(SystemExit):
        summarize.add_mechanism_acl(summarize.configuration_table(t), t)
    # A budget without controls stays empty instead of stopping the summary.
    other = t.assign(epsilon=t.epsilon.where(t.epsilon.isna(), 2.0))
    c = summarize.add_mechanism_acl(summarize.configuration_table(other), other)
    assert c[c.model == "RF"].ACL_mechanism.isna().all()


def test_correlation_table_roles_values_and_combined_reading(monkeypatch):
    from scipy.stats import spearmanr

    full = summarize.clustered_spearman_with_ci
    monkeypatch.setattr(summarize, "clustered_spearman_with_ci",
                        lambda *a: full(*a, n_resamples=200))

    rng = np.random.default_rng(6)
    c = pd.DataFrame([{"dataset": ds, "model": fam, "epsilon": 1.0}
                      for ds in mt.DATASETS for fam in mt.FAMILIES])
    for col in {x for _, x, y in summarize.COMPARISONS for x in (x, y)}:
        c[col] = rng.normal(size=30)
    c[summarize.EXCESS] = -c.ACL + 0.1 * rng.normal(size=30)
    k = summarize.correlation_table(c)
    main = k[k.role != "secondary"]
    assert list(main.y) == [summarize.RAW, summarize.EXCESS]
    assert (main.subset == "all configurations").all() and (main.n == 30).all()
    assert main.rho.iloc[0] == pytest.approx(spearmanr(c.ACL, c[summarize.RAW]).statistic)
    assert main.reading.iloc[1] == "strong"
    assert summarize.combined_reading(k) == "strong"
    sizes = k[k.y == summarize.RAW].groupby("subset").n.first()
    assert sizes["without Lung Cancer"] == 25 and sizes["without RF and SVM"] == 18
    assert sizes["documented datasets (Gallstone, Breast Cancer, Diabetes)"] == 15


def test_draws_keep_acl_and_leakage_of_one_target_and_share_splits():
    # ACL and leakage are the same function of (split, seed): every draw must give
    # rho = 1, which fails if x and y come from different targets.
    runs = _toy_runs(lambda ds, fam, s, t, g: 0.0)
    dp = runs.variant == "dp"
    rng = np.random.default_rng(7)
    table = {}
    value = [table.setdefault(k, rng.uniform(0, 0.5)) for k in zip(
        runs.dataset, runs.model, runs.split_seed, runs.target_seed)]
    runs[summarize.RAW] = value
    runs.loc[dp, "acc_test"] = 0.8 * (1 - np.array(value)[dp])
    d = summarize.single_target_draws(summarize.target_table(runs), n_draws=200)
    assert np.allclose(d[d.y == summarize.RAW].rho_median, 1.0)

    # Leakage follows ACL across datasets, plus one sign per split shared by all
    # families of a dataset: sharing splits must give a wider distribution.
    acl = {f: i / 20 for i, f in enumerate(mt.FAMILIES)}
    sign = {(ds, s): rng.choice([-1, 1]) for ds in mt.DATASETS for s in mt.SPLIT_SEEDS}
    runs.loc[dp, "acc_test"] = 0.8 * (1 - runs.model[dp].map(acl))
    runs[summarize.RAW] = [sign[(ds, s)] * acl[f] for ds, f, s in zip(
        runs.dataset, runs.model, runs.split_seed)]
    d = summarize.single_target_draws(summarize.target_table(runs), n_draws=2000)
    width = d[d.y == summarize.RAW].set_index("draw").range_90
    assert width["one split per dataset"] > 1.2 * width["independent splits"]
    assert d[d.y == summarize.RAW].target_choice_matters.all()


def test_variance_components_of_deterministic_and_single_group_targets():
    rng = np.random.default_rng(8)
    rows = []
    for s in range(500):
        a = 2.0 * rng.normal()
        for g in range(4):
            rows.append(("LR", s, g, a + rng.normal()))
        rows.append(("SVM", s, 0, a))
    runs = pd.DataFrame(rows, columns=["model", "split_seed", "shadow_group", summarize.RAW])
    runs = runs.assign(dataset="D", variant="standard", epsilon=np.nan, target_seed=42)
    v = summarize.variance_components(runs).set_index("model")
    assert v.var_split["LR"] == pytest.approx(4.0, rel=0.2)
    assert v.var_shadow_group["LR"] == pytest.approx(1.0, rel=0.2)
    assert v.var_target_seed["LR"] == 0.0
    assert np.isnan(v.var_split["SVM"]) and "not separable" in v.note["SVM"]


# --------------------------------------------------------------------------- #
# Three-class SVM control and the Shokri driver
# --------------------------------------------------------------------------- #
def test_three_class_control_is_the_limit_of_one_vs_rest_dp_svm():
    from common_svm import DPSVMOneVsRest

    rng = np.random.default_rng(9)
    X = rng.uniform(-1, 1, (600, 4))
    y = np.argmax(X[:, :3] + 0.2 * rng.normal(size=(600, 3)), axis=1)
    ref = DPSVMOneVsRest(epsilon=1e9, Lambda=0.01, h=0.5, normalize=True, random_state=0)
    pred = snc.fit_predict_control(X[:400], y[:400], X[400:])
    assert np.mean(pred == ref.fit(X[:400], y[:400]).predict(X[400:])) > 0.99
    assert np.mean(pred == y[400:]) > 0.6


def test_dp_lr_predicts_on_projected_records_only_with_the_wrapper():
    rng = np.random.default_rng(10)
    X = rng.uniform(-1, 1, (300, 6))
    y = (X[:, 0] > 0).astype(int)
    make = em.make_shadow_factory("LR", "dp", epsilon=5.0, bounds=None, n_features=6,
                                  n_classes=2, base_seed=3)
    m = em.UnitBallInput(make()).fit(X, y)
    Z = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1.0)
    np.testing.assert_allclose(m.predict_proba(X), m.model.predict_proba(Z))
    assert np.abs(m.predict_proba(X) - m.model.predict_proba(X)).max() > 1e-3


def test_shokri_driver_is_independent_of_workers(tmp_path):
    from argparse import Namespace

    import run_mia

    if not em.model_exists(run_mia.REPO, "GALLSTONE", "LR", "standard"):
        pytest.skip("exported models are not available")
    out = []
    for workers in (1, 2):
        args = Namespace(models=["LR", "SVM"], epsilons=[1.0], dp_runs=2, dnn_runs=1,
                         workers=workers, out_dir=str(tmp_path / str(workers)), n_per_class=200,
                         n_shadow=2, shadow_size="match", shadow_size_cap=10000, conf_min=0.4,
                         dnn_shadow="dp", input_projection="unit-ball")
        run_mia.run_dataset_disk("GALLSTONE", args)
        out.append((tmp_path / str(workers) / "GALLSTONE" / "GALLSTONE_results.csv").read_text())
    assert out[0] == out[1]
    assert "unit-ball" in out[0]
