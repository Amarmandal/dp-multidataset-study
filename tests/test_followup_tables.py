"""Contracts of the correlation, privacy-limit and follow-up tables."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
from scipy import stats

REPO = Path(__file__).resolve().parents[1]
for p in ("multitarget", "replication", "Attack/LiRA", "Attack/MIA_Shokri", "analysis/src"):
    sys.path.insert(0, str(REPO / p))

import duplicate_check as dup  # noqa: E402
import exported_models as em  # noqa: E402
import followup_checks as follow  # noqa: E402
import key_correlations as key  # noqa: E402
import loaders as L  # noqa: E402
import privacy_limits as limits  # noqa: E402
from common_svm import DifferentiallyPrivateSVM  # noqa: E402
from lira import permutation_null  # noqa: E402


# --------------------------------------------------------------------------- #
# Privacy limits
# --------------------------------------------------------------------------- #
def test_ceiling_values():
    assert limits.tpr_ceiling(1.0) == pytest.approx(np.e / 100)
    assert limits.tpr_ceiling(0.0) == pytest.approx(0.01)
    assert limits.tpr_ceiling(1.0, 1e-5) == pytest.approx(np.e / 100 + 1e-5)
    grid = [limits.tpr_ceiling(e) for e in np.linspace(0, 12, 50)]
    assert np.all(np.diff(grid) > 0) and grid[-1] <= 1


@pytest.mark.parametrize("eps", [0.1, 0.2, 0.4, 0.8, 2.0])
@pytest.mark.parametrize("n", [255, 1200])
def test_svm_noise_budget_matches_the_implementation(eps, n):
    rng = np.random.default_rng(0)
    X = rng.uniform(-0.5, 0.5, (n, 3))
    m = DifferentiallyPrivateSVM(epsilon=eps, normalize=True, random_state=0)
    m.fit(X, np.where(X[:, 0] > 0, 1, -1))
    _, left, fallback, extra = limits.objective_perturbation("SVM", eps, n)
    assert left == pytest.approx(m.eps_prime_)
    assert extra == pytest.approx(m.Delta_)
    assert fallback == m.fallback_triggered_


@pytest.mark.parametrize("eps", [0.1, 0.4, 0.8, 2.0])
@pytest.mark.parametrize("classes", [2, 3])
def test_lr_noise_budget_matches_the_library(monkeypatch, eps, classes):
    from diffprivlib.accountant import BudgetAccountant
    from diffprivlib.mechanisms import vector
    from diffprivlib.models import LogisticRegression

    seen = []
    original = vector.Vector.randomise

    class Spy:
        """Records the scale and the added curvature of the perturbed objective."""

        def __init__(self, rng):
            self.rng = rng

        def standard_normal(self, size):
            return self.rng.standard_normal(size)

        def gamma(self, shape, scale, size):
            seen.append(scale)
            return np.zeros(size)            # no noise: only the curvature remains

    def spied(self, value):
        self._rng = Spy(np.random.default_rng(0))
        out = original(self, lambda *a: (0.0, np.zeros_like(a[0])))
        w = np.ones(self.dimension)
        seen.append(2 * out(w)[0] / self.dimension)
        return original(self, value)

    monkeypatch.setattr(vector.Vector, "randomise", spied)
    rng = np.random.default_rng(1)
    X = rng.uniform(-0.4, 0.4, (300, 3))
    y = rng.integers(0, classes, 300)
    LogisticRegression(epsilon=eps, data_norm=1.0, max_iter=5, random_state=0,
                       accountant=BudgetAccountant()).fit(X, y)
    parts = classes if classes > 2 else 1
    _, left, _, extra = limits.objective_perturbation("LR", eps / parts, 300)
    assert 2 * np.sqrt(2) / seen[0] == pytest.approx(left)
    assert seen[1] == pytest.approx(extra)


def test_noise_table_matches_the_exported_svm_models():
    table = pd.read_csv(limits.OUT_NOISE)
    checked = 0
    for r in table[table.model == "DP-SVM"].itertuples():
        if not em.model_exists(str(REPO), r.dataset_dir, "SVM", "dp", r.epsilon):
            continue
        m = em.load_target(str(REPO), r.dataset_dir, "SVM", "dp", r.epsilon, 0)._m
        for part in getattr(m, "classifiers", {0: m}).values():
            assert part.eps_prime_ == pytest.approx(r.noise_budget)
            assert part.Delta_ == pytest.approx(r.extra_regularization)
            assert bool(part.fallback_triggered_) == r.fallback
            checked += 1
    if not checked:
        pytest.skip("no exported models")


# --------------------------------------------------------------------------- #
# Correlations
# --------------------------------------------------------------------------- #
def test_smallest_p():
    assert key.smallest_p("exact dataset-block permutation", 6) == pytest.approx(1 / 720)
    assert key.smallest_p("exact dataset-block permutation", 3) == pytest.approx(1 / 6)
    assert np.isnan(key.smallest_p("CR1 dataset-cluster rank regression", 6))


def test_key_correlations_agree_with_the_published_tables():
    k = pd.read_csv(key.OUT)
    k = k[k.targets == "exported model"].set_index(["subset", "x", "y"])
    old = pd.read_csv(L.C.CORRELATION_STATS / "chance_adjusted_primary.csv")
    names = {"all pairs": key.ALL, "without Gallstone": "without Gallstone",
             "without Lung Cancer (no identifiable non-members)": key.NO_LUNG,
             "classical families only (LR, RF, GNB, SVM)": "classical families (LR, RF, GNB, SVM)",
             "DP-DNN only": "DP-DNN only",
             "documented datasets (Gallstone, Breast Cancer, Diabetes)": key.DOC}
    rows = old[old.x.eq("ACL_exported")]
    assert len(rows) == 12
    for r in rows.itertuples():
        new = k.loc[(names[r.subset], r.x, r.y)]
        for column in ("rho", "p", "ci_low", "ci_high"):
            assert new[column] == pytest.approx(getattr(r, column), abs=1e-9)
    by_eps = pd.read_csv(L.C.CORRELATION_STATS / "rho_by_epsilon.csv")
    by_eps = by_eps[(by_eps.subset == "all_pairs") & (by_eps.al_definition == "AL_exported")
                    & (by_eps.metric == "lira_tpr_at_1pct")].set_index("epsilon")
    b = pd.read_csv(key.OUT_BUDGETS)
    b = b[(b.subset == key.ALL) & (b.x == "ACL_exported") & (b.y == key.RAW)].set_index("epsilon")
    assert len(b) == 9
    for eps in b.index:
        assert b.rho[eps] == pytest.approx(by_eps.rho[eps])
        assert b.p[eps] == pytest.approx(by_eps.p[eps])


def test_leakage_table_is_complete_and_consistent():
    t = pd.read_csv(key.OUT_TABLE)
    assert len(t) == 30 and not t.isna().any().any()
    for side in ("baseline", "residual", "mean_baseline", "mean_residual"):
        assert np.allclose(t[f"{side}_raw"] - t[f"{side}_chance"], t[f"{side}_excess"], atol=1e-9)


# --------------------------------------------------------------------------- #
# Follow-up checks
# --------------------------------------------------------------------------- #
def test_benjamini_hochberg_matches_scipy():
    p = np.random.default_rng(0).uniform(size=25) ** 2
    assert np.allclose(follow.benjamini_hochberg(p), stats.false_discovery_control(p))


def test_partial_spearman_matches_the_closed_form():
    x, y, z = np.random.default_rng(1).normal(size=(3, 40)) + np.arange(40) / 20
    a, b, c = (stats.spearmanr(*v)[0] for v in ((x, y), (x, z), (y, z)))
    expected = (a - b * c) / np.sqrt((1 - b**2) * (1 - c**2))
    assert follow.partial_spearman(x, y, z) == pytest.approx(expected)


@pytest.mark.parametrize("n_members,n_nonmembers", [(255, 64), (455, 114), (1200, 300)])
def test_exact_chance_level_agrees_with_label_permutations(n_members, n_nonmembers):
    member = np.r_[np.ones(n_members, int), np.zeros(n_nonmembers, int)]
    score = np.random.default_rng(2).normal(size=len(member))
    null = permutation_null(member, score, n_perm=4000, seed=3)["tpr_at_1pct_null_mean"]
    assert null == pytest.approx(follow.exact_chance(n_nonmembers), rel=0.06)


def test_auc_inside_groups_ignores_differences_between_groups():
    member = np.array([1, 1, 1, 0, 1, 0, 0, 0])
    group = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    score = np.array([2.0, 2, 2, 2, 1, 1, 1, 1])      # follows the group, not the member
    assert dup.auc(member, score) == pytest.approx(0.75)
    assert dup.within_group_auc(member, score, group) == pytest.approx(0.5)


# --------------------------------------------------------------------------- #
# Shokri rows of the combined leakage table
# --------------------------------------------------------------------------- #
def test_combined_table_takes_lr_and_svm_from_the_projected_shokri_run():
    m = L.load_mia()
    m = m[m.attack == "shokri"]
    assert len(m) == 300
    projected = m.model.isin(["LR", "SVM"])
    assert projected.sum() == 120
    assert (m.input_projection[projected] == "unit-ball").all()
    assert (m.input_projection[~projected] == "not_applicable").all()
    keys = ["dataset_dir", "model", "variant", "epsilon"]
    for folder, rows in (("results_unit_ball", m[projected]), ("results", m[~projected])):
        source = pd.concat([
            pd.read_csv(REPO / "Attack/MIA_Shokri" / folder / d / f"{d}_results.csv")
            .assign(dataset_dir=d) for d in L.DATASET_DIRS])
        both = rows.merge(source, on=keys, suffixes=("", "_source"), validate="one_to_one")
        assert len(both) == len(rows)
        for column in ("attack_auc_mean", "attack_auc_std", "advantage_mean",
                       "advantage_std", "tpr_mean", "fpr_mean"):
            assert np.allclose(both[column], both[f"{column}_source"], atol=1e-12)


@pytest.mark.parametrize("fault", ["missing row", "duplicate row", "wrong projection"])
def test_faulty_projected_run_is_refused(tmp_path, fault):
    sys.path.insert(0, str(REPO / "Results" / "attack_results"))
    import prepare_mia_data as prepare

    folder = REPO / "Attack/MIA_Shokri"
    original = folder / "results/BCP/BCP_results.csv"
    good = pd.read_csv(folder / "results_unit_ball/BCP/BCP_results.csv")
    bad = {"missing row": good.iloc[:-1],
           "duplicate row": pd.concat([good, good.iloc[-1:]]),
           "wrong projection": good.assign(input_projection="none")}[fault]
    assert len(L.use_projected_shokri(pd.read_csv(original), good)) == 50
    with pytest.raises(ValueError):
        L.use_projected_shokri(pd.read_csv(original), bad)
    path = tmp_path / "projected.csv"
    bad.to_csv(path, index=False)
    with pytest.raises(ValueError):
        prepare.use_projected_shokri(prepare.read_records(original), path)


def test_old_shokri_run_stays_available_for_comparison():
    t = key.configurations()
    changed = t.shokri_auc != t.shokri_auc_unprojected
    assert set(t.model_key[changed]) <= {"LR", "SVM"}
    assert changed.sum() >= 6
    assert key.correlate(t, "ACL_exported", "shokri_auc")["rho"] == pytest.approx(0.0162, abs=1e-4)
    assert key.correlate(t, "ACL_exported", "shokri_auc_unprojected")["rho"] == pytest.approx(
        0.0799, abs=1e-4)
