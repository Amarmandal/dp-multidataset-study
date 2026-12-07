"""Contracts for the December 2026 audit-design update.

Covers: matched-size stratified LiRA shadows, the legacy half-split path, the
tie-conditional permutation null, DP-SGD shadows for DP-DNN targets, the
thread-count-independent RF shadows, Shokri shadow sizing, and the
random-split RF control. All tests are synthetic and fast except the two DNN
tests (a few seconds each); none reads or writes result files.
"""

from argparse import Namespace
from pathlib import Path
import sys

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
for p in (REPO, REPO / "Attack" / "LiRA", REPO / "Attack" / "MIA_Shokri", REPO / "controls"):
    sys.path.insert(0, str(p))

import lira  # noqa: E402
import exported_models as em  # noqa: E402


# --------------------------------------------------------------------------- #
# LiRA shadow sampling
# --------------------------------------------------------------------------- #
def test_match_resolves_to_target_training_fraction():
    assert lira.resolve_shadow_frac("match", 255, 319) == pytest.approx(255 / 319)
    assert lira.resolve_shadow_frac(None, 80, 100) == pytest.approx(0.8)
    assert lira.resolve_shadow_frac(0.5, 80, 100) == 0.5
    with pytest.raises(ValueError):
        lira.resolve_shadow_frac(1.0, 80, 100)


def test_stratified_mask_has_exact_size_and_class_proportions():
    y = np.array([0] * 161 + [1] * 158)
    mask = lira.stratified_mask(y, 255 / 319, np.random.default_rng(0))
    assert mask.sum() == round(161 * 255 / 319) + round(158 * 255 / 319)
    assert abs(mask.sum() - 255) <= 1
    assert (y[mask] == 0).sum() == round(161 * 255 / 319)


def _toy_view(n=200, d=5, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    y = (X[:, 0] + 0.5 * rng.normal(size=n) > 0).astype(int)
    k = int(0.8 * n)
    return {"X_train": X[:k], "y_train": y[:k], "X_test": X[k:], "y_test": y[k:]}


def test_matched_design_trains_shadows_on_target_size():
    from sklearn.linear_model import LogisticRegression

    view = _toy_view()
    target = LogisticRegression().fit(view["X_train"], view["y_train"])
    m = lira.run_lira(target, lambda: LogisticRegression(), view, 2,
                      n_shadow=16, seed=3, shadow_frac="match")
    assert m["shadow_design"] == "stratified_fixed_size"
    assert m["shadow_train_size_mean"] == pytest.approx(160, abs=1)
    assert m["target_train_size"] == 160


def test_legacy_half_split_is_the_original_coin_flip():
    """shadow_frac=0.5 must consume the RNG exactly as the original code did."""
    from sklearn.linear_model import LogisticRegression

    view = _toy_view()
    target = LogisticRegression().fit(view["X_train"], view["y_train"])
    m = lira.run_lira(target, lambda: LogisticRegression(), view, 2,
                      n_shadow=8, seed=5, shadow_frac=0.5)
    rng = np.random.default_rng(5)
    expected = np.mean([(rng.random(200) < 0.5).sum() for _ in range(8)])
    assert m["shadow_design"] == "legacy_half_coinflip"
    assert m["shadow_train_size_mean"] == pytest.approx(expected)


def test_scores_are_returned_for_persistence():
    from sklearn.linear_model import LogisticRegression

    view = _toy_view()
    target = LogisticRegression().fit(view["X_train"], view["y_train"])
    m = lira.run_lira(target, lambda: LogisticRegression(), view, 2, n_shadow=8,
                      return_scores=True)
    s = m["_scores"]
    assert set(s) == {"record_index", "member", "y", "phi_target", "score"}
    assert len(s["score"]) == 200 and s["member"].sum() == 160


# --------------------------------------------------------------------------- #
# Tie-conditional permutation null
# --------------------------------------------------------------------------- #
def test_null_matches_continuous_theory_with_zero_allowed_false_positives():
    """64 non-members at 1 % FPR allow 0 FP: chance TPR = 1 / (64 + 1)."""
    rng = np.random.default_rng(1)
    member = np.r_[np.ones(255, int), np.zeros(64, int)]
    score = rng.normal(size=len(member))
    out = lira.permutation_null(member, score, n_perm=3000, seed=0)
    assert out["tpr_at_1pct_null_mean"] == pytest.approx(1 / 65, abs=0.003)


def test_null_respects_ties():
    """All scores tied: no threshold separates anyone, so chance TPR is 0."""
    member = np.r_[np.ones(50, int), np.zeros(50, int)]
    out = lira.permutation_null(member, np.zeros(100), n_perm=50)
    assert out["tpr_at_1pct_null_mean"] == 0.0


def test_excess_is_observed_minus_null():
    from sklearn.linear_model import LogisticRegression

    view = _toy_view()
    target = LogisticRegression().fit(view["X_train"], view["y_train"])
    m = lira.run_lira(target, lambda: LogisticRegression(), view, 2, n_shadow=8,
                      null_perms=50)
    assert m["tpr_at_1pct_excess"] == pytest.approx(
        m["tpr_at_1pct"] - m["tpr_at_1pct_null_mean"])


# --------------------------------------------------------------------------- #
# Shadow factories
# --------------------------------------------------------------------------- #
def _factory(fam, variant, eps=1.0, **kw):
    return em.make_shadow_factory(
        fam, variant, epsilon=eps, bounds=(-np.ones(5), np.ones(5)),
        n_features=5, n_classes=2, base_seed=0, dataset="GALLSTONE", **kw)


def test_rf_shadows_are_single_threaded():
    assert _factory("RF", "standard")().n_jobs == 1
    assert _factory("RF", "dp")().n_jobs == 1


def test_dp_dnn_targets_get_dp_shadows_by_default():
    pytest.importorskip("opacus")
    assert type(_factory("DNN", "dp")()).__name__ == "_TorchShadowDPDNN"
    assert type(_factory("DNN", "dp", dp_dnn_shadow=False)()).__name__ == "_TorchShadowDNN"
    assert type(_factory("DNN", "standard")()).__name__ == "_TorchShadowDNN"


def test_dp_dnn_shadow_uses_target_noise_calibration():
    """Same n, batch rule, epochs, delta and epsilon -> same noise multiplier."""
    pytest.importorskip("opacus")
    from opacus import PrivacyEngine
    from opacus.accountants.utils import get_noise_multiplier

    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, size=(255, 5)).astype(np.float32)
    y = (X[:, 0] > 0).astype(int)
    shadow = _factory("DNN", "dp", eps=1.0)()
    shadow.epochs = 2                       # keep the test fast
    shadow.fit(X, y)
    batch = min(256, max(16, 255 // 8))
    expected = get_noise_multiplier(target_epsilon=1.0, target_delta=1e-5,
                                    sample_rate=1 / int(np.ceil(255 / batch)), epochs=2,
                                    accountant=PrivacyEngine().accountant.mechanism())
    assert shadow.noise_multiplier_ == pytest.approx(expected, rel=1e-6)


# --------------------------------------------------------------------------- #
# Shokri shadow sizing
# --------------------------------------------------------------------------- #
def test_shokri_shadow_plan_matches_target_size_with_cap():
    import run_mia as shokri

    args = Namespace(shadow_size="match", shadow_size_cap=10000, n_per_class=200)
    n_per_class, size, chains = shokri.shadow_plan(255, 2, args)
    assert size == 255 and n_per_class * 2 >= 2 * 255
    _, size_big, _ = shokri.shadow_plan(56553, 2, args)
    assert size_big == 10000
    legacy = Namespace(shadow_size="legacy", shadow_size_cap=10000, n_per_class=200)
    assert shokri.shadow_plan(56553, 2, legacy) == (200, None, 64)


# --------------------------------------------------------------------------- #
# Random-split RF control
# --------------------------------------------------------------------------- #
def test_rf_control_shares_dp_tree_structure_but_not_noise():
    import rf_random_split_control as ctl

    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, size=(300, 4))
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    b = (-np.ones(4), np.ones(4))
    dp = ctl._forest("dp", 42, 0.1, b).fit(X, y)
    control = ctl._forest("control", 42, None, b).fit(X, y)
    for t_dp, t_ctl in zip(dp.estimators_, control.estimators_):
        np.testing.assert_array_equal(t_dp.tree_.feature, t_ctl.tree_.feature)
        np.testing.assert_allclose(t_dp.tree_.threshold, t_ctl.tree_.threshold)
    # Leaf labels are the majority class in the control.
    assert (control.predict(X) == y).mean() >= (dp.predict(X) == y).mean()
    # The DP forest is unchanged after a control fit (patch is scoped).
    dp2 = ctl._forest("dp", 42, 0.1, b).fit(X, y)
    np.testing.assert_array_equal(dp.predict(X), dp2.predict(X))
