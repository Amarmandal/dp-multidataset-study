"""
LiRA — Likelihood Ratio Attack (Carlini et al. 2022, IEEE S&P,
"Membership Inference Attacks From First Principles", arXiv:2112.03404).

Why this is *different* from the Shokri shadow attack and the Yeom loss threshold
already in the study:

  * Shokri / Yeom are **average-case**: a single global rule (an attack model over
    posteriors, or one loss threshold) applied to every record. They answer
    "does this model leak on average?" — and report AUC / advantage near 0.5.
  * LiRA is **per-example**: for each record z it calibrates against *that record's*
    own difficulty. It trains many shadow models, splits them into those trained
    WITH z (IN) and WITHOUT z (OUT), fits a Gaussian to the logit-scaled
    confidence under each, and applies a likelihood-ratio test to the target's
    confidence on z. This exposes the handful of records that leak strongly even
    when the average AUC is ~0.5 — the number that actually matters for a medical
    privacy claim.

Key differences from the Shokri module in this repo:
  * Shadows are trained on **real data splits** of X_train ∪ X_test, not on
    synthetic records hill-climbed from the target. This removes the
    synthetic-pool distribution shift that handicaps the Shokri variant.
  * Shadow training-set size. Carlini et al. use random halves. In this study
    the target is trained on a stratified 80 % split, so by default
    (``shadow_frac="match"``) every shadow is trained on a stratified sample of
    exactly the target's training-set size. That keeps the shadows' overfitting
    level and -- for DP shadows -- the noise calibration (which depends on n,
    and for DP-SGD on the batch size / sampling rate) identical to the target's.
    ``shadow_frac=0.5`` reproduces the original half-split design exactly.
  * The headline metric is **TPR at a low fixed FPR** (0.1 % / 1 %), reported on a
    log-log ROC, exactly as Carlini et al. argue MIAs should be evaluated.

The module is target-agnostic: it needs a fitted target exposing predict_proba
and a zero-arg factory that builds fresh shadow estimators of the same kind
(both provided by ``exported_models.py``).
"""

import numpy as np
from scipy.stats import norm
from sklearn.metrics import roc_auc_score, roc_curve


# --------------------------------------------------------------------------- #
# Confidence transform
# --------------------------------------------------------------------------- #
def logit_conf(proba, y, eps=1e-6):
    """Logit-scaled confidence of the *true* class: phi = log(p / (1 - p)).

    Carlini et al. show the model's confidence on the true label is roughly
    Gaussian *after* this logit transform, which is what makes the per-example
    Gaussian likelihood-ratio test well-calibrated.
    """
    proba = np.asarray(proba, float)
    p = proba[np.arange(len(y)), np.asarray(y, int)]
    p = np.clip(p, eps, 1.0 - eps)
    return np.log(p) - np.log1p(-p)


# --------------------------------------------------------------------------- #
# Metrics — TPR at low FPR is the headline
# --------------------------------------------------------------------------- #
LOW_FPR_POINTS = {
    "10pct": 0.10,
    "1pct": 0.01,
    "0p1pct": 0.001,
}


def empirical_operating_point(member, score, fpr, tpr, thresholds, target_fpr):
    """Select an observed ROC point at or below ``target_fpr``.

    The selected point maximises empirical TPR subject to empirical FPR being
    no greater than the requested limit.  Unlike interpolation, the returned
    rates come from integer TP/FP/TN/FN counts at one actual score threshold.
    """
    member = np.asarray(member, int)
    score = np.asarray(score, float)
    fpr = np.asarray(fpr, float)
    tpr = np.asarray(tpr, float)
    thresholds = np.asarray(thresholds, float)

    eligible = np.flatnonzero(fpr <= float(target_fpr) + 1e-15)
    if not len(eligible):
        raise ValueError(f"ROC has no point at or below FPR={target_fpr}")

    eligible_tpr = tpr[eligible]
    best_tpr = np.max(eligible_tpr)
    # roc_curve orders thresholds from strict to permissive.  The last point
    # at the best TPR is the least strict threshold without exceeding the FPR
    # constraint, which makes the tie-breaking rule deterministic.
    best = eligible[np.flatnonzero(eligible_tpr == best_tpr)[-1]]
    threshold = float(thresholds[best])
    predicted_member = score >= threshold
    actual_member = member == 1

    tp = int(np.sum(predicted_member & actual_member))
    fp = int(np.sum(predicted_member & ~actual_member))
    fn = int(np.sum(~predicted_member & actual_member))
    tn = int(np.sum(~predicted_member & ~actual_member))
    n_members = tp + fn
    n_nonmembers = fp + tn

    return {
        "target_fpr": float(target_fpr),
        "threshold": threshold,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "tpr": float(tp / n_members),
        "fpr": float(fp / n_nonmembers),
        "fpr_resolvable": bool(n_nonmembers and 1.0 / n_nonmembers <= target_fpr),
        "selection_rule": "max_tpr_with_empirical_fpr_le_target",
    }


def attack_metrics(member, score):
    """ROC-based metrics for a membership score (higher = more member-like)."""
    member = np.asarray(member, int)
    score = np.asarray(score, float)
    ok = np.isfinite(score)
    member, score = member[ok], score[ok]

    if len(np.unique(member)) < 2:
        return {"error": "only one membership class present"}

    auc = float(roc_auc_score(member, score))
    fpr, tpr, thresholds = roc_curve(member, score)

    def interpolated_tpr_at(target_fpr):
        return float(np.interp(target_fpr, fpr, tpr))

    metrics = {
        "attack_auc": auc,
        "advantage": float(np.max(tpr - fpr)),       # KS statistic (max TPR-FPR)
        "n_members": int((member == 1).sum()),
        "n_nonmembers": int((member == 0).sum()),
        "_roc_fpr": fpr.tolist(),                    # kept for log-log ROC plot
        "_roc_tpr": tpr.tolist(),
        "_roc_threshold": thresholds.tolist(),
    }
    for label, target_fpr in LOW_FPR_POINTS.items():
        point = empirical_operating_point(
            member, score, fpr, tpr, thresholds, target_fpr
        )
        # The primary low-FPR estimate is an attainable empirical ROC point.
        # Retain interpolation under an explicit name only for diagnostics.
        metrics[f"tpr_at_{label}"] = point["tpr"]
        metrics[f"tpr_at_{label}_interpolated"] = interpolated_tpr_at(target_fpr)
        for key, value in point.items():
            metrics[f"op_{label}_{key}"] = value
    return metrics


# --------------------------------------------------------------------------- #
# Evaluation-set balancing
# --------------------------------------------------------------------------- #
def balance_members(member, score, seed=0):
    """Subsample members down to the non-member count -> a 1:1 evaluation set.

    Membership ground truth here is "record ∈ X_train", so an 80/20 target split
    gives 4 members per non-member. The standard MIA threat model instead assumes
    an adversary with a 50/50 prior (Yeom et al. 2018; Carlini et al. 2022 evaluate
    on balanced IN/OUT sets), and a 4:1 pool makes the reported class counts —
    and anything read off them, such as the granularity of the FPR axis — differ
    from dataset to dataset for reasons unrelated to leakage.

    LiRA scores are computed per record and independently, so dropping members
    changes only *which* records are scored, never the score of a retained one.
    Returns (member, score) restricted to the balanced subset.
    """
    member = np.asarray(member, int)
    score = np.asarray(score, float)

    idx_in = np.where(member == 1)[0]
    idx_out = np.where(member == 0)[0]
    if len(idx_in) <= len(idx_out):
        return member, score

    keep = np.random.default_rng(seed).choice(idx_in, size=len(idx_out), replace=False)
    sel = np.sort(np.concatenate([keep, idx_out]))
    return member[sel], score[sel]


# --------------------------------------------------------------------------- #
# Shadow training-set sampling
# --------------------------------------------------------------------------- #
def resolve_shadow_frac(shadow_frac, n_train, n_total):
    """Turn the ``shadow_frac`` option into a number in (0, 1).

    "match" (or None) means "the same fraction the target was trained on",
    i.e. n_train / (n_train + n_test) -- 0.8 for every dataset in this study.
    """
    if shadow_frac is None or (isinstance(shadow_frac, str) and shadow_frac == "match"):
        return float(n_train) / float(n_total)
    frac = float(shadow_frac)
    if not 0.0 < frac < 1.0:
        raise ValueError(f"shadow_frac must be in (0, 1) or 'match', got {shadow_frac!r}")
    return frac


def stratified_mask(y, frac, rng):
    """Boolean mask selecting a stratified sample of round(frac * n_c) per class.

    Mirrors ``train_test_split(..., stratify=y)``: every shadow sees the same
    class proportions and the same total size as the target's training set,
    instead of a size that fluctuates around n/2.
    """
    y = np.asarray(y)
    mask = np.zeros(len(y), dtype=bool)
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        k = int(round(frac * len(idx)))
        k = min(max(k, 1), len(idx) - 1) if len(idx) > 1 else len(idx)
        mask[rng.choice(idx, size=k, replace=False)] = True
    return mask


# --------------------------------------------------------------------------- #
# Tie-conditional chance reference for the low-FPR operating points
# --------------------------------------------------------------------------- #
def _operating_tpr(member, score, target_fpr):
    fpr, tpr, thresholds = roc_curve(member, score)
    return empirical_operating_point(
        member, score, fpr, tpr, thresholds, target_fpr
    )


def permutation_null(member, score, *, n_perm=1000, seed=0, fpr_points=None):
    """Chance-level TPR for the empirical low-FPR rule, conditional on the scores.

    The scores are held fixed (so every tie stays exactly as observed) and the
    member labels are permuted, preserving the member / non-member counts. The
    same "max TPR with empirical FPR <= target" rule is then re-applied. The
    mean of the permuted TPRs is the dataset-specific chance reference: for
    example, with 64 non-members a 1 % FPR limit allows
    zero false positives, and with heavy score ties the attainable operating
    points are coarse, so chance is *not* equal to the nominal FPR.

    Returns ``tpr_at_<label>_null_mean``, ``_null_q95`` and ``_null_p`` (the
    one-sided permutation p-value of the observed TPR) for each low-FPR point.
    """
    member = np.asarray(member, int)
    score = np.asarray(score, float)
    ok = np.isfinite(score)
    member, score = member[ok], score[ok]
    points = fpr_points or LOW_FPR_POINTS
    rng = np.random.default_rng(10_000 + int(seed))

    observed = {
        label: _operating_tpr(member, score, t)["tpr"] for label, t in points.items()
    }
    draws = {label: np.empty(n_perm) for label in points}
    for b in range(n_perm):
        perm = rng.permutation(member)
        fpr, tpr, thresholds = roc_curve(perm, score)
        for label, t in points.items():
            draws[label][b] = empirical_operating_point(
                perm, score, fpr, tpr, thresholds, t
            )["tpr"]

    out = {"null_n_perm": int(n_perm)}
    for label, d in draws.items():
        out[f"tpr_at_{label}_null_mean"] = float(np.mean(d))
        out[f"tpr_at_{label}_null_q95"] = float(np.quantile(d, 0.95))
        out[f"tpr_at_{label}_null_p"] = float(
            (1 + np.sum(d >= observed[label] - 1e-15)) / (n_perm + 1)
        )
    return out


# --------------------------------------------------------------------------- #
# LiRA
# --------------------------------------------------------------------------- #
def calibrate_shadows(phi, incl):
    """Per-record IN/OUT means and one pooled standard deviation per side.

    ``phi[i, j]`` is shadow i's logit confidence on record j and ``incl[i, j]``
    says whether j was in shadow i's training set. This is Carlini's
    "fixed variance" LiRA: per-example means but a shared sigma, which is far
    more robust at modest shadow counts than a per-example sigma.
    Returns ``(mu_in, mu_out, sd_in, sd_out)``.
    """
    n = phi.shape[1]
    mu_in = np.full(n, np.nan)
    mu_out = np.full(n, np.nan)
    in_resid, out_resid = [], []
    for j in range(n):
        col = phi[:, j]
        pin = col[incl[:, j] & np.isfinite(col)]
        pout = col[~incl[:, j] & np.isfinite(col)]
        if len(pin):
            mu_in[j] = pin.mean()
            in_resid.append(pin - mu_in[j])
        if len(pout):
            mu_out[j] = pout.mean()
            out_resid.append(pout - mu_out[j])

    sd_in = max(float(np.std(np.concatenate(in_resid))) if in_resid else 1.0, 1e-3)
    sd_out = max(float(np.std(np.concatenate(out_resid))) if out_resid else 1.0, 1e-3)
    return mu_in, mu_out, sd_in, sd_out


def lira_score(phi_t, mu_in, mu_out, sd_in, sd_out, *, online=True):
    """Likelihood-ratio score of the target's confidences (higher = member)."""
    with np.errstate(invalid="ignore"):
        if online:
            score = norm.logpdf(phi_t, mu_in, sd_in) - norm.logpdf(phi_t, mu_out, sd_out)
            # records with no IN (or no OUT) shadow fall back to the offline test
            bad = ~np.isfinite(score)
            score[bad] = norm.logsf(phi_t[bad], mu_out[bad], sd_out)
        else:
            score = norm.logsf(phi_t, mu_out, sd_out)

    # any remaining non-finite (e.g. record in *every* shadow) -> neutral score
    score[~np.isfinite(score)] = np.nanmedian(score[np.isfinite(score)])
    return score


def run_lira(target, make_shadow, view, n_classes, *,
             n_shadow=32, online=True, seed=0, balance=False,
             shadow_frac=0.5, null_perms=0, return_scores=False):
    """Run LiRA against ``target`` using shadows from ``make_shadow``.

    ``view`` holds the target's real split (X_train/X_test/y_train/y_test) in the
    family's feature space. Membership ground truth is "was z in the target's
    training set" (i.e. z ∈ X_train). Shadows are trained on random halves of the
    pooled records; for record z the shadows that included it form its IN
    distribution and the rest its OUT distribution.

    online=True  -> two-sided LR test  log N(phi_t; mu_in,sd_in) - log N(phi_t; mu_out,sd_out)
    online=False -> offline one-sided test  log P(phi >= phi_t | OUT)  (no IN models needed)

    balance=True subsamples members down to the non-member count before scoring,
    so metrics are reported on a 1:1 member/non-member set (see ``balance_members``).

    shadow_frac: fraction of the pooled records each shadow trains on.
        0.5      -> original Carlini half split (independent coin flips; the exact
                    legacy code path, so old results reproduce bit-for-bit).
        "match"  -> the target's own training fraction n_train / n (0.8 here),
                    drawn as a stratified sample of exactly that size.
        float    -> any other fraction, stratified.
    null_perms: if > 0, also compute the tie-conditional label-permutation null
        for the low-FPR operating points (see ``permutation_null``) and report the
        excess TPR over it.
    return_scores: if True, the returned dict carries ``_scores`` -- per-record
        arrays (record index, member, true label, phi_target, LR score) for the
        *evaluated* set, so the analysis can be redone without rerunning LiRA.

    Returns a metrics dict (see ``attack_metrics``) plus diagnostics.
    """
    rng = np.random.default_rng(seed)

    X = np.vstack([view["X_train"], view["X_test"]]).astype(float)
    y = np.concatenate([view["y_train"], view["y_test"]]).astype(int)
    member = np.concatenate([
        np.ones(len(view["y_train"])), np.zeros(len(view["y_test"]))
    ]).astype(int)
    n = len(y)

    frac = resolve_shadow_frac(shadow_frac, len(view["y_train"]), n)
    legacy_half = isinstance(shadow_frac, (int, float)) and float(shadow_frac) == 0.5

    # ----- train shadows on real data splits; record confidences & membership
    phi = np.full((n_shadow, n), np.nan)        # phi[i, j] = shadow i's logit conf on j
    incl = np.zeros((n_shadow, n), dtype=bool)  # incl[i, j] = j was in shadow i's train set
    n_ok = 0
    for i in range(n_shadow):
        if legacy_half:
            # Original design, kept bit-for-bit so earlier results reproduce:
            # independent coin flips, ~n/2 records per shadow.
            mask = rng.random(n) < 0.5
        else:
            mask = stratified_mask(y, frac, rng)
        if len(np.unique(y[mask])) < 2:         # degenerate split — guarantee 2 classes
            for c in np.unique(y):
                mask[rng.choice(np.where(y == c)[0])] = True
        shadow = make_shadow()
        try:
            shadow.fit(X[mask], y[mask])
            phi[i] = logit_conf(shadow.predict_proba(X), y)
            incl[i] = mask
            n_ok += 1
        except Exception:
            continue  # a single failed shadow shouldn't sink the run

    if n_ok < 2:
        return {"error": f"only {n_ok} shadow(s) trained"}

    mu_in, mu_out, sd_in, sd_out = calibrate_shadows(phi, incl)

    # ----- target confidence on every record, and its likelihood-ratio score
    phi_t = logit_conf(target.predict_proba(X), y)
    score = lira_score(phi_t, mu_in, mu_out, sd_in, sd_out, online=online)

    # ----- diagnostics on how well each record's IN/OUT distributions are populated
    ok_rows = np.isfinite(phi).all(axis=1)
    n_in = incl[ok_rows].sum(axis=0)
    n_out = (~incl[ok_rows]).sum(axis=0)
    shadow_sizes = incl[ok_rows].sum(axis=1)

    record_index = np.arange(n)
    phi_eval = phi_t
    y_eval = y
    if balance:
        sel = balance_members(member, record_index.astype(float), seed=seed)[1]
        sel = sel.astype(int)
        member, score = member[sel], score[sel]
        record_index, phi_eval, y_eval = record_index[sel], phi_t[sel], y[sel]

    metrics = attack_metrics(member, score)
    metrics.update({
        "n_shadow_trained": int(n_ok),
        "online": bool(online),
        "balanced": bool(balance),
        "sd_in": sd_in,
        "sd_out": sd_out,
        "shadow_frac": float(frac),
        "shadow_design": "legacy_half_coinflip" if legacy_half else "stratified_fixed_size",
        "shadow_train_size_mean": float(np.mean(shadow_sizes)),
        "target_train_size": int(len(view["y_train"])),
        "min_in_shadows": int(n_in.min()),
        "min_out_shadows": int(n_out.min()),
        "median_out_shadows": float(np.median(n_out)),
        "n_records_no_in": int((n_in == 0).sum()),
        "n_records_no_out": int((n_out == 0).sum()),
    })
    if null_perms and "error" not in metrics:
        null = permutation_null(member, score, n_perm=null_perms, seed=seed)
        metrics.update(null)
        for label in LOW_FPR_POINTS:
            metrics[f"tpr_at_{label}_excess"] = (
                metrics[f"tpr_at_{label}"] - null[f"tpr_at_{label}_null_mean"]
            )
    if return_scores:
        metrics["_scores"] = {
            "record_index": record_index.astype(np.int32),
            "member": member.astype(np.int8),
            "y": y_eval.astype(np.int16),
            "phi_target": phi_eval.astype(np.float32),
            "score": score.astype(np.float32),
        }
    return metrics
