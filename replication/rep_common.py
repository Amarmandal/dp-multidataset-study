"""Shared pieces of the replication study.

The main benchmark audits one exported target per configuration on one fixed
80/20 split (``random_state=42``). This package tests whether the observed
ordering survives retraining. This package retrains a few pre-specified cases
on several stratified splits x several target seeds, at epsilon = 1 and the
matched non-private baseline, and audits every resulting target with the
matched-design LiRA (``Attack/LiRA/lira.py``).

Everything here *mirrors* the training notebooks rather than replacing them:
hyperparameters, preprocessing, the LR/SVM unit-L2 row projection, the DP-SVM
{-1,+1} label mapping, the DP-SGD recipe and the seed convention
(``seed = 10 * run + 42``) are copied from the STD_/DP_ notebooks. The
notebook artifacts under ``<DATASET>/<FAMILY>/output/model/`` are never read
for training and never written.
"""

from __future__ import annotations

import os
import pickle
import sys
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, ".."))
SHOKRI_DIR = os.path.join(REPO, "Attack", "MIA_Shokri")
LIRA_DIR = os.path.join(REPO, "Attack", "LiRA")
for _p in (REPO, SHOKRI_DIR, LIRA_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import exported_models as em  # noqa: E402

ARTIFACTS = os.path.join(HERE, "artifacts")   # trained replication targets (gitignored)
RESULTS = os.path.join(HERE, "results")       # CSV outputs (tracked)
FIGURES = os.path.join(HERE, "figures")

ORIGINAL_SPLIT_SEED = 42      # the split every notebook uses
DEFAULT_SPLIT_SEEDS = (42, 43, 44)
DEFAULT_TARGET_SEEDS = (42, 52, 62)   # runs 0, 1, 2 under seed = 10 * run + 42
DEFAULT_EPSILON = 1.0

# Pre-specified cases, chosen in advance from the *baseline* results only (no replication outcome was seen):
#   GALLSTONE:RF   largest reported baseline -> residual reduction
#   BCP:SVM        Breast Cancer family with the highest baseline TPR@1% FPR
#   DIABETES:SVM   largest non-member pool and a detectable baseline
#   GALLSTONE:DNN  exercises the DP-matched DP-SGD shadows across splits
# ``runs`` = LiRA shadow reseeds per target; ``n_shadow`` per run.
CASES = {
    "GALLSTONE:RF": {"runs": 5, "n_shadow": 64},
    "BCP:SVM": {"runs": 5, "n_shadow": 64},
    "DIABETES:SVM": {"runs": 3, "n_shadow": 32},   # RBF-SVM shadows on 56k rows
    "GALLSTONE:DNN": {"runs": 5, "n_shadow": 64},
}

# Seed of the *exported* standard model, used only by --check-exports.
# STD_DNN notebooks export after the run loop (the last run); BCP STD_SVM also
# exports after its 30-run loop; every other STD export is run 0 / seed 42.
_STD_DNN_RUNS = {"GALLSTONE": 30, "BCP": 30, "CANCER_RISK": 30,
                 "DIABETES": 10, "KIDNEY_STONE": 10, "LUNG_CANCER": 10}


def exported_standard_seed(dataset, family):
    if family == "DNN":
        return 10 * (_STD_DNN_RUNS.get(dataset, 1) - 1) + 42
    if family == "SVM" and dataset == "BCP":
        return 10 * 29 + 42
    return 42


def parse_case(case):
    ds, fam = case.split(":")
    if fam not in em.MODEL_FAMILIES:
        raise ValueError(f"unknown family in case {case!r}")
    return ds, fam


def eps_tag(variant, epsilon):
    return "std" if variant == "standard" else f"dp_eps{float(epsilon):g}"


# --------------------------------------------------------------------------- #
# Splits
# --------------------------------------------------------------------------- #
def load_processed(dataset):
    with open(os.path.join(REPO, dataset, "data", "processed_data.pkl"), "rb") as f:
        return pickle.load(f)


def make_split(dataset, split_seed):
    """Return the train/test split for ``split_seed`` in the notebooks' format.

    split_seed == 42 returns the stored ``processed_data.pkl`` arrays unchanged,
    so seed 42 *is* the benchmark split. Any other seed:

      1. undoes the stored MinMax scaling (``scaler.inverse_transform``) to get
         the cleaned, encoded features of every record -- this reuses each
         dataset's own cleaning in data_preprocessor.ipynb instead of
         re-implementing six notebooks;
      2. re-splits all records 80/20, stratified, with ``random_state=split_seed``;
      3. fits a fresh ``MinMaxScaler(feature_range=(-1, 1))`` on the new training
         part only (default ``clip=False``, as in the notebooks) and transforms
         both parts. The DP bounds stay the data-independent [-1, 1] box.
    """
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import MinMaxScaler

    d = load_processed(dataset)
    y_train = np.asarray(d["y_train"]).ravel().astype(int)
    y_test = np.asarray(d["y_test"]).ravel().astype(int)
    n_classes = int(d.get("n_classes", len(np.unique(y_train))))
    n_features = np.asarray(d["X_train"]).shape[1]
    bounds = (np.full(n_features, -1.0), np.full(n_features, 1.0))

    if int(split_seed) == ORIGINAL_SPLIT_SEED:
        X_train = np.asarray(d["X_train"], float)
        X_test = np.asarray(d["X_test"], float)
    else:
        scaler = d["scaler"]
        X_raw = scaler.inverse_transform(
            np.vstack([np.asarray(d["X_train"], float), np.asarray(d["X_test"], float)])
        )
        y_all = np.concatenate([y_train, y_test])
        Xtr_raw, Xte_raw, y_train, y_test = train_test_split(
            X_raw, y_all, test_size=0.2, random_state=int(split_seed), stratify=y_all
        )
        new_scaler = MinMaxScaler(feature_range=(-1, 1))
        X_train = new_scaler.fit_transform(Xtr_raw)
        X_test = new_scaler.transform(Xte_raw)

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": np.asarray(y_train).astype(int),
        "y_test": np.asarray(y_test).astype(int),
        "n_classes": n_classes,
        "bounds": bounds,
        "split_seed": int(split_seed),
    }


# --------------------------------------------------------------------------- #
# Training, mirroring the STD_/DP_ notebooks
# --------------------------------------------------------------------------- #
def _dnn_cfg(dataset, variant):
    kw = em._dnn_shadow_kwargs(dataset, variant)
    return kw  # hidden, lr, dropout, epochs, batch_size (None -> DP rule)


def _train_dnn(dataset, variant, X, y, n_classes, seed, epsilon=None):
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    cfg = _dnn_cfg(dataset, variant)
    torch.manual_seed(seed)
    np.random.seed(seed)
    Xt = torch.tensor(np.asarray(X), dtype=torch.float32)
    yt = torch.tensor(np.asarray(y), dtype=torch.long)
    n = len(yt)
    if variant == "standard":
        batch = cfg["batch_size"] or min(256, max(16, n // 8))
    else:
        batch = min(256, max(16, n // 8))
    loader = DataLoader(TensorDataset(Xt, yt), batch_size=batch, shuffle=True)
    net = em.ShadowMLP(X.shape[1], list(cfg["hidden"]), n_classes, cfg["dropout"])
    opt = torch.optim.Adam(net.parameters(), lr=cfg["lr"])
    loss_fn = nn.CrossEntropyLoss()
    noise = None
    if variant != "standard":
        from opacus import PrivacyEngine
        from opacus.validators import ModuleValidator

        net = ModuleValidator.fix(net)
        opt = torch.optim.Adam(net.parameters(), lr=cfg["lr"])
        priv = em._dp_dnn_privacy_kwargs(dataset)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            net, opt, loader = PrivacyEngine().make_private_with_epsilon(
                module=net, optimizer=opt, data_loader=loader,
                target_epsilon=float(epsilon), target_delta=priv["delta"],
                epochs=cfg["epochs"], max_grad_norm=priv["max_grad_norm"],
            )
        if isinstance(opt.noise_multiplier, list):
            opt.noise_multiplier = opt.noise_multiplier[0]
        noise = float(opt.noise_multiplier)
    net.train()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(cfg["epochs"]):
            for xb, yb in loader:
                if len(xb) == 0:
                    continue
                opt.zero_grad()
                loss_fn(net(xb), yb).backward()
                opt.step()
    net.eval()
    net = getattr(net, "_module", net)
    return {
        "kind": "dnn",
        "state_dict": {k: v.detach().cpu() for k, v in net.state_dict().items()},
        "config": {
            "input_size": int(X.shape[1]),
            "hidden": list(cfg["hidden"]),
            "n_classes": int(n_classes),
            "dropout": float(cfg["dropout"]),
            "epochs": int(cfg["epochs"]),
            "batch_size": int(batch),
            "noise_multiplier": noise,
        },
    }


def train_target(dataset, family, variant, split, seed, epsilon=None):
    """Train one target exactly as the notebooks do. Returns a picklable object."""
    from diffprivlib.accountant import BudgetAccountant
    from diffprivlib.models import GaussianNB as DPGaussianNB
    from diffprivlib.models import LogisticRegression as DPLogReg
    from diffprivlib.models import RandomForestClassifier as DPRandomForest
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import GaussianNB
    from sklearn.svm import SVC

    from common_svm import DifferentiallyPrivateSVM, DPSVMOneVsRest

    view, lo, hi = em.family_dataview(family, split, *split["bounds"])
    X, y = view["X_train"], view["y_train"]
    n_classes = split["n_classes"]
    multiclass = n_classes > 2
    seed = int(seed)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if family == "LR":
            if variant == "standard":
                kw = {"multi_class": "multinomial"} if multiclass else {}
                return LogisticRegression(
                    max_iter=1000, random_state=seed, solver="lbfgs", **kw
                ).fit(X, y)
            kw = {"multi_class": "ovr"} if multiclass else {}
            return DPLogReg(
                epsilon=epsilon, max_iter=1000, random_state=seed, data_norm=1.0,
                accountant=BudgetAccountant(), **kw
            ).fit(X, y)

        if family == "RF":
            # n_jobs=1 gives the same trees as the notebooks' n_jobs=-1 (tree
            # seeds are drawn up front) and a deterministic predict_proba.
            if variant == "standard":
                return RandomForestClassifier(
                    n_estimators=20, max_depth=4, random_state=seed, n_jobs=1
                ).fit(X, y)
            return DPRandomForest(
                n_estimators=20, epsilon=epsilon, random_state=seed, n_jobs=1,
                max_depth=4, bounds=(lo, hi), accountant=BudgetAccountant(),
            ).fit(X, y)

        if family == "GNB":
            if variant == "standard":
                return GaussianNB().fit(X, y)
            # The DP_GNB notebooks construct the model without random_state, so
            # diffprivlib draws from the operating system's secure generator and
            # a notebook run cannot be repeated exactly. Passing the seed here
            # makes retrained targets reproducible.
            return DPGaussianNB(
                epsilon=epsilon, bounds=(lo, hi), random_state=seed,
                accountant=BudgetAccountant(),
            ).fit(X, y)

        if family == "SVM":
            if variant == "standard":
                # probability=True in the notebooks only adds a Platt head fitted
                # by internal CV; decision_function / predict are unchanged and
                # the attacks never read it, so it is skipped here (5x faster).
                return SVC(kernel="rbf", C=1.0, gamma="scale", random_state=seed).fit(X, y)
            if multiclass:
                return DPSVMOneVsRest(
                    epsilon=epsilon, Lambda=0.01, h=0.5, fit_intercept=False,
                    normalize=True, random_state=seed,
                ).fit(X, y)
            m = DifferentiallyPrivateSVM(
                epsilon=epsilon, Lambda=0.01, h=0.5, fit_intercept=False,
                normalize=True, random_state=seed,
            )
            return m.fit(X, 2 * y - 1)

        if family == "DNN":
            return _train_dnn(dataset, variant, X, y, n_classes, seed, epsilon)

    raise ValueError(family)


def wrap_target(family, model, n_classes):
    """Give a trained target the ``predict_proba`` head the attacks expect."""
    if family == "SVM":
        return em._SVMProba(model, n_classes)
    if family == "DNN":
        import torch

        cfg = model["config"]
        net = em.ShadowMLP(cfg["input_size"], cfg["hidden"], cfg["n_classes"], cfg["dropout"])
        net.load_state_dict(model["state_dict"])
        net.eval()
        return em._TorchProba(net, n_classes)
    return model


def test_accuracy(family, wrapped, split):
    view, _, _ = em.family_dataview(family, split, *split["bounds"])
    pred = np.asarray(wrapped.predict_proba(view["X_test"])).argmax(1)
    return float(np.mean(pred == view["y_test"]))


# --------------------------------------------------------------------------- #
# Artifact paths
# --------------------------------------------------------------------------- #
def case_dir(dataset, family):
    return os.path.join(ARTIFACTS, f"{dataset}_{family}")


def split_path(dataset, family, split_seed):
    return os.path.join(case_dir(dataset, family), f"split{split_seed}", "split.pkl")


def model_file(dataset, family, split_seed, variant, epsilon, seed):
    return os.path.join(
        case_dir(dataset, family), f"split{split_seed}",
        f"{eps_tag(variant, epsilon)}_seed{seed}.pkl",
    )


def save_pickle(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".part"
    with open(tmp, "wb") as f:
        pickle.dump(obj, f)
    os.replace(tmp, path)


def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)
