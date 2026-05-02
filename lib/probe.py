"""
lib/probe.py — Linear probing utilities.

All probes use LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs").
All probes report AUROC (never accuracy).
No plotting, no IO.
"""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler


def _make_clf() -> LogisticRegression:
    return LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs")


def probe_binary(
    X_pos: np.ndarray,
    X_neg: np.ndarray,
    n_splits: int = 5,
    z_norm: bool = True,
    random_state: int = 42,
) -> float:
    """
    Cross-validated binary AUROC probe.

    Args:
        X_pos: [n_pos, d_model] activations for positive class
        X_neg: [n_neg, d_model] activations for negative class
        n_splits: number of stratified CV folds
        z_norm: whether to z-normalize per fold
        random_state: random seed for reproducibility

    Returns:
        mean AUROC across folds
    """
    X = np.concatenate([X_pos, X_neg], axis=0)
    y = np.array([1] * len(X_pos) + [0] * len(X_neg))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    aurocs = []
    for train_idx, test_idx in skf.split(X, y):
        X_tr, X_te = X[train_idx], X[test_idx]
        y_tr, y_te = y[train_idx], y[test_idx]
        if z_norm:
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X_tr)
            X_te = scaler.transform(X_te)
        clf = _make_clf()
        clf.fit(X_tr, y_tr)
        proba = clf.predict_proba(X_te)[:, 1]
        aurocs.append(roc_auc_score(y_te, proba))
    return float(np.mean(aurocs))


def probe_multiclass(
    X: np.ndarray,
    y: np.ndarray,
    n_splits: int = 5,
    z_norm: bool = True,
    random_state: int = 42,
) -> float:
    """
    Cross-validated multiclass AUROC probe (OVR macro).

    Args:
        X: [n_samples, d_model] activations
        y: [n_samples] integer class labels
        n_splits: number of stratified CV folds
        z_norm: whether to z-normalize per fold
        random_state: random seed

    Returns:
        mean macro AUROC across folds
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    aurocs = []
    for train_idx, test_idx in skf.split(X, y):
        X_tr, X_te = X[train_idx], X[test_idx]
        y_tr, y_te = y[train_idx], y[test_idx]
        if z_norm:
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X_tr)
            X_te = scaler.transform(X_te)
        clf = _make_clf()
        clf.fit(X_tr, y_tr)
        proba = clf.predict_proba(X_te)
        auroc = roc_auc_score(y_te, proba, multi_class="ovr", average="macro",
                              labels=clf.classes_)
        aurocs.append(auroc)
    return float(np.mean(aurocs))


def probe_transfer(
    X_train: np.ndarray,
    y_train,
    X_test: np.ndarray,
    y_test,
    z_norm: bool = True,
    multiclass: bool = False,
) -> float:
    """
    Train-test transfer probe (no cross-validation).

    y_train and y_test can be integer arrays OR string label lists.
    If strings, labels are encoded jointly so class indices align across sets —
    this is the correct approach when train/test come from different stimulus sets
    that were encoded independently.

    Args:
        X_train, y_train: training activations and labels
        X_test, y_test: test activations and labels
        z_norm: whether to z-normalize (fit on train, transform both)
        multiclass: if True, force OVR macro AUROC; auto-detected if >2 classes

    Returns:
        AUROC on test set
    """
    # Joint encoding if string labels passed
    y_train_arr = np.asarray(y_train)
    y_test_arr = np.asarray(y_test)
    if y_train_arr.dtype.kind in ("U", "S", "O"):  # string/object dtype
        all_labels = sorted(set(y_train_arr.tolist()) | set(y_test_arr.tolist()))
        label_map = {l: i for i, l in enumerate(all_labels)}
        y_train_arr = np.array([label_map[l] for l in y_train_arr])
        y_test_arr = np.array([label_map[l] for l in y_test_arr])

    if z_norm:
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)
    clf = _make_clf()
    clf.fit(X_train, y_train_arr)
    proba = clf.predict_proba(X_test)
    if multiclass or len(clf.classes_) > 2:
        # Restrict to classes that appear in y_test — avoids NaN when train has
        # classes absent from test (e.g. "neutral" in Set A but not Set B_clin).
        test_labels = np.unique(y_test_arr)
        shared = np.array([c for c in clf.classes_ if c in test_labels])
        if len(shared) < 2:
            return float("nan")
        col_idx = [int(np.where(clf.classes_ == c)[0][0]) for c in shared]
        proba_shared = proba[:, col_idx]
        proba_shared = proba_shared / proba_shared.sum(axis=1, keepdims=True)
        return float(roc_auc_score(y_test_arr, proba_shared, multi_class="ovr",
                                   average="macro", labels=shared))
    else:
        return float(roc_auc_score(y_test_arr, proba[:, 1]))


def probe_sweep(
    activations: np.ndarray,
    labels: np.ndarray,
    probe_fn: Callable[[np.ndarray, np.ndarray], float],
    layers: Optional[list[int]] = None,
    **probe_kwargs,
) -> dict[int, float]:
    """
    Run a probe function across all (or selected) layers.

    The probe_fn must accept (X, y, **kwargs) where X is [n_samples, d_model]
    and y is [n_samples] labels. Use a lambda to adapt binary probes:

        probe_sweep(acts, labels, lambda X, y, **kw: probe_binary(
            X[y==1], X[y==0], **kw), layers=[10, 20])

    Args:
        activations: [n_samples, n_layers, d_model]
        labels: [n_samples] integer labels
        probe_fn: callable(X_layer, labels, **probe_kwargs) -> float
        layers: list of layer indices to probe; None = all layers
        **probe_kwargs: passed through to probe_fn

    Returns:
        dict mapping layer_index -> AUROC
    """
    n_layers = activations.shape[1]
    if layers is None:
        layers = list(range(n_layers))
    results: dict[int, float] = {}
    for layer in layers:
        X_layer = activations[:, layer, :]
        results[layer] = probe_fn(X_layer, labels, **probe_kwargs)
    return results


def matched_pair_diff_probe(
    X_pos: np.ndarray,
    X_neg: np.ndarray,
    y: np.ndarray,
    n_splits: int = 5,
    z_norm: bool = True,
    multiclass: bool = False,
) -> float:
    """
    Probe on matched-pair difference vectors.

    Computes diff = X_pos - X_neg and probes whether the label y
    is recoverable from the difference. Useful for testing whether
    the direction of change carries label information.

    Args:
        X_pos: [n_pairs, d_model] positive activations
        X_neg: [n_pairs, d_model] matched negative activations
        y: [n_pairs] integer labels (binary 0/1 or multiclass)
        n_splits: CV folds
        z_norm: whether to z-normalize
        multiclass: force multiclass AUROC; auto-detected if y has >2 classes

    Returns:
        mean AUROC across folds
    """
    diffs = X_pos - X_neg
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    aurocs = []
    for train_idx, test_idx in skf.split(diffs, y):
        X_tr, X_te = diffs[train_idx], diffs[test_idx]
        y_tr, y_te = y[train_idx], y[test_idx]
        if z_norm:
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X_tr)
            X_te = scaler.transform(X_te)
        clf = _make_clf()
        clf.fit(X_tr, y_tr)
        proba = clf.predict_proba(X_te)
        if multiclass or len(clf.classes_) > 2:
            aurocs.append(roc_auc_score(y_te, proba, multi_class="ovr", average="macro",
                                        labels=clf.classes_))
        else:
            aurocs.append(roc_auc_score(y_te, proba[:, 1]))
    return float(np.mean(aurocs))


# ── Fixed-probe utilities ────────────────────────────────────────────────────

class FixedProbe:
    """A trained probe that can be evaluated on new data without retraining.

    Stores the fitted classifier and scaler so that post-ablation activations
    can be evaluated with the exact same decision boundary learned from
    baseline (unablated) activations.
    """

    def __init__(self, clf, scaler, is_binary: bool, classes):
        self.clf = clf
        self.scaler = scaler
        self.is_binary = is_binary
        self.classes = classes

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> float:
        """Evaluate AUROC on new data using the frozen probe."""
        if self.scaler is not None:
            X = self.scaler.transform(X)
        proba = self.clf.predict_proba(X)
        if self.is_binary:
            return float(roc_auc_score(y, proba[:, 1]))
        else:
            # Restrict to classes present in y
            test_labels = np.unique(y)
            shared = np.array([c for c in self.classes if c in test_labels])
            if len(shared) < 2:
                return float("nan")
            col_idx = [int(np.where(self.classes == c)[0][0]) for c in shared]
            proba_shared = proba[:, col_idx]
            proba_shared = proba_shared / proba_shared.sum(axis=1, keepdims=True)
            return float(roc_auc_score(
                y, proba_shared, multi_class="ovr", average="macro", labels=shared
            ))


def train_fixed_binary_probe(
    X_pos: np.ndarray,
    X_neg: np.ndarray,
    z_norm: bool = True,
) -> FixedProbe:
    """
    Train a binary probe on the full dataset (no CV). Returns a FixedProbe
    that can be evaluated on post-ablation data.

    Args:
        X_pos: [n_pos, d_model] positive class activations
        X_neg: [n_neg, d_model] negative class activations
        z_norm: whether to z-normalize

    Returns:
        FixedProbe instance
    """
    X = np.concatenate([X_pos, X_neg], axis=0)
    y = np.array([1] * len(X_pos) + [0] * len(X_neg))
    scaler = None
    if z_norm:
        scaler = StandardScaler()
        X = scaler.fit_transform(X)
    clf = _make_clf()
    clf.fit(X, y)
    return FixedProbe(clf, scaler, is_binary=True, classes=clf.classes_)


def train_fixed_multiclass_probe(
    X: np.ndarray,
    y: np.ndarray,
    z_norm: bool = True,
) -> FixedProbe:
    """
    Train a multiclass probe on the full dataset (no CV). Returns a FixedProbe.

    Args:
        X: [n_samples, d_model] activations
        y: [n_samples] integer class labels
        z_norm: whether to z-normalize

    Returns:
        FixedProbe instance
    """
    scaler = None
    if z_norm:
        scaler = StandardScaler()
        X = scaler.fit_transform(X)
    clf = _make_clf()
    clf.fit(X, y)
    return FixedProbe(clf, scaler, is_binary=False, classes=clf.classes_)
