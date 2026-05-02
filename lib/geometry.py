"""
lib/geometry.py — Representational geometry utilities.

Pure numpy/scipy. No plotting, no IO.
"""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np
from scipy.spatial.distance import cosine
from sklearn.metrics import silhouette_score


def pairwise_centroid_distances(
    groups: dict[str, np.ndarray],
) -> dict[tuple[str, str], float]:
    """
    Compute pairwise cosine distances between group centroids.

    Args:
        groups: dict mapping group_name -> [n_samples, d_model] activations

    Returns:
        dict mapping (name1, name2) -> cosine distance (0=identical, 1=orthogonal, 2=opposite)
    """
    names = sorted(groups.keys())
    result: dict[tuple[str, str], float] = {}
    for i, n1 in enumerate(names):
        for n2 in names[i + 1:]:
            c1 = groups[n1].mean(axis=0)
            c2 = groups[n2].mean(axis=0)
            result[(n1, n2)] = float(cosine(c1, c2))
    return result


def pairwise_centroid_sweep(
    groups: dict[str, np.ndarray],
    layers: list[int],
) -> list[dict]:
    """
    Run pairwise centroid distance computation across layers.

    Args:
        groups: dict mapping group_name -> [n_samples, n_layers, d_model]
        layers: list of layer indices to include

    Returns:
        list of dicts with keys: layer, pair, distance
    """
    rows = []
    for layer in layers:
        layer_groups = {name: acts[:, layer, :] for name, acts in groups.items()}
        dists = pairwise_centroid_distances(layer_groups)
        for (n1, n2), dist in dists.items():
            rows.append({"layer": layer, "pair": f"{n1}_vs_{n2}", "distance": dist})
    return rows


def silhouette_scores(
    X: np.ndarray,
    labels: np.ndarray,
) -> float:
    """
    Compute mean silhouette score for a labeled activation set.

    Args:
        X: [n_samples, d_model] activations
        labels: [n_samples] integer cluster labels

    Returns:
        mean silhouette coefficient (higher = better separation)
    """
    n_classes = len(np.unique(labels))
    if n_classes < 2 or len(X) < n_classes + 1:
        return 0.0
    return float(silhouette_score(X, labels))


def matched_pair_consistency(
    X_pos: np.ndarray,
    X_neg: np.ndarray,
) -> float:
    """
    Measure consistency of the matched-pair difference direction.

    Computes the mean cosine similarity of each pair's difference vector
    to the mean difference direction. A value near 1 means all pairs
    shift in the same representational direction.

    Args:
        X_pos: [n_pairs, d_model] positive activations
        X_neg: [n_pairs, d_model] matched negative activations

    Returns:
        mean cosine similarity to mean direction (range: -1 to 1)
    """
    diffs = X_pos - X_neg  # [n_pairs, d_model]
    mean_diff = diffs.mean(axis=0)
    norm_mean = np.linalg.norm(mean_diff)
    if norm_mean < 1e-10:
        return 0.0
    mean_dir = mean_diff / norm_mean

    norms = np.linalg.norm(diffs, axis=1, keepdims=True)
    safe_norms = np.where(norms < 1e-10, 1.0, norms)
    unit_diffs = diffs / safe_norms

    return float(np.mean(unit_diffs @ mean_dir))


def permutation_test(
    X: np.ndarray,
    labels: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_permutations: int = 1000,
    random_state: int = 42,
) -> tuple[float, float]:
    """
    Permutation test for a geometry metric.

    Args:
        X: [n_samples, d_model] activations
        labels: [n_samples] integer labels
        metric_fn: callable(X, labels) -> float. Called on real and shuffled data.
        n_permutations: number of permutations
        random_state: random seed

    Returns:
        (observed_stat, p_value) where p_value = fraction of permutations >= observed
    """
    rng = np.random.default_rng(random_state)
    observed = metric_fn(X, labels)

    null_dist = []
    for _ in range(n_permutations):
        shuffled = rng.permutation(labels)
        null_dist.append(metric_fn(X, shuffled))

    null_dist_arr = np.array(null_dist)
    p_value = float(np.mean(null_dist_arr >= observed))
    return observed, p_value
