"""
lib/pca_ablation.py — PCA-based subspace analysis and multi-direction ablation.

Computes principal components of the affect subspace (B_clin − B_neut) and
provides utilities for projecting out top-k components during forward passes.

No plotting, no IO.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from sklearn.decomposition import PCA


def compute_affect_pca(
    h_pos: np.ndarray,
    h_neg: np.ndarray,
    n_components: int | None = None,
    center: bool = True,
) -> dict:
    """
    PCA on the affect subspace defined by positive vs negative activations.

    Fits PCA on the centered difference: each sample's deviation from the
    grand mean, restricted to positive (emotional) samples. This captures
    the directions of maximal variance in the affect-carrying subspace.

    Args:
        h_pos: [n_pos, d_model] activations for emotional stimuli
        h_neg: [n_neg, d_model] activations for neutral stimuli
        n_components: number of PCs to retain. None = min(n_pos, d_model).
        center: if True, subtract the grand mean (pos+neg) before PCA.
                This isolates affect-specific variance from shared baseline.

    Returns:
        dict with:
            "components": [n_components, d_model] principal components (unit vectors)
            "explained_variance": [n_components] eigenvalues
            "explained_variance_ratio": [n_components] fraction of total variance
            "cumulative_variance_ratio": [n_components] cumulative fraction
            "mean_diff": [d_model] mean(pos) - mean(neg), normalized (= d_detect)
            "mean_diff_raw": [d_model] unnormalized mean difference
            "cosine_pc1_vs_mean_diff": float — alignment between PC1 and d_detect
    """
    h_pos = np.asarray(h_pos, dtype=np.float32)
    h_neg = np.asarray(h_neg, dtype=np.float32)

    # Grand mean across both groups
    grand_mean = np.concatenate([h_pos, h_neg], axis=0).mean(axis=0)

    # Center on grand mean, then PCA on pos samples only
    # (pos samples carry the affect signal; neg is baseline)
    if center:
        X = h_pos - grand_mean
    else:
        X = h_pos.copy()

    if n_components is None:
        n_components = min(X.shape[0], X.shape[1])

    pca = PCA(n_components=n_components, random_state=42)
    pca.fit(X)

    components = pca.components_  # [n_components, d_model]
    ev = pca.explained_variance_
    evr = pca.explained_variance_ratio_
    cumvar = np.cumsum(evr)

    # Mean difference direction (same as d_detect from Phase 11)
    mean_diff_raw = h_pos.mean(axis=0) - h_neg.mean(axis=0)
    norm = np.linalg.norm(mean_diff_raw)
    mean_diff = mean_diff_raw / norm if norm > 1e-8 else mean_diff_raw

    # Alignment: how much of d_detect is captured by PC1?
    cosine_pc1 = float(np.abs(np.dot(components[0], mean_diff)))

    return {
        "components": components,
        "explained_variance": ev,
        "explained_variance_ratio": evr,
        "cumulative_variance_ratio": cumvar,
        "mean_diff": mean_diff,
        "mean_diff_raw": mean_diff_raw,
        "cosine_pc1_vs_mean_diff": cosine_pc1,
    }


def project_onto_subspace(
    h: np.ndarray,
    components: np.ndarray,
) -> np.ndarray:
    """
    Project activations onto the subspace spanned by components.

    Args:
        h: [n, d_model] activations
        components: [k, d_model] orthonormal basis vectors

    Returns:
        [n, d_model] projections (component of h lying in the subspace)
    """
    # coeffs: [n, k] = h @ components.T
    coeffs = h @ components.T
    # projection: [n, d_model] = coeffs @ components
    return coeffs @ components


def ablate_subspace(
    h: np.ndarray,
    components: np.ndarray,
    alpha: float = 1.0,
) -> np.ndarray:
    """
    Remove the top-k subspace from activations (numpy, CPU).

    h' = h - alpha * proj_subspace(h)

    Args:
        h: [n, d_model] activations
        components: [k, d_model] orthonormal basis vectors to ablate
        alpha: ablation strength (1.0 = full removal)

    Returns:
        [n, d_model] ablated activations
    """
    proj = project_onto_subspace(h, components)
    return h - alpha * proj


def ablate_subspace_torch(h, components_tensor, alpha=1.0):
    """
    Remove top-k subspace from activations (torch, GPU, for use in hooks).

    Args:
        h: [batch, seq, d_model] torch tensor on device
        components_tensor: [k, d_model] torch tensor on same device (orthonormal)
        alpha: ablation strength

    Returns:
        [batch, seq, d_model] ablated activations
    """
    # components_tensor may need dtype cast to match h
    C = components_tensor.to(dtype=h.dtype)  # [k, d_model]
    # coeffs: [batch, seq, k]
    coeffs = h @ C.T
    # proj: [batch, seq, d_model]
    proj = coeffs @ C
    return h - alpha * proj


def compute_difference_pca(
    h_pos: np.ndarray,
    h_neg: np.ndarray,
    n_components: int | None = None,
) -> dict:
    """
    PCA on matched-pair difference vectors: h_pos[i] - h_neg[i].

    Unlike compute_affect_pca (which captures within-class variance of
    emotional stimuli), this captures the directions along which
    emotional-vs-neutral *differences* vary most. These are the directions
    that actually carry detection-relevant information.

    Args:
        h_pos: [n_pairs, d_model] emotional activations (matched order)
        h_neg: [n_pairs, d_model] neutral activations (matched order)
        n_components: number of PCs to retain. None = min(n_pairs, d_model).

    Returns:
        dict with:
            "components": [n_components, d_model] principal components (unit vectors)
            "explained_variance": [n_components] eigenvalues
            "explained_variance_ratio": [n_components] fraction of total variance
            "cumulative_variance_ratio": [n_components] cumulative fraction
            "mean_diff": [d_model] mean of differences, normalized (= d_detect)
            "mean_diff_raw": [d_model] unnormalized mean difference
            "cosine_pc1_vs_mean_diff": float — alignment between PC1 and d_detect
            "diffs": [n_pairs, d_model] the difference vectors (for downstream use)
    """
    h_pos = np.asarray(h_pos, dtype=np.float32)
    h_neg = np.asarray(h_neg, dtype=np.float32)
    assert h_pos.shape == h_neg.shape, "h_pos and h_neg must be matched (same shape)"

    diffs = h_pos - h_neg  # [n_pairs, d_model]

    if n_components is None:
        n_components = min(diffs.shape[0], diffs.shape[1])

    # sklearn PCA centers by subtracting sample mean, so PC1 captures
    # the direction of maximum variance in (diffs - mean_diff).
    # But we also want the mean direction itself — it's d_detect.
    # We use PCA with centering=True (default) so components capture
    # variance around the mean difference, i.e., how detection varies
    # across stimulus pairs.
    pca = PCA(n_components=n_components, random_state=42)
    pca.fit(diffs)

    components = pca.components_  # [n_components, d_model]
    ev = pca.explained_variance_
    evr = pca.explained_variance_ratio_
    cumvar = np.cumsum(evr)

    mean_diff_raw = diffs.mean(axis=0)
    norm = np.linalg.norm(mean_diff_raw)
    mean_diff = mean_diff_raw / norm if norm > 1e-8 else mean_diff_raw

    cosine_pc1 = float(np.abs(np.dot(components[0], mean_diff)))

    return {
        "components": components,
        "explained_variance": ev,
        "explained_variance_ratio": evr,
        "cumulative_variance_ratio": cumvar,
        "mean_diff": mean_diff,
        "mean_diff_raw": mean_diff_raw,
        "cosine_pc1_vs_mean_diff": cosine_pc1,
        "diffs": diffs,
    }


def compute_combined_detection_subspace(
    h_pos: np.ndarray,
    h_neg: np.ndarray,
    n_components: int | None = None,
) -> dict:
    """
    Build the full detection subspace: d_detect + top-k PCs of difference variance.

    Returns an orthonormal basis that includes both the mean difference direction
    AND the principal components of variation around that mean. This is the
    maximally informative linear subspace for detection.

    The basis is constructed by:
    1. Start with d_detect (normalized mean difference)
    2. Add PCA components of the centered differences
    3. Gram-Schmidt orthogonalize to ensure orthonormality
    (In practice, PCA components from centered diffs are already orthogonal
    to d_detect because PCA centers by subtracting the mean.)

    Args:
        h_pos: [n_pairs, d_model] emotional activations (matched order)
        h_neg: [n_pairs, d_model] neutral activations (matched order)
        n_components: number of PCA components (total basis = 1 + n_components)

    Returns:
        dict with:
            "basis": [1 + n_components, d_model] orthonormal basis
            "d_detect": [d_model] the mean difference direction (basis[0])
            "pca_components": [n_components, d_model] variance components
            "explained_variance_ratio": [n_components] from PCA
            "cumulative_variance_ratio": [n_components]
            "cosine_pc1_vs_mean_diff": float
    """
    diff_pca = compute_difference_pca(h_pos, h_neg, n_components=n_components)

    d_detect = diff_pca["mean_diff"]  # [d_model], unit vector
    pca_comps = diff_pca["components"]  # [n_components, d_model]

    # PCA was fit on centered diffs, so components should already be
    # ~orthogonal to d_detect. Verify and enforce via Gram-Schmidt.
    basis = [d_detect]
    for comp in pca_comps:
        # Remove projection onto all existing basis vectors
        v = comp.copy()
        for b in basis:
            v = v - np.dot(v, b) * b
        norm = np.linalg.norm(v)
        if norm > 1e-8:
            basis.append(v / norm)

    basis = np.array(basis, dtype=np.float32)  # [1 + k', d_model]

    return {
        "basis": basis,
        "d_detect": d_detect,
        "pca_components": pca_comps,
        "explained_variance_ratio": diff_pca["explained_variance_ratio"],
        "cumulative_variance_ratio": diff_pca["cumulative_variance_ratio"],
        "cosine_pc1_vs_mean_diff": diff_pca["cosine_pc1_vs_mean_diff"],
    }


def cosine_alignment_matrix(
    components: np.ndarray,
    directions: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """
    Compute cosine similarity between each PC and a set of named directions.

    Useful for understanding what each PC "means" — e.g., how much PC1
    aligns with d_detect, PC2 with specific emotion directions, etc.

    Args:
        components: [k, d_model] principal components
        directions: {name: [d_model] unit vector}

    Returns:
        {name: [k] cosine similarities with each PC}
    """
    result = {}
    for name, d in directions.items():
        d = np.asarray(d, dtype=np.float32)
        d_norm = d / (np.linalg.norm(d) + 1e-8)
        # cosine = components @ d_norm (components are already unit vectors from PCA)
        cosines = components @ d_norm  # [k]
        result[name] = cosines
    return result
