"""
Stage 1 — Direction Extraction (22-Model Arsenal, Two Tiers)
============================================================
GPU required (<local-gpu-host>). Mac-side: write + smoke-test imports + push.

For each model:
  1. Forward pass on B_clinical + B_neutral (test+train, both splits).
     Last-token, all layers, no ablation hooks.
  2. Compute d_det per layer (binary mean-difference, unit-normalized).
  3. Compute d_cat_k per layer (one-vs-rest Plutchik mean-difference,
     d_det orthogonalized out + Gram-Schmidt within d_cat block).
  4. Compute random-9D and matched-variance-9D controls.
  5. Probe per layer (binary AUROC + 8-class AUROC) using train/test split
     on the freshly-extracted activations.
  6. Determine post-boundary layer index via stable-run logic
     (config.POST_BOUNDARY_*).
  7. Sanity checks:
     - within-d_cat-block cosine after GS ≈ 0
     - d_det · d_cat_k cosine after projection ≈ 0
     - if 007 cache exists: cosine(d_det_007, d_det_012) per layer
  8. Save:
     - activations/012_*/{name}_directions.npz
     - results/012_*/{name}_stage1.json (per-layer probes + diagnostics)

Pre-registered predictions (design.md §3 Stage 1, JOURNAL Entry 001):
  - post-boundary index ∈ [50%, 66%] relative depth in every model
  - d_det / d_cat block cosine < 0.15 (after the recipe; ≈ 0 by construction
    — non-zero would indicate a numerical bug)
  - base vs instruct of same checkpoint: post-boundary indices within 1–2
    layers; d_det cosine across base/instruct > 0.85

Run:
  # Default = local tier (8 cells, <local-gpu-host> 16 GB)
  uv run python stage1_directions.py
  # Cloud tier (14 cells, A100 80 GB)
  uv run python stage1_directions.py --tier cloud
  # Single model
  uv run python stage1_directions.py --model llama1b_base
  # Resume after partial run
  uv run python stage1_directions.py --skip-loaded

Compute (pessimistic):
  ~1 hr/model × 16 = ~16 GPU-hr; in practice 007 caches ran ~20 min/model.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np

EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_DIR))

from config import (
    ACT_DIR, ACT_DIR_007, CAT_BOUNDARY_MIN_RELATIVE_DEPTH,
    EMOTIONS, MODELS, MODELS_BY_NAME,
    POST_BOUNDARY_AUROC_FLOOR, POST_BOUNDARY_EXCLUDE_LAST_N,
    POST_BOUNDARY_STABLE_RUN, REPO_ROOT, RESULTS_DIR,
    SEED_DIRECTIONS, SEED_RANDOM_CONTROL, SPLIT_SEED,
    STAGE1_PREDICTIONS, TAK_TEMPLATE, TRAIN_FRACTION,
    models_for_tier,
)


# ── Pure-numpy helpers (mac-side smoke-testable) ─────────────────────

def _normalize(v: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Unit-normalize a [d_model] vector. Returns zero if norm < eps."""
    n = float(np.linalg.norm(v))
    if n < eps:
        return v.astype(np.float32)
    return (v / n).astype(np.float32)


def _gs_remove_per_layer(v: np.ndarray, basis: list[np.ndarray],
                         eps: float = 1e-8) -> np.ndarray:
    """
    Gram-Schmidt removal of a basis from v at a single layer.

    v: [d_model] (raw direction at this layer)
    basis: list of [d_model] vectors (each unit-norm; may not be mutually
           orthonormal — re-orthonormalized internally)

    Returns: [d_model] residual after subspace removal (NOT renormalized).
    """
    # Re-orthonormalize basis (defensive — caller may pass non-orthogonal vectors)
    Q: list[np.ndarray] = []
    for b in basis:
        bb = b.astype(np.float64)
        for q in Q:
            bb = bb - float(bb @ q) * q
        n = float(np.linalg.norm(bb))
        if n > eps:
            Q.append(bb / n)
    x = v.astype(np.float64)
    for q in Q:
        x = x - float(x @ q) * q
    return x.astype(np.float32)


def compute_d_det(h_clin_train: np.ndarray, h_neut_train: np.ndarray
                  ) -> np.ndarray:
    """
    Binary mean-difference direction per layer, unit-normalized.

    h_clin_train: [n_clin, n_layers, d_model]
    h_neut_train: [n_neut, n_layers, d_model]

    Returns: d_det [n_layers, d_model] float32.
    """
    n_layers = h_clin_train.shape[1]
    d_model = h_clin_train.shape[2]
    d_det = np.zeros((n_layers, d_model), dtype=np.float32)
    for layer in range(n_layers):
        diff = (h_clin_train[:, layer, :].mean(0)
                - h_neut_train[:, layer, :].mean(0))
        d_det[layer] = _normalize(diff)
    return d_det


def compute_d_cat_block(h_clin_train: np.ndarray, labels_train: list[str],
                        d_det: np.ndarray) -> tuple[np.ndarray, dict]:
    """
    Eight Plutchik one-vs-rest directions per layer, with d_det
    orthogonalized out and Gram-Schmidt applied within the d_cat block.

    Recipe (LOCKED, design.md §"Open decisions" item 3):
      For each emotion k in canonical order:
        raw_k = mean(emotion_k) − mean(other_emotions)
        proj_k = raw_k − project_onto([d_det, d_cat_0..k-1])
        d_cat_k = normalize(proj_k)

    h_clin_train: [n_clin, n_layers, d_model]
    labels_train: list[n_clin] of emotion strings
    d_det: [n_layers, d_model] (already unit-normalized)

    Returns:
      d_cat: [8, n_layers, d_model] in EMOTIONS order
      diagnostics: dict with raw_dcat_norms, residual_norms, raw_cosines_with_ddet
    """
    n_layers, d_model = d_det.shape
    d_cat = np.zeros((len(EMOTIONS), n_layers, d_model), dtype=np.float32)

    # Per-emotion sample indices
    emo_to_idx = {emo: [] for emo in EMOTIONS}
    for i, lab in enumerate(labels_train):
        if lab in emo_to_idx:
            emo_to_idx[lab].append(i)

    diagnostics: dict = {
        "raw_dcat_norms": np.zeros((len(EMOTIONS), n_layers), dtype=np.float32),
        "residual_norms": np.zeros((len(EMOTIONS), n_layers), dtype=np.float32),
        "raw_cosines_with_ddet": np.zeros((len(EMOTIONS), n_layers), dtype=np.float32),
        "samples_per_emotion": {emo: len(emo_to_idx[emo]) for emo in EMOTIONS},
    }

    for k, emo in enumerate(EMOTIONS):
        emo_idx = emo_to_idx[emo]
        other_idx = [i for i, lab in enumerate(labels_train)
                     if lab != emo and lab in emo_to_idx]
        if not emo_idx or not other_idx:
            print(f"    WARNING: d_cat_k[{emo}] has empty partition; "
                  f"emo={len(emo_idx)} other={len(other_idx)}")
            continue
        for layer in range(n_layers):
            raw = (h_clin_train[emo_idx, layer, :].mean(0)
                   - h_clin_train[other_idx, layer, :].mean(0))
            raw_norm = float(np.linalg.norm(raw))
            diagnostics["raw_dcat_norms"][k, layer] = raw_norm

            # Diagnostic: raw cosine with d_det BEFORE projection.
            # (Pre-registered: should be < 0.30 typical; if approaching 1.0,
            # the emotion contrast is collinear with the emotion-vs-neutral
            # contrast at this layer — informative either way.)
            if raw_norm > 1e-8:
                raw_unit = raw / raw_norm
                diagnostics["raw_cosines_with_ddet"][k, layer] = float(
                    abs(raw_unit @ d_det[layer])
                )

            # Build basis to project out: d_det + previously-derived d_cat_0..k-1
            basis = [d_det[layer]]
            for prev_k in range(k):
                basis.append(d_cat[prev_k, layer])
            residual = _gs_remove_per_layer(raw, basis)
            diagnostics["residual_norms"][k, layer] = float(
                np.linalg.norm(residual)
            )
            d_cat[k, layer] = _normalize(residual)

    return d_cat, diagnostics


def compute_random_9d_control(n_layers: int, d_model: int,
                              seed: int) -> np.ndarray:
    """
    Random orthonormal 9D basis per layer (matched-rank, energy-matched
    by construction since orthonormal vectors have unit projection variance
    on themselves).

    Returns: [9, n_layers, d_model] float32.
    """
    rng = np.random.RandomState(seed)
    out = np.zeros((9, n_layers, d_model), dtype=np.float32)
    for layer in range(n_layers):
        raw = rng.randn(9, d_model).astype(np.float32)
        # QR on transpose: columns of Q are orthonormal in d_model
        q, _ = np.linalg.qr(raw.T)
        out[:, layer, :] = q[:, :9].T  # [9, d_model]
    return out


def compute_matched_variance_9d_control(
    h_clin_train: np.ndarray, d_det: np.ndarray, d_cat: np.ndarray,
    seed: int,
) -> np.ndarray:
    """
    Random orthonormal 9D basis per layer, rescaled per-direction to match
    the projection variance of the corresponding emotion direction onto
    h_clin_train.

    Note: returned vectors are NOT unit-norm (they're variance-scaled).
    Used for ablation as project-out direction; for energy-fraction
    measurements, normalize first.

    h_clin_train: [n_clin, n_layers, d_model]
    d_det: [n_layers, d_model]
    d_cat: [8, n_layers, d_model]

    Returns: [9, n_layers, d_model] float32.
    """
    n_layers, d_model = d_det.shape
    rng = np.random.RandomState(seed)
    out = np.zeros((9, n_layers, d_model), dtype=np.float32)

    # Concatenate emotion 9D directions for variance reference
    emo_9d = np.concatenate([d_det[None, :, :], d_cat], axis=0)  # [9, L, D]

    for layer in range(n_layers):
        # Variance of clean activations projected onto each emotion direction
        emo_vars = []
        for k in range(9):
            proj = h_clin_train[:, layer, :] @ emo_9d[k, layer]
            emo_vars.append(float(np.var(proj)))

        # Random orthonormal 9D basis at this layer
        raw = rng.randn(9, d_model).astype(np.float32)
        q, _ = np.linalg.qr(raw.T)
        rand_basis = q[:, :9].T  # [9, d_model] orthonormal

        # Rescale each random direction to match emo variance
        for k in range(9):
            proj_rand = h_clin_train[:, layer, :] @ rand_basis[k]
            var_rand = float(np.var(proj_rand))
            if var_rand > 1e-12:
                scale = float(np.sqrt(emo_vars[k] / var_rand))
            else:
                scale = 1.0
            out[k, layer] = rand_basis[k] * scale

    return out


def determine_post_boundary(binary_aurocs_per_layer: dict[int, float],
                            n_layers: int) -> int | None:
    """
    Binary-detection boundary: lowest layer L (excluding last N) such that
    binary AUROC ≥ FLOOR for at least STABLE_RUN consecutive layers
    starting at L. Used for d_det operations (Stage 5 amplification).

    Returns the layer index, or None if no such L exists.

    Rationale: handles Llama3b L0=1.0 saturation case (memory-pinned 011
    Entry 002) — that L0 spike does not start a stable run because L1+ may
    drop below the floor before consolidating mid-network.
    """
    last_searchable = n_layers - POST_BOUNDARY_EXCLUDE_LAST_N
    floor = POST_BOUNDARY_AUROC_FLOOR
    run = POST_BOUNDARY_STABLE_RUN

    for start in range(last_searchable - run + 1):
        window = [binary_aurocs_per_layer.get(start + i, 0.0)
                  for i in range(run)]
        if all(x >= floor for x in window):
            return start
    return None


def determine_cat_post_boundary(multi_aurocs_per_layer: dict[int, float],
                                n_layers: int) -> tuple[int | None, str]:
    """
    Categorization boundary: layer of maximum 8-class AUROC, restricted to
    relative depth ≥ CAT_MIN_RELATIVE_DEPTH and excluding the last
    POST_BOUNDARY_EXCLUDE_LAST_N layers.

    Used for d_cat operations (Stage 3 AEMO d_cat component, Stage 6
    d_cat-only ablation). JOURNAL Entry 005 supersedes Entry 004's
    stable-above-0.85 criterion: the 8-cell local-tier sweep showed that
    criterion catching the 8-class AUROC ramp (31-49% rel depth) rather
    than the consolidated band, more aggressive than 007's empirically-
    validated AEMO recipe.

    Rationale:
      - 007 ALEX (Entry 002) ablated d_cat from PHASE_BOUNDARY (50% of
        layers) onward — i.e. consolidated-region ablation, not ramp-
        onset ablation. Worked cleanly on Gemma2b and Llama3b.
      - 007 Entry 008 found ALEX_ALL (d_cat at all layers including pre-
        consolidation) is *worse* than ALEX-post-boundary: pre-consolidation
        d_cat ablation creates compensating distortions. Peak-as-boundary
        keeps us safely past the consolidation point.
      - The 30% rel-depth filter is a guard against L0/early saturation
        analogs on the 8-class side (none observed on the 8-cell sweep,
        but kept for safety on cloud-tier cells).

    Returns (layer, source) where source ∈ {"peak", "peak_no_depth_filter",
    "none"}.
    """
    last_searchable = n_layers - POST_BOUNDARY_EXCLUDE_LAST_N
    min_rel_depth = CAT_BOUNDARY_MIN_RELATIVE_DEPTH

    # Primary: peak 8-class AUROC in the qualified depth band
    candidates = {
        L: multi_aurocs_per_layer[L]
        for L in range(last_searchable)
        if L in multi_aurocs_per_layer
        and relative_depth(L, n_layers) >= min_rel_depth
    }
    if candidates:
        return max(candidates, key=candidates.get), "peak"

    # Fallback: peak over full searchable range (very small models or
    # pathological depth profiles where no layer passes the depth filter)
    candidates = {
        L: multi_aurocs_per_layer[L]
        for L in range(last_searchable)
        if L in multi_aurocs_per_layer
    }
    if candidates:
        return max(candidates, key=candidates.get), "peak_no_depth_filter"
    return None, "none"


def relative_depth(layer: int, n_layers: int) -> float:
    """Relative depth in [0, 1]. layer=0 → 0; layer=n_layers-1 → ~1."""
    if n_layers <= 1:
        return 0.0
    return layer / (n_layers - 1)


def compute_boundaries(binary_aurocs: dict[int, float],
                       multi_aurocs: dict[int, float],
                       n_layers: int) -> dict:
    """
    Compute both the binary-detection boundary and the categorization
    boundary from per-layer probe AUROCs.

    Returns a flat dict suitable for spreading into the Stage 1 summary:
      binary_post_boundary_layer:        int | None
      binary_post_boundary_relative_depth: float | None
      cat_post_boundary_layer:           int | None
      cat_post_boundary_relative_depth:  float | None
      cat_post_boundary_source:          "stable_run" | "argmax_fallback" | "none"
      post_boundary_layer:               int | None    (alias of binary, for back-compat)
      post_boundary_relative_depth:      float | None  (alias of binary, for back-compat)

    JOURNAL Entry 004 §"Refinement 6" — d_det operations key off binary;
    d_cat operations (Stage 3 AEMO d_cat component, Stage 6) key off cat.
    """
    binary_pb = determine_post_boundary(binary_aurocs, n_layers)
    binary_rd = (relative_depth(binary_pb, n_layers)
                 if binary_pb is not None else None)
    cat_pb, cat_source = determine_cat_post_boundary(multi_aurocs, n_layers)
    cat_rd = (relative_depth(cat_pb, n_layers)
              if cat_pb is not None else None)
    return {
        "binary_post_boundary_layer": binary_pb,
        "binary_post_boundary_relative_depth": binary_rd,
        "cat_post_boundary_layer": cat_pb,
        "cat_post_boundary_relative_depth": cat_rd,
        "cat_post_boundary_source": cat_source,
        # Back-compat aliases (pre-Entry-004 schema). Equal to the binary
        # boundary, since that's what the old single field tracked.
        "post_boundary_layer": binary_pb,
        "post_boundary_relative_depth": binary_rd,
    }


def cosine_per_layer(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    Per-layer cosine similarity. Both inputs [n_layers, d_model].
    Returns [n_layers] float32.
    """
    assert a.shape == b.shape, f"shape mismatch {a.shape} vs {b.shape}"
    out = np.zeros(a.shape[0], dtype=np.float32)
    for layer in range(a.shape[0]):
        na = float(np.linalg.norm(a[layer]))
        nb = float(np.linalg.norm(b[layer]))
        if na < 1e-8 or nb < 1e-8:
            out[layer] = 0.0
        else:
            out[layer] = float((a[layer] @ b[layer]) / (na * nb))
    return out


def within_block_max_cosine(d_cat: np.ndarray) -> np.ndarray:
    """
    Per-layer max |cosine| across all distinct pairs (i, j), i < j, of the
    8 d_cat directions. Should be ~0 after Gram-Schmidt (numerical residual
    only).

    d_cat: [8, n_layers, d_model] (each direction unit-norm per layer)
    Returns: [n_layers] float32.
    """
    n_emo, n_layers, _ = d_cat.shape
    out = np.zeros(n_layers, dtype=np.float32)
    for layer in range(n_layers):
        worst = 0.0
        for i in range(n_emo):
            for j in range(i + 1, n_emo):
                c = abs(float(d_cat[i, layer] @ d_cat[j, layer]))
                if c > worst:
                    worst = c
        out[layer] = worst
    return out


def d_det_dcat_max_cosine(d_det: np.ndarray, d_cat: np.ndarray) -> np.ndarray:
    """
    Per-layer max |d_det · d_cat_k| across k. Should be ~0 by construction.

    d_det: [n_layers, d_model]
    d_cat: [8, n_layers, d_model]
    Returns: [n_layers] float32.
    """
    n_emo, n_layers, _ = d_cat.shape
    out = np.zeros(n_layers, dtype=np.float32)
    for layer in range(n_layers):
        worst = 0.0
        for k in range(n_emo):
            c = abs(float(d_det[layer] @ d_cat[k, layer]))
            if c > worst:
                worst = c
        out[layer] = worst
    return out


# ── Stimulus loading + train/test split (smoke-testable) ─────────────

def _load_stimuli():
    """Load B_clinical + B_neutral from battery 002, apply TAK template.

    Returns: (texts_clin, texts_neut, labels_str)
    """
    from lib.stimuli import load_battery, format_prompt
    battery = load_battery("002")
    set_b_clin = battery.get("B_clinical", [])
    set_b_neut = battery.get("neutral", [])

    if not set_b_clin or not set_b_neut:
        raise RuntimeError(
            f"Empty battery: B_clinical={len(set_b_clin)} "
            f"B_neutral={len(set_b_neut)}. Check stimuli/sets/002_*.yaml."
        )

    texts_clin = [format_prompt(s.text, TAK_TEMPLATE) for s in set_b_clin]
    texts_neut = [format_prompt(s.text, TAK_TEMPLATE) for s in set_b_neut]
    labels_str = [s.emotion for s in set_b_clin]
    return texts_clin, texts_neut, labels_str


def _train_test_split(n_samples: int, train_frac: float, seed: int
                      ) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic split. Returns (train_idx, test_idx)."""
    rng = np.random.RandomState(seed)
    idx = rng.permutation(n_samples)
    n_train = int(n_samples * train_frac)
    return idx[:n_train], idx[n_train:]


# ── GPU-side: model load + extraction ────────────────────────────────

def _extract_all_layers(model, texts: list[str], batch_size: int,
                        max_ctx: int) -> np.ndarray:
    """
    Wrapper around lib.extract.extract_residual that returns
    [n_texts, n_layers, d_model], last-token, all layers.
    """
    from lib.extract import extract_residual

    return extract_residual(
        model, texts,
        layers=None,           # all layers
        position="last",
        batch_size=batch_size,
        max_length=max_ctx,
    )


def _probe_all_layers(h_clin_test: np.ndarray, h_neut_test: np.ndarray,
                      labels_test: list[str],
                      h_clin_train: np.ndarray, h_neut_train: np.ndarray,
                      labels_train: list[str]
                      ) -> tuple[dict[int, float], dict[int, float]]:
    """
    Per-layer fixed-probe AUROC on test split using probes trained on
    train split. Mirrors 007 phase1a.evaluate_probes.

    Returns (binary_aurocs, multi_aurocs) — dicts {layer_int: float}.
    """
    from lib.probe import (
        train_fixed_binary_probe, train_fixed_multiclass_probe,
    )

    n_layers = h_clin_train.shape[1]
    emo_to_int = {e: i for i, e in enumerate(EMOTIONS)}
    y_train = np.array([emo_to_int[lab] for lab in labels_train])
    y_test = np.array([emo_to_int[lab] for lab in labels_test])

    binary_aurocs: dict[int, float] = {}
    multi_aurocs: dict[int, float] = {}

    for layer in range(n_layers):
        bp = train_fixed_binary_probe(
            h_clin_train[:, layer, :],
            h_neut_train[:, layer, :],
        )
        mp = train_fixed_multiclass_probe(
            h_clin_train[:, layer, :], y_train,
        )
        X_clin = h_clin_test[:, layer, :]
        X_neut = h_neut_test[:, layer, :]
        X_bin = np.concatenate([X_clin, X_neut], axis=0)
        y_bin = np.array([1] * len(X_clin) + [0] * len(X_neut))

        binary_aurocs[layer] = bp.evaluate(X_bin, y_bin)
        multi_aurocs[layer] = mp.evaluate(X_clin, y_test)

    return binary_aurocs, multi_aurocs


def _load_007_d_det(cache_name: str, n_layers: int, d_model: int
                    ) -> np.ndarray | None:
    """Load 007 d_det for cross-pipeline cosine. None if cache missing."""
    path = ACT_DIR_007 / f"{cache_name}_directions.npz"
    if not path.exists():
        return None
    try:
        with np.load(path) as data:
            d_det_007 = data["d_det"]
        if d_det_007.shape != (n_layers, d_model):
            print(f"    WARN: 007 d_det shape {d_det_007.shape} != "
                  f"expected ({n_layers}, {d_model}); skipping cosine check")
            return None
        return d_det_007.astype(np.float32)
    except Exception as exc:
        print(f"    WARN: failed to load 007 cache ({path}): {exc}")
        return None


# ── Per-model run ────────────────────────────────────────────────────

def run_model(cfg: dict) -> dict:
    """Run Stage 1 for a single model. Returns serializable summary."""
    import torch
    from transformer_lens import HookedTransformer

    name = cfg["name"]
    print(f"\n{'=' * 64}")
    print(f"  Stage 1: {name}  ({cfg['hf_id']})  family={cfg['family']}  "
          f"regime={cfg['regime']}")
    print(f"{'=' * 64}")
    if cfg.get("vram_warning"):
        print(f"  VRAM WARNING: {cfg['vram_warning']}")

    # ── Load stimuli ─────────────────────────────────────────────────
    texts_clin, texts_neut, labels_str = _load_stimuli()
    n_clin, n_neut = len(texts_clin), len(texts_neut)
    print(f"  Stimuli: {n_clin} clin, {n_neut} neut")

    # Train/test split — same seeds as 007 for cosine-comparability
    train_idx_clin, test_idx_clin = _train_test_split(
        n_clin, TRAIN_FRACTION, SPLIT_SEED,
    )
    train_idx_neut, test_idx_neut = _train_test_split(
        n_neut, TRAIN_FRACTION, SPLIT_SEED + 1,
    )
    texts_clin_train = [texts_clin[i] for i in train_idx_clin]
    texts_clin_test = [texts_clin[i] for i in test_idx_clin]
    texts_neut_train = [texts_neut[i] for i in train_idx_neut]
    texts_neut_test = [texts_neut[i] for i in test_idx_neut]
    labels_train = [labels_str[i] for i in train_idx_clin]
    labels_test = [labels_str[i] for i in test_idx_clin]
    print(f"  Split: train={len(texts_clin_train)}/{len(texts_neut_train)}, "
          f"test={len(texts_clin_test)}/{len(texts_neut_test)}")

    # ── Load model ───────────────────────────────────────────────────
    print(f"  Loading model...")
    t0 = time.time()
    model = HookedTransformer.from_pretrained(
        cfg["hf_id"],
        dtype=getattr(torch, cfg.get("dtype", "float16")),
        device="cuda",
    )
    model.eval()
    print(f"    loaded ({time.time() - t0:.1f}s)")

    # Defensive: assert n_layers / d_model match config
    assert model.cfg.n_layers == cfg["n_layers"], (
        f"{name}: model.cfg.n_layers={model.cfg.n_layers} "
        f"!= config n_layers={cfg['n_layers']}"
    )
    assert model.cfg.d_model == cfg["d_model"], (
        f"{name}: model.cfg.d_model={model.cfg.d_model} "
        f"!= config d_model={cfg['d_model']}"
    )

    n_layers = cfg["n_layers"]
    d_model = cfg["d_model"]

    # ── Extract activations (train + test, clin + neut) ──────────────
    print(f"  Extracting activations...")
    t0 = time.time()
    h_clin_train = _extract_all_layers(
        model, texts_clin_train, cfg["batch_size"], cfg["max_ctx"],
    )
    h_neut_train = _extract_all_layers(
        model, texts_neut_train, cfg["batch_size"], cfg["max_ctx"],
    )
    h_clin_test = _extract_all_layers(
        model, texts_clin_test, cfg["batch_size"], cfg["max_ctx"],
    )
    h_neut_test = _extract_all_layers(
        model, texts_neut_test, cfg["batch_size"], cfg["max_ctx"],
    )
    print(f"    extracted: clin_train={h_clin_train.shape}, "
          f"neut_train={h_neut_train.shape} ({time.time() - t0:.0f}s)")

    # ── Free model: directions + probes are CPU/numpy from here ──────
    del model
    gc.collect()
    import torch as _torch
    _torch.cuda.empty_cache()

    # ── Compute directions ───────────────────────────────────────────
    print(f"  Computing d_det + d_cat block (recipe locked)...")
    t0 = time.time()
    d_det = compute_d_det(h_clin_train, h_neut_train)
    d_cat, dcat_diag = compute_d_cat_block(h_clin_train, labels_train, d_det)

    d_random_9d = compute_random_9d_control(n_layers, d_model, SEED_RANDOM_CONTROL)
    d_matched_9d = compute_matched_variance_9d_control(
        h_clin_train, d_det, d_cat, SEED_RANDOM_CONTROL + 1,
    )
    print(f"    d_det={d_det.shape}, d_cat={d_cat.shape}, "
          f"random_9d={d_random_9d.shape}, matched_9d={d_matched_9d.shape} "
          f"({time.time() - t0:.1f}s)")

    # ── Probes (train fixed, evaluate on test) ───────────────────────
    print(f"  Training + evaluating fixed probes per layer...")
    t0 = time.time()
    binary_aurocs, multi_aurocs = _probe_all_layers(
        h_clin_test, h_neut_test, labels_test,
        h_clin_train, h_neut_train, labels_train,
    )
    print(f"    done ({time.time() - t0:.1f}s)")

    # ── Sanity diagnostics ───────────────────────────────────────────
    print(f"  Computing sanity diagnostics...")
    within_dcat_cos = within_block_max_cosine(d_cat)            # [n_layers]
    ddet_dcat_cos = d_det_dcat_max_cosine(d_det, d_cat)         # [n_layers]
    raw_cosines_with_ddet = dcat_diag["raw_cosines_with_ddet"]  # [8, n_layers]

    # Both boundaries (binary for d_det, categorization for d_cat)
    boundaries = compute_boundaries(binary_aurocs, multi_aurocs, n_layers)
    binary_pb = boundaries["binary_post_boundary_layer"]
    binary_rd = boundaries["binary_post_boundary_relative_depth"]
    cat_pb = boundaries["cat_post_boundary_layer"]
    cat_rd = boundaries["cat_post_boundary_relative_depth"]
    cat_source = boundaries["cat_post_boundary_source"]

    # Cosine vs 007 cache (if exists)
    cos_with_007_summary = None
    cache_name = cfg.get("from_007_cache")
    if cache_name:
        d_det_007 = _load_007_d_det(cache_name, n_layers, d_model)
        if d_det_007 is not None:
            cos007 = cosine_per_layer(d_det, d_det_007)
            cos_with_007_summary = {
                "cache_name": cache_name,
                "min": float(cos007.min()),
                "median": float(np.median(cos007)),
                "mean": float(cos007.mean()),
                "max": float(cos007.max()),
                "n_layers_below_min_threshold": int(
                    (cos007 < STAGE1_PREDICTIONS["cosine_with_007_min"]).sum()
                ),
                "per_layer": cos007.tolist(),
            }
            print(f"    cosine(d_det_007, d_det_012): "
                  f"min={cos007.min():.4f} median={np.median(cos007):.4f} "
                  f"max={cos007.max():.4f}")
            below = cos_with_007_summary["n_layers_below_min_threshold"]
            if below > 0:
                print(f"    WARN: {below}/{n_layers} layers below "
                      f"{STAGE1_PREDICTIONS['cosine_with_007_min']:.2f} "
                      f"cosine threshold — investigate before downstream stages")

    # ── Save directions ──────────────────────────────────────────────
    npz_path = ACT_DIR / f"{name}_directions.npz"
    np.savez_compressed(
        npz_path,
        d_det=d_det,
        d_cat=d_cat,                    # [8, n_layers, d_model] in EMOTIONS order
        d_random_9d=d_random_9d,        # [9, n_layers, d_model] orthonormal
        d_matched_9d=d_matched_9d,      # [9, n_layers, d_model] variance-matched
        train_idx_clin=train_idx_clin,
        train_idx_neut=train_idx_neut,
        test_idx_clin=test_idx_clin,
        test_idx_neut=test_idx_neut,
        emotions=np.array(EMOTIONS),
    )
    print(f"  Wrote directions: {npz_path}")

    # ── Build summary ────────────────────────────────────────────────
    summary = {
        "model": cfg,
        "n_clin": n_clin,
        "n_neut": n_neut,
        "n_train_clin": len(texts_clin_train),
        "n_test_clin": len(texts_clin_test),
        "samples_per_emotion": dcat_diag["samples_per_emotion"],
        "binary_auroc_per_layer": {str(k): float(v)
                                   for k, v in binary_aurocs.items()},
        "8class_auroc_per_layer": {str(k): float(v)
                                   for k, v in multi_aurocs.items()},
        **boundaries,
        "within_dcat_block_max_cosine_per_layer": within_dcat_cos.tolist(),
        "d_det_d_cat_max_cosine_per_layer": ddet_dcat_cos.tolist(),
        "raw_dcat_cosine_with_d_det_per_emotion_per_layer": (
            raw_cosines_with_ddet.tolist()
        ),
        "d_cat_residual_norms_per_emotion_per_layer": (
            dcat_diag["residual_norms"].tolist()
        ),
        "d_cat_raw_norms_per_emotion_per_layer": (
            dcat_diag["raw_dcat_norms"].tolist()
        ),
        "cosine_with_007_d_det": cos_with_007_summary,
        "stage1_predictions": STAGE1_PREDICTIONS,
        "directions_npz": str(npz_path.relative_to(REPO_ROOT)),
    }

    # ── Inline gate report ───────────────────────────────────────────
    print(f"\n  ── Stage 1 gate report ──")
    _print_boundary_report(boundaries, binary_aurocs, multi_aurocs, n_layers)
    print(f"    within-d_cat-block max cosine: "
          f"max-over-layers={within_dcat_cos.max():.4e} "
          f"(should be ~0)")
    print(f"    d_det · d_cat max cosine: "
          f"max-over-layers={ddet_dcat_cos.max():.4e} (should be ~0)")
    print(f"    raw d_cat · d_det max cosine (pre-projection): "
          f"max-over-emo-layers={raw_cosines_with_ddet.max():.4f} "
          f"(should be < {STAGE1_PREDICTIONS['d_det_d_cat_raw_cosine_max']})")

    return summary


def _print_boundary_report(
    boundaries: dict,
    binary_aurocs: dict[int, float] | dict[str, float],
    multi_aurocs: dict[int, float] | dict[str, float],
    n_layers: int,
) -> None:
    """
    Print binary + cat boundary lines. AUROC dicts may be int- or
    str-keyed (str-keyed when loaded from JSON in the reanalyze path).
    """
    def _at(d, layer):
        if layer is None:
            return None
        if layer in d:
            return d[layer]
        return d.get(str(layer))

    binary_pb = boundaries["binary_post_boundary_layer"]
    binary_rd = boundaries["binary_post_boundary_relative_depth"]
    cat_pb = boundaries["cat_post_boundary_layer"]
    cat_rd = boundaries["cat_post_boundary_relative_depth"]
    cat_source = boundaries["cat_post_boundary_source"]

    pred_min = STAGE1_PREDICTIONS["post_boundary_relative_depth_min"]
    pred_max = STAGE1_PREDICTIONS["post_boundary_relative_depth_max"]

    # Binary boundary
    if binary_pb is None:
        print(f"    binary_post_boundary: NONE FOUND "
              f"(no run of {POST_BOUNDARY_STABLE_RUN} layers ≥ "
              f"{POST_BOUNDARY_AUROC_FLOOR}) — INVESTIGATE")
    else:
        bin_a = _at(binary_aurocs, binary_pb)
        cls_a = _at(multi_aurocs, binary_pb)
        print(f"    binary_post_boundary: L{binary_pb}/{n_layers - 1} "
              f"(rel depth {binary_rd:.2%})  "
              f"binary={bin_a:.4f}  8class={cls_a:.4f}")

    # Cat boundary (Entry 004 §Refinement 6)
    if cat_pb is None:
        print(f"    cat_post_boundary:   NONE FOUND — INVESTIGATE")
    else:
        bin_a = _at(binary_aurocs, cat_pb)
        cls_a = _at(multi_aurocs, cat_pb)
        in_band = pred_min <= cat_rd <= pred_max
        print(f"    cat_post_boundary:    L{cat_pb}/{n_layers - 1} "
              f"(rel depth {cat_rd:.2%}, source={cat_source})  "
              f"binary={bin_a:.4f}  8class={cls_a:.4f}  "
              f"{'IN' if in_band else 'OUT-OF'}-design.md-band "
              f"[{pred_min:.0%},{pred_max:.0%}]")


# ── Reanalyze (CPU-only re-emit boundaries on existing JSON) ─────────

def _reanalyze_existing(out_path, model_filter: str | None = None,
                        tier_filter: str = "all") -> None:
    """
    CPU-only: load existing stage1_directions.json and recompute boundaries
    via Entry 004 §Refinement 6 (binary + cat) from stored per-layer probe
    arrays. Updates each model summary in place and writes back.

    Used to migrate the 4 already-completed Llama cells from the old
    single-boundary schema to the new dual-boundary schema, without GPU.

    Filters:
      - model_filter: only update this model name if provided
      - tier_filter: 'local' / 'cloud' / 'all' (default) — restrict to tier

    Anything in the JSON not affected by boundary recomputation
    (probes, cosines, NPZ paths, sample counts) is preserved untouched.
    """
    if not out_path.exists():
        raise SystemExit(f"No existing results JSON at {out_path}; "
                         f"nothing to reanalyze.")

    with open(out_path) as f:
        all_results = json.load(f)

    if not all_results:
        raise SystemExit(f"{out_path} loaded empty; nothing to reanalyze.")

    print(f"\n{'#' * 64}")
    print(f"# Stage 1: REANALYZE-ONLY (CPU, no extraction)")
    print(f"# Source: {out_path}")
    print(f"# Loaded: {len(all_results)} model(s)")
    print(f"# Filter: model={model_filter or '(all)'}  tier={tier_filter}")
    print(f"{'#' * 64}")

    # Build target set
    if model_filter:
        if model_filter not in all_results:
            raise SystemExit(
                f"Model '{model_filter}' not in JSON. "
                f"Available: {sorted(all_results.keys())}"
            )
        names = [model_filter]
    else:
        if tier_filter == "all":
            names = list(all_results.keys())
        else:
            tier_names = {m["name"] for m in models_for_tier(tier_filter)}
            names = [n for n in all_results if n in tier_names]

    if not names:
        raise SystemExit(f"No models match filter "
                         f"(model={model_filter}, tier={tier_filter}).")

    n_updated = 0
    for name in names:
        summary = all_results[name]
        cfg = summary.get("model", {})
        n_layers = cfg.get("n_layers")
        if n_layers is None:
            print(f"  {name}: WARN — no model.n_layers in summary; skipping")
            continue

        # Reconstruct {int_layer: float_auroc} from JSON's str-keyed dicts
        bin_map = {int(k): float(v)
                   for k, v in summary["binary_auroc_per_layer"].items()}
        cls_map = {int(k): float(v)
                   for k, v in summary["8class_auroc_per_layer"].items()}

        boundaries = compute_boundaries(bin_map, cls_map, n_layers)

        # Merge boundaries into summary in place. Old keys
        # (post_boundary_layer, post_boundary_relative_depth) are
        # back-compat aliases inside `boundaries` and are preserved.
        for k, v in boundaries.items():
            summary[k] = v

        print(f"\n  {name}  (n_layers={n_layers})")
        _print_boundary_report(boundaries, bin_map, cls_map, n_layers)
        n_updated += 1

    # Save back
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n# Updated {n_updated}/{len(names)} model(s) in {out_path}")
    print(f"# Reanalyze done: {time.strftime('%Y-%m-%d %H:%M:%S')}")


# ── Main ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description=("Stage 1: direction extraction across the 22-model "
                     "arsenal (8 local + 14 cloud)"),
    )
    parser.add_argument(
        "--tier", default="local", choices=["local", "cloud", "all"],
        help=("Which tier to run. 'local' (default) = 8 cells fitting 16 GB "
              "<local-gpu-host>; 'cloud' = 14 cells for A100 80 GB AWS; 'all' = both."),
    )
    parser.add_argument(
        "--model", default=None,
        help=("Run a single model by name; overrides --tier. "
              "See config.MODELS_BY_NAME for options."),
    )
    parser.add_argument(
        "--skip-loaded", action="store_true",
        help="Skip models with existing directions npz + stage1.json artifacts.",
    )
    parser.add_argument(
        "--reanalyze-only", action="store_true",
        help=("CPU-only: reload existing stage1_directions.json and recompute "
              "binary + categorization boundaries (Entry 004 §Refinement 6) "
              "from stored per-layer probe arrays. No GPU, no re-extraction."),
    )
    args = parser.parse_args()

    out_path = RESULTS_DIR / "stage1_directions.json"

    if args.reanalyze_only:
        return _reanalyze_existing(out_path,
                                   model_filter=args.model,
                                   tier_filter=args.tier)

    if args.model:
        if args.model not in MODELS_BY_NAME:
            raise SystemExit(
                f"Unknown model '{args.model}'. "
                f"Choices: {sorted(MODELS_BY_NAME.keys())}"
            )
        targets = [MODELS_BY_NAME[args.model]]
    else:
        targets = models_for_tier(args.tier)

    tier_label = (f"single({args.model})" if args.model else
                  f"tier={args.tier}")
    print(f"\n{'#' * 64}")
    print(f"# Experiment 012 — Stage 1: direction extraction")
    print(f"# Selection: {tier_label}  →  {len(targets)} model(s)")
    print(f"# Models: {[m['name'] for m in targets]}")
    print(f"# Started: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'#' * 64}")

    all_results: dict = {}
    if out_path.exists():
        try:
            with open(out_path) as f:
                all_results = json.load(f)
            print(f"# Loaded existing results from {out_path} "
                  f"({len(all_results)} models)")
        except Exception as exc:
            print(f"# Could not load existing results ({exc}); starting fresh")
            all_results = {}

    for cfg in targets:
        name = cfg["name"]
        if args.skip_loaded:
            npz_exists = (ACT_DIR / f"{name}_directions.npz").exists()
            res_exists = name in all_results
            if npz_exists and res_exists:
                print(f"\n# Skipping {name} (artifacts exist; --skip-loaded)")
                continue
        try:
            t0 = time.time()
            summary = run_model(cfg)
            wall = time.time() - t0
            summary["wall_seconds"] = round(wall, 2)
            all_results[name] = summary

            # Save incrementally — protects against late-stage crashes
            with open(out_path, "w") as f:
                json.dump(all_results, f, indent=2)
            print(f"\n  → {name} done in {wall / 60:.1f} min; "
                  f"results saved to {out_path}")
        except Exception:
            import traceback
            print(f"\n  !!! FAILED on {name}:")
            traceback.print_exc()
            print(f"  !!! Skipping to next model. Investigate after run.")
            # Save what we have so far
            with open(out_path, "w") as f:
                json.dump(all_results, f, indent=2)
        finally:
            # ALWAYS clean up GPU between models, success or failure.
            # On OOM mid-load, partial-model allocations are still in torch's
            # CUDA caching allocator; the next model load would fail with even
            # less memory if we skip this. Two GC passes catch circular refs.
            gc.collect()
            gc.collect()
            try:
                import torch as _torch
                if _torch.cuda.is_available():
                    _torch.cuda.empty_cache()
                    _torch.cuda.synchronize()
            except Exception:
                pass

    print(f"\n{'#' * 64}")
    print(f"# Stage 1 complete. Models in results: {len(all_results)}/{len(MODELS)}")
    print(f"# Results: {out_path}")
    print(f"# Finished: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'#' * 64}")


if __name__ == "__main__":
    main()
