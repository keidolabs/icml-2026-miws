"""
Stage 2 — Topic-Direction Extraction + Energy Fraction Comparison
==================================================================
GPU required for activation extraction; analysis is CPU.

Per cell:
  1. Load topic stimuli (8 STEM categories, 60 each = 480 passages,
     curated by 007's curate_topic_stimuli.py — already on disk).
  2. Train/test split (70/30) — same SPLIT_SEED as Stage 1, so any
     comparison across stages is on aligned subsets.
  3. Forward-pass topic train: extract last-token activations all layers.
     Compute d_topic_k per layer via one-vs-rest mean-difference,
     Gram-Schmidt within the 8-direction block (recipe identical to 012
     d_cat MINUS the d_det orthogonalization step — there is no d_det
     analog for topic since the contrast is fully within the topic
     battery).
  4. Forward-pass B_clin / B_neut / topic_test: collect activations.
  5. Per layer, measure energy fraction of three orthonormal 8D bases
     on each activation set:
       - emo_8d  : 012 d_cat directions (already orthonormalized in Stage 1)
       - topic_8d: 012 d_topic directions (this stage)
       - rand_8d : random orthonormal (per-layer, fixed seed)
  6. Aggregate post-boundary (using Stage 1's `cat_post_boundary_layer`
     per model — the categorization phase boundary).
  7. Save per-layer profiles + post-boundary summary + direction npz.

Pre-registered predictions (design.md §3 Stage 2; verdicts logged inline):
  - Topic 8D occupies post-boundary energy fraction in [0.18, 0.40] on B_clin.
  - Emo 8D occupies post-boundary energy fraction in [0.10, 0.22] on B_clin.
  - Topic ≥ emo on every model post-boundary on B_clin (validates Contribution 1).
  - Always-on: |energy(B_clin) − energy(B_neut)| < 0.03 post-boundary mean
    per (basis, model) — for both emo_8d and topic_8d.

Run:
  # Default = local tier (8 cells, <local-gpu-host> 16 GB)
  uv run python stage2_topic.py
  # Cloud tier (14 cells, A100 80 GB)
  uv run python stage2_topic.py --tier cloud
  # Single model
  uv run python stage2_topic.py --model llama1b_base
  # Resume after partial run
  uv run python stage2_topic.py --skip-loaded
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
    ACT_DIR, CAT_BOUNDARY_MIN_RELATIVE_DEPTH, EMOTIONS,
    MODELS, MODELS_BY_NAME, POST_BOUNDARY_EXCLUDE_LAST_N,
    REPO_ROOT, RESULTS_DIR, SEED_RANDOM_CONTROL, SPLIT_SEED,
    TAK_TEMPLATE, TRAIN_FRACTION, models_for_tier,
)
from stage1_directions import _train_test_split, relative_depth


TOPIC_STIM_FILE = (REPO_ROOT / "stimuli" / "sets" / "alex"
                   / "topic_control" / "topic_stimuli.json")


# ── Pure-numpy helpers (mac-side smoke-testable) ─────────────────────

def _normalize(v: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < eps:
        return v.astype(np.float32)
    return (v / n).astype(np.float32)


def gram_schmidt(raw_vectors: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """
    Gram-Schmidt orthonormalization. Drops degenerate (zero-norm) vectors.
    Input: [k, d_model]. Output: [k', d_model] with k' ≤ k, orthonormal.
    """
    raw = np.asarray(raw_vectors, dtype=np.float64)
    basis: list[np.ndarray] = []
    for v in raw:
        v_proj = v.copy()
        for b in basis:
            v_proj = v_proj - float(v_proj @ b) * b
        n = float(np.linalg.norm(v_proj))
        if n > eps:
            basis.append(v_proj / n)
    if not basis:
        return np.zeros((0, raw.shape[1]), dtype=np.float32)
    return np.array(basis, dtype=np.float32)


def compute_d_topic_block(h_topic_train: np.ndarray,
                          labels_train: list[str],
                          topics: list[str]) -> tuple[np.ndarray, dict]:
    """
    Eight one-vs-rest topic directions per layer, Gram-Schmidt
    orthonormalized within the block. No d_det analog for topic, so this
    is "012 d_cat recipe minus the d_det-orthogonalization step."

    h_topic_train: [n_train, n_layers, d_model]
    labels_train:  [n_train] of topic strings
    topics:        canonical 8-element order

    Returns:
      d_topic: [8, n_layers, d_model] (in `topics` order). First 7 directions
               are pairwise orthonormal; the 8th typically collapses (residual
               near zero) due to the linear dependence sum_k raw_k = 0
               inherent to balanced one-vs-rest contrasts. On real high-d
               activations the 8th gets normalized into a float32-noise unit
               vector that contributes ~1/d_model to projection energy
               (negligible vs the 7 informative directions). Stage 1 d_cat
               has the same property; same fundamentally-7-effective-D
               structure for the topic battery.
      diagnostics: raw_norms, residual_norms, samples_per_topic, plus a
                   per-layer `effective_rank` count of directions whose
                   residual/raw ratio exceeded a meaningfulness threshold.
    """
    n_layers, d_model = h_topic_train.shape[1], h_topic_train.shape[2]
    d_topic = np.zeros((len(topics), n_layers, d_model), dtype=np.float32)

    topic_to_idx = {t: [] for t in topics}
    for i, lab in enumerate(labels_train):
        if lab in topic_to_idx:
            topic_to_idx[lab].append(i)

    diagnostics: dict = {
        "raw_norms": np.zeros((len(topics), n_layers), dtype=np.float32),
        "residual_norms": np.zeros((len(topics), n_layers), dtype=np.float32),
        "samples_per_topic": {t: len(topic_to_idx[t]) for t in topics},
        "effective_rank_per_layer": np.zeros(n_layers, dtype=np.int32),
    }
    # A direction is "effectively present" if its residual norm is at least
    # 1% of its raw mean-difference norm. The 8th direction typically falls
    # below this on balanced one-vs-rest contrasts (linear dependence).
    EFFECTIVE_RANK_REL_THRESHOLD = 0.01

    for k, topic in enumerate(topics):
        topic_idx = topic_to_idx[topic]
        other_idx = [i for i, lab in enumerate(labels_train)
                     if lab != topic and lab in topic_to_idx]
        if not topic_idx or not other_idx:
            print(f"    WARNING: d_topic[{topic}] empty partition; "
                  f"topic={len(topic_idx)} other={len(other_idx)}")
            continue
        for layer in range(n_layers):
            raw = (h_topic_train[topic_idx, layer, :].mean(0)
                   - h_topic_train[other_idx, layer, :].mean(0))
            raw_norm = float(np.linalg.norm(raw))
            diagnostics["raw_norms"][k, layer] = raw_norm

            # Project out previously-derived d_topic_0..k-1 at this layer
            v = raw.astype(np.float64)
            for prev_k in range(k):
                b = d_topic[prev_k, layer].astype(np.float64)
                v = v - float(v @ b) * b
            diagnostics["residual_norms"][k, layer] = float(
                np.linalg.norm(v)
            )
            d_topic[k, layer] = _normalize(v)

    # Effective-rank count per layer (informative directions only)
    raw = diagnostics["raw_norms"]
    res = diagnostics["residual_norms"]
    rel_ratios = res / np.maximum(raw, 1e-12)   # [n_topics, n_layers]
    diagnostics["effective_rank_per_layer"] = (
        (rel_ratios >= EFFECTIVE_RANK_REL_THRESHOLD).sum(axis=0)
    ).astype(np.int32)

    return d_topic, diagnostics


def compute_random_8d_basis(d_model: int, n_layers: int, seed: int
                            ) -> np.ndarray:
    """
    Random orthonormal 8D basis per layer, fixed seed (rng-deterministic).
    Returns: [8, n_layers, d_model] float32.
    """
    rng = np.random.RandomState(seed)
    out = np.zeros((8, n_layers, d_model), dtype=np.float32)
    for layer in range(n_layers):
        raw = rng.randn(8, d_model).astype(np.float32)
        q, _ = np.linalg.qr(raw.T)
        out[:, layer, :] = q[:, :8].T
    return out


def compute_energy_fraction(activations: np.ndarray,
                            basis_orthonormal: np.ndarray) -> dict:
    """
    Energy fraction = (||proj of x onto subspace|| / ||x||)² averaged
    across the activation set, plus variance-explained as a second
    measurement (more sensitive to *informative* energy than
    raw-magnitude energy — see 007 Entry 020 for rationale).

    activations:        [n, d_model]
    basis_orthonormal:  [k, d_model] orthonormal rows (k ≤ 8)

    Returns dict with energy_fraction_mean/std/median + variance_explained.
    """
    acts = activations.astype(np.float64)
    B = basis_orthonormal.astype(np.float64)
    k = B.shape[0]
    n = acts.shape[0]

    if k == 0 or n == 0:
        return {
            "k": int(k),
            "n": int(n),
            "energy_fraction_mean": 0.0,
            "energy_fraction_std": 0.0,
            "energy_fraction_median": 0.0,
            "variance_explained": 0.0,
        }

    # Energy fraction = ||proj||² / ||x||² per sample, then averaged
    coeffs = acts @ B.T              # [n, k]
    proj_sq = np.sum(coeffs ** 2, axis=1)  # ||proj||² since B is orthonormal
    total_sq = np.sum(acts ** 2, axis=1)   # ||x||²
    energy_fracs = proj_sq / (total_sq + 1e-12)

    # Variance explained: fraction of total cross-sample variance captured
    acts_centered = acts - acts.mean(axis=0, keepdims=True)
    coeffs_centered = acts_centered @ B.T
    total_var = float(np.sum(acts_centered ** 2)) / max(n - 1, 1)
    subspace_var = float(np.sum(coeffs_centered ** 2)) / max(n - 1, 1)
    var_explained = subspace_var / (total_var + 1e-12)

    return {
        "k": int(k),
        "n": int(n),
        "energy_fraction_mean": float(np.mean(energy_fracs)),
        "energy_fraction_std": float(np.std(energy_fracs)),
        "energy_fraction_median": float(np.median(energy_fracs)),
        "variance_explained": float(var_explained),
    }


def within_block_max_cosine(d_block: np.ndarray) -> np.ndarray:
    """Per-layer max |cosine| across distinct pairs of [k, n_layers, d_model]."""
    k, n_layers, _ = d_block.shape
    out = np.zeros(n_layers, dtype=np.float32)
    for layer in range(n_layers):
        worst = 0.0
        for i in range(k):
            for j in range(i + 1, k):
                c = abs(float(d_block[i, layer] @ d_block[j, layer]))
                if c > worst:
                    worst = c
        out[layer] = worst
    return out


def diagnostics_get_eff_rank(diag: dict, post_layer_hint: int) -> int:
    """Return effective_rank at a specific layer (clipped to valid range)."""
    arr = diag.get("effective_rank_per_layer")
    if arr is None:
        return -1
    L = max(0, min(post_layer_hint, len(arr) - 1))
    return int(arr[L])


# ── Stimulus loading ─────────────────────────────────────────────────

def _load_topic_stimuli() -> tuple[list[str], list[str], list[str]]:
    """
    Load topic battery (480 stimuli, 60 per topic, 8 topics) from
    stimuli/sets/alex/topic_control/topic_stimuli.json (already in tree
    from 007 Entry 024 curation).

    Returns: (texts_with_TAK_template, labels_str, canonical_topics).
    """
    if not TOPIC_STIM_FILE.exists():
        raise FileNotFoundError(
            f"Topic stimuli not found at {TOPIC_STIM_FILE}. "
            f"Run the curate_topic_stimuli script (see stimuli/sets/alex/topic_control/) "
            f"first (mac, CPU)."
        )
    with open(TOPIC_STIM_FILE) as f:
        payload = json.load(f)
    stims = payload["stimuli"]
    topics = payload["meta"]["topics"]
    texts = [TAK_TEMPLATE.format(text=s["text"]) for s in stims]
    labels = [s["topic"] for s in stims]
    return texts, labels, topics


def _load_emotion_stimuli() -> tuple[list[str], list[str], list[str]]:
    """B_clinical + B_neutral with TAK template (matches Stage 1)."""
    from lib.stimuli import format_prompt, load_battery
    battery = load_battery("002")
    set_b_clin = battery.get("B_clinical", [])
    set_b_neut = battery.get("neutral", [])
    if not set_b_clin or not set_b_neut:
        raise RuntimeError(
            f"Empty battery: B_clinical={len(set_b_clin)} "
            f"B_neutral={len(set_b_neut)}"
        )
    texts_clin = [format_prompt(s.text, TAK_TEMPLATE) for s in set_b_clin]
    texts_neut = [format_prompt(s.text, TAK_TEMPLATE) for s in set_b_neut]
    labels_str = [s.emotion for s in set_b_clin]
    return texts_clin, texts_neut, labels_str


# ── Stage 1 cache loader ─────────────────────────────────────────────

def _load_stage1_cell(name: str, n_layers: int, d_model: int) -> dict:
    """
    Load Stage 1 directions npz + the cell's stage1.json summary.

    Returns dict with d_det, d_cat (already orthonormal), and the cell's
    cat_post_boundary_layer.
    """
    npz_path = ACT_DIR / f"{name}_directions.npz"
    if not npz_path.exists():
        raise FileNotFoundError(
            f"Stage 1 directions missing: {npz_path}. "
            f"Run stage1_directions.py first."
        )
    with np.load(npz_path) as data:
        d_det = data["d_det"]
        d_cat = data["d_cat"]  # [8, n_layers, d_model]
    if d_cat.shape != (8, n_layers, d_model):
        raise ValueError(
            f"{name}: cached d_cat shape {d_cat.shape} != "
            f"expected (8, {n_layers}, {d_model})"
        )

    stage1_path = RESULTS_DIR / "stage1_directions.json"
    with open(stage1_path) as f:
        stage1 = json.load(f)
    if name not in stage1:
        raise KeyError(
            f"Stage 1 summary for {name} not in {stage1_path}. "
            f"Run stage1_directions.py first."
        )
    cell_summary = stage1[name]
    cat_pb = cell_summary.get("cat_post_boundary_layer")
    if cat_pb is None:
        raise ValueError(
            f"{name}: cat_post_boundary_layer is None in Stage 1 summary; "
            f"cannot aggregate post-boundary energy"
        )
    return {
        "d_det": d_det,
        "d_cat": d_cat,
        "cat_post_boundary_layer": int(cat_pb),
        "cat_post_boundary_relative_depth": float(
            cell_summary["cat_post_boundary_relative_depth"]
        ),
    }


# ── GPU-side: extract ────────────────────────────────────────────────

def _extract_all_layers(model, texts: list[str], batch_size: int,
                        max_ctx: int) -> np.ndarray:
    from lib.extract import extract_residual
    return extract_residual(
        model, texts,
        layers=None,
        position="last",
        batch_size=batch_size,
        max_length=max_ctx,
    )


# ── Per-cell run ─────────────────────────────────────────────────────

def run_model(cfg: dict) -> dict:
    """Run Stage 2 for a single model. Returns serializable summary."""
    import torch
    from transformer_lens import HookedTransformer

    name = cfg["name"]
    print(f"\n{'=' * 64}")
    print(f"  Stage 2: {name}  ({cfg['hf_id']})  family={cfg['family']}  "
          f"regime={cfg['regime']}  tier={cfg['tier']}")
    print(f"{'=' * 64}")

    n_layers = cfg["n_layers"]
    d_model = cfg["d_model"]
    batch_size = cfg["batch_size"]
    max_ctx = cfg["max_ctx"]

    # ── Load Stage 1 emo directions and cat boundary ─────────────────
    print(f"  Loading Stage 1 emo directions...")
    s1 = _load_stage1_cell(name, n_layers, d_model)
    cat_pb = s1["cat_post_boundary_layer"]
    cat_rd = s1["cat_post_boundary_relative_depth"]
    print(f"    d_cat={s1['d_cat'].shape}  cat_pb=L{cat_pb} "
          f"({cat_rd:.1%} rel depth)")

    # ── Load stimuli ─────────────────────────────────────────────────
    texts_topic, labels_topic_str, topics = _load_topic_stimuli()
    n_topic = len(texts_topic)
    if len(topics) != 8:
        raise ValueError(f"Expected 8 topics, got {len(topics)}: {topics}")
    print(f"  Topic stimuli: {n_topic} ({topics})")

    train_idx_topic, test_idx_topic = _train_test_split(
        n_topic, TRAIN_FRACTION, SPLIT_SEED + 100,  # +100 for distinct topic split
    )
    texts_topic_train = [texts_topic[i] for i in train_idx_topic]
    texts_topic_test = [texts_topic[i] for i in test_idx_topic]
    labels_topic_train = [labels_topic_str[i] for i in train_idx_topic]
    print(f"    split: train={len(texts_topic_train)} test={len(texts_topic_test)}")

    texts_clin, texts_neut, _ = _load_emotion_stimuli()
    n_clin, n_neut = len(texts_clin), len(texts_neut)
    print(f"  Emotion stimuli: {n_clin} clin, {n_neut} neut")

    # ── Load model ───────────────────────────────────────────────────
    print(f"  Loading model...")
    t0 = time.time()
    model = HookedTransformer.from_pretrained(
        cfg["hf_id"], dtype=getattr(torch, cfg.get("dtype", "float16")), device="cuda",
    )
    model.eval()
    assert model.cfg.n_layers == n_layers, (
        f"{name}: model.cfg.n_layers={model.cfg.n_layers} != {n_layers}"
    )
    assert model.cfg.d_model == d_model, (
        f"{name}: model.cfg.d_model={model.cfg.d_model} != {d_model}"
    )
    print(f"    loaded ({time.time() - t0:.1f}s)")

    # ── Extract activations ──────────────────────────────────────────
    print(f"  Extracting activations...")
    t0 = time.time()
    h_topic_train = _extract_all_layers(model, texts_topic_train,
                                        batch_size, max_ctx)
    h_topic_test = _extract_all_layers(model, texts_topic_test,
                                       batch_size, max_ctx)
    h_clin = _extract_all_layers(model, texts_clin, batch_size, max_ctx)
    h_neut = _extract_all_layers(model, texts_neut, batch_size, max_ctx)
    print(f"    extracted: topic_train={h_topic_train.shape}, "
          f"topic_test={h_topic_test.shape}, "
          f"B_clin={h_clin.shape}, B_neut={h_neut.shape} "
          f"({time.time() - t0:.0f}s)")

    # ── Free model ───────────────────────────────────────────────────
    del model
    gc.collect()
    torch.cuda.empty_cache()

    # ── Compute d_topic block ────────────────────────────────────────
    print(f"  Computing d_topic block (one-vs-rest + within-block GS)...")
    t0 = time.time()
    d_topic, dtopic_diag = compute_d_topic_block(
        h_topic_train, labels_topic_train, topics,
    )
    rand_8d = compute_random_8d_basis(d_model, n_layers,
                                      SEED_RANDOM_CONTROL + 1000)
    print(f"    d_topic={d_topic.shape}  rand_8d={rand_8d.shape} "
          f"({time.time() - t0:.1f}s)")

    # Sanity: GS within-block max cosine should be ~0
    within_dtopic_cos = within_block_max_cosine(d_topic)
    print(f"    within-d_topic max cosine: {within_dtopic_cos.max():.2e} (should be ~0)")

    # Effective rank: how many of the 8 directions carry meaningful signal?
    # Expected: 7 (the 8th collapses by linear dependence of balanced one-vs-rest)
    eff_rank = diagnostics_get_eff_rank(dtopic_diag, post_layer_hint=cat_pb)
    print(f"    effective rank at cat_pb=L{cat_pb}: {eff_rank}/8  "
          f"(expected 7; 1 collapses due to sum_k raw_k = 0)")

    emo_8d = s1["d_cat"]   # already orthonormal from Stage 1

    # ── Per-layer energy fractions on three datasets, three bases ────
    print(f"  Computing per-layer energy fractions (3 bases × 3 datasets)...")
    t0 = time.time()
    datasets = {
        "B_clin": h_clin,
        "B_neut": h_neut,
        "topic_test": h_topic_test,
    }
    bases = {
        "emo_8d": emo_8d,
        "topic_8d": d_topic,
        "rand_8d": rand_8d,
    }

    energy_per_layer: dict[str, dict[str, list]] = {
        bn: {dn: [] for dn in datasets} for bn in bases
    }
    var_explained_per_layer: dict[str, dict[str, list]] = {
        bn: {dn: [] for dn in datasets} for bn in bases
    }
    for layer in range(n_layers):
        for bn, B in bases.items():
            for dn, H in datasets.items():
                stats = compute_energy_fraction(H[:, layer, :], B[:, layer, :])
                energy_per_layer[bn][dn].append(stats["energy_fraction_mean"])
                var_explained_per_layer[bn][dn].append(stats["variance_explained"])
    print(f"    done ({time.time() - t0:.1f}s)")

    # ── Aggregate post-boundary (using cat_post_boundary_layer) ──────
    last_searchable = n_layers - POST_BOUNDARY_EXCLUDE_LAST_N
    post_layers = list(range(cat_pb, last_searchable))
    if not post_layers:
        post_layers = [cat_pb]   # safety net

    energy_post: dict[str, dict[str, dict]] = {}
    for bn in bases:
        energy_post[bn] = {}
        for dn in datasets:
            arr = np.array(energy_per_layer[bn][dn])
            post_vals = arr[post_layers]
            energy_post[bn][dn] = {
                "mean": float(post_vals.mean()),
                "median": float(np.median(post_vals)),
                "std": float(post_vals.std()),
                "min": float(post_vals.min()),
                "max": float(post_vals.max()),
            }

    # Always-on property: |B_clin − B_neut| post-boundary mean
    always_on_delta = {
        bn: abs(energy_post[bn]["B_clin"]["mean"]
                - energy_post[bn]["B_neut"]["mean"])
        for bn in bases
    }

    # Topic ≥ emo on B_clin (Contribution 1 prediction)
    topic_ge_emo_b_clin = (
        energy_post["topic_8d"]["B_clin"]["mean"]
        >= energy_post["emo_8d"]["B_clin"]["mean"]
    )

    # ── Save direction npz ───────────────────────────────────────────
    npz_path = ACT_DIR / f"{name}_topic_directions.npz"
    np.savez_compressed(
        npz_path,
        d_topic=d_topic,            # [8, n_layers, d_model] in `topics` order
        rand_8d=rand_8d,             # [8, n_layers, d_model]
        train_idx_topic=train_idx_topic,
        test_idx_topic=test_idx_topic,
        topics=np.array(topics),
    )
    print(f"  Wrote topic directions: {npz_path}")

    # ── Inline gate report (pre-registered predictions) ──────────────
    print(f"\n  ── Stage 2 gate report (post-boundary, cat_pb=L{cat_pb}) ──")
    emo_b_clin = energy_post["emo_8d"]["B_clin"]["mean"]
    topic_b_clin = energy_post["topic_8d"]["B_clin"]["mean"]
    rand_b_clin = energy_post["rand_8d"]["B_clin"]["mean"]
    emo_b_neut = energy_post["emo_8d"]["B_neut"]["mean"]
    topic_b_neut = energy_post["topic_8d"]["B_neut"]["mean"]

    print(f"    emo_8d   energy on B_clin:   {emo_b_clin:.4f}  "
          f"(predicted [0.10, 0.22])  "
          f"{'✓' if 0.10 <= emo_b_clin <= 0.22 else '✗ OUT-OF-BAND'}")
    print(f"    topic_8d energy on B_clin:   {topic_b_clin:.4f}  "
          f"(predicted [0.18, 0.40])  "
          f"{'✓' if 0.18 <= topic_b_clin <= 0.40 else '✗ OUT-OF-BAND'}")
    print(f"    rand_8d  energy on B_clin:   {rand_b_clin:.4f}  "
          f"(theoretical baseline 8/d_model = {8/d_model:.4f})")
    print(f"    topic_8d / emo_8d ratio:     {topic_b_clin/max(emo_b_clin,1e-9):.2f}× "
          f"({'TOPIC ≥ EMO ✓' if topic_ge_emo_b_clin else 'EMO > TOPIC ✗'})")
    print(f"    always-on |B_clin − B_neut|:")
    print(f"      emo_8d:   {always_on_delta['emo_8d']:.4f}  "
          f"(predicted < 0.03)  "
          f"{'✓' if always_on_delta['emo_8d'] < 0.03 else '✗'}")
    print(f"      topic_8d: {always_on_delta['topic_8d']:.4f}  "
          f"(predicted < 0.03)  "
          f"{'✓' if always_on_delta['topic_8d'] < 0.03 else '✗'}")

    summary = {
        "model": cfg,
        "topics": topics,
        "n_topic_total": n_topic,
        "n_topic_train": len(texts_topic_train),
        "n_topic_test": len(texts_topic_test),
        "samples_per_topic_train": dtopic_diag["samples_per_topic"],
        "n_b_clin": n_clin,
        "n_b_neut": n_neut,
        "cat_post_boundary_layer": cat_pb,
        "cat_post_boundary_relative_depth": cat_rd,
        "post_boundary_layers_used": post_layers,
        "energy_fraction_post_boundary": energy_post,
        "energy_fraction_per_layer": energy_per_layer,
        "variance_explained_per_layer": var_explained_per_layer,
        "always_on_delta_post_boundary": always_on_delta,
        "topic_ge_emo_post_boundary_b_clin": bool(topic_ge_emo_b_clin),
        "within_dtopic_block_max_cosine_per_layer": within_dtopic_cos.tolist(),
        "d_topic_residual_norms_per_topic_per_layer": (
            dtopic_diag["residual_norms"].tolist()
        ),
        "d_topic_raw_norms_per_topic_per_layer": (
            dtopic_diag["raw_norms"].tolist()
        ),
        "d_topic_effective_rank_per_layer": (
            dtopic_diag["effective_rank_per_layer"].tolist()
        ),
        "directions_npz": str(npz_path.relative_to(REPO_ROOT)),
    }
    return summary


# ── Reanalyze (CPU-only re-emit aggregates from per-layer arrays) ────

def _reanalyze_existing(out_path, model_filter: str | None = None,
                        tier_filter: str = "all") -> None:
    """
    CPU-only: load existing stage2_topic.json and recompute post-boundary
    aggregates and pre-registered prediction verdicts from the stored
    per-layer energy-fraction arrays. Useful if the cat_post_boundary
    criterion changes (re-import from Stage 1) — no GPU re-extraction.
    """
    if not out_path.exists():
        raise SystemExit(f"No existing results JSON at {out_path}")
    with open(out_path) as f:
        all_results = json.load(f)
    if not all_results:
        raise SystemExit(f"{out_path} loaded empty")

    # Pull current cat_post_boundary_layer per cell from Stage 1
    stage1_path = RESULTS_DIR / "stage1_directions.json"
    with open(stage1_path) as f:
        stage1 = json.load(f)

    if model_filter:
        names = [model_filter] if model_filter in all_results else []
    else:
        if tier_filter == "all":
            names = list(all_results.keys())
        else:
            tier_names = {m["name"] for m in models_for_tier(tier_filter)}
            names = [n for n in all_results if n in tier_names]

    if not names:
        raise SystemExit("No models match filter")

    print(f"\n# Reanalyze Stage 2 from per-layer arrays ({len(names)} cell(s))")
    n_updated = 0
    for name in names:
        s = all_results[name]
        cat_pb = stage1[name]["cat_post_boundary_layer"]
        n_layers = s["model"]["n_layers"]
        last_searchable = n_layers - POST_BOUNDARY_EXCLUDE_LAST_N
        post_layers = list(range(cat_pb, last_searchable))
        if not post_layers:
            post_layers = [cat_pb]

        epl = s["energy_fraction_per_layer"]
        bases = list(epl.keys())
        datasets = list(epl[bases[0]].keys())
        energy_post: dict = {}
        for bn in bases:
            energy_post[bn] = {}
            for dn in datasets:
                arr = np.array(epl[bn][dn])
                post_vals = arr[post_layers]
                energy_post[bn][dn] = {
                    "mean": float(post_vals.mean()),
                    "median": float(np.median(post_vals)),
                    "std": float(post_vals.std()),
                    "min": float(post_vals.min()),
                    "max": float(post_vals.max()),
                }
        always_on_delta = {
            bn: abs(energy_post[bn]["B_clin"]["mean"]
                    - energy_post[bn]["B_neut"]["mean"])
            for bn in bases
        }
        topic_ge_emo_b_clin = (
            energy_post["topic_8d"]["B_clin"]["mean"]
            >= energy_post["emo_8d"]["B_clin"]["mean"]
        )
        s["cat_post_boundary_layer"] = cat_pb
        s["cat_post_boundary_relative_depth"] = (
            stage1[name]["cat_post_boundary_relative_depth"]
        )
        s["post_boundary_layers_used"] = post_layers
        s["energy_fraction_post_boundary"] = energy_post
        s["always_on_delta_post_boundary"] = always_on_delta
        s["topic_ge_emo_post_boundary_b_clin"] = bool(topic_ge_emo_b_clin)
        n_updated += 1

        emo = energy_post["emo_8d"]["B_clin"]["mean"]
        top = energy_post["topic_8d"]["B_clin"]["mean"]
        print(f"  {name}: emo={emo:.4f}  topic={top:.4f}  "
              f"ratio={top/max(emo,1e-9):.2f}×  "
              f"{'TOPIC≥EMO' if topic_ge_emo_b_clin else 'EMO>TOPIC'}")

    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"# Updated {n_updated}/{len(names)} cell(s) in {out_path}")


# ── Main ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Stage 2: topic directions + energy fractions, 22-cell arsenal",
    )
    parser.add_argument(
        "--tier", default="local", choices=["local", "cloud", "all"],
        help="Tier filter (default: local).",
    )
    parser.add_argument(
        "--model", default=None,
        help="Run a single model by name; overrides --tier.",
    )
    parser.add_argument(
        "--skip-loaded", action="store_true",
        help="Skip cells with existing topic-directions npz + JSON entry.",
    )
    parser.add_argument(
        "--reanalyze-only", action="store_true",
        help=("CPU-only: recompute post-boundary aggregates from stored "
              "per-layer arrays. Useful when Stage 1's cat boundaries change."),
    )
    args = parser.parse_args()

    out_path = RESULTS_DIR / "stage2_topic.json"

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
    print(f"# Experiment 012 — Stage 2: topic directions + energy fractions")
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
                  f"({len(all_results)} cells)")
        except Exception as exc:
            print(f"# Could not load existing ({exc}); starting fresh")

    for cfg in targets:
        name = cfg["name"]
        if args.skip_loaded:
            npz_exists = (ACT_DIR / f"{name}_topic_directions.npz").exists()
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
            with open(out_path, "w") as f:
                json.dump(all_results, f, indent=2)
            print(f"\n  → {name} done in {wall / 60:.1f} min; "
                  f"results saved to {out_path}")
        except Exception:
            import traceback
            print(f"\n  !!! FAILED on {name}:")
            traceback.print_exc()
            print(f"  !!! Skipping to next model.")
            with open(out_path, "w") as f:
                json.dump(all_results, f, indent=2)
        finally:
            # GPU cleanup between models (same pattern as Stage 1)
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
    print(f"# Stage 2 complete. Cells in results: {len(all_results)}")
    print(f"# Results: {out_path}")
    print(f"# Finished: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'#' * 64}")


if __name__ == "__main__":
    main()
