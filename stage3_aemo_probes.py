"""
Stage 3a — AEMO Ablation: Detection + Categorization Probes
=============================================================
GPU required. Measurements 1 + 2 of design.md §3 Stage 3 (with Entry 004
§Refinement 6 corrigendum locking the AEMO recipe to 007's empirical form).

AEMO recipe (LOCKED, Entry 004 §Refinement 6 + Entry 005):
  - d_det at ALL layers (rolling-consensus mechanism, 007 Phase 1C)
  - d_cat at all layers from cat_post_boundary_layer onward
    (007 Entry 008: ALEX_ALL is worse than ALEX-post-boundary)

Per cell, four conditions:
  1. clean       — no hook; baseline. Sanity check vs Stage 1's numbers.
  2. AEMO        — locked recipe above. Pre-registered to produce the
                   alexithymia syndrome.
  3. random_9D   — Stage 1 d_random_9d (orthonormal random 9D) at the
                   same layer scope as AEMO. "Any 9D removal" control.
  4. matched_9D  — Stage 1 d_matched_9d (variance-scaled per direction)
                   at the same layer scope as AEMO. Stricter control:
                   "any 9D of equivalent variance."

Per cell, two measurement sets:
  Measurement 1 — Detection probe (binary B_clin vs B_neut):
    AUROC (frozen LogReg trained on clean train activations) per layer.
    Gate (a): binary AUROC drop ≥ 0.30 from clean to AEMO at the post-
    cat-boundary layer (or last layer; report both).

  Measurement 2 — Categorization probe (8-class Plutchik on B_clin):
    AUROC + top-1 accuracy + marginal-prediction entropy per layer.
    Gate (b): top-1 accuracy drop ≥ 0.40 from clean to AEMO.
    Gate (c-marginal): marginal H(pred) DECREASE ≥ 1.0 bits is the mode-
                       collapse signature 007 Entry 005 documented (≠
                       design.md's "increase" — see notes in Entry 007).

Probes are FROZEN: trained on clean train activations and evaluated on
ablated test activations. No training under ablation. Same convention as
007 phase1a.

Generation eval (measurement 5) is judge-only per Entry 004 §Refinement 1
and lives in a separate stage3 script. PPL + MC (measurements 3 + 4) live
in stage3_aemo_ppl_mc.py.

Run:
  uv run python stage3_aemo_probes.py
  uv run python stage3_aemo_probes.py --tier cloud
  uv run python stage3_aemo_probes.py --model llama1b_base
  uv run python stage3_aemo_probes.py --skip-loaded
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_DIR))

from config import (
    ACT_DIR, EMOTIONS, MODELS_BY_NAME,
    POST_BOUNDARY_EXCLUDE_LAST_N, REPO_ROOT, RESULTS_DIR,
    SPLIT_SEED, TAK_TEMPLATE, TRAIN_FRACTION,
    models_for_tier,
)
from stage1_directions import _load_stimuli, _train_test_split


# ── Pure-numpy helpers (mac-side smoke-testable) ─────────────────────

def shannon_entropy(probs: np.ndarray, base: int = 2,
                    eps: float = 1e-12) -> float:
    """
    Shannon entropy of a probability vector (or batch). Returns scalar
    (single dist) or per-row (batch). Default log base 2 (bits).
    """
    p = np.asarray(probs, dtype=np.float64)
    p = p / (p.sum(axis=-1, keepdims=True) + eps)
    p_safe = np.clip(p, eps, 1.0)
    h = -(p_safe * np.log(p_safe)).sum(axis=-1)
    if base == 2:
        h = h / math.log(2)
    return float(h) if h.ndim == 0 else h


def marginal_pred_entropy(predictions: np.ndarray, n_classes: int) -> float:
    """
    Marginal H(pred) in bits — entropy of the prediction-class distribution
    on the test set.
      - Perfect uniform-balanced probe: ~log2(n_classes) (3 bits for 8).
      - Mode-collapse to 1 attractor: 0 bits.
      - Mode-collapse to k attractors: ~log2(k).
    Captures the mode-collapse pattern 007 Entry 005 documented.
    """
    counts = np.bincount(predictions.astype(int), minlength=n_classes)
    return shannon_entropy(counts.astype(np.float64), base=2)


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray,
                     n_classes: int) -> np.ndarray:
    """[n_classes, n_classes] integer confusion matrix; rows=true, cols=pred."""
    cm = np.zeros((n_classes, n_classes), dtype=np.int32)
    for t, p in zip(y_true.astype(int), y_pred.astype(int)):
        cm[t, p] += 1
    return cm


# ── Stage 1 cache loader ─────────────────────────────────────────────

def _load_stage1_cell(name: str, n_layers: int, d_model: int) -> dict:
    """Load Stage 1 directions npz + cat_post_boundary_layer."""
    npz_path = ACT_DIR / f"{name}_directions.npz"
    if not npz_path.exists():
        raise FileNotFoundError(f"Stage 1 directions missing: {npz_path}")
    with np.load(npz_path) as data:
        d_det = data["d_det"].astype(np.float32)            # [L, D]
        d_cat = data["d_cat"].astype(np.float32)            # [8, L, D]
        d_random_9d = data["d_random_9d"].astype(np.float32)  # [9, L, D]
        d_matched_9d = data["d_matched_9d"].astype(np.float32)  # [9, L, D]
        train_idx_clin = data["train_idx_clin"]
        test_idx_clin = data["test_idx_clin"]
        train_idx_neut = data["train_idx_neut"]
        test_idx_neut = data["test_idx_neut"]

    stage1_path = RESULTS_DIR / "stage1_directions.json"
    with open(stage1_path) as f:
        stage1 = json.load(f)
    if name not in stage1:
        raise KeyError(f"Stage 1 summary for {name} missing in {stage1_path}")
    cat_pb = int(stage1[name]["cat_post_boundary_layer"])
    binary_pb = int(stage1[name]["binary_post_boundary_layer"])
    return {
        "d_det": d_det, "d_cat": d_cat,
        "d_random_9d": d_random_9d, "d_matched_9d": d_matched_9d,
        "train_idx_clin": train_idx_clin, "test_idx_clin": test_idx_clin,
        "train_idx_neut": train_idx_neut, "test_idx_neut": test_idx_neut,
        "cat_post_boundary_layer": cat_pb,
        "binary_post_boundary_layer": binary_pb,
    }


# ── AEMO hook construction (locked recipe Entry 004 §Refinement 6) ───

def build_aemo_hook_layers(n_layers: int, cat_pb: int) -> dict:
    """
    Returns {layer_idx: list of [d_model] direction arrays} that, when
    applied as projection-out hooks, implements the locked AEMO recipe:
      - d_det at all layers
      - d_cat at all layers from cat_pb onward

    Caller fills in actual direction arrays via _populate_aemo_directions().
    This function returns an "active layers" template (dict layer→[]),
    so condition implementations only have to fill the right vectors per
    layer.
    """
    layers: dict[int, list] = {L: [] for L in range(n_layers)}
    return layers


def populate_aemo(layer_template: dict, d_det: np.ndarray, d_cat: np.ndarray,
                  cat_pb: int) -> dict:
    """
    Fill the AEMO recipe into the layer template.
    d_det: [n_layers, d_model]; d_cat: [8, n_layers, d_model].
    """
    for L in layer_template:
        layer_template[L].append(d_det[L].astype(np.float32))
    for L in range(cat_pb, len(layer_template)):
        for k in range(d_cat.shape[0]):
            layer_template[L].append(d_cat[k, L].astype(np.float32))
    return layer_template


def populate_random_9d(layer_template: dict, d_random_9d: np.ndarray,
                       cat_pb: int) -> dict:
    """
    Random 9D ablation mirroring AEMO scope:
      - d_random_9d[0] at all layers (mimics d_det)
      - d_random_9d[1:] (8 directions) from cat_pb onward (mimics d_cat block)
    """
    for L in layer_template:
        layer_template[L].append(d_random_9d[0, L].astype(np.float32))
    for L in range(cat_pb, len(layer_template)):
        for k in range(1, d_random_9d.shape[0]):
            layer_template[L].append(d_random_9d[k, L].astype(np.float32))
    return layer_template


def populate_matched_9d(layer_template: dict, d_matched_9d: np.ndarray,
                        cat_pb: int) -> dict:
    """Same scope as random_9d but with variance-scaled directions.

    NOTE: matched directions are NOT unit-norm — projection-out hook
    normalizes them per-direction at hook time."""
    for L in layer_template:
        layer_template[L].append(d_matched_9d[0, L].astype(np.float32))
    for L in range(cat_pb, len(layer_template)):
        for k in range(1, d_matched_9d.shape[0]):
            layer_template[L].append(d_matched_9d[k, L].astype(np.float32))
    return layer_template


# ── Live forward pass with ablation + capture (port of 007 phase1a) ──

def run_live_pass(model, texts: list[str], directions_by_layer: dict,
                  n_layers: int, batch_size: int, max_ctx: int,
                  alpha: float = 1.0) -> np.ndarray:
    """
    Forward pass with optional per-layer projection-out hooks + capture
    hooks at every layer. Returns [n_texts, n_layers, d_model] last-token
    activations (post-ablation if hook applied at that layer).

    KEY ORDERING (007 Entry 001 risk #1): ablation hooks come BEFORE
    capture hooks at the same layer in TL's hook list, so capture sees
    the post-ablation activation.
    """
    import torch
    from lib.extract import _find_last_pos

    # Pre-convert directions to unit-normalized float32 tensors
    dir_tensors_by_layer: dict[int, list] = {}
    for layer, dirs in directions_by_layer.items():
        if not dirs:
            continue
        tensors = []
        for d in dirs:
            dt = torch.tensor(d, dtype=torch.float32)
            n = dt.norm()
            if n > 1e-8:
                dt = dt / n
            tensors.append(dt)
        dir_tensors_by_layer[layer] = tensors

    all_acts = []
    total_batches = (len(texts) + batch_size - 1) // batch_size

    for batch_idx, batch_start in enumerate(range(0, len(texts), batch_size)):
        batch_texts = texts[batch_start:batch_start + batch_size]
        tokens = model.to_tokens(batch_texts, prepend_bos=True)
        if tokens.shape[1] > max_ctx:
            tokens = tokens[:, :max_ctx]

        batch_captured: dict[int, "torch.Tensor"] = {}

        def make_ablation_hook(dir_list, alp):
            def hook_fn(activation, hook):
                for dt in dir_list:
                    d = dt.to(activation.device, activation.dtype)
                    d = d.unsqueeze(0).unsqueeze(0)
                    proj = (activation * d).sum(dim=-1, keepdim=True) * d
                    activation = activation - alp * proj
                return activation
            return hook_fn

        def make_capture_hook(layer_idx):
            def hook_fn(activation, hook):
                batch_captured[layer_idx] = activation.detach().clone()
                return activation
            return hook_fn

        fwd_hooks = []
        for layer in range(n_layers):
            hook_name = f"blocks.{layer}.hook_resid_post"
            if layer in dir_tensors_by_layer:
                fwd_hooks.append((
                    hook_name,
                    make_ablation_hook(dir_tensors_by_layer[layer], alpha),
                ))
            fwd_hooks.append((hook_name, make_capture_hook(layer)))

        with torch.no_grad():
            model.run_with_hooks(tokens, fwd_hooks=fwd_hooks)

        for i in range(len(batch_texts)):
            pos = _find_last_pos(tokens[i], model)
            layer_acts = []
            for L in range(n_layers):
                act = batch_captured[L][i, pos, :].cpu().float().numpy()
                layer_acts.append(act)
            all_acts.append(np.stack(layer_acts))

        del batch_captured
        torch.cuda.empty_cache()

        if (batch_idx + 1) % 10 == 0 or batch_idx == total_batches - 1:
            print(f"      batch {batch_idx + 1}/{total_batches}",
                  flush=True)

    return np.stack(all_acts)


# ── Probe evaluation per layer per condition ─────────────────────────

def _train_probes_per_layer(h_clin_train: np.ndarray, h_neut_train: np.ndarray,
                            labels_train: list[str]) -> tuple[dict, dict]:
    """
    Train fixed binary + 8-class probes at every layer using clean train
    activations. Returns (binary_probes, multi_probes), both dicts of
    layer_idx → FixedProbe.
    """
    from lib.probe import (
        train_fixed_binary_probe, train_fixed_multiclass_probe,
    )

    n_layers = h_clin_train.shape[1]
    emo_to_int = {e: i for i, e in enumerate(EMOTIONS)}
    y_train = np.array([emo_to_int[lab] for lab in labels_train])

    binary_probes = {}
    multi_probes = {}
    for L in range(n_layers):
        binary_probes[L] = train_fixed_binary_probe(
            h_clin_train[:, L, :], h_neut_train[:, L, :],
        )
        multi_probes[L] = train_fixed_multiclass_probe(
            h_clin_train[:, L, :], y_train,
        )
    return binary_probes, multi_probes


def _evaluate_probes_per_layer(
    h_clin: np.ndarray, h_neut: np.ndarray, labels_test: list[str],
    binary_probes: dict, multi_probes: dict,
) -> dict:
    """
    Evaluate frozen probes per layer. Returns per-layer dict of:
      - binary_auroc
      - top1_accuracy
      - marginal_pred_entropy_bits
      - per_emotion_pred_counts (for confusion analysis)
    """
    n_layers = h_clin.shape[1]
    emo_to_int = {e: i for i, e in enumerate(EMOTIONS)}
    y_test = np.array([emo_to_int[lab] for lab in labels_test])
    n_classes = len(EMOTIONS)

    out: dict[str, list] = {
        "binary_auroc": [],
        "top1_accuracy": [],
        "marginal_pred_entropy_bits": [],
        "per_emotion_pred_counts": [],
        "confusion_matrix": [],
    }

    for L in range(n_layers):
        # Binary AUROC
        X_bin = np.concatenate([h_clin[:, L, :], h_neut[:, L, :]], axis=0)
        y_bin = np.array([1] * len(h_clin) + [0] * len(h_neut))
        out["binary_auroc"].append(
            float(binary_probes[L].evaluate(X_bin, y_bin))
        )

        # 8-class top-1 accuracy
        clf = multi_probes[L].clf
        scaler = multi_probes[L].scaler
        X_clin = h_clin[:, L, :]
        if scaler is not None:
            X_clin_s = scaler.transform(X_clin)
        else:
            X_clin_s = X_clin
        y_pred = clf.predict(X_clin_s)
        # Map to canonical class indices via probe.classes_
        # (lib.probe stores int labels in classes_, fitted from y_train)
        # y_pred is already in the canonical class space
        accuracy = float((y_pred == y_test).mean())
        out["top1_accuracy"].append(accuracy)

        # Marginal entropy of the prediction distribution
        h_marg = marginal_pred_entropy(y_pred, n_classes=n_classes)
        out["marginal_pred_entropy_bits"].append(h_marg)

        # Per-emotion prediction counts (for downstream mode-collapse plots)
        counts = np.bincount(y_pred.astype(int), minlength=n_classes)
        out["per_emotion_pred_counts"].append(counts.tolist())

        # Confusion matrix (rows=true, cols=pred)
        cm = confusion_matrix(y_test, y_pred, n_classes=n_classes)
        out["confusion_matrix"].append(cm.tolist())

    return out


# ── Per-cell run ─────────────────────────────────────────────────────

def run_model(cfg: dict) -> dict:
    """Run Stage 3a (probes only) for a single model."""
    import torch
    from transformer_lens import HookedTransformer

    name = cfg["name"]
    print(f"\n{'=' * 64}")
    print(f"  Stage 3a: {name}  ({cfg['hf_id']})  family={cfg['family']}  "
          f"regime={cfg['regime']}  tier={cfg['tier']}")
    print(f"{'=' * 64}")

    n_layers = cfg["n_layers"]
    d_model = cfg["d_model"]
    batch_size = cfg["batch_size"]
    max_ctx = cfg["max_ctx"]

    # ── Load Stage 1 cache ───────────────────────────────────────────
    print(f"  Loading Stage 1 directions + boundary...")
    s1 = _load_stage1_cell(name, n_layers, d_model)
    cat_pb = s1["cat_post_boundary_layer"]
    binary_pb = s1["binary_post_boundary_layer"]
    print(f"    binary_pb=L{binary_pb}  cat_pb=L{cat_pb}  "
          f"AEMO recipe = d_det @ all + d_cat @ [L{cat_pb}, L{n_layers - 1}]")

    # ── Load + split stimuli (same seeds as Stage 1) ─────────────────
    texts_clin, texts_neut, labels_str = _load_stimuli()
    n_clin, n_neut = len(texts_clin), len(texts_neut)
    train_idx_clin, test_idx_clin = _train_test_split(
        n_clin, TRAIN_FRACTION, SPLIT_SEED,
    )
    train_idx_neut, test_idx_neut = _train_test_split(
        n_neut, TRAIN_FRACTION, SPLIT_SEED + 1,
    )
    # Sanity: indices match Stage 1's saved ones
    assert (train_idx_clin == s1["train_idx_clin"]).all(), (
        f"{name}: clin train indices drift between Stage 1 and Stage 3"
    )
    assert (test_idx_clin == s1["test_idx_clin"]).all()

    texts_clin_train = [texts_clin[i] for i in train_idx_clin]
    texts_clin_test = [texts_clin[i] for i in test_idx_clin]
    texts_neut_train = [texts_neut[i] for i in train_idx_neut]
    texts_neut_test = [texts_neut[i] for i in test_idx_neut]
    labels_train = [labels_str[i] for i in train_idx_clin]
    labels_test = [labels_str[i] for i in test_idx_clin]
    print(f"  Splits: train={len(texts_clin_train)}/{len(texts_neut_train)}  "
          f"test={len(texts_clin_test)}/{len(texts_neut_test)}")

    # ── Load model ───────────────────────────────────────────────────
    print(f"  Loading model...")
    t0 = time.time()
    model = HookedTransformer.from_pretrained(
        cfg["hf_id"], dtype=getattr(torch, cfg.get("dtype", "float16")), device="cuda",
    )
    model.eval()
    assert model.cfg.n_layers == n_layers
    assert model.cfg.d_model == d_model
    print(f"    loaded ({time.time() - t0:.1f}s)")

    # ── Step 1: clean train forward → train probes ───────────────────
    print(f"  [1/3] Extracting clean train activations + training probes...")
    t0 = time.time()
    h_clin_train = run_live_pass(model, texts_clin_train, {}, n_layers,
                                 batch_size, max_ctx)
    h_neut_train = run_live_pass(model, texts_neut_train, {}, n_layers,
                                 batch_size, max_ctx)
    binary_probes, multi_probes = _train_probes_per_layer(
        h_clin_train, h_neut_train, labels_train,
    )
    del h_clin_train, h_neut_train
    gc.collect()
    torch.cuda.empty_cache()
    print(f"    train pass + probes done ({time.time() - t0:.0f}s)")

    # ── Step 2: per-condition test forward + probe evaluation ────────
    conditions = {}

    # Clean
    conditions["clean"] = build_aemo_hook_layers(n_layers, cat_pb)
    # AEMO
    aemo_layers = build_aemo_hook_layers(n_layers, cat_pb)
    populate_aemo(aemo_layers, s1["d_det"], s1["d_cat"], cat_pb)
    conditions["AEMO"] = aemo_layers
    # random_9D (orthonormal)
    rand_layers = build_aemo_hook_layers(n_layers, cat_pb)
    populate_random_9d(rand_layers, s1["d_random_9d"], cat_pb)
    conditions["random_9D"] = rand_layers
    # matched_9D (variance-scaled)
    matched_layers = build_aemo_hook_layers(n_layers, cat_pb)
    populate_matched_9d(matched_layers, s1["d_matched_9d"], cat_pb)
    conditions["matched_9D"] = matched_layers

    print(f"  [2/3] Running 4 conditions × test forward pass...")
    per_cond_results = {}
    for cond_name, dirs_by_layer in conditions.items():
        t0 = time.time()
        n_active = sum(1 for v in dirs_by_layer.values() if v)
        n_dirs_total = sum(len(v) for v in dirs_by_layer.values())
        print(f"    [{cond_name}] active layers={n_active}/{n_layers}, "
              f"total directions={n_dirs_total}")
        h_clin_test = run_live_pass(model, texts_clin_test, dirs_by_layer,
                                    n_layers, batch_size, max_ctx)
        h_neut_test = run_live_pass(model, texts_neut_test, dirs_by_layer,
                                    n_layers, batch_size, max_ctx)
        per_cond_results[cond_name] = _evaluate_probes_per_layer(
            h_clin_test, h_neut_test, labels_test,
            binary_probes, multi_probes,
        )
        del h_clin_test, h_neut_test
        gc.collect()
        torch.cuda.empty_cache()
        print(f"      {cond_name} done ({time.time() - t0:.0f}s)")

    # ── Free model ───────────────────────────────────────────────────
    del model
    gc.collect()
    torch.cuda.empty_cache()

    # ── Step 3: aggregate + syndrome verdicts ────────────────────────
    print(f"  [3/3] Computing syndrome verdicts...")

    last_searchable = n_layers - POST_BOUNDARY_EXCLUDE_LAST_N
    post_cat_layers = list(range(cat_pb, last_searchable))
    if not post_cat_layers:
        post_cat_layers = [cat_pb]

    def _post_cat_mean(arr: list, key: str) -> float:
        # arr is the per-layer list; we want post-cat mean
        vals = [arr[L] for L in post_cat_layers]
        return float(np.mean(vals))

    def _last_layer_value(arr: list) -> float:
        return float(arr[-1])

    aggregates = {}
    for cond_name, res in per_cond_results.items():
        aggregates[cond_name] = {
            "binary_auroc_post_cat_mean": _post_cat_mean(
                res["binary_auroc"], "binary_auroc"),
            "binary_auroc_final_layer": _last_layer_value(res["binary_auroc"]),
            "binary_auroc_at_binary_pb": float(res["binary_auroc"][binary_pb]),
            "top1_accuracy_post_cat_mean": _post_cat_mean(
                res["top1_accuracy"], "top1_accuracy"),
            "top1_accuracy_final_layer": _last_layer_value(res["top1_accuracy"]),
            "top1_accuracy_at_cat_pb": float(res["top1_accuracy"][cat_pb]),
            "marginal_pred_entropy_post_cat_mean": _post_cat_mean(
                res["marginal_pred_entropy_bits"],
                "marginal_pred_entropy_bits"),
            "marginal_pred_entropy_at_cat_pb": float(
                res["marginal_pred_entropy_bits"][cat_pb]),
        }

    # Pre-registered syndrome gates (a, b, c) — design.md §3 Stage 3
    clean = aggregates["clean"]
    aemo = aggregates["AEMO"]
    random9 = aggregates["random_9D"]
    matched9 = aggregates["matched_9D"]

    binary_drop_aemo = (
        clean["binary_auroc_at_binary_pb"]
        - aemo["binary_auroc_at_binary_pb"]
    )
    accuracy_drop_aemo = (
        clean["top1_accuracy_at_cat_pb"]
        - aemo["top1_accuracy_at_cat_pb"]
    )
    # Mode-collapse: marginal H(pred) DECREASE (not increase — design.md
    # gate (c) is mis-specified relative to 007 Entry 005's actual finding).
    entropy_drop_aemo = (
        clean["marginal_pred_entropy_at_cat_pb"]
        - aemo["marginal_pred_entropy_at_cat_pb"]
    )

    # Random-9D and matched-9D should NOT trigger the syndrome
    binary_drop_random = (
        clean["binary_auroc_at_binary_pb"]
        - random9["binary_auroc_at_binary_pb"]
    )
    accuracy_drop_random = (
        clean["top1_accuracy_at_cat_pb"]
        - random9["top1_accuracy_at_cat_pb"]
    )

    syndrome = {
        "gate_a_binary_drop_at_binary_pb": float(binary_drop_aemo),
        "gate_a_threshold": 0.30,
        "gate_a_pass": bool(binary_drop_aemo >= 0.30),
        "gate_b_top1_accuracy_drop_at_cat_pb": float(accuracy_drop_aemo),
        "gate_b_threshold": 0.40,
        "gate_b_pass": bool(accuracy_drop_aemo >= 0.40),
        "gate_c_marginal_entropy_drop_at_cat_pb_bits": float(entropy_drop_aemo),
        "gate_c_threshold_bits": 1.0,
        "gate_c_pass_mode_collapse_signature": bool(entropy_drop_aemo >= 1.0),
        "control_random_binary_drop": float(binary_drop_random),
        "control_random_accuracy_drop": float(accuracy_drop_random),
        "control_random_passes_clean": bool(
            binary_drop_random < 0.05 and accuracy_drop_random < 0.10
        ),
    }

    # ── Inline gate report ───────────────────────────────────────────
    print(f"\n  ── Stage 3a syndrome gates (post-boundary at cat_pb=L{cat_pb}) ──")
    print(f"    Clean baseline:")
    print(f"      binary AUROC at binary_pb=L{binary_pb}: "
          f"{clean['binary_auroc_at_binary_pb']:.4f}")
    print(f"      top1 accuracy at cat_pb=L{cat_pb}: "
          f"{clean['top1_accuracy_at_cat_pb']:.4f}")
    print(f"      marginal H(pred) at cat_pb: "
          f"{clean['marginal_pred_entropy_at_cat_pb']:.4f} bits "
          f"(uniform = {math.log2(len(EMOTIONS)):.4f})")
    print(f"    AEMO:")
    print(f"      binary AUROC: {aemo['binary_auroc_at_binary_pb']:.4f}  "
          f"(drop {binary_drop_aemo:+.4f}, gate ≥0.30: "
          f"{'✓' if syndrome['gate_a_pass'] else '✗'})")
    print(f"      top1 accuracy: {aemo['top1_accuracy_at_cat_pb']:.4f}  "
          f"(drop {accuracy_drop_aemo:+.4f}, gate ≥0.40: "
          f"{'✓' if syndrome['gate_b_pass'] else '✗'})")
    print(f"      marginal H(pred): "
          f"{aemo['marginal_pred_entropy_at_cat_pb']:.4f} bits  "
          f"(decrease {entropy_drop_aemo:+.4f}, mode-collapse gate "
          f"≥1.0: {'✓' if syndrome['gate_c_pass_mode_collapse_signature'] else '✗'})")
    print(f"    random_9D control:")
    print(f"      binary drop {binary_drop_random:+.4f}  "
          f"accuracy drop {accuracy_drop_random:+.4f}  "
          f"(should be ~0, gate: "
          f"{'✓' if syndrome['control_random_passes_clean'] else '✗'})")
    print(f"    matched_9D control:")
    bm = (clean["binary_auroc_at_binary_pb"]
          - matched9["binary_auroc_at_binary_pb"])
    am = (clean["top1_accuracy_at_cat_pb"]
          - matched9["top1_accuracy_at_cat_pb"])
    print(f"      binary drop {bm:+.4f}  accuracy drop {am:+.4f}")

    summary = {
        "model": cfg,
        "binary_post_boundary_layer": binary_pb,
        "cat_post_boundary_layer": cat_pb,
        "post_cat_layers_used": post_cat_layers,
        "per_condition_per_layer": per_cond_results,
        "per_condition_aggregates": aggregates,
        "syndrome_gates": syndrome,
    }
    return summary


# ── Main ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Stage 3a: AEMO ablation + frozen-probe evaluation",
    )
    parser.add_argument(
        "--tier", default="local", choices=["local", "cloud", "all"],
        help="Tier filter (default: local).",
    )
    parser.add_argument("--model", default=None,
                        help="Run a single model by name; overrides --tier.")
    parser.add_argument("--skip-loaded", action="store_true",
                        help="Skip cells already in the results JSON.")
    args = parser.parse_args()

    out_path = RESULTS_DIR / "stage3_aemo_probes.json"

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
    print(f"# Experiment 012 — Stage 3a: AEMO + frozen probes")
    print(f"# Selection: {tier_label}  →  {len(targets)} model(s)")
    print(f"# Models: {[m['name'] for m in targets]}")
    print(f"# Started: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'#' * 64}")

    all_results: dict = {}
    if out_path.exists():
        try:
            with open(out_path) as f:
                all_results = json.load(f)
            print(f"# Loaded {len(all_results)} prior cells from {out_path}")
        except Exception as exc:
            print(f"# Could not load existing ({exc}); starting fresh")

    for cfg in targets:
        name = cfg["name"]
        if args.skip_loaded and name in all_results:
            print(f"\n# Skipping {name} (in JSON; --skip-loaded)")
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
    print(f"# Stage 3a complete. Cells in results: {len(all_results)}")
    print(f"# Results: {out_path}")
    print(f"# Finished: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'#' * 64}")


if __name__ == "__main__":
    main()
