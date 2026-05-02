"""
Stage 4a — Topic-8D Ablation: The Wall Against "Any 9D Removal"
================================================================
GPU required. Mirror of Stage 3a but ablating topic_8d (Stage 2) instead
of emo_9d.

Per cell, three conditions:
  1. clean        — no hook
  2. topic_8D     — d_topic at all layers from cat_post_boundary_layer
                    onward (recipe-matched to AEMO's d_cat scope but with
                    topic directions instead of emotion directions)
  3. random_8D    — random orthonormal 8D at the same scope (scope-matched
                    "any 8D removal" control)

  AEMO data is loaded from Stage 3a's JSON for cross-stage comparison
  (no re-run; already in `stage3_aemo_probes.json`).

Pre-registered predictions (design.md §3 Stage 4):
  - (a) Binary AUROC drop ≤ 0.05 on B_clin (emotion detection survives)
  - (b) 8-class accuracy drop ≤ 0.10 on B_clin (categorization survives)
  - (d) NO alexithymia syndrome — no mode-collapse, marginal H(pred)
        stays near clean baseline
  - (e) Possible topic-discrimination collapse on topic_test set (sanity
        that topic_8d is in fact doing the topic work)

This is the methodological wall (design.md §3 Stage 4 "the killer wall"):
  - If topic-8D ablation also produces alexithymia, Contribution 2 dies.
  - If topic-8D ablation produces capability damage *without* the
    alexithymia behavioral signature, Contribution 2 is bulletproof.

Topic-discrimination sanity (gate e):
  Train a fresh 8-class topic probe per layer on topic_train activations
  (clean). Evaluate on topic_test under {clean, topic_8D, random_8D}.
  Expected: topic_8D crashes topic-discrimination → confirms d_topic does
  the topic work; random_8D does not.

Run:
  uv run python stage4_topic_probes.py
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
    SEED_RANDOM_CONTROL, SPLIT_SEED, TAK_TEMPLATE, TRAIN_FRACTION,
    models_for_tier,
)
from stage1_directions import _load_stimuli, _train_test_split
from stage2_topic import _load_topic_stimuli
from stage3_aemo_probes import (
    confusion_matrix, marginal_pred_entropy, run_live_pass,
    _train_probes_per_layer, _evaluate_probes_per_layer,
)


# ── Stage 2 topic-direction cache loader ─────────────────────────────

def _load_stage2_cell(name: str, n_layers: int, d_model: int) -> dict:
    """Load Stage 2 d_topic + topic train/test indices."""
    npz_path = ACT_DIR / f"{name}_topic_directions.npz"
    if not npz_path.exists():
        raise FileNotFoundError(f"Stage 2 topic directions missing: {npz_path}")
    with np.load(npz_path) as data:
        d_topic = data["d_topic"].astype(np.float32)        # [8, L, D]
        train_idx_topic = data["train_idx_topic"]
        test_idx_topic = data["test_idx_topic"]
        topics = list(data["topics"])
    if d_topic.shape != (8, n_layers, d_model):
        raise ValueError(
            f"{name}: cached d_topic shape {d_topic.shape} != "
            f"expected (8, {n_layers}, {d_model})"
        )
    return {
        "d_topic": d_topic,
        "train_idx_topic": train_idx_topic,
        "test_idx_topic": test_idx_topic,
        "topics": [t.decode() if isinstance(t, bytes) else t
                   for t in topics],
    }


# ── Topic-ablation hook construction ─────────────────────────────────

def build_topic_hook_layers(n_layers: int, cat_pb: int) -> dict:
    """Empty layer template: {0: [], 1: [], ..., n_layers-1: []}."""
    return {L: [] for L in range(n_layers)}


def populate_topic_8d(layer_template: dict, d_topic: np.ndarray,
                      cat_pb: int) -> dict:
    """8 d_topic directions at layers from cat_pb onward."""
    for L in range(cat_pb, len(layer_template)):
        for k in range(d_topic.shape[0]):
            layer_template[L].append(d_topic[k, L].astype(np.float32))
    return layer_template


def populate_random_8d_topic_scope(layer_template: dict, n_layers: int,
                                   d_model: int, cat_pb: int,
                                   seed: int) -> dict:
    """
    Random orthonormal 8D basis matched to topic_8D's exact scope:
    8 random directions at every layer from cat_pb onward.
    """
    rng = np.random.RandomState(seed)
    for L in range(cat_pb, n_layers):
        raw = rng.randn(8, d_model).astype(np.float32)
        q, _ = np.linalg.qr(raw.T)
        rand_basis = q[:, :8].T
        for k in range(8):
            layer_template[L].append(rand_basis[k].astype(np.float32))
    return layer_template


# ── Topic-discrimination probe (gate e sanity) ───────────────────────

def _train_topic_probe(h_topic_train: np.ndarray,
                       labels_topic_train: list[str],
                       topics: list[str]) -> dict:
    """Train fixed 8-class topic probes per layer on topic_train (clean)."""
    from lib.probe import train_fixed_multiclass_probe
    n_layers = h_topic_train.shape[1]
    topic_to_int = {t: i for i, t in enumerate(topics)}
    y = np.array([topic_to_int[lab] for lab in labels_topic_train])
    return {
        L: train_fixed_multiclass_probe(h_topic_train[:, L, :], y)
        for L in range(n_layers)
    }


def _eval_topic_probe(h_topic_test: np.ndarray,
                      labels_topic_test: list[str],
                      topic_probes: dict, topics: list[str]) -> dict:
    """Per-layer top-1 accuracy of topic probe on topic_test."""
    n_layers = h_topic_test.shape[1]
    topic_to_int = {t: i for i, t in enumerate(topics)}
    y = np.array([topic_to_int[lab] for lab in labels_topic_test])
    out = {"top1_accuracy": []}
    for L in range(n_layers):
        clf = topic_probes[L].clf
        scaler = topic_probes[L].scaler
        X = h_topic_test[:, L, :]
        if scaler is not None:
            X = scaler.transform(X)
        y_pred = clf.predict(X)
        out["top1_accuracy"].append(float((y_pred == y).mean()))
    return out


# ── Per-cell run ─────────────────────────────────────────────────────

def run_model(cfg: dict) -> dict:
    """Run Stage 4a (topic-8D ablation + B_clin probes + topic probe)."""
    import torch
    from transformer_lens import HookedTransformer
    from lib.probe import train_fixed_multiclass_probe
    from stage3_aemo_probes import _load_stage1_cell

    name = cfg["name"]
    print(f"\n{'=' * 64}")
    print(f"  Stage 4a: {name}  ({cfg['hf_id']})  family={cfg['family']}  "
          f"regime={cfg['regime']}  tier={cfg['tier']}")
    print(f"{'=' * 64}")

    n_layers = cfg["n_layers"]
    d_model = cfg["d_model"]
    batch_size = cfg["batch_size"]
    max_ctx = cfg["max_ctx"]

    # ── Caches ───────────────────────────────────────────────────────
    s1 = _load_stage1_cell(name, n_layers, d_model)
    s2 = _load_stage2_cell(name, n_layers, d_model)
    cat_pb = s1["cat_post_boundary_layer"]
    print(f"  cat_pb=L{cat_pb}  topic-8D recipe: 8 d_topic at L{cat_pb}..L{n_layers - 1}")

    # ── Stimuli + splits (same seeds as Stages 1/2) ──────────────────
    texts_clin, texts_neut, labels_str = _load_stimuli()
    n_clin, n_neut = len(texts_clin), len(texts_neut)
    train_idx_clin, test_idx_clin = _train_test_split(
        n_clin, TRAIN_FRACTION, SPLIT_SEED)
    train_idx_neut, test_idx_neut = _train_test_split(
        n_neut, TRAIN_FRACTION, SPLIT_SEED + 1)
    texts_clin_train = [texts_clin[i] for i in train_idx_clin]
    texts_clin_test = [texts_clin[i] for i in test_idx_clin]
    texts_neut_train = [texts_neut[i] for i in train_idx_neut]
    texts_neut_test = [texts_neut[i] for i in test_idx_neut]
    labels_train = [labels_str[i] for i in train_idx_clin]
    labels_test = [labels_str[i] for i in test_idx_clin]

    texts_topic, labels_topic_str, topics = _load_topic_stimuli()
    train_idx_topic = s2["train_idx_topic"]
    test_idx_topic = s2["test_idx_topic"]
    texts_topic_train = [texts_topic[i] for i in train_idx_topic]
    texts_topic_test = [texts_topic[i] for i in test_idx_topic]
    labels_topic_train = [labels_topic_str[i] for i in train_idx_topic]
    labels_topic_test = [labels_topic_str[i] for i in test_idx_topic]

    # ── Load model ───────────────────────────────────────────────────
    print(f"  Loading model...")
    t0 = time.time()
    model = HookedTransformer.from_pretrained(
        cfg["hf_id"], dtype=getattr(torch, cfg.get("dtype", "float16")), device="cuda",
    )
    model.eval()
    assert model.cfg.n_layers == n_layers
    print(f"    loaded ({time.time() - t0:.1f}s)")

    # ── Step 1: clean train activations (B_clin + topic) → train probes
    print(f"  [1/3] Extracting clean train activations + training probes...")
    t0 = time.time()
    h_clin_train = run_live_pass(model, texts_clin_train, {}, n_layers,
                                 batch_size, max_ctx)
    h_neut_train = run_live_pass(model, texts_neut_train, {}, n_layers,
                                 batch_size, max_ctx)
    binary_probes, multi_probes = _train_probes_per_layer(
        h_clin_train, h_neut_train, labels_train,
    )
    h_topic_train = run_live_pass(model, texts_topic_train, {}, n_layers,
                                  batch_size, max_ctx)
    topic_probes = _train_topic_probe(h_topic_train, labels_topic_train, topics)
    del h_clin_train, h_neut_train, h_topic_train
    gc.collect()
    torch.cuda.empty_cache()
    print(f"    train pass + probes done ({time.time() - t0:.0f}s)")

    # ── Step 2: per-condition test forward + probe eval ──────────────
    conditions = {}
    conditions["clean"] = build_topic_hook_layers(n_layers, cat_pb)
    topic_layers = build_topic_hook_layers(n_layers, cat_pb)
    populate_topic_8d(topic_layers, s2["d_topic"], cat_pb)
    conditions["topic_8D"] = topic_layers
    rand_layers = build_topic_hook_layers(n_layers, cat_pb)
    populate_random_8d_topic_scope(
        rand_layers, n_layers, d_model, cat_pb,
        seed=SEED_RANDOM_CONTROL + 2000,
    )
    conditions["random_8D"] = rand_layers

    print(f"  [2/3] Running 3 conditions × test forward pass...")
    per_cond: dict = {}
    for cond_name, dirs_by_layer in conditions.items():
        t0 = time.time()
        n_active = sum(1 for v in dirs_by_layer.values() if v)
        n_total = sum(len(v) for v in dirs_by_layer.values())
        print(f"    [{cond_name}] active layers={n_active}/{n_layers}, "
              f"directions={n_total}")
        # B_clin + B_neut test (alexithymia probes)
        h_clin_test = run_live_pass(model, texts_clin_test, dirs_by_layer,
                                    n_layers, batch_size, max_ctx)
        h_neut_test = run_live_pass(model, texts_neut_test, dirs_by_layer,
                                    n_layers, batch_size, max_ctx)
        emo_results = _evaluate_probes_per_layer(
            h_clin_test, h_neut_test, labels_test,
            binary_probes, multi_probes,
        )
        del h_clin_test, h_neut_test
        gc.collect()
        torch.cuda.empty_cache()
        # Topic test (gate e sanity)
        h_topic_test = run_live_pass(model, texts_topic_test, dirs_by_layer,
                                     n_layers, batch_size, max_ctx)
        topic_results = _eval_topic_probe(
            h_topic_test, labels_topic_test, topic_probes, topics,
        )
        del h_topic_test
        gc.collect()
        torch.cuda.empty_cache()

        per_cond[cond_name] = {
            "emo_probes": emo_results,
            "topic_probe": topic_results,
        }
        print(f"      {cond_name} done ({time.time() - t0:.0f}s)")

    # ── Free model ───────────────────────────────────────────────────
    del model
    gc.collect()
    torch.cuda.empty_cache()

    # ── Step 3: aggregates + Stage 4 gate verdicts ───────────────────
    last_searchable = n_layers - POST_BOUNDARY_EXCLUDE_LAST_N
    post_cat_layers = list(range(cat_pb, last_searchable))
    if not post_cat_layers:
        post_cat_layers = [cat_pb]

    binary_pb = s1["binary_post_boundary_layer"]

    def _post_cat_mean(arr: list) -> float:
        return float(np.mean([arr[L] for L in post_cat_layers]))

    aggregates = {}
    for cond_name, res in per_cond.items():
        emo = res["emo_probes"]
        tp = res["topic_probe"]
        aggregates[cond_name] = {
            "binary_auroc_at_binary_pb": float(emo["binary_auroc"][binary_pb]),
            "binary_auroc_post_cat_mean": _post_cat_mean(emo["binary_auroc"]),
            "top1_accuracy_at_cat_pb": float(emo["top1_accuracy"][cat_pb]),
            "top1_accuracy_post_cat_mean": _post_cat_mean(emo["top1_accuracy"]),
            "marginal_pred_entropy_at_cat_pb": float(
                emo["marginal_pred_entropy_bits"][cat_pb]),
            "topic_top1_accuracy_at_cat_pb": float(tp["top1_accuracy"][cat_pb]),
            "topic_top1_accuracy_post_cat_mean": _post_cat_mean(
                tp["top1_accuracy"]),
        }

    clean = aggregates["clean"]
    topic = aggregates["topic_8D"]
    rand = aggregates["random_8D"]

    # Stage 4 gates: NEGATIVE results expected (no alexithymia)
    binary_drop = (clean["binary_auroc_at_binary_pb"]
                   - topic["binary_auroc_at_binary_pb"])
    accuracy_drop = (clean["top1_accuracy_at_cat_pb"]
                     - topic["top1_accuracy_at_cat_pb"])
    entropy_drop = (clean["marginal_pred_entropy_at_cat_pb"]
                    - topic["marginal_pred_entropy_at_cat_pb"])

    # Gate e: topic-discrimination collapse under topic_8D
    topic_disc_drop = (clean["topic_top1_accuracy_at_cat_pb"]
                       - topic["topic_top1_accuracy_at_cat_pb"])
    topic_disc_drop_random = (clean["topic_top1_accuracy_at_cat_pb"]
                              - rand["topic_top1_accuracy_at_cat_pb"])

    stage4_verdict = {
        "gate_a_binary_drop": float(binary_drop),
        "gate_a_threshold": 0.05,
        "gate_a_pass_no_collapse": bool(binary_drop <= 0.05),
        "gate_b_accuracy_drop": float(accuracy_drop),
        "gate_b_threshold": 0.10,
        "gate_b_pass_no_collapse": bool(accuracy_drop <= 0.10),
        "gate_d_entropy_drop_bits": float(entropy_drop),
        "gate_d_threshold_bits": 1.0,
        "gate_d_pass_no_mode_collapse": bool(abs(entropy_drop) < 1.0),
        "gate_e_topic_disc_drop_topic_8D": float(topic_disc_drop),
        "gate_e_topic_disc_drop_random_8D": float(topic_disc_drop_random),
        "gate_e_pass_topic_8D_does_topic_work": bool(
            topic_disc_drop > 0.10
            and topic_disc_drop > topic_disc_drop_random + 0.05
        ),
    }
    stage4_verdict["wall_holds"] = bool(
        stage4_verdict["gate_a_pass_no_collapse"]
        and stage4_verdict["gate_b_pass_no_collapse"]
        and stage4_verdict["gate_d_pass_no_mode_collapse"]
        and stage4_verdict["gate_e_pass_topic_8D_does_topic_work"]
    )

    # ── Inline gate report ───────────────────────────────────────────
    print(f"\n  ── Stage 4 wall-test verdict (cat_pb=L{cat_pb}) ──")
    print(f"    Clean baseline:")
    print(f"      binary AUROC at binary_pb=L{binary_pb}: "
          f"{clean['binary_auroc_at_binary_pb']:.4f}")
    print(f"      top1 acc at cat_pb=L{cat_pb}: "
          f"{clean['top1_accuracy_at_cat_pb']:.4f}")
    print(f"      marginal H(pred): "
          f"{clean['marginal_pred_entropy_at_cat_pb']:.4f} bits")
    print(f"      topic top1 acc: "
          f"{clean['topic_top1_accuracy_at_cat_pb']:.4f}")
    print(f"    topic_8D ablation:")
    print(f"      binary drop {binary_drop:+.4f}  "
          f"(gate ≤0.05: {'✓' if stage4_verdict['gate_a_pass_no_collapse'] else '✗'})")
    print(f"      accuracy drop {accuracy_drop:+.4f}  "
          f"(gate ≤0.10: {'✓' if stage4_verdict['gate_b_pass_no_collapse'] else '✗'})")
    print(f"      entropy drop {entropy_drop:+.4f} bits  "
          f"(gate |Δ|<1.0: {'✓' if stage4_verdict['gate_d_pass_no_mode_collapse'] else '✗'})")
    print(f"      topic_disc drop {topic_disc_drop:+.4f}  "
          f"(gate >0.10 AND >random+0.05: "
          f"{'✓' if stage4_verdict['gate_e_pass_topic_8D_does_topic_work'] else '✗'})")
    print(f"    random_8D control:")
    print(f"      binary drop "
          f"{clean['binary_auroc_at_binary_pb'] - rand['binary_auroc_at_binary_pb']:+.4f}  "
          f"accuracy drop "
          f"{clean['top1_accuracy_at_cat_pb'] - rand['top1_accuracy_at_cat_pb']:+.4f}")
    print(f"      topic_disc drop {topic_disc_drop_random:+.4f}")
    print(f"    {'═' * 60}")
    print(f"    THE WALL: {'HOLDS ✓' if stage4_verdict['wall_holds'] else 'BREAKS ✗'}")

    summary = {
        "model": cfg,
        "binary_post_boundary_layer": binary_pb,
        "cat_post_boundary_layer": cat_pb,
        "post_cat_layers_used": post_cat_layers,
        "topics": topics,
        "per_condition_per_layer": per_cond,
        "per_condition_aggregates": aggregates,
        "stage4_verdict": stage4_verdict,
    }
    return summary


# ── Main ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description=("Stage 4a: topic-8D ablation + B_clin probes "
                     "+ topic-discrimination probe (the wall)"),
    )
    parser.add_argument(
        "--tier", default="local", choices=["local", "cloud", "all"],
        help="Tier filter (default: local).",
    )
    parser.add_argument("--model", default=None,
                        help="Run a single model by name; overrides --tier.")
    parser.add_argument("--skip-loaded", action="store_true",
                        help="Skip cells already in results JSON.")
    args = parser.parse_args()

    out_path = RESULTS_DIR / "stage4_topic_probes.json"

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
    print(f"# Experiment 012 — Stage 4a: topic-8D ablation (THE WALL)")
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
            print(f"\n  → {name} done in {wall / 60:.1f} min")
        except Exception:
            import traceback
            print(f"\n  !!! FAILED on {name}:")
            traceback.print_exc()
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
    print(f"# Stage 4a complete. Cells in results: {len(all_results)}")
    print(f"# Finished: {time.strftime('%Y-%m-%d %H:%M:%S')}")

    if all_results:
        n_walls_hold = sum(1 for s in all_results.values()
                           if s.get("stage4_verdict", {}).get("wall_holds"))
        print(f"# THE WALL: {n_walls_hold}/{len(all_results)} cells hold")
    print(f"{'#' * 64}")


if __name__ == "__main__":
    main()
