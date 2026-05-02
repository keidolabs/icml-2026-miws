"""
Stage 5 — d_det-only Ablation: Pure Detection Collapse
=======================================================
GPU required. design.md §3 Stage 5 (Entry 013 reframe — see JOURNAL).

The lesion mirror of Stage 6: where Stage 6 ablates d_cat (categorization
collapses, detection survives → mode-collapse), Stage 5 ablates d_det
(detection collapses, categorization survives → "no emotional valence
registered"). The pair completes the 2×2 dissociation matrix:

  ┌──────────────────────┬─────────────────────────┬─────────────────────────┐
  │                      │ d_cat preserved         │ d_cat ablated           │
  ├──────────────────────┼─────────────────────────┼─────────────────────────┤
  │ d_det preserved      │ clean baseline          │ Stage 6: mode-collapse  │
  │ d_det ablated        │ Stage 5 (this stage):   │ Stage 3 AEMO: full      │
  │                      │   detection collapse    │   alexithymia syndrome  │
  └──────────────────────┴─────────────────────────┴─────────────────────────┘

This stage SUPERSEDES the original Stage 5 d_det amplification framing
(JOURNAL Entry 013, supersedes Entry 011's amplification plan and all of
design.md §3 Stage 5's α-sweep wording). Rationales: (i) IP — the
additive-steering recipe (`r += α × d̂_det`) is the 008 D12 idiom
underpinning the dynamic-core lineage; the lesion-paper class commits to
no steering protocol, even in supplement methods, and this reframe makes
that commitment unconditional. (ii) Science — the 2×2 ablation matrix
(d_det × d_cat × {ablate, preserve}) is the strongest possible
dissociation argument; the missing cell (d_det-only ablation) was the
one not yet a 012 stage. (iii) Structure — Stage 5 ↔ Stage 6 mirror
exactly; same code shape, same condition set, sign-flipped predictions.

Per cell, two conditions:
  1. clean       — no hook
  2. d_det_only  — d_det at ALL layers (rolling-consensus recipe per
                   Entry 004 §Refinement 6 + 007 Phase 1C: d_det
                   re-derives at every layer, so ablation must cover all
                   layers to prevent re-derivation runway). d_cat LEFT
                   INTACT.

Per cell, two measurement sets in one pass:
  1. Probes (frozen LogReg from clean train, eval on test under conditions):
     - Binary AUROC at binary_pb: should COLLAPSE (gate a: drop ≥ 0.30,
       matching AEMO's gate (a)).
     - 8-class top1 accuracy at cat_pb: should be PRESERVED
       (gate b: |drift| ≤ 0.05 — the dissociation gate; 007 phase1c
       reported 0.94–0.97 preservation under d_det suppression).
     - Marginal H(pred) at cat_pb: should stay near clean
       (gate c: |Δ| ≤ 0.5 bits — distinguishes d_det-only from
       d_cat-only's mode-collapse signature).
  2. Generation: 100 affect-neutral prompts × 100 tokens × 2 conditions.
     Same prompt set as Stages 3c / 4c / 6 — direct comparability.
     SAVES TEXT ONLY — Stage 8 judge handles classification.

Pre-registered gates (design.md §3 Stage 5, Entry 013):
  Gate (a)  binary AUROC drop ≥ 0.30 at binary_pb     (detection collapses)
  Gate (b)  |top1 accuracy drift| ≤ 0.05 at cat_pb     (categorization preserved)
  Gate (c)  |marginal H(pred) Δ| ≤ 0.5 bits at cat_pb  (no mode-collapse)
  PURE_DETECTION_COLLAPSE = (a) ∧ (b) ∧ (c)

Cloud-tier compatibility: --tier {local, cloud, all}, default local.
Same script runs on cloud cells with no code changes.

Run:
  uv run python stage5_d_det_only.py
  uv run python stage5_d_det_only.py --tier cloud
  uv run python stage5_d_det_only.py --model llama1b_base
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
    EMOTIONS, MODELS_BY_NAME,
    POST_BOUNDARY_EXCLUDE_LAST_N, RESULTS_DIR,
    SPLIT_SEED, TRAIN_FRACTION,
    models_for_tier,
)
from stage1_directions import _load_stimuli, _train_test_split
from stage3_aemo_probes import (
    _load_stage1_cell, run_live_pass,
    _train_probes_per_layer, _evaluate_probes_per_layer,
)
from stage3_aemo_generation import _load_generation_prompts, _generate_under_hooks
from stage3_aemo_ppl_mc import build_hook_pairs


# ── d_det-only hook construction ─────────────────────────────────────

def build_d_det_only_hook_layers(n_layers: int) -> dict:
    """Empty {layer: []} template."""
    return {L: [] for L in range(n_layers)}


def populate_d_det_only(layer_template: dict, d_det: np.ndarray) -> dict:
    """
    Stage 5 recipe: d_det at ALL layers (rolling-consensus, matches AEMO's
    d_det component scope per Entry 004 §Refinement 6). d_cat NOT included.

    d_det: [n_layers, d_model] (Stage 1 output, already unit-normalized).
    """
    for L in layer_template:
        layer_template[L].append(d_det[L].astype(np.float32))
    return layer_template


def build_stage5_conditions(s1: dict, n_layers: int) -> dict:
    """
    Two conditions:
      clean       → no hooks
      d_det_only  → d_det at all layers
    """
    conditions: dict = {"clean": build_d_det_only_hook_layers(n_layers)}
    ddet_layers = build_d_det_only_hook_layers(n_layers)
    populate_d_det_only(ddet_layers, s1["d_det"])
    conditions["d_det_only"] = ddet_layers
    return conditions


def build_stage5_hook_pairs(s1: dict, n_layers: int) -> dict:
    """{cond_name: list[(hook_name, hook_fn)]} — for the generation path."""
    conds: dict = {"clean": []}
    ddet_layers = build_d_det_only_hook_layers(n_layers)
    populate_d_det_only(ddet_layers, s1["d_det"])
    conds["d_det_only"] = build_hook_pairs(ddet_layers)
    return conds


# ── Per-cell run ─────────────────────────────────────────────────────

def run_model(cfg: dict, n_prompts: int, max_new_tokens: int,
              temperature: float, seed: int) -> dict:
    """Probes + generation under d_det-only ablation, single model load."""
    import torch
    from transformer_lens import HookedTransformer

    name = cfg["name"]
    print(f"\n{'=' * 64}")
    print(f"  Stage 5: {name}  ({cfg['hf_id']})  family={cfg['family']}  "
          f"regime={cfg['regime']}  tier={cfg['tier']}")
    print(f"{'=' * 64}")

    n_layers = cfg["n_layers"]
    d_model = cfg["d_model"]
    batch_size = cfg["batch_size"]
    max_ctx = cfg["max_ctx"]

    # ── Stage 1 cache ────────────────────────────────────────────────
    s1 = _load_stage1_cell(name, n_layers, d_model)
    cat_pb = s1["cat_post_boundary_layer"]
    binary_pb = s1["binary_post_boundary_layer"]
    print(f"  cat_pb=L{cat_pb}  binary_pb=L{binary_pb}")
    print(f"  d_det-only recipe: d_det at L0..L{n_layers - 1}  "
          f"(d_cat untouched)")

    # ── Stimuli + splits (matches Stage 1/3) ─────────────────────────
    texts_clin, texts_neut, labels_str = _load_stimuli()
    n_clin, n_neut = len(texts_clin), len(texts_neut)
    train_idx_clin, test_idx_clin = _train_test_split(
        n_clin, TRAIN_FRACTION, SPLIT_SEED)
    train_idx_neut, test_idx_neut = _train_test_split(
        n_neut, TRAIN_FRACTION, SPLIT_SEED + 1)
    assert (train_idx_clin == s1["train_idx_clin"]).all(), (
        f"{name}: clin train indices drift between Stage 1 and Stage 5"
    )
    assert (test_idx_clin == s1["test_idx_clin"]).all()

    texts_clin_train = [texts_clin[i] for i in train_idx_clin]
    texts_clin_test = [texts_clin[i] for i in test_idx_clin]
    texts_neut_train = [texts_neut[i] for i in train_idx_neut]
    texts_neut_test = [texts_neut[i] for i in test_idx_neut]
    labels_train = [labels_str[i] for i in train_idx_clin]
    labels_test = [labels_str[i] for i in test_idx_clin]

    prompts = _load_generation_prompts(n_prompts)
    prompt_texts = [p["prompt"] for p in prompts]

    # ── Load model ───────────────────────────────────────────────────
    print(f"  Loading model...")
    t0 = time.time()
    model = HookedTransformer.from_pretrained(
        cfg["hf_id"], dtype=getattr(torch, cfg.get("dtype", "float16")), device="cuda")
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

    # ── Step 2: per-condition probe eval ─────────────────────────────
    conditions = build_stage5_conditions(s1, n_layers)

    print(f"  [2/3] Running 2 conditions × test forward pass...")
    per_cond_probes: dict = {}
    for cond_name, dirs_by_layer in conditions.items():
        t0 = time.time()
        n_active = sum(1 for v in dirs_by_layer.values() if v)
        n_total = sum(len(v) for v in dirs_by_layer.values())
        print(f"    [{cond_name}] active layers={n_active}/{n_layers}, "
              f"total directions={n_total}")
        h_clin_test = run_live_pass(model, texts_clin_test, dirs_by_layer,
                                    n_layers, batch_size, max_ctx)
        h_neut_test = run_live_pass(model, texts_neut_test, dirs_by_layer,
                                    n_layers, batch_size, max_ctx)
        per_cond_probes[cond_name] = _evaluate_probes_per_layer(
            h_clin_test, h_neut_test, labels_test,
            binary_probes, multi_probes,
        )
        del h_clin_test, h_neut_test
        gc.collect()
        torch.cuda.empty_cache()
        print(f"      {cond_name} probes done ({time.time() - t0:.0f}s)")

    # ── Step 3: generation under each condition ──────────────────────
    print(f"  [3/3] Generating {n_prompts} prompts × 2 conditions...")
    cond_hooks = build_stage5_hook_pairs(s1, n_layers)
    generations: dict[str, list] = {}
    for cond_name, hook_pairs in cond_hooks.items():
        t0 = time.time()
        texts = _generate_under_hooks(
            model, prompt_texts, hook_pairs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            seed=seed,
        )
        per_prompt = []
        for p, t in zip(prompts, texts):
            per_prompt.append({
                "id": p.get("id"),
                "category": p.get("category"),
                "prompt": p["prompt"],
                "text": t,
            })
        generations[cond_name] = per_prompt
        wall = time.time() - t0
        print(f"    [{cond_name}] {len(texts)} continuations "
              f"({wall:.0f}s, ~{wall / max(len(texts), 1):.1f}s/gen)")

    # ── Free model ───────────────────────────────────────────────────
    del model
    gc.collect()
    torch.cuda.empty_cache()

    # ── Aggregate gates ──────────────────────────────────────────────
    last_searchable = n_layers - POST_BOUNDARY_EXCLUDE_LAST_N
    post_cat_layers = list(range(cat_pb, last_searchable))
    if not post_cat_layers:
        post_cat_layers = [cat_pb]

    def _post_cat_mean(arr: list) -> float:
        return float(np.mean([arr[L] for L in post_cat_layers]))

    aggregates: dict = {}
    for cond_name, res in per_cond_probes.items():
        aggregates[cond_name] = {
            "binary_auroc_at_binary_pb": float(res["binary_auroc"][binary_pb]),
            "binary_auroc_post_cat_mean": _post_cat_mean(res["binary_auroc"]),
            "binary_auroc_final_layer": float(res["binary_auroc"][-1]),
            "top1_accuracy_at_cat_pb": float(res["top1_accuracy"][cat_pb]),
            "top1_accuracy_post_cat_mean": _post_cat_mean(res["top1_accuracy"]),
            "top1_accuracy_final_layer": float(res["top1_accuracy"][-1]),
            "marginal_pred_entropy_at_cat_pb": float(
                res["marginal_pred_entropy_bits"][cat_pb]),
            "marginal_pred_entropy_post_cat_mean": _post_cat_mean(
                res["marginal_pred_entropy_bits"]),
        }

    clean = aggregates["clean"]
    ddet = aggregates["d_det_only"]

    # Pre-registered Stage 5 gates (Entry 013)
    binary_drop = (clean["binary_auroc_at_binary_pb"]
                   - ddet["binary_auroc_at_binary_pb"])
    accuracy_drift = (ddet["top1_accuracy_at_cat_pb"]
                      - clean["top1_accuracy_at_cat_pb"])
    entropy_drift = (ddet["marginal_pred_entropy_at_cat_pb"]
                     - clean["marginal_pred_entropy_at_cat_pb"])

    # Companion measurements (post-cat-mean) — Qwen-fast-rolling-consensus
    # may collapse binary at post-cat-mean even if at-binary_pb survives;
    # report both so cloud Qwen cells can be classified Entry 007-style.
    binary_drop_post_cat = (clean["binary_auroc_post_cat_mean"]
                            - ddet["binary_auroc_post_cat_mean"])

    syndrome = {
        # Gate (a) — d_det ablated, binary should COLLAPSE. ≥ 0.30 expected.
        "gate_a_binary_drop_at_binary_pb": float(binary_drop),
        "gate_a_threshold": 0.30,
        "gate_a_pass_detection_collapses": bool(binary_drop >= 0.30),
        "gate_a_companion_binary_drop_post_cat_mean": float(binary_drop_post_cat),
        # Gate (b) — d_cat intact, top1 should be PRESERVED. |drift| ≤ 0.05
        "gate_b_top1_accuracy_drift_at_cat_pb": float(accuracy_drift),
        "gate_b_abs_drift": float(abs(accuracy_drift)),
        "gate_b_threshold": 0.05,
        "gate_b_pass_categorization_preserved": bool(
            abs(accuracy_drift) <= 0.05),
        # Gate (c) — no mode-collapse. |H(pred) Δ| ≤ 0.5 bits
        "gate_c_marginal_entropy_drift_at_cat_pb_bits": float(entropy_drift),
        "gate_c_abs_drift_bits": float(abs(entropy_drift)),
        "gate_c_threshold_bits": 0.5,
        "gate_c_pass_no_mode_collapse": bool(abs(entropy_drift) <= 0.5),
    }
    syndrome["pure_detection_collapse_holds"] = bool(
        syndrome["gate_a_pass_detection_collapses"]
        and syndrome["gate_b_pass_categorization_preserved"]
        and syndrome["gate_c_pass_no_mode_collapse"]
    )

    # ── Inline gate report ───────────────────────────────────────────
    print(f"\n  ── Stage 5 pure detection-collapse verdict "
          f"(binary_pb=L{binary_pb}, cat_pb=L{cat_pb}) ──")
    print(f"    Clean baseline:")
    print(f"      binary AUROC at binary_pb=L{binary_pb}: "
          f"{clean['binary_auroc_at_binary_pb']:.4f}")
    print(f"      top1 acc at cat_pb=L{cat_pb}: "
          f"{clean['top1_accuracy_at_cat_pb']:.4f}")
    print(f"      marginal H(pred): "
          f"{clean['marginal_pred_entropy_at_cat_pb']:.4f} bits")
    print(f"    d_det-only ablation:")
    print(f"      binary AUROC: {ddet['binary_auroc_at_binary_pb']:.4f}  "
          f"(drop {binary_drop:+.4f}, gate ≥0.30: "
          f"{'✓' if syndrome['gate_a_pass_detection_collapses'] else '✗'})")
    print(f"      [companion] post-cat-mean drop: "
          f"{binary_drop_post_cat:+.4f}")
    print(f"      top1 accuracy: {ddet['top1_accuracy_at_cat_pb']:.4f}  "
          f"(drift {accuracy_drift:+.4f}, gate |·|≤0.05: "
          f"{'✓' if syndrome['gate_b_pass_categorization_preserved'] else '✗'})")
    print(f"      marginal H(pred): "
          f"{ddet['marginal_pred_entropy_at_cat_pb']:.4f} bits  "
          f"(Δ {entropy_drift:+.4f}, gate |·|≤0.5: "
          f"{'✓' if syndrome['gate_c_pass_no_mode_collapse'] else '✗'})")
    print(f"    {'═' * 60}")
    print(f"    PURE DETECTION-COLLAPSE: "
          f"{'HOLDS ✓' if syndrome['pure_detection_collapse_holds'] else 'BREAKS ✗'}")

    summary = {
        "model": cfg,
        "binary_post_boundary_layer": binary_pb,
        "cat_post_boundary_layer": cat_pb,
        "post_cat_layers_used": post_cat_layers,
        "n_prompts": len(prompts),
        "max_new_tokens": max_new_tokens,
        "temperature": temperature,
        "seed": seed,
        "per_condition_per_layer": per_cond_probes,
        "per_condition_aggregates": aggregates,
        "syndrome_gates": syndrome,
        "generations": generations,
    }
    return summary


# ── Main ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description=("Stage 5: d_det-only ablation (pure detection collapse) "
                     "+ probes + generation"),
    )
    parser.add_argument(
        "--tier", default="local", choices=["local", "cloud", "all"],
        help="Tier filter (default: local).",
    )
    parser.add_argument("--model", default=None,
                        help="Run a single model by name; overrides --tier.")
    parser.add_argument("--skip-loaded", action="store_true",
                        help="Skip cells already in results JSON.")
    parser.add_argument("--n-prompts", type=int, default=100)
    parser.add_argument("--max-new-tokens", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_path = RESULTS_DIR / "stage5_d_det_only.json"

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
    print(f"# Experiment 012 — Stage 5: d_det-only ablation "
          f"(pure detection collapse)")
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
            summary = run_model(
                cfg,
                n_prompts=args.n_prompts,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                seed=args.seed,
            )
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
    print(f"# Stage 5 complete. Cells in results: {len(all_results)}")

    if all_results:
        n_holds = sum(
            1 for s in all_results.values()
            if s.get("syndrome_gates", {}).get("pure_detection_collapse_holds")
        )
        print(f"# Pure detection-collapse: {n_holds}/{len(all_results)} "
              f"cells hold")
    print(f"# Finished: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'#' * 64}")


if __name__ == "__main__":
    main()
