"""
Stage 6 — d_cat-only Ablation: Pure Mode-Collapse Characterization
====================================================================
GPU required. design.md §3 Stage 6.

Per cell, two conditions:
  1. clean       — no hook
  2. d_cat_only  — 8 d_cat directions at all layers from cat_post_boundary
                   onward; d_det LEFT INTACT

This is the missing piece of the d_det × d_cat manipulation grid:
  - Stage 3 (AEMO):       d_det + d_cat removed → full alexithymia
  - Stage 4 (topic_8D):   8 topic dirs removed → no alexithymia (the wall)
  - Stage 5 (d_det amp):  d_det amplified → "feeling without naming"
  - Stage 6 (this stage): d_cat removed alone → pure mode-collapse
                          (categorization scatters; detection intact)

Per cell, two measurement sets in one pass:
  1. Probes (frozen LogReg from clean train, eval on test under conditions):
     - Binary AUROC: should stay near clean (d_det intact → gate a: drop ≤ 0.05)
     - 8-class top-1 accuracy: should crater (gate b: drop ≥ 0.40)
     - Marginal H(pred) — mode-collapse signature (gate c: decrease ≥ 1.0 bits)
  2. Generation: 100 affect-neutral prompts × 100 tokens × 2 conditions.
     Same prompt set as Stage 3c / 4c (008's generation_prompts.json).
     SAVES TEXT ONLY — Stage 8 judge handles classification.

Pre-registered family-attractor predictions (design.md §3 Stage 6,
test-of-replication per Entry 004 §Refinement 3):
  - Gemma → vigilance / amazement
  - Llama → ecstasy / admiration
  - Qwen → reorganizing pattern (mode varies with scale)
  - Mistral → TBD

Cloud-tier compatibility: --tier {local, cloud, all}, default local.
Same scripts run on cloud cells with no code changes.

Run:
  uv run python stage6_dcat_only.py
  uv run python stage6_dcat_only.py --tier cloud
  uv run python stage6_dcat_only.py --model llama1b_base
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
from stage3_aemo_probes import (
    _load_stage1_cell, marginal_pred_entropy, confusion_matrix,
    run_live_pass, _train_probes_per_layer, _evaluate_probes_per_layer,
)
from stage3_aemo_generation import _load_generation_prompts, _generate_under_hooks
from stage3_aemo_ppl_mc import build_hook_pairs


# ── d_cat-only hook construction ─────────────────────────────────────

def build_dcat_only_hook_layers(n_layers: int, cat_pb: int) -> dict:
    """Empty layer template: {0: [], 1: [], ..., n_layers-1: []}."""
    return {L: [] for L in range(n_layers)}


def populate_dcat_only(layer_template: dict, d_cat: np.ndarray,
                       cat_pb: int) -> dict:
    """
    Stage 6 recipe: 8 d_cat directions at all layers from cat_pb onward.
    d_det NOT included (vs AEMO's recipe).

    d_cat: [8, n_layers, d_model] (Stage 1 output, already orthonormalized)
    """
    for L in range(cat_pb, len(layer_template)):
        for k in range(d_cat.shape[0]):
            layer_template[L].append(d_cat[k, L].astype(np.float32))
    return layer_template


def build_stage6_conditions(s1: dict, n_layers: int, cat_pb: int) -> dict:
    """
    Two conditions:
      clean       → no hooks
      d_cat_only  → 8 d_cat at L[cat_pb..n_layers)
    """
    conditions = {}
    conditions["clean"] = build_dcat_only_hook_layers(n_layers, cat_pb)
    dcat_layers = build_dcat_only_hook_layers(n_layers, cat_pb)
    populate_dcat_only(dcat_layers, s1["d_cat"], cat_pb)
    conditions["d_cat_only"] = dcat_layers
    return conditions


def build_stage6_hook_pairs(s1: dict, n_layers: int, cat_pb: int) -> dict:
    """{cond_name: list[(hook_name, hook_fn)]} — for the generation path."""
    conds = {}
    conds["clean"] = []
    dcat_layers = build_dcat_only_hook_layers(n_layers, cat_pb)
    populate_dcat_only(dcat_layers, s1["d_cat"], cat_pb)
    conds["d_cat_only"] = build_hook_pairs(dcat_layers)
    return conds


# ── Per-cell run ─────────────────────────────────────────────────────

def run_model(cfg: dict, n_prompts: int, max_new_tokens: int,
              temperature: float, seed: int) -> dict:
    """Probes + generation under d_cat-only ablation, single model load."""
    import torch
    from transformer_lens import HookedTransformer

    name = cfg["name"]
    print(f"\n{'=' * 64}")
    print(f"  Stage 6: {name}  ({cfg['hf_id']})  family={cfg['family']}  "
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
    print(f"  d_cat-only recipe: 8 d_cat at L{cat_pb}..L{n_layers - 1}  "
          f"(d_det untouched)")

    # ── Stimuli + splits (matches Stage 1/3) ─────────────────────────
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
    conditions = build_stage6_conditions(s1, n_layers, cat_pb)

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
    cond_hooks = build_stage6_hook_pairs(s1, n_layers, cat_pb)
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

    aggregates = {}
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
    dcat = aggregates["d_cat_only"]

    # Pre-registered Stage 6 gates (mirror Stage 3a but tighter on
    # binary preservation since d_det is intact)
    binary_drop = (clean["binary_auroc_at_binary_pb"]
                   - dcat["binary_auroc_at_binary_pb"])
    accuracy_drop = (clean["top1_accuracy_at_cat_pb"]
                     - dcat["top1_accuracy_at_cat_pb"])
    entropy_drop = (clean["marginal_pred_entropy_at_cat_pb"]
                    - dcat["marginal_pred_entropy_at_cat_pb"])

    syndrome = {
        # Gate (a) — d_det intact, binary should NOT drop. ≤ 0.05 expected.
        "gate_a_binary_drop_at_binary_pb": float(binary_drop),
        "gate_a_threshold": 0.05,
        "gate_a_pass_detection_preserved": bool(binary_drop <= 0.05),
        # Gate (b) — d_cat ablated, 8-class should crater. ≥ 0.40 expected.
        "gate_b_top1_accuracy_drop_at_cat_pb": float(accuracy_drop),
        "gate_b_threshold": 0.40,
        "gate_b_pass_categorization_collapses": bool(accuracy_drop >= 0.40),
        # Gate (c) — mode-collapse signature, marginal H(pred) decrease ≥ 1.0
        "gate_c_marginal_entropy_drop_at_cat_pb_bits": float(entropy_drop),
        "gate_c_threshold_bits": 1.0,
        "gate_c_pass_mode_collapse_signature": bool(entropy_drop >= 1.0),
    }
    syndrome["pure_mode_collapse_holds"] = bool(
        syndrome["gate_a_pass_detection_preserved"]
        and syndrome["gate_b_pass_categorization_collapses"]
        and syndrome["gate_c_pass_mode_collapse_signature"]
    )

    # ── Inline gate report ───────────────────────────────────────────
    print(f"\n  ── Stage 6 pure mode-collapse verdict (cat_pb=L{cat_pb}) ──")
    print(f"    Clean baseline:")
    print(f"      binary AUROC at binary_pb=L{binary_pb}: "
          f"{clean['binary_auroc_at_binary_pb']:.4f}")
    print(f"      top1 acc at cat_pb=L{cat_pb}: "
          f"{clean['top1_accuracy_at_cat_pb']:.4f}")
    print(f"      marginal H(pred): "
          f"{clean['marginal_pred_entropy_at_cat_pb']:.4f} bits")
    print(f"    d_cat-only ablation:")
    print(f"      binary AUROC: {dcat['binary_auroc_at_binary_pb']:.4f}  "
          f"(drop {binary_drop:+.4f}, gate ≤0.05: "
          f"{'✓' if syndrome['gate_a_pass_detection_preserved'] else '✗'})")
    print(f"      top1 accuracy: {dcat['top1_accuracy_at_cat_pb']:.4f}  "
          f"(drop {accuracy_drop:+.4f}, gate ≥0.40: "
          f"{'✓' if syndrome['gate_b_pass_categorization_collapses'] else '✗'})")
    print(f"      marginal H(pred): "
          f"{dcat['marginal_pred_entropy_at_cat_pb']:.4f} bits  "
          f"(decrease {entropy_drop:+.4f}, gate ≥1.0: "
          f"{'✓' if syndrome['gate_c_pass_mode_collapse_signature'] else '✗'})")
    print(f"    {'═' * 60}")
    print(f"    PURE MODE-COLLAPSE: "
          f"{'HOLDS ✓' if syndrome['pure_mode_collapse_holds'] else 'BREAKS ✗'}")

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
        description=("Stage 6: d_cat-only ablation (pure mode-collapse) "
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

    out_path = RESULTS_DIR / "stage6_dcat_only.json"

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
    print(f"# Experiment 012 — Stage 6: d_cat-only ablation (pure mode-collapse)")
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
    print(f"# Stage 6 complete. Cells in results: {len(all_results)}")

    # Summary table
    if all_results:
        n_holds = sum(1 for s in all_results.values()
                      if s.get("syndrome_gates", {}).get("pure_mode_collapse_holds"))
        print(f"# Pure mode-collapse: {n_holds}/{len(all_results)} cells hold")
    print(f"# Finished: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'#' * 64}")


if __name__ == "__main__":
    main()
