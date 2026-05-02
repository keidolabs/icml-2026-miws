"""
Stage 4b — Topic-8D Ablation: PPL + MC
=======================================
Mirror of Stage 3b but ablating topic_8d at all layers from
cat_post_boundary_layer onward.

Per cell, three conditions:
  1. clean
  2. topic_8D     — d_topic from cat_pb onward (8 directions)
  3. random_8D    — random orthonormal 8D, same scope as topic_8D

Pre-registered prediction (design.md §3 Stage 4 (c)):
  PPL inflation under topic_8D should be COMPARABLE TO OR LARGER THAN
  AEMO on neutral text — topic 8D is more energetic than emo 8D
  (Stage 2 finding: topic_8d energy 18-37% vs emo_8d 10-18% on B_clin).
  If topic energy were doing language work, ablating it should damage
  language at least as much as ablating emo.

This makes the wall *stronger*: topic-8D ablation can damage language
modeling without producing alexithymia. Damage-without-syndrome is the
emotion-specificity proof.

Run:
  uv run python stage4_topic_ppl_mc.py
  uv run python stage4_topic_ppl_mc.py --eval-size full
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
    MODELS_BY_NAME, REPO_ROOT, RESULTS_DIR, SEED_RANDOM_CONTROL,
    models_for_tier,
)
from stage3_aemo_ppl_mc import (
    EVAL_SIZE_PROFILES, WIKITEXT_FILE, TECHNICAL_FILE,
    HELLASWAG_FILE, ARC_FILE, _load_passages, _load_mc,
    build_hook_pairs, compute_passage_ppl, compute_mc_accuracy,
)
from stage3_aemo_probes import _load_stage1_cell
from stage4_topic_probes import (
    _load_stage2_cell, build_topic_hook_layers,
    populate_topic_8d, populate_random_8d_topic_scope,
)


def build_topic_condition_hooks(s1: dict, s2: dict, n_layers: int,
                                cat_pb: int, d_model: int) -> dict:
    """{cond_name: list[(hook_name, hook_fn)]} for clean/topic_8D/random_8D."""
    conds = {}
    conds["clean"] = []
    topic_layers = build_topic_hook_layers(n_layers, cat_pb)
    populate_topic_8d(topic_layers, s2["d_topic"], cat_pb)
    conds["topic_8D"] = build_hook_pairs(topic_layers)
    rand_layers = build_topic_hook_layers(n_layers, cat_pb)
    populate_random_8d_topic_scope(
        rand_layers, n_layers, d_model, cat_pb,
        seed=SEED_RANDOM_CONTROL + 2000,
    )
    conds["random_8D"] = build_hook_pairs(rand_layers)
    return conds


def run_model(cfg: dict, eval_sizes: dict) -> dict:
    """Run Stage 4b for a single model."""
    import torch
    from transformer_lens import HookedTransformer

    name = cfg["name"]
    print(f"\n{'=' * 64}")
    print(f"  Stage 4b: {name}  ({cfg['hf_id']})  family={cfg['family']}  "
          f"regime={cfg['regime']}  tier={cfg['tier']}")
    print(f"  Eval sizes: {eval_sizes}")
    print(f"{'=' * 64}")

    n_layers = cfg["n_layers"]
    d_model = cfg["d_model"]
    batch_size = cfg["batch_size"]
    max_ctx = cfg["max_ctx"]

    s1 = _load_stage1_cell(name, n_layers, d_model)
    s2 = _load_stage2_cell(name, n_layers, d_model)
    cat_pb = s1["cat_post_boundary_layer"]
    print(f"  cat_pb=L{cat_pb}  topic-8D recipe: 8 d_topic at L{cat_pb}..L{n_layers - 1}")

    print(f"  Loading eval data...")
    wikitext = _load_passages(WIKITEXT_FILE, eval_sizes["wikitext"])
    technical = _load_passages(TECHNICAL_FILE, eval_sizes["technical"])
    hellaswag = _load_mc(HELLASWAG_FILE, eval_sizes["mc"])
    arc = _load_mc(ARC_FILE, eval_sizes["mc"])
    print(f"    {len(wikitext)} wiki, {len(technical)} tech, "
          f"{len(hellaswag)} HellaSwag, {len(arc)} ARC")

    print(f"  Loading model...")
    t0 = time.time()
    model = HookedTransformer.from_pretrained(
        cfg["hf_id"], dtype=getattr(torch, cfg.get("dtype", "float16")), device="cuda")
    model.eval()
    assert model.cfg.n_layers == n_layers
    print(f"    loaded ({time.time() - t0:.1f}s)")

    cond_hooks = build_topic_condition_hooks(s1, s2, n_layers, cat_pb, d_model)
    print(f"  Conditions: {list(cond_hooks.keys())}")

    per_cond: dict = {}
    for cond_name, hook_pairs in cond_hooks.items():
        print(f"\n  [Condition: {cond_name}]")
        cond_results: dict = {}
        t0 = time.time()
        print(f"    PPL on wikitext ({len(wikitext)} passages)...")
        ppl_w = compute_passage_ppl(model, wikitext, hook_pairs,
                                    max_ctx, batch_size)
        cond_results["ppl_wikitext"] = {
            "per_passage": ppl_w,
            "mean": float(np.mean(ppl_w)),
            "median": float(np.median(ppl_w)),
            "geom_mean": float(np.exp(np.mean(np.log(np.clip(ppl_w, 1e-12, None))))),
            "n": len(ppl_w),
        }
        print(f"    PPL on technical ({len(technical)} passages)...")
        ppl_t = compute_passage_ppl(model, technical, hook_pairs,
                                    max_ctx, batch_size)
        cond_results["ppl_technical"] = {
            "per_passage": ppl_t,
            "mean": float(np.mean(ppl_t)),
            "median": float(np.median(ppl_t)),
            "geom_mean": float(np.exp(np.mean(np.log(np.clip(ppl_t, 1e-12, None))))),
            "n": len(ppl_t),
        }
        print(f"    HellaSwag ({len(hellaswag)} items)...")
        hs = compute_mc_accuracy(model, hellaswag, hook_pairs,
                                 max_ctx, context_field="context")
        cond_results["hellaswag"] = hs
        print(f"    ARC-Easy ({len(arc)} items)...")
        ar = compute_mc_accuracy(model, arc, hook_pairs,
                                 max_ctx, context_field="question")
        cond_results["arc_easy"] = ar
        per_cond[cond_name] = cond_results
        print(f"    [{cond_name}] done in {time.time() - t0:.0f}s")

    del model
    gc.collect()
    torch.cuda.empty_cache()

    # Cross-stage: load Stage 3b for AEMO comparison
    s3b_path = RESULTS_DIR / f"stage3_aemo_ppl_mc_{eval_sizes_to_profile_name(eval_sizes)}.json"
    aemo_compare = None
    if s3b_path.exists():
        try:
            with open(s3b_path) as f:
                s3b = json.load(f)
            if name in s3b:
                aemo_compare = s3b[name]["per_condition"].get("AEMO")
        except Exception:
            pass

    # Aggregate gates
    def _med(cond, ds):
        return per_cond[cond][ds]["median"]
    def _inflation(cond, ds):
        c = _med("clean", ds)
        return (_med(cond, ds) / max(c, 1e-12) - 1.0) * 100.0
    def _mc_drop(cond, ds):
        c = per_cond["clean"][ds]["accuracy"]
        return (c - per_cond[cond][ds]["accuracy"]) * 100.0

    verdict = {
        "topic_8D_ppl_wiki_pct_med": _inflation("topic_8D", "ppl_wikitext"),
        "topic_8D_ppl_tech_pct_med": _inflation("topic_8D", "ppl_technical"),
        "random_8D_ppl_wiki_pct_med": _inflation("random_8D", "ppl_wikitext"),
        "random_8D_ppl_tech_pct_med": _inflation("random_8D", "ppl_technical"),
        "topic_8D_hellaswag_drop_pp": _mc_drop("topic_8D", "hellaswag"),
        "topic_8D_arc_drop_pp": _mc_drop("topic_8D", "arc_easy"),
    }
    if aemo_compare is not None:
        # Re-derive AEMO median inflation from saved per-passage arrays
        try:
            aemo_w_med = float(np.median(aemo_compare["ppl_wikitext"]["per_passage"]))
            aemo_t_med = float(np.median(aemo_compare["ppl_technical"]["per_passage"]))
            clean_w_med = _med("clean", "ppl_wikitext")
            clean_t_med = _med("clean", "ppl_technical")
            verdict["aemo_ppl_wiki_pct_med"] = (aemo_w_med / max(clean_w_med, 1e-12) - 1.0) * 100.0
            verdict["aemo_ppl_tech_pct_med"] = (aemo_t_med / max(clean_t_med, 1e-12) - 1.0) * 100.0
            # Stage 4 prediction (c): topic >= AEMO PPL inflation
            verdict["topic_ge_aemo_wiki_pred_c"] = bool(
                verdict["topic_8D_ppl_wiki_pct_med"] >= verdict["aemo_ppl_wiki_pct_med"])
            verdict["topic_ge_aemo_tech_pred_c"] = bool(
                verdict["topic_8D_ppl_tech_pct_med"] >= verdict["aemo_ppl_tech_pct_med"])
        except (KeyError, ValueError):
            pass

    print(f"\n  ── Stage 4b PPL/MC (cat_pb=L{cat_pb}, median aggregator) ──")
    print(f"    topic_8D PPL inflation: "
          f"wiki={verdict['topic_8D_ppl_wiki_pct_med']:+.2f}%  "
          f"tech={verdict['topic_8D_ppl_tech_pct_med']:+.2f}%")
    print(f"    random_8D PPL inflation: "
          f"wiki={verdict['random_8D_ppl_wiki_pct_med']:+.2f}%  "
          f"tech={verdict['random_8D_ppl_tech_pct_med']:+.2f}%")
    if "aemo_ppl_wiki_pct_med" in verdict:
        print(f"    AEMO (Stage 3b) PPL inflation: "
              f"wiki={verdict['aemo_ppl_wiki_pct_med']:+.2f}%  "
              f"tech={verdict['aemo_ppl_tech_pct_med']:+.2f}%")
        print(f"    topic ≥ AEMO (gate c prediction): "
              f"wiki={'✓' if verdict.get('topic_ge_aemo_wiki_pred_c') else '✗'}  "
              f"tech={'✓' if verdict.get('topic_ge_aemo_tech_pred_c') else '✗'}")
    print(f"    topic_8D MC drops: HS={verdict['topic_8D_hellaswag_drop_pp']:+.2f}pp  "
          f"ARC={verdict['topic_8D_arc_drop_pp']:+.2f}pp")

    return {
        "model": cfg,
        "eval_sizes": eval_sizes,
        "cat_post_boundary_layer": cat_pb,
        "per_condition": per_cond,
        "verdict": verdict,
    }


def eval_sizes_to_profile_name(eval_sizes: dict) -> str:
    """Find which profile name matches the given dict."""
    for name, prof in EVAL_SIZE_PROFILES.items():
        if prof == eval_sizes:
            return name
    return "small"


def main():
    parser = argparse.ArgumentParser(
        description="Stage 4b: topic-8D ablation + PPL + MC",
    )
    parser.add_argument("--tier", default="local",
                        choices=["local", "cloud", "all"])
    parser.add_argument("--model", default=None)
    parser.add_argument("--skip-loaded", action="store_true")
    parser.add_argument("--eval-size", default="small",
                        choices=["tiny", "small", "full"])
    args = parser.parse_args()

    eval_sizes = EVAL_SIZE_PROFILES[args.eval_size]
    out_path = RESULTS_DIR / f"stage4_topic_ppl_mc_{args.eval_size}.json"

    if args.model:
        if args.model not in MODELS_BY_NAME:
            raise SystemExit(f"Unknown model '{args.model}'")
        targets = [MODELS_BY_NAME[args.model]]
    else:
        targets = models_for_tier(args.tier)

    tier_label = (f"single({args.model})" if args.model else
                  f"tier={args.tier}")
    print(f"\n{'#' * 64}")
    print(f"# Experiment 012 — Stage 4b: topic-8D PPL + MC")
    print(f"# Selection: {tier_label}  →  {len(targets)} model(s)")
    print(f"# Eval profile: {args.eval_size} = {eval_sizes}")
    print(f"# Started: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'#' * 64}")

    all_results: dict = {}
    if out_path.exists():
        try:
            with open(out_path) as f:
                all_results = json.load(f)
            print(f"# Loaded {len(all_results)} prior cells")
        except Exception as exc:
            print(f"# Could not load existing ({exc})")

    for cfg in targets:
        name = cfg["name"]
        if args.skip_loaded and name in all_results:
            print(f"\n# Skipping {name}")
            continue
        try:
            t0 = time.time()
            summary = run_model(cfg, eval_sizes)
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
    print(f"# Stage 4b complete: {len(all_results)} cells")
    print(f"{'#' * 64}")


if __name__ == "__main__":
    main()
