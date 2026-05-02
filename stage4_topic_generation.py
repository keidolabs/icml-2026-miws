"""
Stage 4c — Topic-8D Ablation: Generation Extraction
====================================================
Mirror of Stage 3c but with topic-8D ablation + random_8D control.
Same 100 affect-neutral prompts × 100 tokens. Saves text only; the
Stage 8 Claude judge handles classification.

Critical question this stage answers: does topic-8D ablation produce
the same catastrophic conflict-soup signature on gemma2b_it / qwen3b_it
that AEMO did (Entry 008's two-syndrome finding)?

  - If YES: the IT-conflict-soup is "any 7-effective-D removal breaks
    the IT model" — not emo-specific. Contribution 2's emotion-
    specificity claim weakens on the broken-text cells (though still
    holds on the modular-alexithymia cells).
  - If NO: conflict-soup is AEMO-specific. The "Two Personality
    Systems in Conflict" mechanism (009 Entry 025) requires the
    specific affect axis the RLHF persona was using to steer; topic-
    discriminative directions don't sit on that axis and their removal
    leaves the persona intact.

Stage 8 judge is the load-bearing test, but a coherence audit on the
saved generations gives us a quick answer.

Run:
  uv run python stage4_topic_generation.py
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_DIR))

from config import MODELS_BY_NAME, REPO_ROOT, RESULTS_DIR, models_for_tier
from stage3_aemo_generation import _load_generation_prompts, _generate_under_hooks
from stage3_aemo_probes import _load_stage1_cell
from stage4_topic_ppl_mc import build_topic_condition_hooks
from stage4_topic_probes import _load_stage2_cell


def run_model(cfg: dict, n_prompts: int, max_new_tokens: int,
              temperature: float, seed: int) -> dict:
    import torch
    from transformer_lens import HookedTransformer

    name = cfg["name"]
    print(f"\n{'=' * 64}")
    print(f"  Stage 4c: {name}  ({cfg['hf_id']})  family={cfg['family']}  "
          f"regime={cfg['regime']}  tier={cfg['tier']}")
    print(f"  n_prompts={n_prompts}  max_new_tokens={max_new_tokens}  "
          f"temperature={temperature}  seed={seed}")
    print(f"{'=' * 64}")

    n_layers = cfg["n_layers"]
    d_model = cfg["d_model"]

    s1 = _load_stage1_cell(name, n_layers, d_model)
    s2 = _load_stage2_cell(name, n_layers, d_model)
    cat_pb = s1["cat_post_boundary_layer"]
    print(f"  cat_pb=L{cat_pb}")

    prompts = _load_generation_prompts(n_prompts)
    prompt_texts = [p["prompt"] for p in prompts]
    print(f"  Loaded {len(prompts)} prompts")

    print(f"  Loading model...")
    t0 = time.time()
    model = HookedTransformer.from_pretrained(
        cfg["hf_id"], dtype=getattr(torch, cfg.get("dtype", "float16")), device="cuda")
    model.eval()
    assert model.cfg.n_layers == n_layers
    print(f"    loaded ({time.time() - t0:.1f}s)")

    cond_hooks = build_topic_condition_hooks(s1, s2, n_layers, cat_pb, d_model)

    generations: dict[str, list] = {}
    for cond_name, hook_pairs in cond_hooks.items():
        print(f"\n  [Condition: {cond_name}]")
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

    del model
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "model": cfg,
        "n_prompts": len(prompts),
        "max_new_tokens": max_new_tokens,
        "temperature": temperature,
        "seed": seed,
        "cat_post_boundary_layer": cat_pb,
        "generations": generations,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Stage 4c: topic-8D + generation extraction",
    )
    parser.add_argument("--tier", default="local",
                        choices=["local", "cloud", "all"])
    parser.add_argument("--model", default=None)
    parser.add_argument("--skip-loaded", action="store_true")
    parser.add_argument("--n-prompts", type=int, default=100)
    parser.add_argument("--max-new-tokens", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_path = RESULTS_DIR / "stage4_topic_generations.json"

    if args.model:
        if args.model not in MODELS_BY_NAME:
            raise SystemExit(f"Unknown model '{args.model}'")
        targets = [MODELS_BY_NAME[args.model]]
    else:
        targets = models_for_tier(args.tier)

    tier_label = (f"single({args.model})" if args.model else
                  f"tier={args.tier}")
    print(f"\n{'#' * 64}")
    print(f"# Experiment 012 — Stage 4c: topic-8D + generation")
    print(f"# Selection: {tier_label}  →  {len(targets)} model(s)")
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
    print(f"# Stage 4c complete: {len(all_results)} cells")
    print(f"{'#' * 64}")


if __name__ == "__main__":
    main()
