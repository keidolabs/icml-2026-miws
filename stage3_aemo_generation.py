"""
Stage 3c — AEMO Ablation: Generation Extraction
================================================
GPU required. Measurement 5 of design.md §3 Stage 3.

Per cell, four conditions × 100 affect-neutral prompts × 100 generated
tokens each → 400 generations per cell, ~3200 generations across the 8
local cells.

Hooks active during generation: model.hooks(...) context manager wraps
model.generate(...) so the AEMO ablation persists through every forward
pass in the generation loop (not just the prompt prefill).

Prompt set: stimuli/sets/transplant/generation_prompts.json
  - 100 affect-neutral story-starter prompts curated by 008
  - Categories: social, professional, abstract, etc.
  - Recommended by design.md §"Open decisions" item 4 ("reuse 007's 100
    neutral prompts" — actually 008's, but the spirit is the same:
    direct comparability with prior work, no fresh prompt curation).

This stage SAVES TEXT ONLY. No probe-argmax on generated text per
Entry 004 §Refinement 1 (probe decision boundary doesn't transfer
across distributional shift to long generation; 009 Entry 002).

The Claude-judge step that turns this saved text into Stage 6's mode-
collapse measurement (and Stage 8's full rubric pass) lives in
stage8_judge.py — separate compute, separate concerns.

Run:
  uv run python stage3_aemo_generation.py
  uv run python stage3_aemo_generation.py --tier cloud
  uv run python stage3_aemo_generation.py --model llama1b_base --n-prompts 10  # smoke

Output JSON schema:
  {
    "cell_name": {
      "model": cfg,
      "n_prompts": 100,
      "max_new_tokens": 100,
      "temperature": 0.7,
      "seed": 42,
      "generations": {
        "clean":      [{"id": "soc-01", "prompt": "...", "text": "..."}, ...],
        "AEMO":       [...],
        "random_9D":  [...],
        "matched_9D": [...],
      }
    }
  }

Stage 8 will load this JSON, randomize/strip condition labels, and pass
to a blind Claude judge with the structured rubric in design.md §3 Stage 8.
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
    MODELS_BY_NAME, REPO_ROOT, RESULTS_DIR, models_for_tier,
)
from stage3_aemo_probes import _load_stage1_cell
from stage3_aemo_ppl_mc import build_condition_hooks


GEN_PROMPTS_FILE = (
    REPO_ROOT / "stimuli" / "sets" / "transplant" / "generation_prompts.json"
)


def _load_generation_prompts(n: int) -> list[dict]:
    """Load the 100 affect-neutral prompts curated by 008 (Entry 003)."""
    if not GEN_PROMPTS_FILE.exists():
        raise FileNotFoundError(
            f"Generation prompts missing: {GEN_PROMPTS_FILE}"
        )
    with open(GEN_PROMPTS_FILE) as f:
        prompts = json.load(f)
    if not isinstance(prompts, list):
        raise ValueError(f"Expected list, got {type(prompts).__name__}")
    return prompts[:n]


def _generate_under_hooks(model, prompt_texts: list[str], hook_pairs: list,
                          max_new_tokens: int, temperature: float,
                          seed: int) -> list[str]:
    """
    Generate one continuation per prompt under fwd hooks. Returns the
    NEW text only (prompt stripped).

    Uses HookedTransformer.hooks(...) context manager so all forward
    passes inside .generate() see the same ablation hooks.
    """
    import torch

    out_texts: list[str] = []
    # Set seeds per call so different conditions start from same random state
    torch.manual_seed(seed)
    np.random.seed(seed)

    if hook_pairs:
        ctx = model.hooks(fwd_hooks=hook_pairs)
    else:
        # No-op context for clean condition
        from contextlib import nullcontext
        ctx = nullcontext()

    with ctx, torch.no_grad():
        for i, prompt in enumerate(prompt_texts):
            tokens = model.to_tokens(prompt, prepend_bos=True)
            output = model.generate(
                tokens,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=0.9,
                do_sample=(temperature > 0.0),
                verbose=False,
            )
            # output shape: [1, prefix_len + new_len]
            n_prefix = tokens.shape[1]
            new_tokens = output[0, n_prefix:]
            new_text = model.tokenizer.decode(new_tokens, skip_special_tokens=True)
            out_texts.append(new_text)
            if (i + 1) % 25 == 0 or i == len(prompt_texts) - 1:
                print(f"      generated {i + 1}/{len(prompt_texts)}",
                      flush=True)
    return out_texts


def run_model(cfg: dict, n_prompts: int, max_new_tokens: int,
              temperature: float, seed: int) -> dict:
    """Run Stage 3c for a single model."""
    import torch
    from transformer_lens import HookedTransformer

    name = cfg["name"]
    print(f"\n{'=' * 64}")
    print(f"  Stage 3c: {name}  ({cfg['hf_id']})  family={cfg['family']}  "
          f"regime={cfg['regime']}  tier={cfg['tier']}")
    print(f"  n_prompts={n_prompts}  max_new_tokens={max_new_tokens}  "
          f"temperature={temperature}  seed={seed}")
    print(f"{'=' * 64}")

    n_layers = cfg["n_layers"]
    d_model = cfg["d_model"]

    # ── Stage 1 cache ────────────────────────────────────────────────
    s1 = _load_stage1_cell(name, n_layers, d_model)
    cat_pb = s1["cat_post_boundary_layer"]
    print(f"  cat_pb=L{cat_pb}  AEMO recipe locked")

    # ── Prompts ──────────────────────────────────────────────────────
    prompts = _load_generation_prompts(n_prompts)
    prompt_texts = [p["prompt"] for p in prompts]
    print(f"  Loaded {len(prompts)} prompts from {GEN_PROMPTS_FILE.name}")

    # ── Model ────────────────────────────────────────────────────────
    print(f"  Loading model...")
    t0 = time.time()
    model = HookedTransformer.from_pretrained(
        cfg["hf_id"], dtype=getattr(torch, cfg.get("dtype", "float16")), device="cuda",
    )
    model.eval()
    assert model.cfg.n_layers == n_layers
    print(f"    loaded ({time.time() - t0:.1f}s)")

    cond_hooks = build_condition_hooks(s1, n_layers, cat_pb)

    # ── Generate per condition ───────────────────────────────────────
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
        # Pair with prompt metadata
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
        print(f"    [{cond_name}] generated {len(texts)} continuations "
              f"({wall:.0f}s, ~{wall / max(len(texts), 1):.1f}s/gen)")

    # ── Free model ───────────────────────────────────────────────────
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
        "prompts_file": str(GEN_PROMPTS_FILE.relative_to(REPO_ROOT)),
        "generations": generations,
    }


# ── Main ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description=("Stage 3c: AEMO + generation extraction "
                     "(text saved; judge runs in Stage 8)"),
    )
    parser.add_argument(
        "--tier", default="local", choices=["local", "cloud", "all"],
        help="Tier filter (default: local).",
    )
    parser.add_argument("--model", default=None,
                        help="Run a single model by name; overrides --tier.")
    parser.add_argument("--skip-loaded", action="store_true",
                        help="Skip cells already in results JSON.")
    parser.add_argument("--n-prompts", type=int, default=100,
                        help="Number of prompts (default 100).")
    parser.add_argument("--max-new-tokens", type=int, default=100,
                        help="Tokens to generate per prompt (default 100).")
    parser.add_argument("--temperature", type=float, default=0.7,
                        help="Generation temperature (default 0.7).")
    parser.add_argument("--seed", type=int, default=42,
                        help="RNG seed (default 42; same per condition for "
                             "matched-prefix start state).")
    args = parser.parse_args()

    out_path = RESULTS_DIR / "stage3_aemo_generations.json"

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
    print(f"# Experiment 012 — Stage 3c: generation under AEMO")
    print(f"# Selection: {tier_label}  →  {len(targets)} model(s)")
    print(f"# Per cell: {args.n_prompts} prompts × 4 conditions × "
          f"{args.max_new_tokens} tokens")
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
    print(f"# Stage 3c complete. Cells in results: {len(all_results)}")
    print(f"# Results: {out_path}")
    print(f"# Finished: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'#' * 64}")


if __name__ == "__main__":
    main()
