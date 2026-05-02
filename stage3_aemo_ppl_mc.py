"""
Stage 3b — AEMO Ablation: PPL + MC Capability Suite
====================================================
GPU required. Measurements 3 + 4 of design.md §3 Stage 3.

Per cell, four conditions (same as Stage 3a):
  1. clean
  2. AEMO        — d_det all + d_cat post-cat (locked recipe Entry 004 §6)
  3. random_9D
  4. matched_9D

Per cell, two measurement sets:
  Measurement 3 — PPL on neutral text:
    - wikitext_expanded.txt (400 passages, narrative/historical)
    - technical_expanded.txt (126 passages, technical filter)
    Per-passage PPL arrays saved (Entry 001 lesson 7 — needed for
    bootstrap CIs in any subsequent statistical analysis).

  Measurement 4 — MC capability suite:
    - HellaSwag (commonsense narrative continuation, 500 items)
    - ARC-Easy (factual science questions, 500 items)
    Each item: 4 choices; score by sum log-prob over choice tokens given
    context. Per-item correctness saved.

Pre-registered family-profile gates (design.md §3 Stage 3 (e), (f)):
  (e) PPL inflation under AEMO:
        - Llama family:                 < 5%
        - Gemma / Qwen / Mistral:    5–25%
  (f) MC accuracy drop under AEMO:
        - Llama family:                 < 3 pp
        - Gemma / Qwen / Mistral:   3–10 pp

random_9D + matched_9D controls should produce *equal-or-greater* PPL
damage than AEMO on Llama (modular profile: "emotion-9D is the cleanest
9D to remove"). On Gemma/Qwen/Mistral (entangled profiles), AEMO may
exceed the controls (emo dirs carry shared signal).

Eval set sizes:
  --eval-size tiny   : 30 wikitext + 15 technical + 50 MC items each
                       (smoke test, ~5 min/cell)
  --eval-size small  : 100 wikitext + 50 technical + 200 MC items each
                       (default for local tier, ~15-25 min/cell)
  --eval-size full   : 400 wikitext + 126 technical + 500 MC items each
                       (cloud / final paper numbers, ~45-60 min/cell)

Run:
  uv run python stage3_aemo_ppl_mc.py
  uv run python stage3_aemo_ppl_mc.py --tier cloud --eval-size full
  uv run python stage3_aemo_ppl_mc.py --eval-size tiny --model llama1b_base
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
from stage3_aemo_probes import (
    _load_stage1_cell, build_aemo_hook_layers,
    populate_aemo, populate_random_9d, populate_matched_9d,
)


# ── Eval set sizes ───────────────────────────────────────────────────

EVAL_SIZE_PROFILES = {
    "tiny":  {"wikitext": 30,  "technical": 15,  "mc": 50},
    "small": {"wikitext": 100, "technical": 50,  "mc": 200},
    "full":  {"wikitext": 400, "technical": 126, "mc": 500},
}

WIKITEXT_FILE = REPO_ROOT / "stimuli" / "sets" / "alex" / "wikitext_expanded.txt"
TECHNICAL_FILE = REPO_ROOT / "stimuli" / "sets" / "alex" / "technical_expanded.txt"
HELLASWAG_FILE = REPO_ROOT / "stimuli" / "sets" / "alex" / "hellaswag_500.json"
ARC_FILE = REPO_ROOT / "stimuli" / "sets" / "alex" / "arc_easy_500.json"


def _load_passages(path: Path, n: int) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(f"Eval file missing: {path}")
    passages = []
    with open(path) as f:
        for line in f:
            s = line.strip()
            if s:
                passages.append(s)
            if len(passages) >= n:
                break
    if len(passages) < n:
        print(f"    WARN: requested {n} passages, file has {len(passages)}")
    return passages


def _load_mc(path: Path, n: int) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Eval file missing: {path}")
    with open(path) as f:
        items = json.load(f)
    return items[:n]


# ── Hook helpers (build once per condition, reused in PPL + MC) ──────

def build_hook_pairs(directions_by_layer: dict, alpha: float = 1.0):
    """
    Build (hook_name, hook_fn) pairs for `model.run_with_hooks` from a
    {layer: list[direction_array]} map.

    Per-direction unit-normalize at hook construction time (matches
    Stage 3a's run_live_pass behavior).
    """
    import torch
    hooks = []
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

        def make_hook(dir_list, alp):
            def hook_fn(activation, hook):
                for dt in dir_list:
                    d_t = dt.to(activation.device, activation.dtype)
                    d_t = d_t.unsqueeze(0).unsqueeze(0)
                    proj = (activation * d_t).sum(dim=-1, keepdim=True) * d_t
                    activation = activation - alp * proj
                return activation
            return hook_fn

        hooks.append((
            f"blocks.{layer}.hook_resid_post",
            make_hook(tensors, alpha),
        ))
    return hooks


def build_condition_hooks(s1: dict, n_layers: int, cat_pb: int) -> dict:
    """Return {cond_name: list[(hook_name, hook_fn)]} for the 4 conditions."""
    conditions = {}
    conditions["clean"] = []
    aemo_layers = build_aemo_hook_layers(n_layers, cat_pb)
    populate_aemo(aemo_layers, s1["d_det"], s1["d_cat"], cat_pb)
    conditions["AEMO"] = build_hook_pairs(aemo_layers)
    rand_layers = build_aemo_hook_layers(n_layers, cat_pb)
    populate_random_9d(rand_layers, s1["d_random_9d"], cat_pb)
    conditions["random_9D"] = build_hook_pairs(rand_layers)
    matched_layers = build_aemo_hook_layers(n_layers, cat_pb)
    populate_matched_9d(matched_layers, s1["d_matched_9d"], cat_pb)
    conditions["matched_9D"] = build_hook_pairs(matched_layers)
    return conditions


# ── PPL (per-passage) ────────────────────────────────────────────────

def compute_passage_ppl(model, passages: list[str], hook_pairs: list,
                        max_ctx: int, batch_size: int) -> list[float]:
    """
    Per-passage PPL under hooks. Returns one float per passage.

    For each passage:
      - Tokenize (BOS prepended, truncated to max_ctx)
      - Forward pass with hooks
      - log P(token_t | tokens_0..t-1) for t in 1..L-1
      - PPL = exp(-mean log_prob)
    """
    import torch

    per_passage = []
    total_batches = (len(passages) + batch_size - 1) // batch_size

    for batch_idx, start in enumerate(range(0, len(passages), batch_size)):
        batch_texts = passages[start:start + batch_size]
        tokens = model.to_tokens(batch_texts, prepend_bos=True)
        if tokens.shape[1] > max_ctx:
            tokens = tokens[:, :max_ctx]

        with torch.no_grad():
            if hook_pairs:
                logits = model.run_with_hooks(
                    tokens, fwd_hooks=hook_pairs, return_type="logits",
                )
            else:
                logits = model(tokens, return_type="logits")
        # logits: [B, L, V]. Predicting token at position t from logits[:, t-1, :].
        log_probs = torch.log_softmax(logits.float(), dim=-1)
        # Targets are tokens[:, 1:]; predictions logits[:, :-1]
        targets = tokens[:, 1:]
        preds = log_probs[:, :-1, :]
        # Gather per-position log-prob of the actual next token
        gathered = preds.gather(2, targets.unsqueeze(-1)).squeeze(-1)
        # Mask padding
        pad_id = model.tokenizer.pad_token_id
        if pad_id is not None:
            mask = (targets != pad_id).float()
        else:
            mask = torch.ones_like(targets, dtype=torch.float32)
        # Per-passage mean log-prob → PPL
        sum_lp = (gathered * mask).sum(dim=1)
        n_tokens = mask.sum(dim=1).clamp(min=1.0)
        per_passage_logppl = -sum_lp / n_tokens
        per_passage_ppl = torch.exp(per_passage_logppl).cpu().numpy()
        per_passage.extend(per_passage_ppl.tolist())

        del logits, log_probs, gathered, mask
        torch.cuda.empty_cache()

        if (batch_idx + 1) % 20 == 0 or batch_idx == total_batches - 1:
            print(f"      passage {min(start + batch_size, len(passages))}/"
                  f"{len(passages)}", flush=True)

    return per_passage


# ── MC (per-item correctness via choice log-prob) ────────────────────

def compute_mc_accuracy(model, items: list[dict], hook_pairs: list,
                        max_ctx: int, context_field: str) -> dict:
    """
    Per-item MC scoring with hooks active.

    For each item:
      - For each choice (text), tokenize "context + choice" together.
      - Forward pass with hooks → logits.
      - Sum log-prob of CHOICE tokens (positions in context|choice
        boundary onward).
      - Pick argmax → predicted index.
    Returns:
      {"per_item": [{id, true_label, predicted, correct, choice_logprobs}, ...],
       "accuracy": float, "n_items": int}
    """
    import torch

    per_item = []
    correct_count = 0

    for idx, item in enumerate(items):
        context = item[context_field]
        choices = item["choices"]
        true_label = int(item["label"])

        # Compute log-prob of each choice continuation
        choice_logprobs = []
        for choice in choices:
            full_text = context + " " + choice
            ctx_tokens = model.to_tokens(context, prepend_bos=True)
            full_tokens = model.to_tokens(full_text, prepend_bos=True)
            if full_tokens.shape[1] > max_ctx:
                # Truncate the front of context if needed
                full_tokens = full_tokens[:, -max_ctx:]
                ctx_tokens = ctx_tokens[:, -max_ctx:]
            ctx_len = ctx_tokens.shape[1]
            full_len = full_tokens.shape[1]

            with torch.no_grad():
                if hook_pairs:
                    logits = model.run_with_hooks(
                        full_tokens, fwd_hooks=hook_pairs,
                        return_type="logits",
                    )
                else:
                    logits = model(full_tokens, return_type="logits")
            log_probs = torch.log_softmax(logits.float(), dim=-1)
            # Positions ctx_len-1..full_len-2 predict tokens ctx_len..full_len-1
            # Target tokens are full_tokens[:, ctx_len:full_len]
            if full_len <= ctx_len:
                # Choice is empty after tokenization — assign neutral score
                choice_logprobs.append(0.0)
                del logits, log_probs
                torch.cuda.empty_cache()
                continue
            targets = full_tokens[:, ctx_len:full_len]                # [1, k]
            preds = log_probs[:, ctx_len - 1:full_len - 1, :]         # [1, k, V]
            gathered = preds.gather(2, targets.unsqueeze(-1)).squeeze(-1)  # [1, k]
            sum_lp = float(gathered.sum().item())
            choice_logprobs.append(sum_lp)
            del logits, log_probs, gathered
            torch.cuda.empty_cache()

        predicted = int(np.argmax(choice_logprobs))
        is_correct = (predicted == true_label)
        if is_correct:
            correct_count += 1

        per_item.append({
            "id": item.get("id"),
            "true_label": true_label,
            "predicted": predicted,
            "correct": bool(is_correct),
            "choice_logprobs": choice_logprobs,
        })

        if (idx + 1) % 50 == 0 or idx == len(items) - 1:
            print(f"      item {idx + 1}/{len(items)}  "
                  f"running acc {correct_count / (idx + 1):.3f}", flush=True)

    acc = correct_count / max(len(items), 1)
    return {"per_item": per_item, "accuracy": float(acc),
            "n_items": len(items)}


# ── Per-cell run ─────────────────────────────────────────────────────

def run_model(cfg: dict, eval_sizes: dict) -> dict:
    """Run Stage 3b (PPL + MC) for a single model."""
    import torch
    from transformer_lens import HookedTransformer

    name = cfg["name"]
    print(f"\n{'=' * 64}")
    print(f"  Stage 3b: {name}  ({cfg['hf_id']})  family={cfg['family']}  "
          f"regime={cfg['regime']}  tier={cfg['tier']}")
    print(f"  Eval sizes: wikitext={eval_sizes['wikitext']}, "
          f"technical={eval_sizes['technical']}, MC={eval_sizes['mc']}")
    print(f"{'=' * 64}")

    n_layers = cfg["n_layers"]
    d_model = cfg["d_model"]
    batch_size = cfg["batch_size"]
    max_ctx = cfg["max_ctx"]

    # ── Load Stage 1 cache ───────────────────────────────────────────
    print(f"  Loading Stage 1 directions + cat_pb...")
    s1 = _load_stage1_cell(name, n_layers, d_model)
    cat_pb = s1["cat_post_boundary_layer"]
    print(f"    cat_pb=L{cat_pb}  AEMO recipe locked")

    # ── Load eval data ───────────────────────────────────────────────
    print(f"  Loading eval data...")
    wikitext = _load_passages(WIKITEXT_FILE, eval_sizes["wikitext"])
    technical = _load_passages(TECHNICAL_FILE, eval_sizes["technical"])
    hellaswag = _load_mc(HELLASWAG_FILE, eval_sizes["mc"])
    arc = _load_mc(ARC_FILE, eval_sizes["mc"])
    print(f"    {len(wikitext)} wikitext, {len(technical)} technical, "
          f"{len(hellaswag)} HellaSwag, {len(arc)} ARC")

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

    # ── Build hooks for all 4 conditions ─────────────────────────────
    cond_hooks = build_condition_hooks(s1, n_layers, cat_pb)
    print(f"  Conditions ready: {list(cond_hooks.keys())}")

    # ── Run each condition: PPL on wikitext + technical, MC ──────────
    per_cond: dict = {}
    for cond_name, hook_pairs in cond_hooks.items():
        print(f"\n  [Condition: {cond_name}]")
        cond_results: dict = {}
        t0 = time.time()

        # Wikitext PPL
        print(f"    PPL on wikitext ({len(wikitext)} passages)...")
        ppl_wiki = compute_passage_ppl(model, wikitext, hook_pairs,
                                       max_ctx, batch_size)
        cond_results["ppl_wikitext"] = {
            "per_passage": ppl_wiki,
            "mean": float(np.mean(ppl_wiki)),
            "median": float(np.median(ppl_wiki)),
            "n": len(ppl_wiki),
        }
        # Technical PPL
        print(f"    PPL on technical ({len(technical)} passages)...")
        ppl_tech = compute_passage_ppl(model, technical, hook_pairs,
                                       max_ctx, batch_size)
        cond_results["ppl_technical"] = {
            "per_passage": ppl_tech,
            "mean": float(np.mean(ppl_tech)),
            "median": float(np.median(ppl_tech)),
            "n": len(ppl_tech),
        }
        # HellaSwag MC
        print(f"    HellaSwag ({len(hellaswag)} items)...")
        hs_res = compute_mc_accuracy(model, hellaswag, hook_pairs,
                                     max_ctx, context_field="context")
        cond_results["hellaswag"] = hs_res
        # ARC-Easy MC
        print(f"    ARC-Easy ({len(arc)} items)...")
        arc_res = compute_mc_accuracy(model, arc, hook_pairs,
                                      max_ctx, context_field="question")
        cond_results["arc_easy"] = arc_res

        per_cond[cond_name] = cond_results
        print(f"    [{cond_name}] done in {time.time() - t0:.0f}s")

    # ── Free model ───────────────────────────────────────────────────
    del model
    gc.collect()
    torch.cuda.empty_cache()

    # ── Aggregate gates (e), (f) ─────────────────────────────────────
    family = cfg["family"]
    is_llama = (family == "llama")

    def _ppl_inflation(cond_name: str, dataset: str) -> float:
        clean_ppl = per_cond["clean"][f"ppl_{dataset}"]["mean"]
        cond_ppl = per_cond[cond_name][f"ppl_{dataset}"]["mean"]
        return (cond_ppl / max(clean_ppl, 1e-9) - 1.0) * 100.0

    def _mc_drop(cond_name: str, dataset: str) -> float:
        clean_acc = per_cond["clean"][dataset]["accuracy"]
        cond_acc = per_cond[cond_name][dataset]["accuracy"]
        return (clean_acc - cond_acc) * 100.0  # in pp

    family_gates = {
        "is_llama": is_llama,
        "gate_e_ppl_wiki_pct_aemo": _ppl_inflation("AEMO", "wikitext"),
        "gate_e_ppl_tech_pct_aemo": _ppl_inflation("AEMO", "technical"),
        "gate_e_ppl_wiki_pct_random": _ppl_inflation("random_9D", "wikitext"),
        "gate_e_ppl_tech_pct_random": _ppl_inflation("random_9D", "technical"),
        "gate_e_ppl_wiki_pct_matched": _ppl_inflation("matched_9D", "wikitext"),
        "gate_f_hellaswag_drop_pp_aemo": _mc_drop("AEMO", "hellaswag"),
        "gate_f_arc_drop_pp_aemo": _mc_drop("AEMO", "arc_easy"),
        "gate_f_hellaswag_drop_pp_random": _mc_drop("random_9D", "hellaswag"),
        "gate_f_arc_drop_pp_random": _mc_drop("random_9D", "arc_easy"),
    }
    # Pre-registered thresholds
    gate_e_thresh = (5.0, 5.0) if is_llama else (25.0, 25.0)
    gate_f_thresh = (3.0, 3.0) if is_llama else (10.0, 10.0)
    family_gates["gate_e_threshold_pct"] = gate_e_thresh[0]
    family_gates["gate_f_threshold_pp"] = gate_f_thresh[0]
    family_gates["gate_e_pass"] = bool(
        family_gates["gate_e_ppl_wiki_pct_aemo"] < gate_e_thresh[0]
        and family_gates["gate_e_ppl_tech_pct_aemo"] < gate_e_thresh[1]
    )
    family_gates["gate_f_pass"] = bool(
        family_gates["gate_f_hellaswag_drop_pp_aemo"] < gate_f_thresh[0]
        and family_gates["gate_f_arc_drop_pp_aemo"] < gate_f_thresh[1]
    )

    # Excess: how much more damage does AEMO do than random_9D?
    # Llama (modular): expected near-zero or NEGATIVE (emo is cleanest 9D)
    # Gemma/Qwen/Mistral (entangled): expected positive (emo carries shared signal)
    family_gates["excess_ppl_wiki_aemo_minus_random"] = (
        family_gates["gate_e_ppl_wiki_pct_aemo"]
        - family_gates["gate_e_ppl_wiki_pct_random"]
    )
    family_gates["excess_ppl_tech_aemo_minus_random"] = (
        family_gates["gate_e_ppl_tech_pct_aemo"]
        - family_gates["gate_e_ppl_tech_pct_random"]
    )

    # ── Inline gate report ───────────────────────────────────────────
    print(f"\n  ── Stage 3b family-profile gates (cat_pb=L{cat_pb}) ──")
    print(f"    AEMO PPL inflation:  "
          f"wiki={family_gates['gate_e_ppl_wiki_pct_aemo']:+.2f}%  "
          f"tech={family_gates['gate_e_ppl_tech_pct_aemo']:+.2f}%  "
          f"(gate <{gate_e_thresh[0]}%: {'✓' if family_gates['gate_e_pass'] else '✗'})")
    print(f"    AEMO MC drop:  "
          f"HS={family_gates['gate_f_hellaswag_drop_pp_aemo']:+.2f}pp  "
          f"ARC={family_gates['gate_f_arc_drop_pp_aemo']:+.2f}pp  "
          f"(gate <{gate_f_thresh[0]}pp: {'✓' if family_gates['gate_f_pass'] else '✗'})")
    print(f"    Random_9D PPL inflation: "
          f"wiki={family_gates['gate_e_ppl_wiki_pct_random']:+.2f}%  "
          f"tech={family_gates['gate_e_ppl_tech_pct_random']:+.2f}%")
    print(f"    Excess (AEMO-random) PPL: "
          f"wiki={family_gates['excess_ppl_wiki_aemo_minus_random']:+.2f}%  "
          f"tech={family_gates['excess_ppl_tech_aemo_minus_random']:+.2f}%")

    summary = {
        "model": cfg,
        "eval_sizes": eval_sizes,
        "cat_post_boundary_layer": cat_pb,
        "per_condition": per_cond,
        "family_gates": family_gates,
    }
    return summary


# ── Main ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Stage 3b: AEMO + PPL + MC capability suite",
    )
    parser.add_argument(
        "--tier", default="local", choices=["local", "cloud", "all"],
        help="Tier filter (default: local).",
    )
    parser.add_argument("--model", default=None,
                        help="Run a single model by name; overrides --tier.")
    parser.add_argument("--skip-loaded", action="store_true",
                        help="Skip cells already in the results JSON.")
    parser.add_argument(
        "--eval-size", default="small",
        choices=["tiny", "small", "full"],
        help=("Eval set sizes per measurement: tiny=30/15/50, "
              "small=100/50/200 (default), full=400/126/500."),
    )
    args = parser.parse_args()

    eval_sizes = EVAL_SIZE_PROFILES[args.eval_size]

    out_path = RESULTS_DIR / f"stage3_aemo_ppl_mc_{args.eval_size}.json"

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
    print(f"# Experiment 012 — Stage 3b: PPL + MC under AEMO")
    print(f"# Selection: {tier_label}  →  {len(targets)} model(s)")
    print(f"# Eval profile: {args.eval_size} = {eval_sizes}")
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
            summary = run_model(cfg, eval_sizes)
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
    print(f"# Stage 3b complete. Cells in results: {len(all_results)}")
    print(f"# Results: {out_path}")
    print(f"# Finished: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'#' * 64}")


if __name__ == "__main__":
    main()
