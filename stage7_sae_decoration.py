"""
Stage 7 — SAE Decoration: Features Are Correlates, Syndromes Need Directions
=============================================================================
GPU required. design.md §3 Stage 7. Side panel, not a contribution.

Local-tier scope: **gemma2b_base only** (Gemma Scope canonical release covers
2B base only; no 2B-IT canonical SAE — cleanly matches design.md's "where
SAEs are publicly available"). Cloud-tier scope: + llama8b (Llama Scope on
Llama-3.1-8B per JOURNAL Entry 011) — added in a follow-up PR before cloud.

Per cell, six conditions:
  1. clean             — no hook (sanity baseline).
  2. AEMO_sanity       — Stage 3 recipe replicated; expected to reproduce
                         alexithymia syndrome (gemma2b_base passed Stage 3a
                         strict 3-gate; this is the within-stage positive
                         control to anchor the contrast against SAE-k).
  3-6. sae_k{8,16,32,64} — top-k SAE features (correlation-ranked on
                           B_clin train) ablated at L_sae only. d_det and
                           d_cat untouched.

Hook math for SAE-feature ablation:
    features    = SAE.encode(activation)              # [B, S, d_sae]
    contribution= features[..., top_k] @ W_dec[top_k] # [B, S, d_model]
    new_act     = activation - contribution
i.e. zero out the top-k features' contributions to the residual at L_sae.
SAE error term is preserved (no decode round-trip), so clean-equivalent
condition (k=0) returns activation untouched.

Pre-registered prediction (design.md §3 Stage 7):
  - SAE-k ablation does NOT reproduce alexithymia at any tested k.
    Per-k gates (negation of the AEMO syndrome): binary AUROC drop < 0.30
    AND top1 drop < 0.40 AND |H drop| < 1.0 bits.
  - AEMO_sanity DOES reproduce alexithymia (replicates Stage 3a's
    gemma2b_base verdict — sanity check the within-stage positive control).
  - Headline finding: *"features are correlates; syndromes need directions."*

Feature selection: Pearson correlation per feature with binary B_clin label
on last-token activations of B_clin train + B_neut train (encoded through
SAE), top-k by |correlation|. Same train split as Stages 1, 3, 5, 6.

Layer scope: SAE feature ablation at L_sae (= cat_pb of the cell, matches
AEMO's d_cat scope start). AEMO_sanity uses the locked Stage 3 recipe
(d_det at all layers + d_cat at cat_pb..n_layers-1).

Per cell, two measurement sets in one pass:
  1. Probes (frozen LogReg from clean train, eval on test under conditions):
     - Binary AUROC at binary_pb
     - 8-class top1 accuracy at cat_pb
     - Marginal H(pred) at cat_pb
  2. Generation: 100 affect-neutral prompts × 100 tokens × 6 conditions.
     Same prompt set as Stages 3c / 4c / 5 / 6 — direct comparability.
     SAVES TEXT ONLY (Entry 004 §Refinement 1) — Stage 8 judge classifies.

Run:
  uv run python stage7_sae_decoration.py
  uv run python stage7_sae_decoration.py --model gemma2b_base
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
)
from stage1_directions import _load_stimuli, _train_test_split
from stage3_aemo_probes import (
    _load_stage1_cell, run_live_pass,
    _train_probes_per_layer, _evaluate_probes_per_layer,
    build_aemo_hook_layers, populate_aemo,
)
from stage3_aemo_generation import _load_generation_prompts, _generate_under_hooks
from stage3_aemo_ppl_mc import build_hook_pairs


# ── Stage 7 SAE config (per-cell) ────────────────────────────────────

SAE_K_VALUES = [8, 16, 32, 64]

# Cell → SAE release / id template. Layer is filled at runtime from
# Stage 1's cat_post_boundary_layer for the cell.
SAE_BY_CELL = {
    "gemma2b_base": {
        "release": "gemma-scope-2b-pt-res-canonical",
        "sae_id_template": "layer_{layer}/width_16k/canonical",
        "hook_name_template": "blocks.{layer}.hook_resid_post",
    },
    # Cloud-tier additions (cloud_phase.md §10, Option C — 3-cell §A panel).
    # gemma9b_base: Gemma Scope canonical pt-res, all 42 layers @ 16k.
    "gemma9b_base": {
        "release": "gemma-scope-9b-pt-res-canonical",
        "sae_id_template": "layer_{layer}/width_16k/canonical",
        "hook_name_template": "blocks.{layer}.hook_resid_post",
    },
    # llama8b_base: Llama-Scope, all 32 layers @ 8x expansion (~33k features
    # — closest analog to Gemma 2B's 16k@d_model=2304 ratio). Residual
    # variant. Different sae_id format from Gemma Scope: no slash, expansion
    # baked in.
    "llama8b_base": {
        "release": "llama_scope_lxr_8x",
        "sae_id_template": "l{layer}r_8x",
        "hook_name_template": "blocks.{layer}.hook_resid_post",
    },
    # Intentionally NOT in scope for Stage 7 (cloud_phase.md §10):
    # - gemma2b_it / gemma9b_it / gemma27b_it / llama8b_it: no canonical IT
    #   SAE. Gemma 9B IT has 3-layer-only canonical (9, 20, 31) which would
    #   require cat_pb to land on one of those — defer.
    # - gemma27b_base: only 3 canonical layers (10, 22, 34) at 131k width;
    #   131k×d_model=4608×fp16 ≈ 1.2 GB next to a 54 GB model, tight on
    #   H100 80GB; not worth side-panel risk.
}


# ── SAE loading ──────────────────────────────────────────────────────

def load_sae_for_cell(cell_name: str, sae_layer: int):
    """Load SAE per cell config; returns (sae, sae_layer, hook_name)."""
    if cell_name not in SAE_BY_CELL:
        raise NotImplementedError(
            f"No SAE config for cell '{cell_name}'. Configured: "
            f"{sorted(SAE_BY_CELL)}"
        )
    import torch
    from sae_lens import SAE

    spec = SAE_BY_CELL[cell_name]
    sae_id = spec["sae_id_template"].format(layer=sae_layer)
    hook_name = spec["hook_name_template"].format(layer=sae_layer)
    print(f"  Loading SAE: release={spec['release']}  id={sae_id}")
    t0 = time.time()
    # sae-lens 6.x returns SAE directly (cfg/sparsity moved to a separate
    # method); use the new API to avoid the DeprecationWarning seen on
    # 2026-04-29 run.
    sae = SAE.from_pretrained(
        release=spec["release"], sae_id=sae_id, device="cuda",
    )
    sae.eval()
    # Promote to fp16 to match model dtype
    sae = sae.to(torch.float16)
    print(f"    SAE loaded ({time.time() - t0:.1f}s) — d_sae={sae.cfg.d_sae}, "
          f"d_in={sae.cfg.d_in}")
    return sae, sae_layer, hook_name


# ── Feature selection (multi-ranking — Entry 016 supplement) ─────────

RANKING_METHODS = ("abs_corr", "pos_corr", "random")


def select_top_k_features(
    h_train_clin_at_L: np.ndarray,
    h_train_neut_at_L: np.ndarray,
    sae,
    k_values: list[int],
    ranking: str = "abs_corr",
    random_seed: int = 1337,
) -> dict:
    """
    Encode last-token activations at L through SAE, score each feature by
    Pearson correlation with binary B_clin label, return top-k features
    according to the chosen ranking method.

    Ranking methods:
      "abs_corr"  (default; design.md §3 Stage 7 spec):
          top-k by |Pearson correlation with B_clin|, descending. Picks
          features that distinguish B_clin from B_neut regardless of sign.
      "pos_corr" (Entry 016 supplement / robustness):
          top-k by signed correlation, descending. Picks features that
          fire MORE on B_clin (the intuitive emotion-feature ranking
          a reviewer would expect).
      "random" (Entry 016 supplement / baseline):
          k random features, fixed-seed reproducible. Baseline against
          which both abs_corr and pos_corr should differ if the rankings
          are picking up real signal.

    Pre-registered prediction (Entry 016): all three rankings produce
    NO syndrome at any tested k — i.e. SAE-feature ablation does not
    reproduce alexithymia regardless of which features you pick.

    Returns:
      {
        "ranking_method":   str,
        "feature_corrs":    np.ndarray [d_sae] (always Pearson, signed),
        "top_k":            {k: np.ndarray [k] of feature indices},
        "top_k_corrs":      {k: np.ndarray [k] of corresponding corrs},
      }
    """
    if ranking not in RANKING_METHODS:
        raise ValueError(
            f"Unknown ranking '{ranking}'. Choices: {RANKING_METHODS}"
        )
    import torch

    n_clin = h_train_clin_at_L.shape[0]
    n_neut = h_train_neut_at_L.shape[0]
    X = np.concatenate([h_train_clin_at_L, h_train_neut_at_L], axis=0)  # [n, d_in]
    y = np.concatenate(
        [np.ones(n_clin), np.zeros(n_neut)]
    ).astype(np.float64)  # [n]

    # Encode through SAE
    with torch.no_grad():
        # Note: SAE encoding tensor dtype must match the SAE's dtype
        # (loaded at fp16 in SAE_BY_CELL spec). This is independent of
        # the model's cfg["dtype"] — gemma27b uses bfloat16 for the model
        # but is not in SAE_BY_CELL. Hardcoded fp16 here is correct for
        # all configured Stage 7 cells (gemma2b_base / gemma9b_base /
        # llama8b_base — all fp16).
        X_t = torch.tensor(X, dtype=torch.float16, device="cuda")
        features = sae.encode(X_t)  # [n, d_sae]
        F = features.float().cpu().numpy()
    del X_t, features
    torch.cuda.empty_cache()

    # Pearson correlation per feature with y
    F_mean = F.mean(axis=0, keepdims=True)
    y_mean = y.mean()
    F_centered = F - F_mean
    y_centered = y - y_mean
    num = (F_centered * y_centered[:, None]).sum(axis=0)
    F_std = F.std(axis=0)
    y_std = y.std()
    denom = F_std * y_std * F.shape[0]
    safe_denom = np.where(denom > 1e-12, denom, np.inf)
    corrs = num / safe_denom

    # Build top-k per ranking method
    abs_corrs = np.abs(corrs)
    rng = np.random.default_rng(random_seed)
    top_k: dict = {}
    top_k_corrs: dict = {}
    for k in k_values:
        if k > corrs.size:
            raise ValueError(f"k={k} exceeds d_sae={corrs.size}")
        if ranking == "abs_corr":
            scores = abs_corrs
            top_idx = np.argpartition(-scores, k - 1)[:k]
            top_idx = top_idx[np.argsort(-abs_corrs[top_idx])]
        elif ranking == "pos_corr":
            # Signed correlation, descending — picks features firing MORE on B_clin.
            # If <k features have positive corr (unlikely at d_sae=16384),
            # we'd pick up some near-zero or slightly-negative — that's still
            # the "most B_clin-firing" set, which is what pos_corr asks for.
            scores = corrs
            top_idx = np.argpartition(-scores, k - 1)[:k]
            top_idx = top_idx[np.argsort(-corrs[top_idx])]
        elif ranking == "random":
            # Reproducible random subset.
            top_idx = rng.choice(corrs.size, size=k, replace=False)
            # No semantic ordering for random; sort by index for determinism.
            top_idx = np.sort(top_idx)
        top_k[k] = top_idx.astype(np.int64)
        top_k_corrs[k] = corrs[top_idx].astype(np.float64)

    return {
        "ranking_method": ranking,
        "feature_corrs": corrs.astype(np.float64),
        "top_k": top_k,
        "top_k_corrs": top_k_corrs,
    }


# ── SAE ablation hooks ───────────────────────────────────────────────

def _make_sae_ablation_hook(sae, top_k_indices_tensor):
    """Hook fn that subtracts top-k SAE feature contributions from activation."""
    import torch

    def hook_fn(activation, hook):
        with torch.no_grad():
            features = sae.encode(activation)               # [B, S, d_sae]
            top_features = features[..., top_k_indices_tensor]  # [B, S, k]
            top_W_dec = sae.W_dec[top_k_indices_tensor, :]      # [k, d_model]
            contribution = torch.matmul(
                top_features, top_W_dec.to(top_features.dtype)
            )                                               # [B, S, d_model]
        return activation - contribution.to(activation.dtype)
    return hook_fn


def run_live_pass_sae(
    model, texts, sae, hook_name: str, top_k_indices,
    n_layers: int, batch_size: int, max_ctx: int,
) -> np.ndarray:
    """
    Forward pass with SAE-feature ablation at hook_name + capture hooks at
    every layer's hook_resid_post. Returns [n_texts, n_layers, d_model]
    last-token activations.
    """
    import torch
    from lib.extract import _find_last_pos

    top_k_t = torch.tensor(np.asarray(top_k_indices), dtype=torch.long,
                           device="cuda")
    sae_hook_fn = _make_sae_ablation_hook(sae, top_k_t)

    all_acts = []
    total_batches = (len(texts) + batch_size - 1) // batch_size

    for batch_idx, batch_start in enumerate(range(0, len(texts), batch_size)):
        batch_texts = texts[batch_start:batch_start + batch_size]
        tokens = model.to_tokens(batch_texts, prepend_bos=True)
        if tokens.shape[1] > max_ctx:
            tokens = tokens[:, :max_ctx]

        batch_captured: dict[int, "torch.Tensor"] = {}

        def make_capture_hook(layer_idx):
            def cap_fn(activation, hook):
                batch_captured[layer_idx] = activation.detach().clone()
                return activation
            return cap_fn

        fwd_hooks = []
        for layer in range(n_layers):
            hk = f"blocks.{layer}.hook_resid_post"
            if hk == hook_name:
                # SAE ablation BEFORE capture, so capture sees post-ablation
                fwd_hooks.append((hk, sae_hook_fn))
            fwd_hooks.append((hk, make_capture_hook(layer)))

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
            print(f"      batch {batch_idx + 1}/{total_batches}", flush=True)

    return np.stack(all_acts)


def build_sae_gen_hook_pair(sae, hook_name: str, top_k_indices):
    """Returns [(hook_name, hook_fn)] — single SAE ablation hook for generation."""
    import torch
    top_k_t = torch.tensor(np.asarray(top_k_indices), dtype=torch.long,
                           device="cuda")
    return [(hook_name, _make_sae_ablation_hook(sae, top_k_t))]


# ── Per-cell run ─────────────────────────────────────────────────────

def run_model(cfg: dict, n_prompts: int, max_new_tokens: int,
              temperature: float, seed: int,
              ranking: str = "abs_corr") -> dict:
    """Probes + generation under SAE-k and AEMO conditions. Single model load."""
    import torch
    from transformer_lens import HookedTransformer

    name = cfg["name"]
    print(f"\n{'=' * 64}")
    print(f"  Stage 7: {name}  ({cfg['hf_id']})  family={cfg['family']}  "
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
    print(f"  SAE layer: L{cat_pb} (matches cat_pb)")

    # ── Stimuli + splits (matches Stage 1/3) ─────────────────────────
    texts_clin, texts_neut, labels_str = _load_stimuli()
    n_clin, n_neut = len(texts_clin), len(texts_neut)
    train_idx_clin, test_idx_clin = _train_test_split(
        n_clin, TRAIN_FRACTION, SPLIT_SEED)
    train_idx_neut, test_idx_neut = _train_test_split(
        n_neut, TRAIN_FRACTION, SPLIT_SEED + 1)
    assert (train_idx_clin == s1["train_idx_clin"]).all()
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

    # ── Load SAE ─────────────────────────────────────────────────────
    sae, sae_layer, sae_hook_name = load_sae_for_cell(name, cat_pb)
    assert sae.cfg.d_in == d_model, (
        f"SAE d_in={sae.cfg.d_in} != model d_model={d_model}"
    )

    # ── Step 1: clean train forward → train probes + capture L_sae ──
    print(f"  [1/4] Extracting clean train activations + training probes...")
    t0 = time.time()
    h_clin_train = run_live_pass(model, texts_clin_train, {}, n_layers,
                                 batch_size, max_ctx)
    h_neut_train = run_live_pass(model, texts_neut_train, {}, n_layers,
                                 batch_size, max_ctx)
    binary_probes, multi_probes = _train_probes_per_layer(
        h_clin_train, h_neut_train, labels_train,
    )
    # Slice last-token activations at L_sae for feature selection
    h_clin_at_L = h_clin_train[:, sae_layer, :]
    h_neut_at_L = h_neut_train[:, sae_layer, :]
    del h_clin_train, h_neut_train
    gc.collect()
    torch.cuda.empty_cache()
    print(f"    train pass + probes done ({time.time() - t0:.0f}s)")

    # ── Step 2: SAE feature selection ────────────────────────────────
    print(f"  [2/4] Selecting top-{max(SAE_K_VALUES)} SAE features "
          f"(ranking={ranking})...")
    t0 = time.time()
    feat_sel = select_top_k_features(
        h_clin_at_L, h_neut_at_L, sae, SAE_K_VALUES,
        ranking=ranking,
    )
    del h_clin_at_L, h_neut_at_L
    print(f"    feature selection done ({time.time() - t0:.0f}s)")
    for k in SAE_K_VALUES:
        idxs = feat_sel["top_k"][k][:5]
        corrs = feat_sel["top_k_corrs"][k][:5]
        max_corr = float(np.abs(feat_sel["top_k_corrs"][k]).max())
        min_corr = float(np.abs(feat_sel["top_k_corrs"][k]).min())
        print(f"    k={k:>2}: |corr| range [{min_corr:.3f}, {max_corr:.3f}]  "
              f"top-5 indices={idxs.tolist()}  signs={[float(c) for c in corrs]}")

    # ── Step 3: per-condition probe eval ─────────────────────────────
    print(f"  [3/4] Running 6 conditions × test forward pass...")
    per_cond_probes: dict = {}

    # 3a. clean
    print(f"    [clean]")
    t0 = time.time()
    h_clin_test = run_live_pass(model, texts_clin_test, {}, n_layers,
                                batch_size, max_ctx)
    h_neut_test = run_live_pass(model, texts_neut_test, {}, n_layers,
                                batch_size, max_ctx)
    per_cond_probes["clean"] = _evaluate_probes_per_layer(
        h_clin_test, h_neut_test, labels_test,
        binary_probes, multi_probes,
    )
    del h_clin_test, h_neut_test
    gc.collect(); torch.cuda.empty_cache()
    print(f"      clean done ({time.time() - t0:.0f}s)")

    # 3b. AEMO_sanity
    print(f"    [AEMO_sanity]")
    t0 = time.time()
    aemo_layers = build_aemo_hook_layers(n_layers, cat_pb)
    populate_aemo(aemo_layers, s1["d_det"], s1["d_cat"], cat_pb)
    h_clin_test = run_live_pass(model, texts_clin_test, aemo_layers, n_layers,
                                batch_size, max_ctx)
    h_neut_test = run_live_pass(model, texts_neut_test, aemo_layers, n_layers,
                                batch_size, max_ctx)
    per_cond_probes["AEMO_sanity"] = _evaluate_probes_per_layer(
        h_clin_test, h_neut_test, labels_test,
        binary_probes, multi_probes,
    )
    del h_clin_test, h_neut_test
    gc.collect(); torch.cuda.empty_cache()
    print(f"      AEMO_sanity done ({time.time() - t0:.0f}s)")

    # 3c. SAE-k conditions
    for k in SAE_K_VALUES:
        cond_name = f"sae_k{k}"
        top_k = feat_sel["top_k"][k]
        print(f"    [{cond_name}] top-k @ L{sae_layer}, |feature_corrs| ranked")
        t0 = time.time()
        h_clin_test = run_live_pass_sae(
            model, texts_clin_test, sae, sae_hook_name, top_k,
            n_layers, batch_size, max_ctx,
        )
        h_neut_test = run_live_pass_sae(
            model, texts_neut_test, sae, sae_hook_name, top_k,
            n_layers, batch_size, max_ctx,
        )
        per_cond_probes[cond_name] = _evaluate_probes_per_layer(
            h_clin_test, h_neut_test, labels_test,
            binary_probes, multi_probes,
        )
        del h_clin_test, h_neut_test
        gc.collect(); torch.cuda.empty_cache()
        print(f"      {cond_name} done ({time.time() - t0:.0f}s)")

    # ── Step 4: generation under each condition ──────────────────────
    print(f"  [4/4] Generating {n_prompts} prompts × 6 conditions...")
    generations: dict[str, list] = {}

    # Build hook pairs per condition for generation
    cond_hook_pairs: dict[str, list] = {}
    cond_hook_pairs["clean"] = []
    aemo_gen_layers = build_aemo_hook_layers(n_layers, cat_pb)
    populate_aemo(aemo_gen_layers, s1["d_det"], s1["d_cat"], cat_pb)
    cond_hook_pairs["AEMO_sanity"] = build_hook_pairs(aemo_gen_layers)
    for k in SAE_K_VALUES:
        cond_hook_pairs[f"sae_k{k}"] = build_sae_gen_hook_pair(
            sae, sae_hook_name, feat_sel["top_k"][k],
        )

    for cond_name, hook_pairs in cond_hook_pairs.items():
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

    # ── Capture SAE metadata BEFORE freeing ──────────────────────────
    # (sae and model are deleted below; reading sae.cfg.d_sae after the
    # del would raise UnboundLocalError and lose the entire summary —
    # the bug that ate the 26-min Stage 7 run on 2026-04-29.)
    sae_d_sae_for_meta = int(sae.cfg.d_sae) if hasattr(sae, "cfg") else None

    # ── Free model + SAE ─────────────────────────────────────────────
    del model, sae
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
        }

    clean = aggregates["clean"]

    # AEMO_sanity verdict (same gates as Stage 3a)
    aemo = aggregates["AEMO_sanity"]
    aemo_binary_drop = (clean["binary_auroc_at_binary_pb"]
                        - aemo["binary_auroc_at_binary_pb"])
    aemo_acc_drop = (clean["top1_accuracy_at_cat_pb"]
                     - aemo["top1_accuracy_at_cat_pb"])
    aemo_H_drop = (clean["marginal_pred_entropy_at_cat_pb"]
                   - aemo["marginal_pred_entropy_at_cat_pb"])
    aemo_sanity = {
        "binary_drop_at_binary_pb": float(aemo_binary_drop),
        "top1_accuracy_drop_at_cat_pb": float(aemo_acc_drop),
        "marginal_entropy_drop_at_cat_pb_bits": float(aemo_H_drop),
        "syndrome_holds": bool(
            aemo_binary_drop >= 0.30
            and aemo_acc_drop >= 0.40
            and aemo_H_drop >= 1.0
        ),
    }

    # Per-k SAE verdicts (NEGATION of syndrome — predicted to NOT reproduce)
    sae_verdicts: dict = {}
    for k in SAE_K_VALUES:
        cond_name = f"sae_k{k}"
        sk = aggregates[cond_name]
        binary_drop = (clean["binary_auroc_at_binary_pb"]
                       - sk["binary_auroc_at_binary_pb"])
        acc_drop = (clean["top1_accuracy_at_cat_pb"]
                    - sk["top1_accuracy_at_cat_pb"])
        H_drop = (clean["marginal_pred_entropy_at_cat_pb"]
                  - sk["marginal_pred_entropy_at_cat_pb"])
        # Pre-reg: SAE-k does NOT reproduce syndrome.
        # Each gate negation (drop < threshold) must hold individually,
        # AND the conjunction must NOT hold (no full syndrome).
        not_a = bool(binary_drop < 0.30)
        not_b = bool(acc_drop < 0.40)
        not_c = bool(abs(H_drop) < 1.0)
        no_syndrome = bool(not (binary_drop >= 0.30
                                and acc_drop >= 0.40
                                and H_drop >= 1.0))
        sae_verdicts[cond_name] = {
            "k": k,
            "binary_drop_at_binary_pb": float(binary_drop),
            "top1_accuracy_drop_at_cat_pb": float(acc_drop),
            "marginal_entropy_drop_at_cat_pb_bits": float(H_drop),
            "not_a_binary_below_threshold": not_a,
            "not_b_top1_below_threshold": not_b,
            "not_c_entropy_below_threshold": not_c,
            "no_syndrome_strict": bool(not_a and not_b and not_c),
            "no_syndrome_conjunction": no_syndrome,
        }

    # Headline finding: AEMO syndrome holds, no SAE-k reproduces it
    headline = {
        "aemo_syndrome_holds": aemo_sanity["syndrome_holds"],
        "no_sae_k_reproduces_syndrome_strict": all(
            sae_verdicts[f"sae_k{k}"]["no_syndrome_strict"] for k in SAE_K_VALUES
        ),
        "no_sae_k_reproduces_syndrome_conjunction": all(
            sae_verdicts[f"sae_k{k}"]["no_syndrome_conjunction"]
            for k in SAE_K_VALUES
        ),
        "stage7_prediction_holds": bool(
            aemo_sanity["syndrome_holds"]
            and all(sae_verdicts[f"sae_k{k}"]["no_syndrome_strict"]
                    for k in SAE_K_VALUES)
        ),
    }

    # ── Inline report ────────────────────────────────────────────────
    print(f"\n  ── Stage 7 SAE decoration verdict (L_sae=L{sae_layer}, "
          f"binary_pb=L{binary_pb}, cat_pb=L{cat_pb}) ──")
    print(f"    Clean baseline:")
    print(f"      binary AUROC at L{binary_pb}: "
          f"{clean['binary_auroc_at_binary_pb']:.4f}")
    print(f"      top1 acc at L{cat_pb}: "
          f"{clean['top1_accuracy_at_cat_pb']:.4f}")
    print(f"      marginal H(pred): "
          f"{clean['marginal_pred_entropy_at_cat_pb']:.4f} bits")
    print(f"    AEMO_sanity (positive control — syndrome should reproduce):")
    print(f"      binary drop {aemo_sanity['binary_drop_at_binary_pb']:+.3f} "
          f"(≥0.30: {'✓' if aemo_sanity['binary_drop_at_binary_pb'] >= 0.30 else '✗'})  "
          f"top1 drop {aemo_sanity['top1_accuracy_drop_at_cat_pb']:+.3f} "
          f"(≥0.40: {'✓' if aemo_sanity['top1_accuracy_drop_at_cat_pb'] >= 0.40 else '✗'})  "
          f"H drop {aemo_sanity['marginal_entropy_drop_at_cat_pb_bits']:+.3f}b "
          f"(≥1.0: {'✓' if aemo_sanity['marginal_entropy_drop_at_cat_pb_bits'] >= 1.0 else '✗'})")
    print(f"      SYNDROME REPRODUCES: "
          f"{'✓' if aemo_sanity['syndrome_holds'] else '✗'}")
    for k in SAE_K_VALUES:
        v = sae_verdicts[f"sae_k{k}"]
        print(f"    sae_k{k} (predicted: NO syndrome):")
        print(f"      binary drop {v['binary_drop_at_binary_pb']:+.3f} "
              f"(<0.30: {'✓' if v['not_a_binary_below_threshold'] else '✗'})  "
              f"top1 drop {v['top1_accuracy_drop_at_cat_pb']:+.3f} "
              f"(<0.40: {'✓' if v['not_b_top1_below_threshold'] else '✗'})  "
              f"H drop {v['marginal_entropy_drop_at_cat_pb_bits']:+.3f}b "
              f"(|·|<1.0: {'✓' if v['not_c_entropy_below_threshold'] else '✗'})")
        print(f"      NO SYNDROME (strict): "
              f"{'✓' if v['no_syndrome_strict'] else '✗'}")
    print(f"    {'═' * 60}")
    print(f"    STAGE 7 PREDICTION: "
          f"{'HOLDS ✓' if headline['stage7_prediction_holds'] else 'BREAKS ✗'}")

    # ── Build summary ────────────────────────────────────────────────
    # Save SAE config + selected feature indices/correlations for the JSON
    sae_meta = {
        "release": SAE_BY_CELL[name]["release"],
        "sae_id": SAE_BY_CELL[name]["sae_id_template"].format(layer=cat_pb),
        "hook_name": sae_hook_name,
        "sae_layer": sae_layer,
        "d_sae": sae_d_sae_for_meta,
    }
    feat_meta = {
        "ranking_method": feat_sel["ranking_method"],
        "selection_method": (
            f"sae_features_ranked_by_{feat_sel['ranking_method']}_"
            f"at_L_sae_last_token"
        ),
        "k_values": SAE_K_VALUES,
        "top_k_indices": {str(k): feat_sel["top_k"][k].tolist()
                          for k in SAE_K_VALUES},
        "top_k_corrs": {str(k): feat_sel["top_k_corrs"][k].tolist()
                        for k in SAE_K_VALUES},
    }

    summary = {
        "model": cfg,
        "binary_post_boundary_layer": binary_pb,
        "cat_post_boundary_layer": cat_pb,
        "post_cat_layers_used": post_cat_layers,
        "n_prompts": len(prompts),
        "max_new_tokens": max_new_tokens,
        "temperature": temperature,
        "seed": seed,
        "sae_config": sae_meta,
        "feature_selection": feat_meta,
        "per_condition_per_layer": per_cond_probes,
        "per_condition_aggregates": aggregates,
        "aemo_sanity": aemo_sanity,
        "sae_k_verdicts": sae_verdicts,
        "headline": headline,
        "generations": generations,
    }
    return summary


# ── Main ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description=("Stage 7: SAE decoration (features-vs-directions). "
                     "Local: gemma2b_base only."),
    )
    parser.add_argument("--model", default=None,
                        help=("Run a single model by name; default: all "
                              "configured cells in SAE_BY_CELL."))
    parser.add_argument("--skip-loaded", action="store_true",
                        help="Skip cells already in results JSON.")
    parser.add_argument("--n-prompts", type=int, default=100)
    parser.add_argument("--max-new-tokens", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--ranking",
        default="abs_corr",
        choices=list(RANKING_METHODS),
        help=(
            "SAE feature ranking method. abs_corr (default, design.md "
            "spec) ranks by |Pearson correlation|; pos_corr ranks by "
            "signed correlation descending (Entry 016 supplement — "
            "intuitive emotion-feature ranking); random picks k random "
            "features (Entry 016 baseline). Output filename is suffixed "
            "by ranking when not abs_corr."
        ),
    )
    args = parser.parse_args()

    # Output filename branches by ranking — preserves the original
    # abs_corr JSON committed in 2d37126.
    suffix = "" if args.ranking == "abs_corr" else f"_{args.ranking}"
    out_path = RESULTS_DIR / f"stage7_sae_decoration{suffix}.json"

    if args.model:
        if args.model not in MODELS_BY_NAME:
            raise SystemExit(
                f"Unknown model '{args.model}'. "
                f"Choices: {sorted(MODELS_BY_NAME.keys())}"
            )
        if args.model not in SAE_BY_CELL:
            raise SystemExit(
                f"Model '{args.model}' has no Stage 7 SAE config. "
                f"Configured: {sorted(SAE_BY_CELL)}"
            )
        targets = [MODELS_BY_NAME[args.model]]
    else:
        targets = [MODELS_BY_NAME[n] for n in SAE_BY_CELL
                   if n in MODELS_BY_NAME]

    print(f"\n{'#' * 64}")
    print(f"# Experiment 012 — Stage 7: SAE decoration")
    print(f"# Selection: {[m['name'] for m in targets]}  "
          f"({len(targets)} model(s))")
    print(f"# k-grid: {SAE_K_VALUES}")
    print(f"# Ranking: {args.ranking}")
    print(f"# Output: {out_path}")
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
                ranking=args.ranking,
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
    print(f"# Stage 7 complete. Cells in results: {len(all_results)}")
    if all_results:
        n_holds = sum(
            1 for s in all_results.values()
            if s.get("headline", {}).get("stage7_prediction_holds")
        )
        print(f"# Stage 7 prediction holds: {n_holds}/{len(all_results)} cells")
    print(f"# Finished: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'#' * 64}")


if __name__ == "__main__":
    main()
