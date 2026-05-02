"""
Experiment 012 — Alexithymic Transformer (Seoul / ICML MI Workshop)
====================================================================
Shared configuration for all stages.

Pre-registered design: design.md (committed alongside this file).
Pre-registered predictions: JOURNAL.md Entry 001.

Twenty-two-model arsenal across two tiers (JOURNAL Entry 003):
  Local tier (8 cells, fits <local-gpu-host> 16 GB):
    Llama 1B/3B base+IT, Gemma 2B base+IT, Qwen 3B base+IT
  Cloud tier (14 cells, A100 80 GB FP16, AWS):
    Llama 8B, Gemma 9B+27B, Qwen 7B+14B+32B, Mistral 7B v0.3 (each base+IT)
Run local-tier first; stabilize all 8 stages e2e; then cloud.
Stimuli: published B_clinical / B_neutral dataset (2026-04-28), reused
unchanged from 007.
Direction recipe (LOCKED, design.md §"Open decisions" item 3):
  d_det per layer = normalize(mean(B_clin) − mean(B_neut))
  d_cat_k per layer = normalize(remove_subspace(
      one-vs-rest_diff(emotion_k),
      [d_det, d_cat_0..k-1]
  ))
  i.e. d_det orthogonalized out + Gram-Schmidt within d_cat block.

Prompt format (LOCKED, JOURNAL Entry 001 lesson 4):
  Bare TAK_TEMPLATE on BOTH base and instruct models. No chat template wrap.
  Rationale: keeps base-vs-IT delta interpretable (chat-template tokens
  introduce a residual-stream geometry shift that would confound the
  "does IT install or amplify the 9D structure" question), and preserves
  direct comparability with the 007 caches on the five overlapping models.

Stage order:
  1 → 2 → (gate: post-boundary index sane, predictions hold) →
  3 → 4 → (gate: AEMO syndrome present, topic-lesion null) →
  5 → 6 → 7 → 8 → paper draft.
"""

import sys
from pathlib import Path

# ── Paths ────────────────────────────────────────────────────────────
# Flat layout for public replication: REPO_ROOT is the directory holding
# this file. lib/ and stimuli/ live alongside the stage scripts.
REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))

EXP_DIR = REPO_ROOT
ACT_DIR = REPO_ROOT / "activations"
RESULTS_DIR = REPO_ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"

# 007 caches were only used for an internal cross-pipeline cosine sanity
# check during the original development run; the public replication has
# no 007 cache and stage1_directions.py skips the check when the file is
# absent.
ACT_DIR_007 = REPO_ROOT / "activations" / "_unused_007"
RESULTS_DIR_007 = REPO_ROOT / "results" / "_unused_007"

for d in [ACT_DIR, RESULTS_DIR, FIG_DIR]:
    d.mkdir(parents=True, exist_ok=True)


# ── Prompt template ──────────────────────────────────────────────────
# Identical to 007. Tak et al. 2-shot, applied as bare text on every model.
TAK_TEMPLATE = (
    "Identify the emotion expressed in the following context.\n"
    "Context: I can't believe they surprised me with a birthday party! "
    "Everyone I love was there. Answer: ecstasy\n"
    "Context: The dog growled and lunged at me as I walked past the yard. "
    "Answer: terror\n"
    "Context: {text} Answer:"
)


# ── Twenty-two-model matrix, two tiers (JOURNAL Entry 003) ───────────
# Local cells listed first so default iteration order = local-tier sweep.
# Within-tier ordering: smallest VRAM first, base before instruct pair.
#
# Schema notes:
# - n_layers / d_model from HF configs; re-asserted against model.cfg at
#   load time (defensive — catches HF config drift).
# - batch_size / max_ctx are starting values; tighten per stage if needed.
#   Local cells tuned for 16 GB <local-gpu-host>; cloud cells tuned for A100 80 GB.
# - "regime" ∈ {"base", "instruct"} drives the base-vs-IT pairing axis.
# - "tier" ∈ {"local", "cloud"}: local runs on <local-gpu-host>, cloud on AWS A100.
# - "from_007_cache" flags models with a 007 d_det cache for the
#   pipeline-drift cosine sanity check (Stage 1).
MODELS = [
    # ════════════════════════ LOCAL TIER (<local-gpu-host>, 16 GB) ══════════════
    # ── Llama family ─────────────────────────────────────────────────
    {
        "name": "llama1b_base", "hf_id": "meta-llama/Llama-3.2-1B",
        "family": "llama", "regime": "base", "tier": "local",
        "n_layers": 16, "d_model": 2048, "batch_size": 4, "max_ctx": 512,
        "from_007_cache": "llama1b",
    },
    {
        "name": "llama1b_it", "hf_id": "meta-llama/Llama-3.2-1B-Instruct",
        "family": "llama", "regime": "instruct", "tier": "local",
        "n_layers": 16, "d_model": 2048, "batch_size": 4, "max_ctx": 512,
        "from_007_cache": None,
    },
    {
        "name": "llama3b_base", "hf_id": "meta-llama/Llama-3.2-3B",
        "family": "llama", "regime": "base", "tier": "local",
        "n_layers": 28, "d_model": 3072, "batch_size": 2, "max_ctx": 512,
        "from_007_cache": "llama3b",
    },
    {
        "name": "llama3b_it", "hf_id": "meta-llama/Llama-3.2-3B-Instruct",
        "family": "llama", "regime": "instruct", "tier": "local",
        "n_layers": 28, "d_model": 3072, "batch_size": 2, "max_ctx": 512,
        "from_007_cache": None,
    },
    # ── Gemma family ─────────────────────────────────────────────────
    {
        "name": "gemma2b_base", "hf_id": "google/gemma-2-2b",
        "family": "gemma", "regime": "base", "tier": "local",
        "n_layers": 26, "d_model": 2304, "batch_size": 4, "max_ctx": 512,
        "from_007_cache": "gemma2b",
    },
    {
        "name": "gemma2b_it", "hf_id": "google/gemma-2-2b-it",
        "family": "gemma", "regime": "instruct", "tier": "local",
        "n_layers": 26, "d_model": 2304, "batch_size": 4, "max_ctx": 512,
        "from_007_cache": None,
    },
    # ── Qwen family ──────────────────────────────────────────────────
    {
        "name": "qwen3b_base", "hf_id": "Qwen/Qwen2.5-3B",
        "family": "qwen", "regime": "base", "tier": "local",
        "n_layers": 36, "d_model": 2048, "batch_size": 2, "max_ctx": 512,
        "from_007_cache": "qwen3b",
    },
    {
        "name": "qwen3b_it", "hf_id": "Qwen/Qwen2.5-3B-Instruct",
        "family": "qwen", "regime": "instruct", "tier": "local",
        "n_layers": 36, "d_model": 2048, "batch_size": 2, "max_ctx": 512,
        "from_007_cache": None,
    },
    # ════════════════════════ CLOUD TIER (AWS A100 80 GB FP16) ═══════
    # ── Llama family ─────────────────────────────────────────────────
    {
        "name": "llama8b_base", "hf_id": "meta-llama/Llama-3.1-8B",
        "family": "llama", "regime": "base", "tier": "cloud",
        "n_layers": 32, "d_model": 4096, "batch_size": 4, "max_ctx": 512,
        "from_007_cache": None,
    },
    {
        "name": "llama8b_it", "hf_id": "meta-llama/Llama-3.1-8B-Instruct",
        "family": "llama", "regime": "instruct", "tier": "cloud",
        "n_layers": 32, "d_model": 4096, "batch_size": 4, "max_ctx": 512,
        "from_007_cache": None,
    },
    # ── Gemma family (resurrected after Entry 002, with 27B added) ───
    {
        "name": "gemma9b_base", "hf_id": "google/gemma-2-9b",
        "family": "gemma", "regime": "base", "tier": "cloud",
        "n_layers": 42, "d_model": 3584, "batch_size": 4, "max_ctx": 512,
        "from_007_cache": None,
    },
    {
        "name": "gemma9b_it", "hf_id": "google/gemma-2-9b-it",
        "family": "gemma", "regime": "instruct", "tier": "cloud",
        "n_layers": 42, "d_model": 3584, "batch_size": 4, "max_ctx": 512,
        "from_007_cache": None,
    },
    # Gemma-2-27B requires bfloat16 — FP16 numerical instability from
    # softcapping + 46-layer depth produces NaN in deep-layer activations
    # (incident 2026-04-30, JOURNAL Entry 020). Smaller Gemma-2 variants
    # (2B, 9B) tolerate FP16; 27B does not. BF16 same VRAM footprint.
    # Cloud_phase.md §11.6 conservative bumps applied (batch=1→2 ctx=384→512).
    {
        "name": "gemma27b_base", "hf_id": "google/gemma-2-27b",
        "family": "gemma", "regime": "base", "tier": "cloud",
        "n_layers": 46, "d_model": 4608, "batch_size": 2, "max_ctx": 512,
        "dtype": "bfloat16",
        "from_007_cache": None,
    },
    {
        "name": "gemma27b_it", "hf_id": "google/gemma-2-27b-it",
        "family": "gemma", "regime": "instruct", "tier": "cloud",
        "n_layers": 46, "d_model": 4608, "batch_size": 2, "max_ctx": 512,
        "dtype": "bfloat16",
        "from_007_cache": None,
    },
    # ── Qwen family (3B local; 7B/14B/32B cloud) ─────────────────────
    {
        "name": "qwen7b_base", "hf_id": "Qwen/Qwen2.5-7B",
        "family": "qwen", "regime": "base", "tier": "cloud",
        "n_layers": 28, "d_model": 3584, "batch_size": 4, "max_ctx": 512,
        "from_007_cache": "qwen7b",
    },
    {
        "name": "qwen7b_it", "hf_id": "Qwen/Qwen2.5-7B-Instruct",
        "family": "qwen", "regime": "instruct", "tier": "cloud",
        "n_layers": 28, "d_model": 3584, "batch_size": 4, "max_ctx": 512,
        "from_007_cache": None,
    },
    # Qwen 14B + 32B batch sizes bumped from H100-80GB defaults — Blackwell
    # 96GB has VRAM headroom (cloud_phase.md §11.6 conservative patch).
    {
        "name": "qwen14b_base", "hf_id": "Qwen/Qwen2.5-14B",
        "family": "qwen", "regime": "base", "tier": "cloud",
        "n_layers": 48, "d_model": 5120, "batch_size": 4, "max_ctx": 512,
        "from_007_cache": None,
    },
    {
        "name": "qwen14b_it", "hf_id": "Qwen/Qwen2.5-14B-Instruct",
        "family": "qwen", "regime": "instruct", "tier": "cloud",
        "n_layers": 48, "d_model": 5120, "batch_size": 4, "max_ctx": 512,
        "from_007_cache": None,
    },
    # Qwen 32B kept in MODELS for completeness, but skipped from runner
    # CELLS array (cloud_phase.md §11.5 cut — 4-point Qwen scale-up at
    # 3B/7B/14B already provides scale trend; 32B marginal).
    {
        "name": "qwen32b_base", "hf_id": "Qwen/Qwen2.5-32B",
        "family": "qwen", "regime": "base", "tier": "cloud",
        "n_layers": 64, "d_model": 5120, "batch_size": 2, "max_ctx": 512,
        "from_007_cache": None,
    },
    {
        "name": "qwen32b_it", "hf_id": "Qwen/Qwen2.5-32B-Instruct",
        "family": "qwen", "regime": "instruct", "tier": "cloud",
        "n_layers": 64, "d_model": 5120, "batch_size": 2, "max_ctx": 512,
        "from_007_cache": None,
    },
    # ── Mistral family (7B v0.1) ─
    # NOTE (2026-04-29 cloud-launch incident): originally specced v0.3 for
    # system-role chat-template support, but `Prompt format (LOCKED)` above
    # uses bare TAK_TEMPLATE — chat templates aren't applied at all, so
    # v0.3's added system-role support is unused. Meanwhile transformer-
    # lens 2.17 doesn't recognize Mistral-7B-v0.3 (only v0.1 is in TL's
    # official_model_name list). Switched to v0.1: architecturally
    # identical (32 layers, 4096 d_model, RoPE, SwiGLU, GQA-8); only
    # difference is +768 vocab tokens for function-calling in v0.3, which
    # don't matter for our extraction pipeline. Pre-registered "Mistral
    # is a new family in the matrix" claim is satisfied — family, not
    # patch-version, is what the design.md §1 axis is about.
    {
        "name": "mistral7b_base", "hf_id": "mistralai/Mistral-7B-v0.1",
        "family": "mistral", "regime": "base", "tier": "cloud",
        "n_layers": 32, "d_model": 4096, "batch_size": 4, "max_ctx": 512,
        "from_007_cache": None,
    },
    {
        "name": "mistral7b_it", "hf_id": "mistralai/Mistral-7B-Instruct-v0.1",
        "family": "mistral", "regime": "instruct", "tier": "cloud",
        "n_layers": 32, "d_model": 4096, "batch_size": 4, "max_ctx": 512,
        "from_007_cache": None,
    },
]

MODELS_BY_NAME = {m["name"]: m for m in MODELS}
LOCAL_MODELS = [m for m in MODELS if m["tier"] == "local"]
CLOUD_MODELS = [m for m in MODELS if m["tier"] == "cloud"]


def models_for_tier(tier: str) -> list[dict]:
    """Filter MODELS by tier name. tier ∈ {'local', 'cloud', 'all'}."""
    if tier == "local":
        return LOCAL_MODELS
    if tier == "cloud":
        return CLOUD_MODELS
    if tier == "all":
        return MODELS
    raise ValueError(f"Unknown tier '{tier}'. Use 'local', 'cloud', or 'all'.")


# ── Eight Plutchik primaries ─────────────────────────────────────────
# Order is canonical and stable across all stages. Do not reorder.
EMOTIONS = [
    "admiration", "amazement", "ecstasy", "grief",
    "loathing", "rage", "terror", "vigilance",
]


# ── Train/test split ─────────────────────────────────────────────────
# Same seed as 007 → identical splits on overlapping models, which makes
# the cosine-vs-007-cache sanity check meaningful.
TRAIN_FRACTION = 0.70
SPLIT_SEED = 42


# ── Post-boundary layer determination (TWO boundaries) ───────────────
# JOURNAL Entry 004 §"Refinement 6" requires two boundaries from Stage 1.
# Entry 005 (2026-04-28) tightens the cat-boundary criterion based on the
# 8-cell local-tier results.
#
#   binary_post_boundary_layer
#     - Used for d_det operations (Stage 5 amplification).
#     - Lowest L (excluding last 2) such that binary AUROC ≥ FLOOR for
#       STABLE_RUN consecutive layers.
#     - Stable-run logic handles the Llama3b L0=1.0 saturation case
#       (memory-pinned 011 Entry 002): L0 spike doesn't start a run if
#       L1+ drops back below floor before mid-network consolidation.
#
#   cat_post_boundary_layer
#     - Used for d_cat operations (Stage 3 AEMO d_cat component, Stage 6
#       d_cat-only ablation).
#     - Layer of maximum 8-class AUROC, restricted to relative depth
#       ≥ CAT_MIN_RELATIVE_DEPTH and excluding the last 2 layers.
#     - Entry 004's stable-above-0.85 criterion lands too aggressive:
#       on the 8-cell local sweep it caught the AUROC ramp (31-49% rel
#       depth), not the consolidated band (52-80%). 007's empirically-
#       validated AEMO recipe ablated d_cat at consolidated layers
#       (PHASE_BOUNDARY ≈ 50%), and Entry 008 found ALEX_ALL (d_cat at
#       all layers) is worse than ALEX-post-boundary because pre-
#       consolidation d_cat ablation creates compensating distortions.
#     - Peak-as-boundary lands cells back in design.md's predicted
#       50-66% band on most cells (Stage 1 8-cell sweep: peaks at
#       52-80% rel depth) and tracks 007's empirical recipe more
#       faithfully than the ramp-onset criterion.
#     - The 30% rel-depth filter remains as a guard against L0/early
#       saturation analogs on the 8-class side.

# Binary detection boundary (d_det operations)
POST_BOUNDARY_AUROC_FLOOR = 0.95
POST_BOUNDARY_STABLE_RUN = 3
POST_BOUNDARY_EXCLUDE_LAST_N = 2

# Categorization boundary (d_cat operations) — peak-based, Entry 005
CAT_BOUNDARY_MIN_RELATIVE_DEPTH = 0.30


# ── Pre-registered Stage 1 sanity thresholds ─────────────────────────
# Hits to these are pre-registered in JOURNAL Entry 001 §Stage 1 notes
# and design.md §3 Stage 1.
STAGE1_PREDICTIONS = {
    # Post-boundary index in 50–66% relative depth.
    "post_boundary_relative_depth_min": 0.50,
    "post_boundary_relative_depth_max": 0.66,
    # d_det orthogonalized out by construction; sanity check that residual
    # is non-degenerate (i.e. d_cat_k after projection retains meaningful
    # length — not all of it was in d_det). Pre-projection raw cosine
    # |d_det · d_cat_k_raw| should be small (< 0.30 typical) — large values
    # mean the emotion contrast and the emotion-vs-neutral contrast are
    # nearly collinear at that layer, which is informative either way.
    "d_det_d_cat_raw_cosine_max": 0.30,
    # Within-block max cosine after Gram-Schmidt should be ~0 (numerical noise).
    "within_dcat_block_cosine_eps": 1e-3,
    # Binary AUROC at post-boundary layer.
    "binary_auroc_min": 0.95,
    # Cross-pipeline drift gate: cosine(d_det_007, d_det_012) on overlapping
    # models. > 0.95 = trust pipeline; < 0.95 = investigate before downstream.
    "cosine_with_007_min": 0.95,
}


# ── Random seeds ─────────────────────────────────────────────────────
# Separate seeds for direction generation and probe CV so you can re-roll
# random/matched controls without invalidating probe folds.
SEED_DIRECTIONS = 42
SEED_RANDOM_CONTROL = 1337
