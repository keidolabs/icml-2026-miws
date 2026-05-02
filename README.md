# Functional Alexithymia in Transformer Language Models

Replication code and stimuli for *"Functional Alexithymia in Transformer
Language Models: A 9D Residual-Stream Lesion Across 20 LLMs."*
ICML 2026 Mechanistic Interpretability Workshop submission.

> **Anonymity.** This repository is anonymous for the duration of double-blind
> review. Authorship, affiliation, citation metadata, and provenance commit
> identities are blinded; the code and data are otherwise complete. The
> camera-ready will replace the anonymous markers with full author / repo
> details.

---

## What's here

The repository reproduces every numeric and figure-level claim in the paper
from raw model weights:

- **Pipeline.** Eight pre-registered stages (`stage1_directions.py` →
  `stage8_*.py`) that extract per-layer detection (*d_det*) and Plutchik
  categorical (*d_cat*) directions from each cell, run the four pre-registered
  ablations (AEMO, topic-8D, *d_det*-only, *d_cat*-only), score the three
  probe-level gates, and judge the generation outputs.
- **Stimuli.** The keyword-free clinical battery used for direction
  extraction (`stimuli/sets/002_set_b_clinical.yaml` /
  `002_set_b_neutral.yaml`), the 8-way STEM topic-control battery
  (`stimuli/sets/alex/topic_control/topic_stimuli.json`), the 100-prompt
  generation set (`stimuli/sets/alex/transplant/generation_prompts.json`),
  and the capability-eval splits (WikiText / technical / HellaSwag /
  ARC-Easy).
- **Locked tables.** `paper_numbers.md` and `paper_examples.md` — every
  numeric claim and qualitative example in the paper, regenerable from the
  per-stage `results/*.json` via `build_paper_numbers.py` /
  `build_paper_examples.py`.
- **Pre-registered design.** `design.md` is the original pre-registration
  document committed before any cloud-tier results existed; `paper_provenance.md`
  is the commit-level audit trail referenced in Appendix C of the paper.
- **Figures.** `paper-figures/` ships both the source scripts and the
  rendered PDFs/PNGs used in the body of the paper, regenerable via
  `paper-figures/build_all.py`.

Layout:

```
.
├── README.md                  ← this file
├── pyproject.toml             ← uv-managed deps (pinned to paper-run versions)
├── .env.example               ← required tokens (HF + optional Anthropic)
├── config.py                  ← 20-cell arsenal + locked recipe constants
├── runner.sh                  ← full 20-cell sweep runner
├── onstart.sh                 ← cloud-instance bootstrap (vast.ai/Lambda)
├── preflight_cloud.py         ← pre-flight HF + tokenizer checks
├── stage1_directions.py       ← per-layer d_det + d_cat extraction
├── stage2_topic.py            ← d_topic extraction (recipe-matched 8D control)
├── stage3_aemo_*.py           ← AEMO ablation: probes, ppl/MC, generation
├── stage4_topic_*.py          ← topic-8D ablation (same triplet)
├── stage5_d_det_only.py       ← d_det-only ablation
├── stage6_dcat_only.py        ← d_cat-only ablation
├── stage7_sae_decoration.py   ← Appendix B SAE-feature comparison
├── stage8_*.py                ← Haiku-4.5 generation judge + aggregates
├── build_paper_numbers.py     ← regenerate paper_numbers.md from results/
├── build_paper_examples.py    ← regenerate paper_examples.md from stage8 jsonl
├── design.md                  ← pre-registered experimental design
├── paper_numbers.md           ← locked numbers (every paper claim traces here)
├── paper_examples.md          ← locked qualitative examples (Appendix A)
├── paper_provenance.md        ← commit-level audit trail (Appendix C)
├── lib/                       ← reusable extraction / probing / hook utilities
├── stimuli/                   ← clinical battery + topic-control + cap-eval
├── paper-figures/             ← Figure 1-3 source scripts + rendered PDFs
└── scripts/
    └── smoke_test.sh          ← single-cell e2e on a 1B model (15-25 min)
```

---

## Quick start (smoke test, single GPU)

The smoke test exercises the probe-level pipeline end-to-end on
`llama1b_base` (Llama-3.2-1B, ~1.5 GB VRAM). It runs Stages 1, 2,
3-probes, 4-probes, 5, and 6 — i.e. everything load-bearing for the
probe-level alexithymia syndrome and the recipe-matched topic-8D wall.

```bash
# 1. Clone and enter
git clone https://github.com/<anonymous>/replication.git icml-2026-miws
cd icml-2026-miws

# 2. Install uv (if not already) and sync the locked env
curl -LsSf https://astral.sh/uv/install.sh | sh
uv sync

# 3. Configure secrets
cp .env.example .env
$EDITOR .env        # paste HF_TOKEN; ANTHROPIC_API_KEY optional for smoke test
set -a; . ./.env; set +a

# 4. Run the smoke test (~15-25 min on any 8 GB+ NVIDIA GPU)
bash scripts/smoke_test.sh
```

A successful run writes per-stage JSON under `results/` and prints a
verdict line for `llama1b_base`. The expected probe-level verdict on
this cell is **FULL alexithymia** (gate-a 0.36 / gate-b 0.55 / gate-c
2.95 bits — see `paper_numbers.md` §C row 1).

---

## Full reproduction (20 cells)

The full arsenal — 4 families × 4 scales × 2 training regimes, 1B–27B —
needs more compute than a single consumer GPU. The 8 local-tier cells
(Llama 1B/3B base+IT, Gemma 2B base+IT, Qwen 3B base+IT) fit on a 16 GB
card; the 12 cloud-tier cells (Llama 8B, Gemma 9B/27B, Qwen 7B/14B,
Mistral 7B v0.1 — each base+IT) need ≥48 GB VRAM (gemma-27B-bf16 sets
the floor).

Total wall time on the original run: ~12 hr local + ~27 hr cloud (RTX PRO 6000 96 GB).

### Local-tier run (16 GB GPU)

```bash
CELLS="llama1b_base llama1b_it llama3b_base llama3b_it \
       gemma2b_base gemma2b_it qwen3b_base qwen3b_it" \
  bash runner.sh
```

### Cloud-tier run (48 GB+ GPU)

```bash
# On the cloud instance:
git clone https://github.com/<anonymous>/replication.git /workspace/replication
cd /workspace/replication
export HF_TOKEN=hf_...
export ANTHROPIC_API_KEY=sk-ant-...      # for Stage 3/8 generation judge
bash onstart.sh                           # full bootstrap + tmux runner
# OR, if uv is already installed and deps are synced:
bash runner.sh                            # default = 12 cloud cells
```

The runner is resumable: per-(cell, stage) sentinel files live under
`results/_done/`, so a re-launched job skips completed work. Override
the cell list via `CELLS="cell_a cell_b ..." bash runner.sh`.

### Generation + Haiku judge (Stages 3-generation, 4-generation, 8)

The generation stages call the model under each ablation condition on
100 narrative-prompt seeds, and the Stage 8 judge submits the resulting
~27 k generations to a Haiku-4.5 four-field rubric (coherence,
affect_category, affect_intensity, generic_register). These stages
require `ANTHROPIC_API_KEY` and add ~$16 of API spend to a full-arsenal
reproduction.

```bash
uv run python stage3_aemo_generation.py  --model llama3b_base
uv run python stage4_topic_generation.py --model llama3b_base
# After all generations land:
uv run python stage8_judge_haiku.py     --batch
uv run python stage8_aggregate.py
```

### Regenerate paper tables and figures

```bash
uv run python build_paper_numbers.py     # → paper_numbers.md
uv run python build_paper_examples.py    # → paper_examples.md
uv run python paper-figures/build_all.py # → paper-figures/fig{1,2,3}.{pdf,png}
```

---

## Required access

- **HuggingFace.** The arsenal includes gated repos under `meta-llama/`,
  `google/`, and `mistralai/`. Visit each model page and accept the
  license before running Stage 1. The full list with HF IDs lives in
  `config.py` (search for `MODELS = [`).
- **Anthropic API.** Used by `stage3_aemo_generation.py`,
  `stage4_topic_generation.py`, and `stage8_judge_haiku.py` for the
  Haiku-4.5 generation rubric. Probe-level reproduction (Stages 1, 2,
  3-probes, 4-probes, 5, 6) does *not* require this key.
- **GPU.** A 16 GB NVIDIA card runs the eight local-tier cells. A single
  48 GB card (A100, H100, RTX PRO 6000) runs the twelve cloud-tier cells
  one at a time.

---

## Pinned dependencies

We pin against versions known to reproduce the paper numbers verbatim:

- Python 3.12+
- `torch >= 2.10`
- `transformer-lens >= 2.17` (Mistral-7B-v0.1 support; `>= 2.18` not yet
  tested against this code)
- `sae-lens >= 6.39` (Stage 7 only)
- `numpy < 2` (transformer-lens 2.x constraint)
- `anthropic >= 0.52` (Haiku-4.5 batch API)

Full dependency list in `pyproject.toml`. Use `uv sync --frozen` on
fresh machines for byte-identical environment.

---

## Pre-registration and provenance

The pre-registered design committed *before* any cloud-tier results
existed lives in `design.md`. The full commit-level audit trail —
including the timezone-and-identity split between laptop and cloud
runner — lives in `paper_provenance.md`. Appendix C of the paper
summarises the headline facts; this repository carries the underlying
data.

---

## Contact during review

Issues reproducing the smoke test or any specific cell's verdict can be
filed via the anonymous review system attached to the submission. After
acceptance, this README will be updated with author contact details and
a citation block.
