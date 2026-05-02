#!/usr/bin/env bash
# End-to-end smoke test on a single small cell (llama1b_base).
#
# Verifies that the pipeline runs from raw model load through to the
# probe-level alexithymia-syndrome verdict. Uses:
#   - one model (Llama-3.2-1B base, ~1.5 GB VRAM)
#   - reduced eval-size for capability gates (tiny: 30 wikitext + 15
#     technical + 50 MC items)
#   - probe-level stages only (1, 2, 3-probes, 4-probes, 5, 6)
#
# Skipped in smoke test:
#   - stage3/4 generation + Haiku judge (require ANTHROPIC_API_KEY and
#     ~30 min of API calls)
#   - stage7 SAE (only meaningful for cells with public
#     SAE dictionaries; appendix-scope only)
#
# Expected wall time: ~15-25 min on any 8 GB+ NVIDIA GPU.
#
# Required env:
#   HF_TOKEN — must have accepted the meta-llama/Llama-3.2-1B license.

set -euo pipefail

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_DIR"

CELL="${CELL:-llama1b_base}"
EVAL_SIZE="${EVAL_SIZE:-tiny}"

echo "════════════════════════════════════════════════════════"
echo "  Smoke test  cell=$CELL  eval-size=$EVAL_SIZE"
echo "  repo_dir=$REPO_DIR"
echo "════════════════════════════════════════════════════════"

if [ -z "${HF_TOKEN:-}" ]; then
  echo "WARNING: HF_TOKEN not set. Llama-3.2-1B is gated; download will fail." >&2
  echo "         Source .env or `export HF_TOKEN=...` and retry." >&2
fi

# Resolve uv (prefer ~/.local/bin/uv if it's there).
export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
  echo "uv not found. Install via: curl -LsSf https://astral.sh/uv/install.sh | sh" >&2
  exit 1
fi

run() {
  echo
  echo "── $* ──"
  uv run python "$@"
}

# Probe-level pipeline (no API keys required).
run stage1_directions.py        --model "$CELL"
run stage2_topic.py             --model "$CELL"
run stage3_aemo_probes.py       --model "$CELL"
run stage3_aemo_ppl_mc.py       --model "$CELL" --eval-size "$EVAL_SIZE"
run stage4_topic_probes.py      --model "$CELL"
run stage4_topic_ppl_mc.py      --model "$CELL" --eval-size "$EVAL_SIZE"
run stage5_d_det_only.py        --model "$CELL"
run stage6_dcat_only.py         --model "$CELL"

echo
echo "════════════════════════════════════════════════════════"
echo "  Smoke test PASSED for cell=$CELL"
echo
echo "  Outputs under results/:"
ls -1 results/ 2>/dev/null | head -20
echo "════════════════════════════════════════════════════════"
