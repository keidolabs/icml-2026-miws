#!/usr/bin/env bash
# Per-cell pipeline runner for the full 20-cell sweep.
#
# Resumable across runs via per-(cell, stage) sentinel files under
# results/_done/. Sentinels are filesystem-only here — the original cloud
# pipeline committed them to git for crash-recovery; the public runner
# skips that step.
#
# Usage:
#   bash runner.sh            # full 20-cell sweep on all cloud cells below
#   CELLS=llama1b_base ... bash runner.sh   # override the cell list
#
# Smoke-test (single small cell):
#   bash scripts/smoke_test.sh

set -o pipefail

REPO_DIR="${REPO_DIR:-$(cd "$(dirname "$0")" && pwd)}"
cd "$REPO_DIR"

export PATH="$HOME/.local/bin:$PATH"
export HF_HOME="${HF_HOME:-$REPO_DIR/.hf_cache}"

DONE_DIR="results/_done"
LOG_DIR="logs"
mkdir -p "$DONE_DIR" "$LOG_DIR"

# Default cell list = the 12 cloud cells from the paper (the 8 local cells
# fit on a single 16 GB consumer GPU and are run separately via the local
# runner / smoke-test). Override with `CELLS="..." bash runner.sh`.
DEFAULT_CELLS=(
  mistral7b_base mistral7b_it
  llama8b_base   llama8b_it
  qwen7b_base    qwen7b_it
  gemma9b_base   gemma9b_it
  qwen14b_base   qwen14b_it
  gemma27b_base  gemma27b_it
)
if [ -n "${CELLS:-}" ]; then
  # shellcheck disable=SC2206
  CELLS=( ${CELLS} )
else
  CELLS=( "${DEFAULT_CELLS[@]}" )
fi

# Per-cell stage sub-sequence.
STAGES_MAIN=(
  "stage1_directions.py"
  "stage2_topic.py"
  "stage3_aemo_probes.py"
  "stage3_aemo_ppl_mc.py --eval-size full"
  "stage3_aemo_generation.py"
  "stage4_topic_probes.py"
  "stage4_topic_ppl_mc.py --eval-size full"
  "stage4_topic_generation.py"
  "stage5_d_det_only.py"
  "stage6_dcat_only.py"
)

slack() {
  if [ -n "${SLACK_WEBHOOK_URL:-}" ]; then
    curl -s -X POST -H 'Content-type: application/json' \
      --data "{\"text\":\"$1\"}" "$SLACK_WEBHOOK_URL" > /dev/null || true
  fi
}

sentinel_path() {
  local cell=$1 stage=$2
  echo "$DONE_DIR/${cell}__${stage// /_}.done"
}

run_stage() {
  local cell=$1 stage=$2
  local sentinel
  sentinel=$(sentinel_path "$cell" "$stage")

  if [ -f "$sentinel" ]; then
    echo "[runner] skip (done): $cell / $stage"
    return 0
  fi

  local logf="$LOG_DIR/${cell}__${stage// /_}.log"
  local t0
  t0=$(date +%s)

  echo "[runner] $(date -u +%FT%TZ)  start: $cell / $stage"
  # $stage may carry flags ("stage3_aemo_ppl_mc.py --eval-size full").
  # Leave UNQUOTED so bash word-splits the path from its flags into argv.
  # shellcheck disable=SC2086
  if uv run python $stage --model "$cell" 2>&1 | tee "$logf"; then
    local dt=$(( $(date +%s) - t0 ))
    touch "$sentinel"
    slack ":white_check_mark: $cell / $stage  (${dt}s)"
    return 0
  else
    slack ":rotating_light: $cell / $stage FAILED — see $logf"
    echo "[runner] FAIL: $cell / $stage (see $logf)"
    return 1
  fi
}

slack ":rocket: replication runner started on \`$(hostname)\`"

# ── Main pass: stages 1-6 across all selected cells ──────────────────
for cell in "${CELLS[@]}"; do
  cell_ok=true
  for stage in "${STAGES_MAIN[@]}"; do
    if ! run_stage "$cell" "$stage"; then
      cell_ok=false
      break    # skip rest of this cell, move on
    fi
  done
  $cell_ok && slack ":checkered_flag: $cell complete"
done

slack ":bell: main pass done. Starting Stage 7 SAE-decoration (gemma9b_base + llama8b_base)."

# ── Stage 7 pass: SAE-decoration on the cells that have public canonical
# SAE dictionaries (Appendix B). Only base cells; only two families.
for cell in gemma9b_base llama8b_base; do
  for ranking in abs_corr pos_corr random; do
    stage="stage7_sae_decoration.py --ranking $ranking"
    run_stage "$cell" "$stage" || true   # keep going if one ranking fails
  done
done

slack ":tada: replication runner ALL DONE."
echo "[runner] $(date -u +%FT%TZ)  ALL DONE"
