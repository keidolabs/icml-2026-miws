#!/usr/bin/env bash
# Cloud-instance first-boot script.
#
# Tested against vast.ai; should work on Lambda, RunPod, or any bare CUDA
# image (e.g. nvidia/cuda:12.4-runtime-ubuntu22.04). Idempotent — safe to
# re-run by hand if it half-succeeds.
#
# Required env vars (passed through `--env -e KEY=...` in vast.ai, or
# `export` before invocation on other providers):
#   HF_TOKEN          — HuggingFace token with access to gated meta-llama,
#                       google/gemma, mistralai repos
# Optional:
#   ANTHROPIC_API_KEY — only needed if you intend to run stage8_judge_haiku.py
#                       on this instance; otherwise judge offline on a CPU box
#   SLACK_WEBHOOK_URL — for runner status pings (no-op if unset)
#
# After bootstrap, the runner is launched in a detached tmux session named
# `run`. Attach with `tmux attach -t run`.

set -euo pipefail
exec > /workspace/onstart.log 2>&1   # capture for SSH-side `tail -f`

REPO_DIR="${REPO_DIR:-/workspace/replication}"

slack() {
  if [ -n "${SLACK_WEBHOOK_URL:-}" ]; then
    curl -s -X POST -H 'Content-type: application/json' \
      --data "{\"text\":\"$1\"}" "$SLACK_WEBHOOK_URL" > /dev/null || true
  fi
}

echo "[onstart] $(date -u +%FT%TZ)  beginning bootstrap"

# 1. System deps (CUDA image is barebones).
apt-get update -qq
apt-get install -y -qq curl ca-certificates tmux build-essential git

# 2. Persistent env (HF cache on the container disk; secrets re-exported
# into bashrc so `tmux attach` sessions inherit them).
{
  echo "export HF_HOME=/workspace/hf"
  echo "export SLACK_WEBHOOK_URL=${SLACK_WEBHOOK_URL:-}"
  echo "export HF_TOKEN=${HF_TOKEN:-}"
  echo "export ANTHROPIC_API_KEY=${ANTHROPIC_API_KEY:-}"
} >> /root/.bashrc
export HF_HOME=/workspace/hf
mkdir -p "$HF_HOME"

# 3. uv (Python env manager).
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
echo 'export PATH="$HOME/.local/bin:$PATH"' >> /root/.bashrc

# 4. Sync python env from committed lockfile.
cd "$REPO_DIR"
uv sync --frozen

# 5. HF login (silent — token from env var). Required for gated repos.
if [ -n "${HF_TOKEN:-}" ]; then
  uv run huggingface-cli login --token "$HF_TOKEN" --add-to-git-credential
fi

# 6. Sanity: GPU visible?
if ! nvidia-smi -L >/dev/null 2>&1; then
  slack ":rotating_light: bootstrap: nvidia-smi failed."
  echo "[onstart] FATAL: nvidia-smi unavailable"
  exit 1
fi
GPU_LINE=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1)
echo "[onstart] GPU: $GPU_LINE"

# 7. Notify ready, then auto-launch runner in detached tmux session.
slack ":green_circle: bootstrap done on \`$(hostname)\` ($GPU_LINE). Starting runner.sh in tmux \`run\`."

cd "$REPO_DIR"
tmux new-session -d -s run \
  "bash $REPO_DIR/runner.sh; exec bash"

echo "[onstart] $(date -u +%FT%TZ)  bootstrap complete; runner detached in tmux 'run'"
