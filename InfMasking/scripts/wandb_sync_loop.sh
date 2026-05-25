#!/bin/bash
# Sync wandb offline runs from /tmpdir to wandb.ai while jobs run.
# Olympe compute nodes have no internet, so training runs in offline mode and
# this loop (run on a login node, which has internet) pushes data periodically.
#
# Usage:
#   nohup bash scripts/wandb_sync_loop.sh > /tmpdir/$USER/cache/wandb/sync.log 2>&1 &
#   tail -f /tmpdir/$USER/cache/wandb/sync.log

set -euo pipefail

INTERVAL="${WANDB_SYNC_INTERVAL:-60}"
WANDB_ROOT="${WANDB_DIR:-/tmpdir/$USER/cache/wandb}/wandb"

mkdir -p "$WANDB_ROOT"

module purge 2>/dev/null || true
module load conda/24.11.1 2>/dev/null
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate multimodal

export WANDB_PROJECT="${WANDB_PROJECT:-infmasking_trifeatures}"
export WANDB_ENTITY="${WANDB_ENTITY:-vanrullen-lab}"

echo "[wandb-sync-loop] root=$WANDB_ROOT interval=${INTERVAL}s entity=$WANDB_ENTITY project=$WANDB_PROJECT"
echo "[wandb-sync-loop] PID=$$"

sync_one() {
  local d="$1"
  if [ ! -s "$d"/run-*.wandb ]; then
    return
  fi
  echo "  -> $d"
  timeout 90 wandb sync "$d" 2>&1 | tail -8 || true
}

while true; do
  if compgen -G "$WANDB_ROOT/offline-run-*" > /dev/null; then
    echo "=== $(date -Iseconds) sync cycle ==="
    for d in "$WANDB_ROOT"/offline-run-*; do
      sync_one "$d"
    done
  fi
  sleep "$INTERVAL"
done
