#!/bin/bash
#SBATCH -J trif_L2syn
#SBATCH -N 1
#SBATCH -n 9
#SBATCH --ntasks-per-node=9
#SBATCH --ntasks-per-core=1
#SBATCH --gres=gpu:1
#SBATCH --mem=48000
#SBATCH --time=24:00:00
#SBATCH --export=NONE
#SBATCH -o /tmpdir/%u/logs/trifeatures_fast/%x_%j.out
#SBATCH -e /tmpdir/%u/logs/trifeatures_fast/%x_%j.err

source "/tmpdir/$USER/repos/trifeatures_fast/slurm/_common.sh"

export PYTHONUNBUFFERED=1
# Reduce fragmentation OOMs on 16 GB V100 (L2 + synthetic pool is tight).
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

RUN_DIR="${RUN_DIR:-$TRIFEAT_FAST_RESULTS/large_net_synthetic_syn}"
SUMMARY="${SUMMARY:-$RUN_DIR/summary_resume.jsonl}"
# 256 OOM'd intermittently; 128 fits with headroom on olympevolta V100.
BATCH_SIZE="${BATCH_SIZE:-128}"
EPOCHS="${EPOCHS:-80}"
SEEDS="${SEEDS:-42 43}"
LAMBDAS="${LAMBDAS:-0.5 1.0 2.0 5.0}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"

mkdir -p "$RUN_DIR"

EXTRA=()
if [[ "$SKIP_EXISTING" != "0" ]]; then
  EXTRA+=(--skip-existing --append-summary)
fi

python scripts/run_large_net_synthetic_syn.py \
    --root "$TRIFEAT_ROOT" \
    --log-dir "$RUN_DIR" \
    --out "$SUMMARY" \
    --batch-size "$BATCH_SIZE" \
    --epochs "$EPOCHS" \
    --seeds $SEEDS \
    --lambdas $LAMBDAS \
    "${EXTRA[@]}"
