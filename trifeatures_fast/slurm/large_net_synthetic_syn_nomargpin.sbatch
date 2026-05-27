#!/bin/bash
#SBATCH -J trif_L2syn_np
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

# Same setup as L2_syn_lam0p5_s43 (~81pp synergy) but with
# synthetic_pin_marginals=False (marginals vary uniformly on the
# non-conditioning side; false negatives still excluded).

source "/tmpdir/$USER/repos/trifeatures_fast/slurm/_common.sh"

export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

RUN_DIR="${RUN_DIR:-$TRIFEAT_FAST_RESULTS/large_net_synthetic_syn_nomargpin}"
SUMMARY="${SUMMARY:-$RUN_DIR/summary.jsonl}"
BATCH_SIZE="${BATCH_SIZE:-128}"
EPOCHS="${EPOCHS:-80}"
SEEDS="${SEEDS:-43}"
LAMBDAS="${LAMBDAS:-0.5}"

mkdir -p "$RUN_DIR"

python scripts/run_large_net_synthetic_syn.py \
    --root "$TRIFEAT_ROOT" \
    --log-dir "$RUN_DIR" \
    --out "$SUMMARY" \
    --batch-size "$BATCH_SIZE" \
    --epochs "$EPOCHS" \
    --seeds $SEEDS \
    --lambdas $LAMBDAS \
    --no-pin-marginals
