#!/bin/bash
#SBATCH -J trif_L2syn
#SBATCH -N 1
#SBATCH -n 9
#SBATCH --ntasks-per-node=9
#SBATCH --ntasks-per-core=1
#SBATCH --gres=gpu:1
#SBATCH --mem=48000
#SBATCH --time=12:00:00
#SBATCH --export=NONE
#SBATCH -o /tmpdir/%u/logs/trifeatures_fast/%x_%j.out
#SBATCH -e /tmpdir/%u/logs/trifeatures_fast/%x_%j.err

source "/tmpdir/$USER/repos/trifeatures_fast/slurm/_common.sh"

export PYTHONUNBUFFERED=1

RUN_DIR="${RUN_DIR:-$TRIFEAT_FAST_RESULTS/large_net_synthetic_syn}"
SUMMARY="${SUMMARY:-$RUN_DIR/summary.jsonl}"
BATCH_SIZE="${BATCH_SIZE:-256}"
EPOCHS="${EPOCHS:-80}"
SEEDS="${SEEDS:-42 43}"
LAMBDAS="${LAMBDAS:-0.5 1.0 2.0 5.0}"

mkdir -p "$RUN_DIR"

python scripts/run_large_net_synthetic_syn.py \
    --root "$TRIFEAT_ROOT" \
    --log-dir "$RUN_DIR" \
    --out "$SUMMARY" \
    --batch-size "$BATCH_SIZE" \
    --epochs "$EPOCHS" \
    --seeds $SEEDS \
    --lambdas $LAMBDAS
