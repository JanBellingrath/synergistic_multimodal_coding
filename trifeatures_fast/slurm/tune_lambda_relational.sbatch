#!/bin/bash
#SBATCH -J trif_tune_lam
#SBATCH -N 1
#SBATCH -n 9
#SBATCH --ntasks-per-node=9
#SBATCH --ntasks-per-core=1
#SBATCH --gres=gpu:1
#SBATCH --mem=32000
#SBATCH --time=01:00:00
#SBATCH --export=NONE
#SBATCH -o /tmpdir/%u/logs/trifeatures_fast/%x_%j.out
#SBATCH -e /tmpdir/%u/logs/trifeatures_fast/%x_%j.err

source "/tmpdir/$USER/repos/trifeatures_fast/slurm/_common.sh"

# Unbuffered Python output so we can stream metrics into the Slurm log.
export PYTHONUNBUFFERED=1

ASSET="${ASSET:-$TRIFEAT_FAST_CACHE/asset_k64.pt}"
RUN_DIR="${RUN_DIR:-$TRIFEAT_FAST_RESULTS/tune_lambda_rel}"
SUMMARY="${SUMMARY:-$RUN_DIR/summary.jsonl}"
SEED="${SEED:-42}"
EPOCHS="${EPOCHS:-80}"
KSTEP="${KSTEP:-16}"
LAMBDAS="${LAMBDAS:-0.5 1.0 2.0 5.0}"

mkdir -p "$RUN_DIR"

python scripts/tune_lambda_relational.py \
    --root "$TRIFEAT_ROOT" \
    --asset "$ASSET" \
    --log-dir "$RUN_DIR" \
    --out "$SUMMARY" \
    --seed "$SEED" \
    --epochs "$EPOCHS" \
    --k-step "$KSTEP" \
    --lambdas $LAMBDAS
