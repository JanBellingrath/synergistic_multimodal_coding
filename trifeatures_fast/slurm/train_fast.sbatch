#!/bin/bash
#SBATCH -J trif_train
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

ASSET="${ASSET:-$TRIFEAT_FAST_CACHE/asset_k64.pt}"
RUN_DIR="${RUN_DIR:-$TRIFEAT_FAST_RESULTS/single}"
SEED="${SEED:-42}"
EPOCHS="${EPOCHS:-50}"
LAMBDA="${LAMBDA:-0.1}"

python scripts/run_train.py \
    --root "$TRIFEAT_ROOT" \
    --asset "$ASSET" \
    --log-dir "$RUN_DIR" \
    --epochs "$EPOCHS" \
    --lambda-syn "$LAMBDA" \
    --seed "$SEED"
