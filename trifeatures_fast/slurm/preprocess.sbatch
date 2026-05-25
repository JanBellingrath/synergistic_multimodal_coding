#!/bin/bash
#SBATCH -J trif_pre
#SBATCH -N 1
#SBATCH -n 9
#SBATCH --ntasks-per-node=9
#SBATCH --ntasks-per-core=1
#SBATCH --gres=gpu:1
#SBATCH --mem=16000
#SBATCH --time=00:15:00
#SBATCH --export=NONE
#SBATCH -o /tmpdir/%u/logs/trifeatures_fast/%x_%j.out
#SBATCH -e /tmpdir/%u/logs/trifeatures_fast/%x_%j.err

source "/tmpdir/$USER/repos/trifeatures_fast/slurm/_common.sh"

CONDITIONER="${CONDITIONER:-$TRIFEAT_FAST_CACHE/conditioner.pt}"
OUTPUT="${OUTPUT:-$TRIFEAT_FAST_CACHE/asset_k64.pt}"
K="${K:-64}"
SEED="${SEED:-42}"
IMAGE_SIZE="${IMAGE_SIZE:-64}"

python scripts/run_preprocess.py \
    --root "$TRIFEAT_ROOT" \
    --conditioner "$CONDITIONER" \
    --output "$OUTPUT" \
    --k "$K" \
    --image-size "$IMAGE_SIZE" \
    --seed "$SEED"
