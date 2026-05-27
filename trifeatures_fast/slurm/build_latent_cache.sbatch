#!/bin/bash
#SBATCH -J trif_lcache
#SBATCH -N 1
#SBATCH -n 9
#SBATCH --ntasks-per-node=9
#SBATCH --ntasks-per-core=1
#SBATCH --gres=gpu:1
#SBATCH --mem=32000
#SBATCH --time=00:30:00
#SBATCH --export=NONE
#SBATCH -o /tmpdir/%u/logs/trifeatures_fast/%x_%j.out
#SBATCH -e /tmpdir/%u/logs/trifeatures_fast/%x_%j.err

source "/tmpdir/$USER/repos/trifeatures_fast/slurm/_common.sh"

ENCODER="${ENCODER:-$TRIFEAT_FAST_CACHE/pretrained_encoder.pt}"
OUTPUT="${OUTPUT:-$TRIFEAT_FAST_CACHE/latent_cache.pt}"
LOG_DIR="${LOG_DIR:-$TRIFEAT_FAST_RESULTS/latent_cache}"
IMAGE_SIZE="${IMAGE_SIZE:-224}"
K_AUG="${K_AUG:-16}"
SEED="${SEED:-42}"
DTYPE="${DTYPE:-bf16}"

python scripts/build_latent_cache.py \
    --root "$TRIFEAT_ROOT" \
    --encoder "$ENCODER" \
    --save-path "$OUTPUT" \
    --log-dir "$LOG_DIR" \
    --image-size "$IMAGE_SIZE" \
    --k-aug "$K_AUG" \
    --seed "$SEED" \
    --dtype "$DTYPE"
