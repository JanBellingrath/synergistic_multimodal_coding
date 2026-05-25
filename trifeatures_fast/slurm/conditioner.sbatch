#!/bin/bash
#SBATCH -J trif_cond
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

OUTPUT="${OUTPUT:-$TRIFEAT_FAST_CACHE/conditioner.pt}"
SEED="${SEED:-42}"
EPOCHS="${EPOCHS:-10}"
WIDTH="${WIDTH:-64}"
DEPTH="${DEPTH:-4}"
IMAGE_SIZE="${IMAGE_SIZE:-64}"

python scripts/train_conditioner.py \
    --root "$TRIFEAT_ROOT" \
    --output "$OUTPUT" \
    --epochs "$EPOCHS" \
    --width "$WIDTH" \
    --depth "$DEPTH" \
    --image-size "$IMAGE_SIZE" \
    --seed "$SEED"
