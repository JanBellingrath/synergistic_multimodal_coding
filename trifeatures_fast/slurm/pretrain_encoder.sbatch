#!/bin/bash
#SBATCH -J trif_pre
#SBATCH -N 1
#SBATCH -n 9
#SBATCH --ntasks-per-node=9
#SBATCH --ntasks-per-core=1
#SBATCH --gres=gpu:1
#SBATCH --mem=24000
#SBATCH --time=00:45:00
#SBATCH --export=NONE
#SBATCH -o /tmpdir/%u/logs/trifeatures_fast/%x_%j.out
#SBATCH -e /tmpdir/%u/logs/trifeatures_fast/%x_%j.err

source "/tmpdir/$USER/repos/trifeatures_fast/slurm/_common.sh"

OUTPUT="${OUTPUT:-$TRIFEAT_FAST_CACHE/pretrained_encoder.pt}"
LOG_DIR="${LOG_DIR:-$TRIFEAT_FAST_RESULTS/pretrain_encoder}"
SEED="${SEED:-42}"
EPOCHS="${EPOCHS:-100}"
BATCH_SIZE="${BATCH_SIZE:-128}"
HEAD_MODE="${HEAD_MODE:-classifier4096}"
AUG_PIPELINE="${AUG_PIPELINE:-mild_crop}"
LR="${LR:-1e-3}"
ENCODER_NAME="${ENCODER_NAME:-alexnet}"
IMAGE_SIZE="${IMAGE_SIZE:-224}"

python scripts/pretrain_encoder.py \
    --root "$TRIFEAT_ROOT" \
    --save-path "$OUTPUT" \
    --log-dir "$LOG_DIR" \
    --encoder-name "$ENCODER_NAME" \
    --head-mode "$HEAD_MODE" \
    --aug-pipeline "$AUG_PIPELINE" \
    --image-size "$IMAGE_SIZE" \
    --epochs "$EPOCHS" \
    --batch-size "$BATCH_SIZE" \
    --lr "$LR" \
    --seed "$SEED"
