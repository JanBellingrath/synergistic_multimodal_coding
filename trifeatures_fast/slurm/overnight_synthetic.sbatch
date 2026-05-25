#!/bin/bash
#SBATCH -J trif_synth
#SBATCH -N 1
#SBATCH -n 9
#SBATCH --ntasks-per-node=9
#SBATCH --ntasks-per-core=1
#SBATCH --gres=gpu:1
#SBATCH --mem=48000
#SBATCH --time=08:00:00
#SBATCH --export=NONE
#SBATCH -o /tmpdir/%u/logs/trifeatures_fast/%x_%j.out
#SBATCH -e /tmpdir/%u/logs/trifeatures_fast/%x_%j.err

source "/tmpdir/$USER/repos/trifeatures_fast/slurm/_common.sh"

# Unbuffered Python output so we can stream metrics into the Slurm log.
export PYTHONUNBUFFERED=1

ASSET="${ASSET:-$TRIFEAT_FAST_CACHE/asset_k64.pt}"
RUN_DIR="${RUN_DIR:-$TRIFEAT_FAST_RESULTS/overnight_synthetic}"
SUMMARY="${SUMMARY:-$RUN_DIR/summary.jsonl}"
BATCH_SIZE="${BATCH_SIZE:-256}"
EPOCHS_DEFAULT="${EPOCHS_DEFAULT:-80}"
EPOCHS_LONG="${EPOCHS_LONG:-150}"

mkdir -p "$RUN_DIR"

OPT_FLAGS=()
if [[ ! -f "$ASSET" ]]; then
  echo "[overnight] WARNING: asset $ASSET missing; skipping the legacy-knn baseline."
  OPT_FLAGS+=(--skip-knn-baseline)
else
  OPT_FLAGS+=(--asset "$ASSET")
fi

python scripts/run_overnight_synthetic.py \
    --root "$TRIFEAT_ROOT" \
    --log-dir "$RUN_DIR" \
    --out "$SUMMARY" \
    --batch-size "$BATCH_SIZE" \
    --epochs-default "$EPOCHS_DEFAULT" \
    --epochs-long "$EPOCHS_LONG" \
    "${OPT_FLAGS[@]}"
