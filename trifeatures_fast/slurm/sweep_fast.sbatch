#!/bin/bash
#SBATCH -J trif_sweep
#SBATCH -N 1
#SBATCH -n 9
#SBATCH --ntasks-per-node=9
#SBATCH --ntasks-per-core=1
#SBATCH --gres=gpu:1
#SBATCH --mem=32000
#SBATCH --time=14:00:00
#SBATCH --export=NONE
#SBATCH -o /tmpdir/%u/logs/trifeatures_fast/%x_%j.out
#SBATCH -e /tmpdir/%u/logs/trifeatures_fast/%x_%j.err

source "/tmpdir/$USER/repos/trifeatures_fast/slurm/_common.sh"

ASSET="${ASSET:-$TRIFEAT_FAST_CACHE/asset_k64.pt}"
OUT_DIR="${OUT_DIR:-$TRIFEAT_FAST_RESULTS/sweep_$(date +%Y%m%d_%H%M%S)}"
# NOTE: #SBATCH --export=NONE strips the submitting shell's env.  Override
# sweep knobs at submit time with e.g.:
#   sbatch --export=OVERNIGHT=0,PROBE_ALL=0 slurm/sweep_fast.sbatch
EPOCHS="${EPOCHS:-50}"
QUICK="${QUICK:-0}"
OVERNIGHT="${OVERNIGHT:-1}"
PROBE_ALL="${PROBE_ALL:-1}"

EXTRA=""
if [[ "$OVERNIGHT" != "0" ]]; then
  EXTRA="--overnight"
elif [[ "$QUICK" != "0" ]]; then
  EXTRA="--quick"
fi
if [[ "$PROBE_ALL" != "0" ]]; then
  EXTRA="$EXTRA --probe-all-epochs"
fi

SWEEP_LOG="${OUT_DIR}/sweep.log"
mkdir -p "$OUT_DIR"
python -u scripts/run_sweep.py \
    --root "$TRIFEAT_ROOT" \
    --asset "$ASSET" \
    --out "$OUT_DIR" \
    --epochs "$EPOCHS" \
    $EXTRA 2>&1 | tee "$SWEEP_LOG"
