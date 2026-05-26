#!/bin/bash
#SBATCH -J trif_bsyn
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

source "/tmpdir/$USER/repos/trifeatures_fast/slurm/_common.sh"

export PYTHONUNBUFFERED=1

RUN_DIR="${RUN_DIR:-$TRIFEAT_FAST_RESULTS/overnight_base_syn_probes}"
SUMMARY="${SUMMARY:-$RUN_DIR/summary.jsonl}"
BATCH_SIZE="${BATCH_SIZE:-256}"
EPOCHS="${EPOCHS:-80}"
PROBE_EVERY="${PROBE_EVERY:-5}"
INCLUDE_EXTRAS="${INCLUDE_EXTRAS:-1}"

mkdir -p "$RUN_DIR"

EXTRA_FLAG=()
if [[ "$INCLUDE_EXTRAS" != "0" ]]; then
  EXTRA_FLAG=(--include-extras)
fi

python scripts/run_overnight_base_syn_synthetic.py \
    --root "$TRIFEAT_ROOT" \
    --log-dir "$RUN_DIR" \
    --out "$SUMMARY" \
    --batch-size "$BATCH_SIZE" \
    --epochs "$EPOCHS" \
    --probe-every "$PROBE_EVERY" \
    "${EXTRA_FLAG[@]}"
