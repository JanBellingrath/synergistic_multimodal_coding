#!/bin/bash
#SBATCH -J trif_hvz
#SBATCH -N 1
#SBATCH -n 9
#SBATCH --ntasks-per-node=9
#SBATCH --ntasks-per-core=1
#SBATCH --gres=gpu:1
#SBATCH --mem=48000
#SBATCH --time=03:00:00
#SBATCH --export=NONE
#SBATCH -o /tmpdir/%u/logs/trifeatures_fast/%x_%j.out
#SBATCH -e /tmpdir/%u/logs/trifeatures_fast/%x_%j.err

source "/tmpdir/$USER/repos/trifeatures_fast/slurm/_common.sh"

export PYTHONUNBUFFERED=1

RUN_DIR="${RUN_DIR:-$TRIFEAT_FAST_RESULTS/probe_h_vs_z}"
SUMMARY="${SUMMARY:-$RUN_DIR/summary.jsonl}"
# Comma-separated run names (no spaces). Default: 7 representative configs.
CONFIGS="${CONFIGS:-comm_syn_lam0p05_s42,comm_syn_lam0p5_s42,comm_syn_lam1_s42,comm_syn_lam5_s42,inf_syn_lam1_s42,comm_syn_lam1_T0p2_s42,comm_syn_lam0p5_T0p05_s42}"
INCLUDE_EXTRAS="${INCLUDE_EXTRAS:-1}"

mkdir -p "$RUN_DIR"

EXTRA_FLAG=()
if [[ "${INCLUDE_EXTRAS:-0}" != "0" ]]; then
  EXTRA_FLAG=(--include-extras)
fi

python scripts/run_probe_h_vs_z.py \
    --root "$TRIFEAT_ROOT" \
    --log-dir "$RUN_DIR" \
    --out "$SUMMARY" \
    --batch-size 256 \
    --epochs 80 \
    --configs "$CONFIGS" \
    "${EXTRA_FLAG[@]}"
