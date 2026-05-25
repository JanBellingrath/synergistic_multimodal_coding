#!/bin/bash
#SBATCH -J trif_cmp_smp
#SBATCH -N 1
#SBATCH -n 9
#SBATCH --ntasks-per-node=9
#SBATCH --ntasks-per-core=1
#SBATCH --gres=gpu:1
#SBATCH --mem=32000
#SBATCH --time=00:45:00
#SBATCH --export=NONE
#SBATCH -o /tmpdir/%u/logs/trifeatures_fast/%x_%j.out
#SBATCH -e /tmpdir/%u/logs/trifeatures_fast/%x_%j.err

source "/tmpdir/$USER/repos/trifeatures_fast/slurm/_common.sh"

ASSET="${ASSET:-$TRIFEAT_FAST_CACHE/asset_k64.pt}"
RUN_DIR="${RUN_DIR:-$TRIFEAT_FAST_RESULTS/compare_sampler}"
SUMMARY="${SUMMARY:-$RUN_DIR/summary.jsonl}"
SEED="${SEED:-42}"
EPOCHS="${EPOCHS:-50}"
LAMBDA="${LAMBDA:-0.1}"
KSTEP="${KSTEP:-8}"

mkdir -p "$RUN_DIR"

python scripts/run_compare_sampler.py \
    --root "$TRIFEAT_ROOT" \
    --asset "$ASSET" \
    --log-dir "$RUN_DIR" \
    --out "$SUMMARY" \
    --seed "$SEED" \
    --epochs "$EPOCHS" \
    --lambda-syn "$LAMBDA" \
    --k-step "$KSTEP"
