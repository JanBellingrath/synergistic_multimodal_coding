#!/bin/bash
#SBATCH -J trif_ablate
#SBATCH -N 1
#SBATCH -n 9
#SBATCH --ntasks-per-node=9
#SBATCH --ntasks-per-core=1
#SBATCH --gres=gpu:1
#SBATCH --mem=64000
#SBATCH --time=14:00:00
#SBATCH --export=NONE
#SBATCH -o /tmpdir/%u/logs/trifeatures_fast/%x_%j.out
#SBATCH -e /tmpdir/%u/logs/trifeatures_fast/%x_%j.err

source "/tmpdir/$USER/repos/trifeatures_fast/slurm/_common.sh"

# NOTE: --export=NONE strips the submitting shell's env.  Override via:
#   sbatch --export=CELLS="L1_num_mask6 L2_capacity512",SKIP_BASELINE=1 ...
ASSET="${ASSET:-$TRIFEAT_FAST_CACHE/asset_k64.pt}"
OUT_DIR="${OUT_DIR:-$TRIFEAT_FAST_RESULTS/ablation_$(date +%Y%m%d_%H%M%S)}"
EPOCHS="${EPOCHS:-50}"
SKIP_BASELINE="${SKIP_BASELINE:-1}"   # default: L0 already known from sweep
SKIP_REPRO="${SKIP_REPRO:-0}"
CELLS="${CELLS:-}"

EXTRA=""
if [[ "$SKIP_BASELINE" != "0" ]]; then EXTRA="$EXTRA --skip-baseline"; fi
if [[ "$SKIP_REPRO"    != "0" ]]; then EXTRA="$EXTRA --skip-repro";    fi
if [[ -n "$CELLS"               ]]; then EXTRA="$EXTRA --cells $CELLS"; fi

LOG_FILE="${OUT_DIR}/ablation.log"
mkdir -p "$OUT_DIR"

python -u scripts/run_ablation.py \
    --root "$TRIFEAT_ROOT" \
    --asset "$ASSET" \
    --out "$OUT_DIR" \
    --epochs "$EPOCHS" \
    $EXTRA 2>&1 | tee "$LOG_FILE"
