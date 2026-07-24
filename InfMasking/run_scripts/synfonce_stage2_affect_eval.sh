#!/bin/bash
#SBATCH -J s2aff_ev
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH -o /tmpdir/%u/runs/synfonce_stage2_affect/logs/%x_%A_%a.out
#SBATCH -e /tmpdir/%u/runs/synfonce_stage2_affect/logs/%x_%A_%a.err
#SBATCH --array=0-0

# One-shot test evaluation for a trained Affect variant (never used for selection).

set -euo pipefail
SEEDS=(42 43 44 45 46)
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  SEED="${SEED:-${SEEDS[$SLURM_ARRAY_TASK_ID]}}"
else
  SEED="${SEED:-42}"
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/synfonce_stage2_affect_common.sh"
synfonce_stage2_affect_resolve

mkdir -p "${ROOT}/logs"

cd "${CODE_DIR}"
if [[ -n "${CONDA_ENV:-}" ]]; then
  # shellcheck disable=SC1091
  source "${CONDA_INIT:-}" 2>/dev/null || true
  conda activate "${CONDA_ENV}"
fi

python main_synfonce_stage2.py \
  --config-name="${CONFIG_NAME}" \
  mode=test \
  seed="${SEED}" \
  output_root="${ROOT}" \
  variant="${VARIANT}" \
  stage2_assets_path="${ASSETS}" \
  "${STAGE1_ARGS[@]}" \
  "${DATA_ARGS[@]}" \
  "${VARIANT_EXTRA[@]}"

jobinfo "${SLURM_JOB_ID:-}" || true
