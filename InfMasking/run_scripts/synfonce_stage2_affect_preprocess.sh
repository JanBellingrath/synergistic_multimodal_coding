#!/bin/bash
#SBATCH -J s2aff_pre
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH -o /tmpdir/%u/runs/synfonce_stage2_affect/logs/%x_%j.out
#SBATCH -e /tmpdir/%u/runs/synfonce_stage2_affect/logs/%x_%j.err

# Preprocess stage-two assets for one Affect benchmark seed.
# Usage:
#   sbatch --export=ALL,BENCHMARK=mosi,SEED=42 synfonce_stage2_affect_preprocess.sh

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/synfonce_stage2_affect_common.sh"
synfonce_stage2_affect_resolve

mkdir -p "${ROOT}/logs" "${ROOT}/manifests" "${ROOT}/seed_${SEED}/assets"

cd "${CODE_DIR}"
# shellcheck disable=SC1091
source "${CONDA_INIT:-}" 2>/dev/null || true
if [[ -n "${CONDA_ENV:-}" ]]; then
  conda activate "${CONDA_ENV}"
fi

python main_synfonce_stage2.py \
  --config-name="${CONFIG_NAME}" \
  mode=preprocess \
  seed="${SEED}" \
  output_root="${ROOT}" \
  stage2_assets_path="${ASSETS}" \
  overwrite_assets="${OVERWRITE_ASSETS:-false}" \
  "${STAGE1_ARGS[@]}" \
  "${DATA_ARGS[@]}"

jobinfo "${SLURM_JOB_ID:-}" || true
