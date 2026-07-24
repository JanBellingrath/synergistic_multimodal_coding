#!/bin/bash
#SBATCH -J s2aff_smoke
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH -o /tmpdir/%u/runs/synfonce_stage2_affect/logs/%x_%j.out
#SBATCH -e /tmpdir/%u/runs/synfonce_stage2_affect/logs/%x_%j.err

# Real-data smoke (seed 42, ~128 samples). Not for scientific use.
# Export: BENCHMARK=urfunny|mosi|mustard

set -euo pipefail
SEED=42
VARIANT=smoke

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/synfonce_stage2_affect_common.sh"
synfonce_stage2_affect_resolve

SMOKE_ASSETS="${ROOT}/seed_${SEED}/smoke/assets/stage2_assets.pt"
mkdir -p "${ROOT}/logs" "${ROOT}/seed_${SEED}/smoke/assets"

cd "${CODE_DIR}"
if [[ -n "${CONDA_ENV:-}" ]]; then
  # shellcheck disable=SC1091
  source "${CONDA_INIT:-}" 2>/dev/null || true
  conda activate "${CONDA_ENV}"
fi

python main_synfonce_stage2.py \
  --config-name="${CONFIG_NAME}" \
  mode=preprocess \
  seed="${SEED}" \
  smoke=true \
  max_train_samples=128 \
  geometry.M=8 geometry.K=3 preprocess.ess_target=4.0 \
  output_root="${ROOT}" \
  variant=smoke \
  stage2_assets_path="${SMOKE_ASSETS}" \
  overwrite_assets=true \
  "${STAGE1_ARGS[@]}" \
  "${DATA_ARGS[@]}"

python main_synfonce_stage2.py \
  --config-name="${CONFIG_NAME}" \
  mode=train \
  seed="${SEED}" \
  smoke=true \
  max_train_samples=128 \
  geometry.M=8 geometry.K=3 preprocess.ess_target=4.0 \
  trainer.max_epochs=1 \
  batch_size=32 \
  output_root="${ROOT}" \
  variant=smoke \
  stage2_assets_path="${SMOKE_ASSETS}" \
  early_stopping_patience=0 \
  "${STAGE1_ARGS[@]}" \
  "${DATA_ARGS[@]}"

jobinfo "${SLURM_JOB_ID:-}" || true
