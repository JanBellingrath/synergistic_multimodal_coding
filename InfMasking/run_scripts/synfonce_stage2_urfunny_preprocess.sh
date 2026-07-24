#!/bin/bash
#SBATCH -J s2urf_pre
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH -o /tmpdir/%u/runs/synfonce_stage2_urfunny/logs/%x_%j.out
#SBATCH -e /tmpdir/%u/runs/synfonce_stage2_urfunny/logs/%x_%j.err

# Preprocess stage-two assets for one UR-FUNNY (humor) seed.
# Usage: sbatch --export=ALL,SEED=42 synfonce_stage2_urfunny_preprocess.sh

set -euo pipefail
SEED="${SEED:-42}"
USER_NAME="${USER}"
ROOT="${ROOT:-/tmpdir/${USER_NAME}/runs/synfonce_stage2_urfunny}"
BASELINE="${BASELINE:-/tmpdir/${USER_NAME}/runs/infmasking_multibench_affective_baseline}"
CODE_DIR="${CODE_DIR:-${HOME}/synergistic_multimodal_coding/InfMasking}"

mkdir -p "${ROOT}/logs" "${ROOT}/manifests" "${ROOT}/seed_${SEED}/assets"

cd "${CODE_DIR}"
# shellcheck disable=SC1091
source "${CONDA_INIT:-}" 2>/dev/null || true
if [[ -n "${CONDA_ENV:-}" ]]; then
  conda activate "${CONDA_ENV}"
fi

python main_synfonce_stage2.py \
  --config-name=benchmark/synfonce_stage2_urfunny \
  mode=preprocess \
  seed="${SEED}" \
  stage1_baseline_root="${BASELINE}" \
  output_root="${ROOT}" \
  variant=assets \
  overwrite_assets="${OVERWRITE_ASSETS:-false}"

jobinfo "${SLURM_JOB_ID:-}" || true
