#!/bin/bash
#SBATCH -J s2urf_smoke
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH -o /tmpdir/%u/runs/synfonce_stage2_urfunny/logs/%x_%j.out
#SBATCH -e /tmpdir/%u/runs/synfonce_stage2_urfunny/logs/%x_%j.err

# Phase A: real-data smoke (seed 42, ~128 samples). Not for scientific use.

set -euo pipefail
SEED=42
USER_NAME="${USER}"
ROOT="${ROOT:-/tmpdir/${USER_NAME}/runs/synfonce_stage2_urfunny}"
BASELINE="${BASELINE:-/tmpdir/${USER_NAME}/runs/infmasking_multibench_affective_baseline}"
CODE_DIR="${CODE_DIR:-${HOME}/synergistic_multimodal_coding/InfMasking}"

mkdir -p "${ROOT}/logs" "${ROOT}/seed_${SEED}/smoke"

cd "${CODE_DIR}"
if [[ -n "${CONDA_ENV:-}" ]]; then
  # shellcheck disable=SC1091
  source "${CONDA_INIT:-}" 2>/dev/null || true
  conda activate "${CONDA_ENV}"
fi

python main_synfonce_stage2.py \
  --config-name=benchmark/synfonce_stage2_urfunny \
  mode=preprocess \
  seed="${SEED}" \
  smoke=true \
  max_train_samples=128 \
  geometry.M=8 geometry.K=3 preprocess.ess_target=4.0 \
  stage1_baseline_root="${BASELINE}" \
  output_root="${ROOT}" \
  variant=smoke \
  overwrite_assets=true

python main_synfonce_stage2.py \
  --config-name=benchmark/synfonce_stage2_urfunny \
  mode=train \
  seed="${SEED}" \
  smoke=true \
  max_train_samples=128 \
  geometry.M=8 geometry.K=3 preprocess.ess_target=4.0 \
  trainer.max_epochs=1 \
  batch_size=32 \
  stage1_baseline_root="${BASELINE}" \
  output_root="${ROOT}" \
  variant=smoke \
  early_stopping_patience=0

jobinfo "${SLURM_JOB_ID:-}" || true
