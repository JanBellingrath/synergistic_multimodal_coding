#!/bin/bash
#SBATCH -J s2urf_ev
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH -o /tmpdir/%u/runs/synfonce_stage2_urfunny/logs/%x_%A_%a.out
#SBATCH -e /tmpdir/%u/runs/synfonce_stage2_urfunny/logs/%x_%A_%a.err
#SBATCH --array=0-0

# One-shot test evaluation for a trained variant (never used for selection).

set -euo pipefail
SEEDS=(42 43 44 45 46)
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  SEED="${SEED:-${SEEDS[$SLURM_ARRAY_TASK_ID]}}"
else
  SEED="${SEED:-42}"
fi
VARIANT="${VARIANT:-text_conditioned}"
USER_NAME="${USER}"
ROOT="${ROOT:-/tmpdir/${USER_NAME}/runs/synfonce_stage2_urfunny}"
BASELINE="${BASELINE:-/tmpdir/${USER_NAME}/runs/infmasking_multibench_affective_baseline}"
CODE_DIR="${CODE_DIR:-${HOME}/synergistic_multimodal_coding/InfMasking}"
ASSETS="${ROOT}/seed_${SEED}/assets/stage2_assets.pt"

mkdir -p "${ROOT}/logs"

cd "${CODE_DIR}"
if [[ -n "${CONDA_ENV:-}" ]]; then
  # shellcheck disable=SC1091
  source "${CONDA_INIT:-}" 2>/dev/null || true
  conda activate "${CONDA_ENV}"
fi

EXTRA=()
case "${VARIANT}" in
  text_conditioned) EXTRA+=(objective.enabled_directions=[2]) ;;
  vision_conditioned) EXTRA+=(objective.enabled_directions=[1]) ;;
  symmetric) EXTRA+=(objective.enabled_directions=[1,2]) ;;
  uniform_control) EXTRA+=(objective.enabled_directions=[2] geometry.sampler=uniform_eligible) ;;
  continuation_control) EXTRA+=(objective.enabled_directions=[2] objective.lambda_syn=0.0) ;;
esac

python main_synfonce_stage2.py \
  --config-name=benchmark/synfonce_stage2_urfunny \
  mode=test \
  seed="${SEED}" \
  stage1_baseline_root="${BASELINE}" \
  output_root="${ROOT}" \
  variant="${VARIANT}" \
  stage2_assets_path="${ASSETS}" \
  "${EXTRA[@]}"

jobinfo "${SLURM_JOB_ID:-}" || true
