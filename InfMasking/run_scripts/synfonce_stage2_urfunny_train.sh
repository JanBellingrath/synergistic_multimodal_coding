#!/bin/bash
#SBATCH -J s2urf_tr
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH -o /tmpdir/%u/runs/synfonce_stage2_urfunny/logs/%x_%A_%a.out
#SBATCH -e /tmpdir/%u/runs/synfonce_stage2_urfunny/logs/%x_%A_%a.err
#SBATCH --array=0-0

# Train one UR-FUNNY stage-two variant.
# Export: SEED, VARIANT (text_conditioned|vision_conditioned|symmetric|uniform_control|continuation_control)
#
# Array example (seeds 42-46):
#   sbatch --array=0-4 --export=ALL,VARIANT=text_conditioned synfonce_stage2_urfunny_train.sh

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

mkdir -p "${ROOT}/logs" "${ROOT}/seed_${SEED}/${VARIANT}"

EXTRA=()
case "${VARIANT}" in
  text_conditioned)
    EXTRA+=(objective.enabled_directions=[2])
    ;;
  vision_conditioned)
    EXTRA+=(objective.enabled_directions=[1])
    ;;
  symmetric)
    EXTRA+=(objective.enabled_directions=[1,2] objective.direction_weights=[1.0,1.0])
    ;;
  uniform_control)
    EXTRA+=(objective.enabled_directions=[2] geometry.sampler=uniform_eligible)
    ;;
  continuation_control)
    EXTRA+=(objective.enabled_directions=[2] objective.lambda_syn=0.0)
    ;;
  *)
    echo "Unknown VARIANT=${VARIANT}" >&2
    exit 1
    ;;
esac

cd "${CODE_DIR}"
if [[ -n "${CONDA_ENV:-}" ]]; then
  # shellcheck disable=SC1091
  source "${CONDA_INIT:-}" 2>/dev/null || true
  conda activate "${CONDA_ENV}"
fi

# Reuse seed-level assets when present (shared across variants).
ASSETS="${ROOT}/seed_${SEED}/assets/stage2_assets.pt"
if [[ ! -f "${ASSETS}" ]]; then
  python main_synfonce_stage2.py \
    --config-name=benchmark/synfonce_stage2_urfunny \
    mode=preprocess \
    seed="${SEED}" \
    stage1_baseline_root="${BASELINE}" \
    output_root="${ROOT}" \
    variant=assets \
    stage2_assets_path="${ASSETS}"
fi

python main_synfonce_stage2.py \
  --config-name=benchmark/synfonce_stage2_urfunny \
  mode=train \
  seed="${SEED}" \
  stage1_baseline_root="${BASELINE}" \
  output_root="${ROOT}" \
  variant="${VARIANT}" \
  stage2_assets_path="${ASSETS}" \
  "${EXTRA[@]}"

jobinfo "${SLURM_JOB_ID:-}" || true
