#!/bin/bash
# Local (non-Slurm) one-seed Affect stage-two: preprocess (if needed) + train.
#
# Usage:
#   BENCHMARK=urfunny SEED=42 VARIANT=text_conditioned \
#     BASELINE=$HOME/runs/infmasking_multibench_affective_baseline \
#     ROOT=$HOME/runs/synfonce_stage2_urfunny \
#     bash run_scripts/launch_synfonce_stage2_affect_one.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
USER_NAME="${USER:-$(whoami)}"
HOME="${HOME:-/home/${USER_NAME}}"

# Set local paths before common.sh resolve (defaults otherwise use /tmpdir).
export BENCHMARK="${BENCHMARK:-urfunny}"
export SEED="${SEED:-42}"
export VARIANT="${VARIANT:-text_conditioned}"
export BASELINE="${BASELINE:-${HOME}/runs/infmasking_multibench_affective_baseline}"
export CODE_DIR="${CODE_DIR:-${HOME}/synergistic_multimodal_coding/InfMasking}"

# shellcheck disable=SC1091
source "${SCRIPT_DIR}/synfonce_stage2_affect_common.sh"
synfonce_stage2_affect_resolve

# ROOT default depends on DEFAULT_ROOT_SUFFIX from resolve.
export ROOT="${ROOT:-${HOME}/runs/synfonce_stage2_${DEFAULT_ROOT_SUFFIX}}"
export ASSETS="${ASSETS:-${ROOT}/seed_${SEED}/assets/stage2_assets.pt}"

# Rebuild stage1 args after local ROOT/BASELINE are final.
# Quote paths for Hydra: checkpoint filenames contain '=' (epoch=..-acc1=..).
STAGE1_ARGS=()
if [[ -n "${STAGE1_CKPT:-}" ]]; then
  STAGE1_ARGS+=("stage1_init_checkpoint='${STAGE1_CKPT}'")
else
  STAGE1_ARGS+=("stage1_baseline_root='${BASELINE}'")
fi

DATA_ARGS=()
if [[ -n "${DATA_PATH:-}" ]]; then
  DATA_ARGS+=("data_path='${DATA_PATH}'")
fi

STAGE1_DONE_MARKER="${BASELINE}/InfMasking/${DATASET_ALIAS}/seed_${SEED}/STAGE1_DONE"
DONE_MARKER="${ROOT}/seed_${SEED}/${VARIANT}/STAGE2_DONE"

mkdir -p "${ROOT}/logs" "${ROOT}/seed_${SEED}/assets" "${ROOT}/seed_${SEED}/${VARIANT}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/mplcache}"
mkdir -p "${MPLCONFIGDIR}"

if [[ "${SKIP_COMPLETED:-1}" == "1" || "${SKIP_COMPLETED:-1}" == "true" ]]; then
  if [[ -f "${DONE_MARKER}" ]]; then
    echo "=== Skip stage-two ${BENCHMARK} seed=${SEED} variant=${VARIANT} (found ${DONE_MARKER}) ==="
    exit 0
  fi
fi

# Allow an explicit stage-one checkpoint (e.g. best-so-far while stage-one still runs).
if [[ ! -f "${STAGE1_DONE_MARKER}" ]]; then
  if [[ -n "${STAGE1_CKPT:-}" && -f "${STAGE1_CKPT}" ]]; then
    echo "=== WARN: ${STAGE1_DONE_MARKER} missing; using STAGE1_CKPT=${STAGE1_CKPT} ==="
  elif [[ "${ALLOW_INCOMPLETE_STAGE1:-0}" == "1" || "${ALLOW_INCOMPLETE_STAGE1:-0}" == "true" ]]; then
    echo "=== WARN: ${STAGE1_DONE_MARKER} missing; ALLOW_INCOMPLETE_STAGE1=1 ==="
  else
    echo "ERROR: stage-one not finished for ${DATASET_ALIAS} seed=${SEED}" >&2
    echo "  missing ${STAGE1_DONE_MARKER}" >&2
    echo "  (set STAGE1_CKPT=/path/to.ckpt or ALLOW_INCOMPLETE_STAGE1=1 to override)" >&2
    exit 1
  fi
fi

cd "${CODE_DIR}"

echo "=== Stage-two ${BENCHMARK} seed=${SEED} variant=${VARIANT} ==="
echo "  baseline=${BASELINE}"
echo "  root=${ROOT}"
echo "  assets=${ASSETS}"

if [[ ! -f "${ASSETS}" ]]; then
  echo "--- preprocess ---"
  python3 main_synfonce_stage2.py \
    --config-name="${CONFIG_NAME}" \
    mode=preprocess \
    seed="${SEED}" \
    output_root="${ROOT}" \
    stage2_assets_path="${ASSETS}" \
    overwrite_assets="${OVERWRITE_ASSETS:-false}" \
    "${STAGE1_ARGS[@]}" \
    "${DATA_ARGS[@]}"
fi

# Optional Hydra overrides, e.g.:
#   EXTRA_HYDRA="objective.beta_keep=0.5 early_stopping_patience=5"
EXTRA_HYDRA_ARGS=()
if [[ -n "${EXTRA_HYDRA:-}" ]]; then
  # shellcheck disable=SC2206
  EXTRA_HYDRA_ARGS=(${EXTRA_HYDRA})
fi

echo "--- train ---"
if ((${#EXTRA_HYDRA_ARGS[@]})); then
  echo "  EXTRA_HYDRA: ${EXTRA_HYDRA_ARGS[*]}"
fi
python3 main_synfonce_stage2.py \
  --config-name="${CONFIG_NAME}" \
  mode=train \
  seed="${SEED}" \
  output_root="${ROOT}" \
  variant="${VARIANT}" \
  stage2_assets_path="${ASSETS}" \
  "${STAGE1_ARGS[@]}" \
  "${DATA_ARGS[@]}" \
  "${VARIANT_EXTRA[@]}" \
  "${EXTRA_HYDRA_ARGS[@]}"

date -u +"%Y-%m-%dT%H:%M:%SZ" >"${DONE_MARKER}"
echo "=== Finished stage-two ${BENCHMARK} seed=${SEED} variant=${VARIANT} ==="
