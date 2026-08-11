#!/bin/bash
# Launch paper-faithful InfMasking stage-one for MUSTARD (binary sarcasm labels).
# Requires FORCE_BINARY_AFFECT=1 (set here) because the shared Affect launcher
# skips binary-only benchmarks by default.
#
# Usage:
#   bash run_scripts/launch_infmasking_stage1_mustard.sh
#   SEEDS="42 43" bash run_scripts/launch_infmasking_stage1_mustard.sh

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
USER_NAME="${USER:-$(whoami)}"
MASK_PADDING="${MASK_PADDING:-0}"
if [[ "${MASK_PADDING}" == "1" || "${MASK_PADDING}" == "true" ]]; then
  BASELINE_ROOT="${BASELINE_ROOT:-${HOME}/runs/infmasking_multibench_affective_baseline_masked_pad}"
else
  BASELINE_ROOT="${BASELINE_ROOT:-${HOME}/runs/infmasking_multibench_affective_baseline}"
fi
SEEDS="${SEEDS:-42 43 44 45 46}"
LOG_DIR="${BASELINE_ROOT}/logs"
mkdir -p "${LOG_DIR}"

echo "======== Full stage-one: mustard seeds=${SEEDS} (FORCE_BINARY_AFFECT=1 mask_padding=${MASK_PADDING}) ========"
BENCHMARK=mustard \
  FORCE_BINARY_AFFECT=1 \
  MASK_PADDING="${MASK_PADDING}" \
  SEEDS="${SEEDS}" \
  BASELINE_ROOT="${BASELINE_ROOT}" \
  EARLY_STOPPING="${EARLY_STOPPING:-true}" \
  MAX_EPOCHS="${MAX_EPOCHS:-100}" \
  SKIP_COMPLETED="${SKIP_COMPLETED:-1}" \
  bash "${SCRIPT_DIR}/infmasking_stage1_affect.sh" \
    2>&1 | tee -a "${LOG_DIR}/full_mustard.log"

echo "MUSTARD InfMasking stage-one complete under ${BASELINE_ROOT}"
