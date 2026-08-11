#!/bin/bash
# Launch paper-faithful InfMasking stage-one baselines for Affect benchmarks
# with non-binary raw labels (UR-FUNNY already done; MOSI continuous in [-3, 3]).
# MUSTARD is binary-only and is skipped by default (override via
# FORCE_BINARY_AFFECT=1, or automatically when MASK_PADDING=1).
# Runs sequentially on one GPU.
#
# Usage:
#   bash run_scripts/launch_infmasking_stage1_affect_all.sh
#   BASELINE_ROOT=/path SEEDS="42 43 44 45 46" bash run_scripts/launch_infmasking_stage1_affect_all.sh
#   MASK_PADDING=1 bash run_scripts/launch_infmasking_stage1_affect_all.sh

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
USER_NAME="${USER:-$(whoami)}"
MASK_PADDING="${MASK_PADDING:-0}"
if [[ "${MASK_PADDING}" == "1" || "${MASK_PADDING}" == "true" ]]; then
  BASELINE_ROOT="${BASELINE_ROOT:-${HOME}/runs/infmasking_multibench_affective_baseline_masked_pad}"
  # Retrain with proper pad masks includes binary MUSTARD as well.
  BENCHMARKS="${BENCHMARKS:-urfunny mosi mustard}"
  FORCE_BINARY_AFFECT="${FORCE_BINARY_AFFECT:-1}"
else
  BASELINE_ROOT="${BASELINE_ROOT:-${HOME}/runs/infmasking_multibench_affective_baseline}"
  # Legacy: mustard omitted (binary-only); use launch_infmasking_stage1_mustard.sh.
  BENCHMARKS="${BENCHMARKS:-urfunny mosi}"
fi
SEEDS="${SEEDS:-42 43 44 45 46}"
LOG_DIR="${BASELINE_ROOT}/logs"
mkdir -p "${LOG_DIR}"

for BENCHMARK in ${BENCHMARKS}; do
  echo "======== Full stage-one: ${BENCHMARK} seeds=${SEEDS} mask_padding=${MASK_PADDING} ========"
  BENCHMARK="${BENCHMARK}" \
    SEEDS="${SEEDS}" \
    BASELINE_ROOT="${BASELINE_ROOT}" \
    MASK_PADDING="${MASK_PADDING}" \
    FORCE_BINARY_AFFECT="${FORCE_BINARY_AFFECT:-0}" \
    EARLY_STOPPING="${EARLY_STOPPING:-true}" \
    MAX_EPOCHS="${MAX_EPOCHS:-100}" \
    SKIP_COMPLETED="${SKIP_COMPLETED:-1}" \
    bash "${SCRIPT_DIR}/infmasking_stage1_affect.sh" \
      2>&1 | tee "${LOG_DIR}/full_${BENCHMARK}.log"
done

echo "All Affect InfMasking stage-one baselines complete under ${BASELINE_ROOT}"
