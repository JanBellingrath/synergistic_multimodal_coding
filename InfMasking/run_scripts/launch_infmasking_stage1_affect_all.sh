#!/bin/bash
# Launch paper-faithful InfMasking stage-one baselines for Affect benchmarks
# with non-binary raw labels (UR-FUNNY already done; MOSI continuous in [-3, 3]).
# MUSTARD is binary-only and is skipped (override via FORCE_BINARY_AFFECT=1 on
# infmasking_stage1_affect.sh). Runs sequentially on one GPU.
#
# Usage:
#   bash run_scripts/launch_infmasking_stage1_affect_all.sh
#   BASELINE_ROOT=/path SEEDS="42 43 44 45 46" bash run_scripts/launch_infmasking_stage1_affect_all.sh

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
USER_NAME="${USER:-$(whoami)}"
BASELINE_ROOT="${BASELINE_ROOT:-${HOME}/runs/infmasking_multibench_affective_baseline}"
SEEDS="${SEEDS:-42 43 44 45 46}"
LOG_DIR="${BASELINE_ROOT}/logs"
mkdir -p "${LOG_DIR}"

# urfunny: binary but already completed (SKIP_COMPLETED). mosi: continuous raw labels.
# mustard: binary-only — omitted.
for BENCHMARK in urfunny mosi; do
  echo "======== Full stage-one: ${BENCHMARK} seeds=${SEEDS} ========"
  BENCHMARK="${BENCHMARK}" \
    SEEDS="${SEEDS}" \
    BASELINE_ROOT="${BASELINE_ROOT}" \
    EARLY_STOPPING="${EARLY_STOPPING:-true}" \
    MAX_EPOCHS="${MAX_EPOCHS:-100}" \
    bash "${SCRIPT_DIR}/infmasking_stage1_affect.sh" \
      2>&1 | tee "${LOG_DIR}/full_${BENCHMARK}.log"
done

echo "All Affect InfMasking stage-one baselines complete under ${BASELINE_ROOT}"
