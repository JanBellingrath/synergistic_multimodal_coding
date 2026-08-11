#!/bin/bash
# Gate: for each UR-FUNNY seed, wait for STAGE1_DONE, then run stage-two
# text_conditioned. Stage-one humor is already complete for seeds 42–46.

set -euo pipefail

CODE_DIR="${CODE_DIR:-/home/janerik/synergistic_multimodal_coding/InfMasking}"
BASELINE="${BASELINE:-/home/janerik/runs/infmasking_multibench_affective_baseline}"
ROOT="${ROOT:-/home/janerik/runs/synfonce_stage2_urfunny}"
SEEDS="${SEEDS:-42 43 44 45 46}"
VARIANT="${VARIANT:-text_conditioned}"
LAUNCH="${CODE_DIR}/run_scripts/launch_synfonce_stage2_affect_one.sh"

mkdir -p "${ROOT}/logs" /tmp/mplcache

for SEED in ${SEEDS}; do
  DONE_MARKER="${ROOT}/seed_${SEED}/${VARIANT}/STAGE2_DONE"
  WAIT_FOR="${BASELINE}/InfMasking/humor/seed_${SEED}/STAGE1_DONE"

  if [[ -f "${DONE_MARKER}" ]]; then
    echo "[$(date -u +%H:%M:%SZ)] Skip stage-two urfunny seed=${SEED} (found ${DONE_MARKER})"
    continue
  fi

  echo "[$(date -u +%H:%M:%SZ)] Waiting for stage-one marker: ${WAIT_FOR}"
  while [[ ! -f "${WAIT_FOR}" ]]; do
    sleep 60
  done
  echo "[$(date -u +%H:%M:%SZ)] Stage-one urfunny seed=${SEED} complete."

  echo "[$(date -u +%H:%M:%SZ)] Starting stage-two urfunny seed=${SEED} variant=${VARIANT}..."
  BENCHMARK=urfunny \
    SEED="${SEED}" \
    VARIANT="${VARIANT}" \
    BASELINE="${BASELINE}" \
    ROOT="${ROOT}" \
    CODE_DIR="${CODE_DIR}" \
    SKIP_COMPLETED=1 \
    bash "${LAUNCH}"
done

echo "[$(date -u +%H:%M:%SZ)] All requested urfunny stage-two seeds finished under ${ROOT}"
