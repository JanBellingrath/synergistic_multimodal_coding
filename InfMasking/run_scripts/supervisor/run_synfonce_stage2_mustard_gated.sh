#!/bin/bash
# Gate: for each MUSTARD seed, wait for STAGE1_DONE, pause stage-one, run
# stage-two text_conditioned, then resume stage-one for the next seed.

set -euo pipefail

CODE_DIR="${CODE_DIR:-/home/janerik/synergistic_multimodal_coding/InfMasking}"
BASELINE="${BASELINE:-/home/janerik/runs/infmasking_multibench_affective_baseline}"
ROOT="${ROOT:-/home/janerik/runs/synfonce_stage2_mustard}"
SEEDS="${SEEDS:-42 43 44 45 46}"
VARIANT="${VARIANT:-text_conditioned}"
STAGE1_START="${CODE_DIR}/run_scripts/supervisor/start_infmasking_stage1_mustard.sh"
STAGE1_STOP="${CODE_DIR}/run_scripts/supervisor/stop_infmasking_stage1_mustard.sh"
STAGE1_CTL="${CODE_DIR}/.venv-supervisor/bin/supervisorctl"
STAGE1_CONF="${CODE_DIR}/run_scripts/supervisor/infmasking_stage1_mustard.conf"
LAUNCH="${CODE_DIR}/run_scripts/launch_synfonce_stage2_affect_one.sh"
STAGE1_SOCK="/home/janerik/runs/infmasking_multibench_affective_baseline/supervisor_mustard/supervisord.sock"

mkdir -p "${ROOT}/logs" /tmp/mplcache

pause_stage1() {
  echo "[$(date -u +%H:%M:%SZ)] Pausing mustard stage-one (free GPU for stage-two)..."
  if [[ -x "${STAGE1_CTL}" ]] && [[ -S "${STAGE1_SOCK}" ]]; then
    "${STAGE1_CTL}" -c "${STAGE1_CONF}" stop infmasking_stage1_mustard || true
  else
    bash "${STAGE1_STOP}" || true
  fi
  pkill -f 'main_multibench.py mode=train .*data_module.dataset=sarcasm' 2>/dev/null || true
  sleep 5
}

resume_stage1() {
  echo "[$(date -u +%H:%M:%SZ)] Resuming mustard stage-one supervisor..."
  # Only restart if remaining seeds may still need training.
  REPLACE_EXISTING=0 bash "${STAGE1_START}" || true
}

for SEED in ${SEEDS}; do
  DONE_MARKER="${ROOT}/seed_${SEED}/${VARIANT}/STAGE2_DONE"
  WAIT_FOR="${BASELINE}/InfMasking/sarcasm/seed_${SEED}/STAGE1_DONE"

  if [[ -f "${DONE_MARKER}" ]]; then
    echo "[$(date -u +%H:%M:%SZ)] Skip stage-two mustard seed=${SEED} (found ${DONE_MARKER})"
    continue
  fi

  echo "[$(date -u +%H:%M:%SZ)] Waiting for stage-one marker: ${WAIT_FOR}"
  while [[ ! -f "${WAIT_FOR}" ]]; do
    sleep 60
  done
  echo "[$(date -u +%H:%M:%SZ)] Stage-one mustard seed=${SEED} complete."
  sleep 10

  pause_stage1
  trap resume_stage1 EXIT

  echo "[$(date -u +%H:%M:%SZ)] Starting stage-two mustard seed=${SEED} variant=${VARIANT}..."
  BENCHMARK=mustard \
    SEED="${SEED}" \
    VARIANT="${VARIANT}" \
    BASELINE="${BASELINE}" \
    ROOT="${ROOT}" \
    CODE_DIR="${CODE_DIR}" \
    SKIP_COMPLETED=1 \
    bash "${LAUNCH}"

  trap - EXIT
  resume_stage1
done

echo "[$(date -u +%H:%M:%SZ)] All requested mustard stage-two seeds finished under ${ROOT}"
