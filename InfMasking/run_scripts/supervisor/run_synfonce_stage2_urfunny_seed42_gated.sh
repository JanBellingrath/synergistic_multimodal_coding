#!/bin/bash
# Gate: wait for stage-one UR-FUNNY seed 46, pause stage-one, run stage-two seed 42,
# then restart stage-one so MOSI/MUSTARD continue.

set -euo pipefail

CODE_DIR="${CODE_DIR:-/home/janerik/synergistic_multimodal_coding/InfMasking}"
BASELINE="${BASELINE:-/home/janerik/runs/infmasking_multibench_affective_baseline}"
ROOT="${ROOT:-/home/janerik/runs/synfonce_stage2_urfunny}"
WAIT_FOR="${WAIT_FOR_STAGE1_MARKER:-${BASELINE}/InfMasking/humor/seed_46/STAGE1_DONE}"
STAGE1_START="${CODE_DIR}/run_scripts/supervisor/start_infmasking_stage1_affect.sh"
STAGE1_STOP="${CODE_DIR}/run_scripts/supervisor/stop_infmasking_stage1_affect.sh"
STAGE1_CTL="${CODE_DIR}/.venv-supervisor/bin/supervisorctl"
STAGE1_CONF="${CODE_DIR}/run_scripts/supervisor/infmasking_stage1_affect.conf"
LAUNCH="${CODE_DIR}/run_scripts/launch_synfonce_stage2_affect_one.sh"
DONE_MARKER="${ROOT}/seed_42/${VARIANT:-text_conditioned}/STAGE2_DONE"

mkdir -p "${ROOT}/logs" /tmp/mplcache

if [[ -f "${DONE_MARKER}" ]]; then
  echo "Stage-two already done: ${DONE_MARKER}"
  exit 0
fi

echo "[$(date -u +%H:%M:%SZ)] Waiting for stage-one marker: ${WAIT_FOR}"
while [[ ! -f "${WAIT_FOR}" ]]; do
  sleep 60
done
echo "[$(date -u +%H:%M:%SZ)] Stage-one seed 46 complete."

# Let the launcher finish validation / advance past humor before we pause it.
sleep 30

echo "[$(date -u +%H:%M:%SZ)] Pausing stage-one supervisor (free GPU for stage-two)..."
if [[ -x "${STAGE1_CTL}" ]] && [[ -S /home/janerik/runs/infmasking_multibench_affective_baseline/supervisor/supervisord.sock ]]; then
  "${STAGE1_CTL}" -c "${STAGE1_CONF}" stop infmasking_stage1_affect || true
else
  bash "${STAGE1_STOP}" || true
fi

# Ensure no leftover trainers hold the GPU.
pkill -f 'main_multibench.py mode=train .*infmasking_multibench_affective_baseline' 2>/dev/null || true
sleep 5

restart_stage1() {
  echo "[$(date -u +%H:%M:%SZ)] Restarting stage-one supervisor..."
  REPLACE_EXISTING=0 bash "${STAGE1_START}" || true
}
trap restart_stage1 EXIT

echo "[$(date -u +%H:%M:%SZ)] Starting stage-two UR-FUNNY seed 42..."
BENCHMARK=urfunny \
  SEED=42 \
  VARIANT="${VARIANT:-text_conditioned}" \
  BASELINE="${BASELINE}" \
  ROOT="${ROOT}" \
  CODE_DIR="${CODE_DIR}" \
  SKIP_COMPLETED=1 \
  bash "${LAUNCH}"

echo "[$(date -u +%H:%M:%SZ)] Stage-two seed 42 finished; stage-one will resume via EXIT trap."
