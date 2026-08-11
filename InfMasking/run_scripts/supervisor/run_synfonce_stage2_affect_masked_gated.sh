#!/bin/bash
# Gate Stage-two on masked-pad Stage-one for Affect benches × seeds.
#
# Per seed: wait for that seed's STAGE1_DONE, pause Stage-one (free GPU),
# run Stage-two text_conditioned, then resume Stage-one.
#
# Env overrides:
#   BASELINE, ROOT_PREFIX, BENCHMARKS, SEEDS, VARIANT, CODE_DIR

set -euo pipefail

CODE_DIR="${CODE_DIR:-/home/janerik/synergistic_multimodal_coding/InfMasking}"
BASELINE="${BASELINE:-/home/janerik/runs/infmasking_multibench_affective_baseline_masked_pad}"
ROOT_PREFIX="${ROOT_PREFIX:-/home/janerik/runs/synfonce_stage2}"
BENCHMARKS="${BENCHMARKS:-urfunny mosi mustard}"
SEEDS="${SEEDS:-42 43 44 45 46}"
VARIANT="${VARIANT:-text_conditioned}"
LAUNCH="${CODE_DIR}/run_scripts/launch_synfonce_stage2_affect_one.sh"
STAGE1_START="${CODE_DIR}/run_scripts/supervisor/start_infmasking_stage1_affect.sh"
STAGE1_CTL="${CODE_DIR}/.venv-supervisor/bin/supervisorctl"
STAGE1_CONF="${CODE_DIR}/run_scripts/supervisor/infmasking_stage1_affect.conf"
STAGE1_SOCK="${BASELINE}/supervisor/supervisord.sock"

dataset_alias() {
  case "$1" in
    urfunny|ur-funny|humor) echo humor ;;
    mosi) echo mosi ;;
    mustard|sarcasm) echo sarcasm ;;
    *) echo "Unknown BENCHMARK=$1" >&2; return 1 ;;
  esac
}

root_for() {
  echo "${ROOT_PREFIX}_${1}_masked_pad"
}

pause_stage1() {
  echo "[$(date -u +%H:%M:%SZ)] Pausing Stage-one (free GPU for Stage-two)..."
  if [[ -x "${STAGE1_CTL}" ]] && [[ -S "${STAGE1_SOCK}" ]]; then
    "${STAGE1_CTL}" -c "${STAGE1_CONF}" stop infmasking_stage1_affect || true
  fi
  # Kill any leftover trainers (DDP children) for the masked baseline.
  pkill -f 'main_multibench.py mode=train .*infmasking_multibench_affective_baseline_masked_pad' 2>/dev/null || true
  sleep 5
}

resume_stage1() {
  echo "[$(date -u +%H:%M:%SZ)] Resuming Stage-one supervisor..."
  REPLACE_EXISTING=0 bash "${STAGE1_START}" || true
}

mkdir -p /tmp/mplcache

echo "[$(date -u +%H:%M:%SZ)] Per-seed Stage-two gate under ${BASELINE}"
echo "  benchmarks=${BENCHMARKS} seeds=${SEEDS}"

for BENCHMARK in ${BENCHMARKS}; do
  ALIAS="$(dataset_alias "${BENCHMARK}")"
  ROOT="$(root_for "${BENCHMARK}")"
  mkdir -p "${ROOT}/logs"

  for SEED in ${SEEDS}; do
    DONE_MARKER="${ROOT}/seed_${SEED}/${VARIANT}/STAGE2_DONE"
    WAIT_FOR="${BASELINE}/InfMasking/${ALIAS}/seed_${SEED}/STAGE1_DONE"

    if [[ -f "${DONE_MARKER}" ]]; then
      echo "[$(date -u +%H:%M:%SZ)] Skip Stage-two ${BENCHMARK} seed=${SEED} (found ${DONE_MARKER})"
      continue
    fi

    echo "[$(date -u +%H:%M:%SZ)] Waiting for Stage-one: ${WAIT_FOR}"
    while [[ ! -f "${WAIT_FOR}" ]]; do
      sleep 60
    done
    echo "[$(date -u +%H:%M:%SZ)] Stage-one ${BENCHMARK} seed=${SEED} complete."
    sleep 5

    pause_stage1
    trap resume_stage1 EXIT

    echo "[$(date -u +%H:%M:%SZ)] Starting Stage-two ${BENCHMARK} seed=${SEED} → ${ROOT}"
    BENCHMARK="${BENCHMARK}" \
      SEED="${SEED}" \
      VARIANT="${VARIANT}" \
      BASELINE="${BASELINE}" \
      ROOT="${ROOT}" \
      CODE_DIR="${CODE_DIR}" \
      SKIP_COMPLETED=1 \
      bash "${LAUNCH}" \
      2>&1 | tee -a "${ROOT}/logs/seed_${SEED}_${VARIANT}.out"

    trap - EXIT
    resume_stage1
  done
done

echo "[$(date -u +%H:%M:%SZ)] All requested Stage-two runs finished under ${ROOT_PREFIX}_*_masked_pad"
