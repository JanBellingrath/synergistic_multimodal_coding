#!/bin/bash
# Start InfMasking stage-one MUSTARD under supervisord (nohup + autorestart).
#
# Usage:
#   bash run_scripts/supervisor/start_infmasking_stage1_mustard.sh
#   REPLACE_EXISTING=1 bash run_scripts/supervisor/start_infmasking_stage1_mustard.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BASELINE_ROOT="${BASELINE_ROOT:-${HOME}/runs/infmasking_multibench_affective_baseline}"
SUPER_DIR="${BASELINE_ROOT}/supervisor_mustard"
LOG_DIR="${BASELINE_ROOT}/logs"
CONF="${SCRIPT_DIR}/infmasking_stage1_mustard.conf"
VENV_DIR="${CODE_DIR}/.venv-supervisor"
SUPERVISORD="${VENV_DIR}/bin/supervisord"
SUPERVISORCTL="${VENV_DIR}/bin/supervisorctl"
REPLACE_EXISTING="${REPLACE_EXISTING:-0}"

mkdir -p "${SUPER_DIR}" "${LOG_DIR}" /tmp/mplcache
chmod +x \
  "${CODE_DIR}/run_scripts/launch_infmasking_stage1_mustard.sh" \
  "${SCRIPT_DIR}/start_infmasking_stage1_mustard.sh" \
  "${SCRIPT_DIR}/stop_infmasking_stage1_mustard.sh" 2>/dev/null || true

if [[ ! -x "${SUPERVISORD}" ]]; then
  echo "Installing supervisor into ${VENV_DIR} ..."
  python3 -m venv "${VENV_DIR}"
  "${VENV_DIR}/bin/pip" install -q supervisor
fi

if [[ "${REPLACE_EXISTING}" == "1" || "${REPLACE_EXISTING}" == "true" ]]; then
  echo "Stopping existing mustard stage-one launchers / trainers ..."
  pkill -f 'run_scripts/launch_infmasking_stage1_mustard.sh' 2>/dev/null || true
  pkill -f 'main_multibench.py mode=train .*data_module.dataset=sarcasm' 2>/dev/null || true
  sleep 2
fi

if [[ -S "${SUPER_DIR}/supervisord.sock" ]]; then
  "${SUPERVISORCTL}" -c "${CONF}" shutdown 2>/dev/null || true
  sleep 1
fi
rm -f "${SUPER_DIR}/supervisord.sock" "${SUPER_DIR}/supervisord.pid"

echo "Starting mustard stage-one supervisord via nohup ..."
nohup "${SUPERVISORD}" -c "${CONF}" \
  >>"${SUPER_DIR}/nohup_supervisord.out" 2>&1 &
echo "supervisord_launcher_pid=$!"

for _ in $(seq 1 30); do
  sleep 1
  if "${SUPERVISORCTL}" -c "${CONF}" status infmasking_stage1_mustard 2>/dev/null | grep -q RUNNING; then
    "${SUPERVISORCTL}" -c "${CONF}" status
    echo "OK: supervised mustard stage-one is RUNNING"
    echo "  logs: ${LOG_DIR}/launch_mustard.out"
    echo "  ctl:  ${SUPERVISORCTL} -c ${CONF} status"
    exit 0
  fi
done

echo "ERROR: program did not reach RUNNING state" >&2
"${SUPERVISORCTL}" -c "${CONF}" status || true
tail -40 "${SUPER_DIR}/nohup_supervisord.out" || true
tail -40 "${LOG_DIR}/launch_mustard.out" || true
exit 1
