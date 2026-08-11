#!/bin/bash
# Start InfMasking stage-one Affect baselines under supervisord (nohup + autorestart).
#
# Usage:
#   bash run_scripts/supervisor/start_infmasking_stage1_affect.sh
#   REPLACE_EXISTING=1 bash run_scripts/supervisor/start_infmasking_stage1_affect.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
MASK_PADDING="${MASK_PADDING:-1}"
if [[ "${MASK_PADDING}" == "1" || "${MASK_PADDING}" == "true" ]]; then
  BASELINE_ROOT="${BASELINE_ROOT:-${HOME}/runs/infmasking_multibench_affective_baseline_masked_pad}"
else
  BASELINE_ROOT="${BASELINE_ROOT:-${HOME}/runs/infmasking_multibench_affective_baseline}"
fi
SUPER_DIR="${BASELINE_ROOT}/supervisor"
LOG_DIR="${BASELINE_ROOT}/logs"
CONF="${SCRIPT_DIR}/infmasking_stage1_affect.conf"
export MASK_PADDING BASELINE_ROOT
VENV_DIR="${CODE_DIR}/.venv-supervisor"
SUPERVISORD="${VENV_DIR}/bin/supervisord"
SUPERVISORCTL="${VENV_DIR}/bin/supervisorctl"
REPLACE_EXISTING="${REPLACE_EXISTING:-0}"

mkdir -p "${SUPER_DIR}" "${LOG_DIR}" /tmp/mplcache

if [[ ! -x "${SUPERVISORD}" ]]; then
  echo "Installing supervisor into ${VENV_DIR} ..."
  python3 -m venv "${VENV_DIR}"
  "${VENV_DIR}/bin/pip" install -q supervisor
fi

# Stop any bare (non-supervisor) launchers/trainers if requested.
if [[ "${REPLACE_EXISTING}" == "1" || "${REPLACE_EXISTING}" == "true" ]]; then
  echo "Stopping existing bare launchers / trainers ..."
  pkill -f 'run_scripts/launch_infmasking_stage1_affect_all.sh' 2>/dev/null || true
  pkill -f 'main_multibench.py mode=train .*infmasking_multibench_affective_baseline' 2>/dev/null || true
  sleep 2
fi

# Stop previous supervisord for this project if present.
if [[ -S "${SUPER_DIR}/supervisord.sock" ]]; then
  "${SUPERVISORCTL}" -c "${CONF}" shutdown 2>/dev/null || true
  sleep 1
fi
rm -f "${SUPER_DIR}/supervisord.sock" "${SUPER_DIR}/supervisord.pid"

echo "Starting supervisord via nohup ..."
nohup "${SUPERVISORD}" -c "${CONF}" \
  >>"${SUPER_DIR}/nohup_supervisord.out" 2>&1 &
echo "supervisord_launcher_pid=$!"

# Wait until the program is RUNNING.
for _ in $(seq 1 30); do
  sleep 1
  if "${SUPERVISORCTL}" -c "${CONF}" status infmasking_stage1_affect 2>/dev/null | grep -q RUNNING; then
    "${SUPERVISORCTL}" -c "${CONF}" status
    echo "OK: supervised stage-one baselines are RUNNING"
    echo "  logs: ${LOG_DIR}/launch_all.out"
    echo "  ctl:  ${SUPERVISORCTL} -c ${CONF} status"
    exit 0
  fi
done

echo "ERROR: program did not reach RUNNING state" >&2
"${SUPERVISORCTL}" -c "${CONF}" status || true
tail -40 "${SUPER_DIR}/nohup_supervisord.out" || true
tail -40 "${LOG_DIR}/launch_all.out" || true
exit 1
