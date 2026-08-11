#!/bin/bash
# Start supervised Stage-two for all Affect benches on masked-pad Stage-one.
#
# Usage:
#   bash run_scripts/supervisor/start_synfonce_stage2_affect_masked.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
ROOT="${ROOT:-${HOME}/runs/synfonce_stage2_affect_masked_pad}"
SUPER_DIR="${ROOT}/supervisor"
LOG_DIR="${ROOT}/logs"
CONF="${SCRIPT_DIR}/synfonce_stage2_affect_masked.conf"
VENV_DIR="${CODE_DIR}/.venv-supervisor"
SUPERVISORD="${VENV_DIR}/bin/supervisord"
SUPERVISORCTL="${VENV_DIR}/bin/supervisorctl"

mkdir -p "${SUPER_DIR}" "${LOG_DIR}" /tmp/mplcache
chmod +x \
  "${SCRIPT_DIR}/run_synfonce_stage2_affect_masked_gated.sh" \
  "${SCRIPT_DIR}/start_synfonce_stage2_affect_masked.sh" \
  "${SCRIPT_DIR}/stop_synfonce_stage2_affect_masked.sh" \
  "${CODE_DIR}/run_scripts/launch_synfonce_stage2_affect_one.sh" 2>/dev/null || true

if [[ ! -x "${SUPERVISORD}" ]]; then
  echo "Installing supervisor into ${VENV_DIR} ..."
  python3 -m venv "${VENV_DIR}"
  "${VENV_DIR}/bin/pip" install -q supervisor
fi

if [[ -S "${SUPER_DIR}/supervisord.sock" ]]; then
  "${SUPERVISORCTL}" -c "${CONF}" shutdown 2>/dev/null || true
  sleep 1
fi
rm -f "${SUPER_DIR}/supervisord.sock" "${SUPER_DIR}/supervisord.pid"

echo "Starting masked-pad Stage-two supervisord via nohup ..."
nohup "${SUPERVISORD}" -c "${CONF}" \
  >>"${SUPER_DIR}/nohup_supervisord.out" 2>&1 &
echo "supervisord_launcher_pid=$!"

for _ in $(seq 1 30); do
  sleep 1
  if "${SUPERVISORCTL}" -c "${CONF}" status synfonce_stage2_affect_masked 2>/dev/null | grep -Eq 'RUNNING|STARTING'; then
    "${SUPERVISORCTL}" -c "${CONF}" status
    echo "OK: masked Stage-two supervisor is up (urfunny/mosi/mustard × seeds 42–46)."
    echo "  waits for all STAGE1_DONE under masked baseline, then trains Stage-two."
    echo "  log: ${LOG_DIR}/gated_all_benches.out"
    exit 0
  fi
done

echo "ERROR: program did not reach RUNNING state" >&2
"${SUPERVISORCTL}" -c "${CONF}" status || true
tail -40 "${SUPER_DIR}/supervisord.log" || true
exit 1
