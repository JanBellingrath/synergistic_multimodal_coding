#!/bin/bash
# Start MOSI Stage-two ablation wave 3 under supervisord (nohup + autorestart).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
CAMPAIGN_ROOT="${CAMPAIGN_ROOT:-${HOME}/runs/synfonce_stage2_mosi_masked_pad_ablations}"
SUPER_DIR="${CAMPAIGN_ROOT}/supervisor_v3"
LOG_DIR="${CAMPAIGN_ROOT}/logs"
CONF="${SCRIPT_DIR}/synfonce_stage2_mosi_ablations_v3.conf"
VENV_DIR="${CODE_DIR}/.venv-supervisor"
SUPERVISORD="${VENV_DIR}/bin/supervisord"
SUPERVISORCTL="${VENV_DIR}/bin/supervisorctl"

mkdir -p "${SUPER_DIR}" "${LOG_DIR}" /tmp/mplcache
chmod +x \
  "${SCRIPT_DIR}/run_synfonce_stage2_mosi_ablations.sh" \
  "${SCRIPT_DIR}/start_synfonce_stage2_mosi_ablations_v3.sh" \
  "${SCRIPT_DIR}/stop_synfonce_stage2_mosi_ablations_v3.sh" \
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

echo "Starting MOSI ablation wave-3 supervisord via nohup ..."
nohup "${SUPERVISORD}" -c "${CONF}" \
  >>"${SUPER_DIR}/nohup_supervisord.out" 2>&1 &
echo "supervisord_launcher_pid=$!"

for _ in $(seq 1 30); do
  sleep 1
  if "${SUPERVISORCTL}" -c "${CONF}" status synfonce_stage2_mosi_ablations_v3 2>/dev/null | grep -Eq 'RUNNING|STARTING'; then
    "${SUPERVISORCTL}" -c "${CONF}" status
    echo "OK: MOSI stage-2 ablation wave 3 is up (seeds 42–46)."
    echo "  order: vision_mm → vision_keep → vision_desat → vision_keep15"
    echo "  root: ${CAMPAIGN_ROOT}"
    echo "  log:  ${LOG_DIR}/gated_v3.out"
    exit 0
  fi
done

echo "ERROR: program did not reach RUNNING state" >&2
"${SUPERVISORCTL}" -c "${CONF}" status || true
tail -40 "${SUPER_DIR}/supervisord.log" || true
exit 1
