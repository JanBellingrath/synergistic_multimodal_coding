#!/bin/bash
# Start UR-FUNNY Stage-two keep/warmup campaign under supervisord.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
ROOT="${ROOT:-${HOME}/runs/synfonce_stage2_urfunny_masked_pad_keep_warmup}"
SUPER_DIR="${ROOT}/supervisor"
LOG_DIR="${ROOT}/logs"
CONF="${SCRIPT_DIR}/synfonce_stage2_urfunny_keep_warmup.conf"
VENV_DIR="${CODE_DIR}/.venv-supervisor"
SUPERVISORD="${VENV_DIR}/bin/supervisord"
SUPERVISORCTL="${VENV_DIR}/bin/supervisorctl"

mkdir -p "${SUPER_DIR}" "${LOG_DIR}" /tmp/mplcache
chmod +x \
  "${SCRIPT_DIR}/run_synfonce_stage2_urfunny_keep_warmup.sh" \
  "${SCRIPT_DIR}/start_synfonce_stage2_urfunny_keep_warmup.sh" \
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

echo "Starting keep/warmup Stage-two supervisord via nohup ..."
nohup "${SUPERVISORD}" -c "${CONF}" \
  >>"${SUPER_DIR}/nohup_supervisord.out" 2>&1 &
echo "supervisord_launcher_pid=$!"

for _ in $(seq 1 30); do
  sleep 1
  if "${SUPERVISORCTL}" -c "${CONF}" status synfonce_stage2_urfunny_keep_warmup 2>/dev/null | grep -Eq 'RUNNING|STARTING'; then
    "${SUPERVISORCTL}" -c "${CONF}" status
    echo "OK: keep/warmup UR-FUNNY Stage-two is up (seeds 42–46)."
    echo "  beta_keep=0.5  lambda_syn warmup 10 epochs from 0  early_stop patience=5"
    echo "  root: ${ROOT}"
    echo "  log:  ${LOG_DIR}/gated.out"
    exit 0
  fi
done

echo "ERROR: program did not reach RUNNING state" >&2
"${SUPERVISORCTL}" -c "${CONF}" status || true
tail -40 "${SUPER_DIR}/supervisord.log" || true
exit 1
