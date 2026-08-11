#!/bin/bash
# Stop MOSI Stage-two ablation wave-2 supervisord.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
CAMPAIGN_ROOT="${CAMPAIGN_ROOT:-${HOME}/runs/synfonce_stage2_mosi_masked_pad_ablations}"
CONF="${SCRIPT_DIR}/synfonce_stage2_mosi_ablations_v2.conf"
SUPERVISORCTL="${CODE_DIR}/.venv-supervisor/bin/supervisorctl"

if [[ -S "${CAMPAIGN_ROOT}/supervisor_v2/supervisord.sock" ]]; then
  "${SUPERVISORCTL}" -c "${CONF}" stop synfonce_stage2_mosi_ablations_v2 || true
  "${SUPERVISORCTL}" -c "${CONF}" shutdown || true
fi
pkill -f 'run_synfonce_stage2_mosi_ablations.sh' 2>/dev/null || true
echo "Stopped MOSI ablation wave-2 supervisor (if it was running)."
