#!/bin/bash
# Stop MOSI Stage-two ablation supervisord.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
CAMPAIGN_ROOT="${CAMPAIGN_ROOT:-${HOME}/runs/synfonce_stage2_mosi_masked_pad_ablations}"
CONF="${SCRIPT_DIR}/synfonce_stage2_mosi_ablations.conf"
SUPERVISORCTL="${CODE_DIR}/.venv-supervisor/bin/supervisorctl"

if [[ -S "${CAMPAIGN_ROOT}/supervisor/supervisord.sock" ]]; then
  "${SUPERVISORCTL}" -c "${CONF}" stop synfonce_stage2_mosi_ablations || true
  "${SUPERVISORCTL}" -c "${CONF}" shutdown || true
fi
pkill -f 'run_synfonce_stage2_mosi_ablations.sh' 2>/dev/null || true
pkill -f 'main_synfonce_stage2.py.*synfonce_stage2_mosi_masked_pad_ablations' 2>/dev/null || true
echo "Stopped MOSI ablation Stage-two supervisor (if it was running)."
