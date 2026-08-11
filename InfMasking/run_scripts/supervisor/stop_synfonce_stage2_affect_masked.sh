#!/bin/bash
# Stop supervised Stage-two masked-pad Affect campaign.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
CONF="${SCRIPT_DIR}/synfonce_stage2_affect_masked.conf"
SUPERVISORCTL="${CODE_DIR}/.venv-supervisor/bin/supervisorctl"

if [[ ! -x "${SUPERVISORCTL}" ]]; then
  echo "supervisorctl not found at ${SUPERVISORCTL}" >&2
  exit 1
fi

"${SUPERVISORCTL}" -c "${CONF}" stop synfonce_stage2_affect_masked || true
"${SUPERVISORCTL}" -c "${CONF}" shutdown || true
echo "Stopped masked Stage-two Affect supervisor."
