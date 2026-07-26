#!/bin/bash
# Stop supervised InfMasking stage-one Affect baselines.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
CONF="${SCRIPT_DIR}/infmasking_stage1_affect.conf"
SUPERVISORCTL="${CODE_DIR}/.venv-supervisor/bin/supervisorctl"

if [[ ! -x "${SUPERVISORCTL}" ]]; then
  echo "supervisorctl not found at ${SUPERVISORCTL}" >&2
  exit 1
fi

"${SUPERVISORCTL}" -c "${CONF}" stop infmasking_stage1_affect || true
"${SUPERVISORCTL}" -c "${CONF}" shutdown || true
echo "Stopped supervisord for InfMasking stage-one Affect baselines."
