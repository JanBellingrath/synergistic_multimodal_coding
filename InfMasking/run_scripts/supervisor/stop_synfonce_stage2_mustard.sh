#!/bin/bash
# Stop supervised stage-two MUSTARD.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
CONF="${SCRIPT_DIR}/synfonce_stage2_mustard.conf"
SUPERVISORCTL="${CODE_DIR}/.venv-supervisor/bin/supervisorctl"

if [[ ! -x "${SUPERVISORCTL}" ]]; then
  echo "supervisorctl not found at ${SUPERVISORCTL}" >&2
  exit 1
fi

"${SUPERVISORCTL}" -c "${CONF}" stop synfonce_stage2_mustard || true
"${SUPERVISORCTL}" -c "${CONF}" shutdown || true
echo "Stopped stage-two MUSTARD supervisor."
