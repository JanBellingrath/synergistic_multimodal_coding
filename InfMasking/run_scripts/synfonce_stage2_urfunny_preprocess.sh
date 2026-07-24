#!/bin/bash
# Compatibility wrapper → synfonce_stage2_affect_preprocess.sh
set -euo pipefail
export BENCHMARK=urfunny
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "${SCRIPT_DIR}/synfonce_stage2_affect_preprocess.sh" "$@"
