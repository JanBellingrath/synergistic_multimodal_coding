#!/bin/bash
# Wait for enough free GPU memory, then run matched MUSTARD probe eval under nohup.
#
# Usage:
#   bash run_scripts/launch_mustard_matched_probe_eval.sh
#   MIN_FREE_MIB=20000 bash run_scripts/launch_mustard_matched_probe_eval.sh

set -euo pipefail

CODE_DIR="${CODE_DIR:-/home/janerik/synergistic_multimodal_coding/InfMasking}"
OUT_DIR="${OUT_DIR:-/home/janerik/runs/synfonce_stage2_mustard/seed_42/diagnostics}"
LOG="${OUT_DIR}/matched_probe_eval.out"
JSON="${OUT_DIR}/matched_probe_eval.json"
MIN_FREE_MIB="${MIN_FREE_MIB:-8000}"
POLL_SEC="${POLL_SEC:-60}"

mkdir -p "${OUT_DIR}" /tmp/mplcache
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/mplcache}"

free_mib() {
  nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null \
    | head -1 | tr -d ' '
}

echo "[$(date -u +%H:%M:%SZ)] Launching matched MUSTARD probe eval (nohup)"
echo "  log=${LOG}"
echo "  json=${JSON}"
echo "  wait_until_free_mib>=${MIN_FREE_MIB}"

nohup bash -c "
set -euo pipefail
CODE_DIR='${CODE_DIR}'
OUT_DIR='${OUT_DIR}'
LOG='${LOG}'
JSON='${JSON}'
MIN_FREE_MIB='${MIN_FREE_MIB}'
POLL_SEC='${POLL_SEC}'
cd \"\${CODE_DIR}\"
export MPLCONFIGDIR=\"\${MPLCONFIGDIR:-/tmp/mplcache}\"
mkdir -p \"\${OUT_DIR}\" \"\${MPLCONFIGDIR}\"

free_mib() {
  nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null \
    | head -1 | tr -d ' '
}

echo \"[\$(date -u +%H:%M:%SZ)] Waiting for >= \${MIN_FREE_MIB} MiB free GPU...\"
while true; do
  FREE=\$(free_mib || echo 0)
  echo \"[\$(date -u +%H:%M:%SZ)] free_mib=\${FREE}\"
  if [[ \"\${FREE}\" =~ ^[0-9]+$ ]] && (( FREE >= MIN_FREE_MIB )); then
    break
  fi
  sleep \"\${POLL_SEC}\"
done

echo \"[\$(date -u +%H:%M:%SZ)] Starting matched probe eval\"
python3 run_scripts/mustard_matched_probe_eval.py \
  --out \"\${JSON}\" \
  2>&1
echo \"[\$(date -u +%H:%M:%SZ)] DONE\"
" >>"${LOG}" 2>&1 &

echo "nohup_pid=$!"
echo "tail -f ${LOG}"
