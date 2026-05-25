#!/bin/bash
# Live progress dashboard for the trifeatures-synergy training array.
# Parses the streamed Slurm .out logs and prints a one-line-per-task summary
# of: current epoch, latest train_loss (if visible), and the four linear
# probe acc@1s (share / unique1 / unique2 / synergy).
#
# Usage:
#   bash scripts/live_status.sh                     # one snapshot
#   watch -n 30 bash scripts/live_status.sh         # auto-refresh every 30s
#
# Env:
#   LOG_DIR  default /tmpdir/$USER/logs/infmasking_trifeatures
#   JOB_ID   default = newest tri_syn_<JOBID>_*.out
set -u
LOG_DIR="${LOG_DIR:-/tmpdir/$USER/logs/infmasking_trifeatures}"
JOB_ID="${JOB_ID:-}"

if [ -z "$JOB_ID" ]; then
  JOB_ID="$(ls -1t "$LOG_DIR"/tri_syn_*.out 2>/dev/null | head -1 | sed -E 's|.*/tri_syn_([0-9]+)_[0-9]+\.out|\1|')"
fi
if [ -z "$JOB_ID" ]; then
  echo "no logs found in $LOG_DIR" >&2; exit 1
fi

echo "=== $(date -Iseconds) job=$JOB_ID  squeue ==="
squeue -u "$USER" -j "$JOB_ID" -O 'JobID:.18,State:.10,TimeUsed:.10,TimeLeft:.11,NodeList:.16' 2>/dev/null
echo
echo "=== per-task progress ==="
printf '%-7s %-7s %-8s %-26s | acc1 share / uniq1 / uniq2 / SYN\n' 'task' 'epoch' 'last' 'last linear-probe row'
for f in $(ls -1 "$LOG_DIR"/tri_syn_${JOB_ID}_*.out 2>/dev/null | sort -t_ -k4 -n); do
  task=$(basename "$f" | sed -E 's|tri_syn_[0-9]+_([0-9]+)\.out|\1|')
  epoch=$(grep -aoE 'Epoch [0-9]+' "$f" 2>/dev/null | tail -1 | awk '{print $2}')
  last_lp_row=$(grep -aE 'Linear probe \(synergy\):' "$f" 2>/dev/null | tail -1 | sed -E 's|^.*synergy\): ||')
  last_share=$(grep -aE 'Linear probe \(share\):'    "$f" 2>/dev/null | tail -1 | grep -oE 'acc1=[0-9.]+'   | head -1 | cut -d= -f2)
  last_uniq1=$(grep -aE 'Linear probe \(unique1\):'  "$f" 2>/dev/null | tail -1 | grep -oE 'acc1=[0-9.]+'   | head -1 | cut -d= -f2)
  last_uniq2=$(grep -aE 'Linear probe \(unique2\):'  "$f" 2>/dev/null | tail -1 | grep -oE 'acc1=[0-9.]+'   | head -1 | cut -d= -f2)
  last_syn=$(  grep -aE 'Linear probe \(synergy\):'  "$f" 2>/dev/null | tail -1 | grep -oE 'acc1=[0-9.]+'   | head -1 | cut -d= -f2)
  last_mtime=$(stat -c '%y' "$f" 2>/dev/null | cut -c12-19)
  printf '%-7s %-7s %-8s | %-7s %-7s %-7s %-7s\n' \
    "$task" "${epoch:-?}" "${last_mtime}" \
    "${last_share:-?}" "${last_uniq1:-?}" "${last_uniq2:-?}" "${last_syn:-?}"
done
echo
echo "=== task seed/model assignment (from .out 'starting' line) ==="
for f in $(ls -1 "$LOG_DIR"/tri_syn_${JOB_ID}_*.out 2>/dev/null | sort -t_ -k4 -n); do
  task=$(basename "$f" | sed -E 's|tri_syn_[0-9]+_([0-9]+)\.out|\1|')
  exp=$(grep -aoE 'exp_name=[A-Za-z0-9_-]+' "$f" 2>/dev/null | head -1 | cut -d= -f2)
  printf '%-7s exp_name=%s\n' "$task" "${exp:-(not yet visible)}"
done
