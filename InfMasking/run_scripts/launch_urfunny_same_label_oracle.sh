#!/usr/bin/env bash
# Test 3: causal oracle ablations for UR-FUNNY same-label bottleneck (seed 42).
# Uses real_pair so candidate labels are well-defined.
#
# Conditions:
#   alpha1          — baseline (α=1, conditional, real_pair)
#   alpha0.5        — same-label negatives downweighted
#   alpha0          — same-label negatives excluded
#   random          — uniform_eligible negatives
#   opposite_refill — replace same-label negs with opposite-label near neighbors
#
# Usage:
#   bash launch_urfunny_same_label_oracle.sh
#   CONDITION=alpha0 bash launch_urfunny_same_label_oracle.sh

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

SEED="${SEED:-42}"
MAX_EPOCHS="${MAX_EPOCHS:-12}"
EARLY_STOPPING_PATIENCE="${EARLY_STOPPING_PATIENCE:-6}"
STAGE1_CKPT="${STAGE1_CKPT:-/home/janerik/runs/infmasking_multibench_affective_baseline/InfMasking/humor/seed_42/logs/version_1/checkpoints/epoch=34-acc1=0.6392.ckpt}"
RUN_ROOT="${RUN_ROOT:-$HOME/runs/synfonce_stage2_urfunny}"
OUT_ROOT="${OUT_ROOT:-${RUN_ROOT}/seed_${SEED}/oracle_same_label}"
ASSETS="${ASSETS:-${RUN_ROOT}/seed_${SEED}/assets/stage2_assets.pt}"
STAGE1_ROOT="${STAGE1_BASELINE_ROOT:-$HOME/runs/infmasking_multibench_affective_baseline}"

mkdir -p "${OUT_ROOT}/logs"

run_one() {
  local name="$1"
  shift
  local out="${OUT_ROOT}/${name}"
  local log="${OUT_ROOT}/logs/${name}.out"
  mkdir -p "${out}"
  if [[ -f "${out}/STAGE2_DONE" ]]; then
    echo "=== Skip ${name} (STAGE2_DONE) ==="
    return 0
  fi
  echo "=== Oracle ${name} ==="
  set +e
  # Hydra needs quotes *inside* the override when values contain '='.
  python3 main_synfonce_stage2.py \
    --config-name=benchmark/synfonce_stage2_urfunny \
    mode=train \
    seed="${SEED}" \
    "variant=oracle_${name}" \
    "output_root=${RUN_ROOT}" \
    "output_dir=${out}" \
    "stage1_baseline_root=${STAGE1_ROOT}" \
    "stage1_init_checkpoint='${STAGE1_CKPT}'" \
    "stage2_assets_path=${ASSETS}" \
    "trainer.max_epochs=${MAX_EPOCHS}" \
    "early_stopping_patience=${EARLY_STOPPING_PATIENCE}" \
    objective.candidate_mode=real_pair \
    'objective.enabled_directions=[2]' \
    "$@" \
    2>&1 | tee "${log}"
  local ec=${PIPESTATUS[0]}
  set -e
  if [[ "${ec}" -ne 0 ]]; then
    echo "Oracle ${name} failed (exit ${ec})" >&2
    return "${ec}"
  fi
  touch "${out}/STAGE2_DONE"
}

CONDITION="${CONDITION:-all}"

run_cond() {
  case "$1" in
    alpha1)
      run_one alpha1 \
        objective.negative_label_policy=none \
        objective.same_label_negative_weight=1.0 \
        geometry.sampler=adaptive_kernel
      ;;
    alpha0.5)
      run_one alpha0.5 \
        objective.negative_label_policy=downweight \
        objective.same_label_negative_weight=0.5 \
        geometry.sampler=adaptive_kernel
      ;;
    alpha0)
      run_one alpha0 \
        objective.negative_label_policy=exclude \
        objective.same_label_negative_weight=0.0 \
        geometry.sampler=adaptive_kernel
      ;;
    random)
      run_one random \
        objective.negative_label_policy=none \
        geometry.sampler=uniform_eligible
      ;;
    opposite_refill)
      run_one opposite_refill \
        objective.negative_label_policy=none \
        geometry.sampler=opposite_label_refill
      ;;
    *)
      echo "Unknown CONDITION=$1" >&2
      exit 1
      ;;
  esac
}

if [[ "${CONDITION}" == "all" ]]; then
  for c in alpha1 alpha0.5 alpha0 random opposite_refill; do
    run_cond "$c"
  done
else
  run_cond "${CONDITION}"
fi

echo "=== Oracle ablations finished under ${OUT_ROOT} ==="
