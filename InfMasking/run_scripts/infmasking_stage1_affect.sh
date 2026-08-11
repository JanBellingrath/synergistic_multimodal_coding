#!/bin/bash
# Paper-faithful InfMasking stage-one training for Affect vision–text benchmarks.
#
# Usage:
#   BENCHMARK=mosi SEEDS="42" bash run_scripts/infmasking_stage1_affect.sh
#   BENCHMARK=urfunny SEEDS="42 43 44 45 46" BASELINE_ROOT=/path/to/root \
#     bash run_scripts/infmasking_stage1_affect.sh
#
# Smoke (short pipeline check — not scientific):
#   BENCHMARK=mustard SMOKE=1 SEEDS="42" bash run_scripts/infmasking_stage1_affect.sh
# Uses 1 epoch and limited train/val batches so UR-FUNNY does not take ages.
#
# Proper pad masking (attention ignores collate zeros; default off = legacy):
#   MASK_PADDING=1 BENCHMARK=urfunny SEEDS="42" bash run_scripts/infmasking_stage1_affect.sh
# When MASK_PADDING=1 and BASELINE_ROOT is unset, writes under
#   ${HOME}/runs/infmasking_multibench_affective_baseline_masked_pad
#
# Layout (required by stage-two discovery):
#   ${BASELINE_ROOT}/InfMasking/{humor|mosi|sarcasm}/seed_${SEED}/
#     logs/version_*/checkpoints/*acc1=*.ckpt
#     run_meta.json
#
# Hyper-parameters are taken from synfonce.stage2.affect_specs.AffectBenchmarkSpec
# (must match run_scripts/multibench_run.sh). Do not copy a second divergent table.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_DIR="${CODE_DIR:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
BENCHMARK="${BENCHMARK:?Set BENCHMARK=urfunny|mosi|mustard}"
SEEDS="${SEEDS:-42 43 44 45 46}"
USER_NAME="${USER:-$(whoami)}"
MASK_PADDING="${MASK_PADDING:-0}"
if [[ "${MASK_PADDING}" == "1" || "${MASK_PADDING}" == "true" ]]; then
  BASELINE_ROOT="${BASELINE_ROOT:-${HOME}/runs/infmasking_multibench_affective_baseline_masked_pad}"
else
  BASELINE_ROOT="${BASELINE_ROOT:-${HOME}/runs/infmasking_multibench_affective_baseline}"
fi
# Paper-faithful default: early stopping on validation acc1, patience 20.
EARLY_STOPPING="${EARLY_STOPPING:-true}"
EARLY_STOPPING_PATIENCE="${EARLY_STOPPING_PATIENCE:-20}"
MAX_EPOCHS="${MAX_EPOCHS:-100}"
BATCH_SIZE="${BATCH_SIZE:-64}"
NUM_WORKERS="${NUM_WORKERS:-8}"
SMOKE="${SMOKE:-0}"
TRAINER_LIMIT_ARGS=()

# MUSTARD/sarcasm labels are binary-only ({-1, +1}). Skip unless explicitly forced.
# MOSI raw labels are continuous in [-3, 3]; InfMasking still binarizes them for the probe.
if [[ "${FORCE_BINARY_AFFECT:-0}" != "1" ]] && [[ "${BENCHMARK}" == "mustard" || "${BENCHMARK}" == "sarcasm" ]]; then
  echo "=== Skip ${BENCHMARK}: labels are binary-only (set FORCE_BINARY_AFFECT=1 to override) ==="
  exit 0
fi

if [[ "${SMOKE}" == "1" || "${SMOKE}" == "true" ]]; then
  # Fast plumbing check only. Do not use smoke outputs for science.
  MAX_EPOCHS="${SMOKE_MAX_EPOCHS:-1}"
  EARLY_STOPPING=false
  BATCH_SIZE="${SMOKE_BATCH_SIZE:-32}"
  NUM_WORKERS="${SMOKE_NUM_WORKERS:-2}"
  BASELINE_ROOT="${BASELINE_ROOT}_smoke"
  # Keys are absent from the structed trainer config, so append with +.
  TRAINER_LIMIT_ARGS+=(
    "+trainer.limit_train_batches=${SMOKE_TRAIN_BATCHES:-8}"
    "+trainer.limit_val_batches=${SMOKE_VAL_BATCHES:-4}"
    "+trainer.num_sanity_val_steps=0"
    "smoke_skip_probe=true"
  )
fi

cd "${CODE_DIR}"
# shellcheck disable=SC1091
source "${CONDA_INIT:-}" 2>/dev/null || true
if [[ -n "${CONDA_ENV:-}" ]]; then
  conda activate "${CONDA_ENV}"
fi

eval "$(python3 "${SCRIPT_DIR}/infmasking_stage1_affect_spec.py" "${BENCHMARK}")"
echo "Stage-one InfMasking: ${DISPLAY_NAME} (${DATASET_ALIAS})"
echo "  vision/text widths: ${VISION_WIDTH}/${TEXT_WIDTH}"
echo "  lr=${LR} weight_decay=${WEIGHT_DECAY} T=${TEMPERATURE} mask_lambda=${MASK_LAMBDA}"
echo "  mask_ratio=${MASK_RATIO} num_mask=${NUM_MASK} weights=${INFMASKING_WEIGHTS:-none}"
echo "  mask_padding=${MASK_PADDING} baseline_root=${BASELINE_ROOT}"
echo "  early_stopping=${EARLY_STOPPING} max_epochs=${MAX_EPOCHS}"
echo "  seeds: ${SEEDS}"

mkdir -p "${BASELINE_ROOT}" "${BASELINE_ROOT}/logs"

SKIP_COMPLETED="${SKIP_COMPLETED:-1}"

for SEED in ${SEEDS}; do
  RUN_DIR="${BASELINE_ROOT}/InfMasking/${DATASET_ALIAS}/seed_${SEED}"
  mkdir -p "${RUN_DIR}"
  DONE_MARKER="${RUN_DIR}/STAGE1_DONE"

  # Idempotent restart: only STAGE1_DONE means "finished full run".
  # Mid-training / smoke checkpoints must not skip (they can still validate).
  if [[ "${SKIP_COMPLETED}" == "1" || "${SKIP_COMPLETED}" == "true" ]]; then
    if [[ -f "${DONE_MARKER}" ]]; then
      echo "=== Skip ${DATASET_ALIAS} seed=${SEED} (found ${DONE_MARKER}) ==="
      continue
    fi
  fi

  echo "=== Training ${DATASET_ALIAS} seed=${SEED} → ${RUN_DIR} ==="

  EXTRA=()
  if [[ "${HAS_WEIGHTS}" == "1" ]]; then
    EXTRA+=(+model.model.loss_kwargs.weights="${INFMASKING_WEIGHTS}")
  fi
  # Affect collate pads with 0.0. Setting pad_value wires unimodal + fusion
  # key_padding_mask (Transformer returns attention_mask for InfFusion).
  if [[ "${MASK_PADDING}" == "1" || "${MASK_PADDING}" == "true" ]]; then
    EXTRA+=(
      "+${DATASET_ALIAS}.encoders.0.pad_value=0.0"
      "+${DATASET_ALIAS}.encoders.1.pad_value=0.0"
    )
  fi

  python3 main_multibench.py \
    mode=train \
    seed="${SEED}" \
    trainer.default_root_dir="${BASELINE_ROOT}" \
    trainer.max_epochs="${MAX_EPOCHS}" \
    trainer.strategy=ddp_find_unused_parameters_false \
    data.data_module.dataset="${DATASET_ALIAS}" \
    data.data_module.batch_size="${BATCH_SIZE}" \
    data.data_module.num_workers="${NUM_WORKERS}" \
    model=infmasking \
    optim.lr="${LR}" \
    optim.weight_decay="${WEIGHT_DECAY}" \
    model.model.loss_kwargs.temperature="${TEMPERATURE}" \
    model.model.loss_kwargs.mask_lambda="${MASK_LAMBDA}" \
    +model.model.encoder.mask_ratio="${MASK_RATIO}" \
    +model.model.encoder.num_mask="${NUM_MASK}" \
    early_stopping="${EARLY_STOPPING}" \
    early_stopping_patience="${EARLY_STOPPING_PATIENCE}" \
    +exp_name="seed_${SEED}" \
    "${TRAINER_LIMIT_ARGS[@]}" \
    "${EXTRA[@]}"

  # Acceptance check against AffectBenchmarkSpec + discovery path.
  python3 "${SCRIPT_DIR}/../scripts/validate_stage1_affect_checkpoint.py" \
    --benchmark "${BENCHMARK}" \
    --seed "${SEED}" \
    --baseline-root "${BASELINE_ROOT}"

  if [[ "${SMOKE}" != "1" && "${SMOKE}" != "true" ]]; then
    date -u +"%Y-%m-%dT%H:%M:%SZ" >"${DONE_MARKER}"
  fi
  echo "=== Finished ${DATASET_ALIAS} seed=${SEED} ==="
done

echo "All requested seeds complete under ${BASELINE_ROOT}/InfMasking/${DATASET_ALIAS}/"
