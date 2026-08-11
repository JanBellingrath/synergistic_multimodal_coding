#!/bin/bash
# Shared helpers for Affect stage-two SynFoNCE runners.
# Sourced by preprocess / train / eval / smoke scripts.

synfonce_stage2_affect_resolve() {
  BENCHMARK="${BENCHMARK:-urfunny}"
  case "${BENCHMARK}" in
    urfunny|ur-funny|humor)
      BENCHMARK=urfunny
      DATASET_ALIAS=humor
      CONFIG_NAME=benchmark/synfonce_stage2_urfunny
      DEFAULT_ROOT_SUFFIX=urfunny
      ;;
    mosi)
      BENCHMARK=mosi
      DATASET_ALIAS=mosi
      CONFIG_NAME=benchmark/synfonce_stage2_mosi
      DEFAULT_ROOT_SUFFIX=mosi
      ;;
    mustard|sarcasm)
      BENCHMARK=mustard
      DATASET_ALIAS=sarcasm
      CONFIG_NAME=benchmark/synfonce_stage2_mustard
      DEFAULT_ROOT_SUFFIX=mustard
      ;;
    *)
      echo "Unknown BENCHMARK=${BENCHMARK}. Use urfunny|mosi|mustard." >&2
      return 1
      ;;
  esac

  SEED="${SEED:-42}"
  VARIANT="${VARIANT:-text_conditioned}"
  USER_NAME="${USER}"
  ROOT="${ROOT:-/tmpdir/${USER_NAME}/runs/synfonce_stage2_${DEFAULT_ROOT_SUFFIX}}"
  BASELINE="${BASELINE:-/tmpdir/${USER_NAME}/runs/infmasking_multibench_affective_baseline}"
  CODE_DIR="${CODE_DIR:-${HOME}/synergistic_multimodal_coding/InfMasking}"
  ASSETS="${ASSETS:-${ROOT}/seed_${SEED}/assets/stage2_assets.pt}"

  STAGE1_ARGS=()
  if [[ -n "${STAGE1_CKPT:-}" ]]; then
    # Quote for Hydra: ckpt filenames contain '=' (epoch=..-acc1=..).
    STAGE1_ARGS+=("stage1_init_checkpoint='${STAGE1_CKPT}'")
  else
    STAGE1_ARGS+=("stage1_baseline_root='${BASELINE}'")
  fi

  DATA_ARGS=()
  if [[ -n "${DATA_PATH:-}" ]]; then
    DATA_ARGS+=("data_path='${DATA_PATH}'")
  fi

  VARIANT_EXTRA=()
  case "${VARIANT}" in
    text_conditioned)
      VARIANT_EXTRA+=(objective.enabled_directions=[2])
      ;;
    vision_conditioned)
      VARIANT_EXTRA+=(objective.enabled_directions=[1])
      ;;
    symmetric)
      VARIANT_EXTRA+=(objective.enabled_directions=[1,2] objective.direction_weights=[1.0,1.0])
      ;;
    uniform_control)
      VARIANT_EXTRA+=(objective.enabled_directions=[2] geometry.sampler=uniform_eligible)
      ;;
    continuation_control)
      # Applied in main via variant=continuation_control
      # (lambda_syn=0, lambda_base=1, beta_keep=0)
      VARIANT_EXTRA+=(objective.enabled_directions=[2])
      ;;
    assets|smoke|default)
      ;;
    *)
      echo "Unknown VARIANT=${VARIANT}" >&2
      return 1
      ;;
  esac
}
