#!/usr/bin/env bash
# SynfoNCE-regularized CoMM / InfMasking on bimodal Trifeatures.
#
# Pipeline:
#   (1) Build the conditional-neighbour assets once (frozen pretrained AlexNet)
#       per (biased, seed, share/unique/synergy attributes, max_size, k).
#   (2) Train CoMM / InfMasking with the SynfoNCE term enabled.
#
# This script is intentionally a *thin* wrapper. It does NOT modify or replace
# `run_scripts/trifeatures_run.sh`.
#
# Usage:
#   bash run_scripts/trifeatures_synfonce_run.sh
#
# Override settings via env vars, e.g.:
#   K=16 LAMBDA_SYN=0.05 BASE_MODEL=infmasking_synfonce \
#       bash run_scripts/trifeatures_synfonce_run.sh

set -euo pipefail

# -----------------------------------------------------------------------------
# Configurable knobs.
# -----------------------------------------------------------------------------
BASE_MODEL=${BASE_MODEL:-comm_synfonce}            # or infmasking_synfonce
K=${K:-32}                                          # number of conditional neighbours
LAMBDA_SYN=${LAMBDA_SYN:-0.1}                       # weight of the SynfoNCE term
SEEDS=${SEEDS:-42 43 44}                            # seed list
BIASED=${BIASED:-true}                              # set false for R/U eval
ASSETS_DIR=${ASSETS_DIR:-${TMPDIR_USER:-/tmpdir/${USER}}/cache/synfonce}
CONDITIONER_LAYER=${CONDITIONER_LAYER:-avgpool}

mkdir -p "${ASSETS_DIR}"

# -----------------------------------------------------------------------------
# Step 1: preprocess (one asset per biased flag + seed, since idx_pairs depend
#         on both via the dataset rng).
# -----------------------------------------------------------------------------
for seed in ${SEEDS}; do
  if [ "${BIASED}" = "true" ]; then
    biased_flag="--biased"
    suffix="biased"
  else
    biased_flag=""
    suffix="unbiased"
  fi
  assets_path="${ASSETS_DIR}/trifeatures_${suffix}_seed${seed}_k${K}_${CONDITIONER_LAYER}.pt"
  if [ ! -f "${assets_path}" ]; then
    echo "[synfonce] Building assets for seed=${seed} biased=${BIASED}"
    python -m synfonce.preprocess \
      --output "${assets_path}" \
      --split train \
      --share-attr shape --unique-attr texture --synergy-attr texture color \
      --max-size 10000 --num-per-combination 3 \
      --seed "${seed}" \
      --k "${K}" \
      --conditioner-layer "${CONDITIONER_LAYER}" \
      ${biased_flag}
  else
    echo "[synfonce] Reusing existing assets: ${assets_path}"
  fi
done

# -----------------------------------------------------------------------------
# Step 2: training runs.
# -----------------------------------------------------------------------------
for seed in ${SEEDS}; do
  if [ "${BIASED}" = "true" ]; then
    suffix="biased"
  else
    suffix="unbiased"
  fi
  assets_path="${ASSETS_DIR}/trifeatures_${suffix}_seed${seed}_k${K}_${CONDITIONER_LAYER}.pt"

  echo "[synfonce] Training ${BASE_MODEL} seed=${seed} lambda_syn=${LAMBDA_SYN}"
  python main_trifeatures_synfonce.py \
    seed="${seed}" \
    trainer.strategy=ddp_find_unused_parameters_true \
    +data=trifeatures_synfonce \
    data.data_module.synfonce_assets_path="${assets_path}" \
    data.data_module.k="${K}" \
    data.data_module.biased="${BIASED}" \
    data.data_module.seed="${seed}" \
    +model="${BASE_MODEL}" \
    model.model.encoder.embed_dim=512 \
    model.model.lambda_syn="${LAMBDA_SYN}" \
    optim.lr=3e-4 \
    mode="train" \
    +exp_name="SYN-seed_${seed}-k${K}-l${LAMBDA_SYN}"
done
