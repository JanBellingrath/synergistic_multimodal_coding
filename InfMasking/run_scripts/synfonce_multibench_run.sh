#!/bin/bash
# conda activate multimodal
# HYDRA_FULL_ERROR=1 bash run_scripts/synfonce_multibench_run.sh
#
# Sweep the additive SynFoNCE coefficient from the shell:
#   LAMBDAS="0.25 0.5 1.0" bash run_scripts/synfonce_multibench_run.sh

set -euo pipefail

LAMBDAS=${LAMBDAS:-"0.25 0.5 1.0"}
SYNFONCE_K_STEP=${SYNFONCE_K_STEP:-9}
PYTHON=${PYTHON:-python}
ROOT_DIR=${ROOT_DIR:-/tmpdir/${USER}/runs/synfonce_multibench_affective}

############################# binary classification tasks #############################

# ================================== mosi ==================================
dataset="mosi"
for lambda_syn in ${LAMBDAS}; do
for seed in {42..46}; do
      "${PYTHON}" main_multibench.py \
            seed=${seed} \
            trainer.strategy=auto \
            trainer.default_root_dir="${ROOT_DIR}" \
            trainer.accelerator=gpu \
            trainer.devices=1 \
            data.data_module.dataset=${dataset} \
            +data.data_module.synfonce_k_step=${SYNFONCE_K_STEP} \
            model="synfonce" \
            optim.lr=1e-3 \
            model.model.loss_kwargs.temperature=0.1 \
            model.model.loss_kwargs.mask_lambda=0.25 \
            model.model.synfonce_temperature=0.1 \
            model.model.lambda_syn=${lambda_syn} \
            +model.model.encoder.mask_ratio=0.8 \
            +model.model.encoder.num_mask=5 \
            +synfonce_reference.negative_sampler="random_pairs" \
            +synfonce_reference.k_step=${SYNFONCE_K_STEP} \
            +synfonce_reference.temperature=0.1 \
            +synfonce_reference.mask_ratio=0.8 \
            +synfonce_reference.num_mask=5 \
            +synfonce_reference.mask_lambda=0.25 \
            +exp_name=lambda_${lambda_syn}_seed_${seed}
done
done

# ================================== humor ==================================
dataset="humor"
for lambda_syn in ${LAMBDAS}; do
for seed in {42..46}; do
      "${PYTHON}" main_multibench.py \
            seed=${seed} \
            trainer.strategy=auto \
            trainer.default_root_dir="${ROOT_DIR}" \
            trainer.accelerator=gpu \
            trainer.devices=1 \
            data.data_module.dataset=${dataset} \
            +data.data_module.synfonce_k_step=${SYNFONCE_K_STEP} \
            model="synfonce" \
            optim.lr=1e-3 \
            model.model.loss_kwargs.temperature=0.05 \
            model.model.loss_kwargs.mask_lambda=2 \
            model.model.synfonce_temperature=0.05 \
            model.model.lambda_syn=${lambda_syn} \
            +model.model.encoder.mask_ratio=0.5 \
            +model.model.encoder.num_mask=4 \
            +model.model.loss_kwargs.weights="[1,1,1,1,5]" \
            +synfonce_reference.negative_sampler="random_pairs" \
            +synfonce_reference.k_step=${SYNFONCE_K_STEP} \
            +synfonce_reference.temperature=0.05 \
            +synfonce_reference.mask_ratio=0.5 \
            +synfonce_reference.num_mask=4 \
            +synfonce_reference.mask_lambda=2 \
            +synfonce_reference.weights="[1,1,1,1,5]" \
            +exp_name=lambda_${lambda_syn}_seed_${seed}
done
done

# ================================== sarcasm ==================================
dataset="sarcasm"
for lambda_syn in ${LAMBDAS}; do
for seed in {42..46}; do
      "${PYTHON}" main_multibench.py \
            seed=${seed} \
            trainer.strategy=auto \
            trainer.default_root_dir="${ROOT_DIR}" \
            trainer.accelerator=gpu \
            trainer.devices=1 \
            data.data_module.dataset=${dataset} \
            +data.data_module.synfonce_k_step=${SYNFONCE_K_STEP} \
            model="synfonce" \
            optim.weight_decay=5e-2 \
            optim.lr=1e-3 \
            model.model.loss_kwargs.temperature=0.05 \
            model.model.loss_kwargs.mask_lambda=1 \
            model.model.synfonce_temperature=0.05 \
            model.model.lambda_syn=${lambda_syn} \
            +model.model.encoder.mask_ratio=0.5 \
            +model.model.encoder.num_mask=5 \
            +synfonce_reference.negative_sampler="random_pairs" \
            +synfonce_reference.k_step=${SYNFONCE_K_STEP} \
            +synfonce_reference.temperature=0.05 \
            +synfonce_reference.mask_ratio=0.5 \
            +synfonce_reference.num_mask=5 \
            +synfonce_reference.mask_lambda=1 \
            +exp_name=lambda_${lambda_syn}_seed_${seed}
done
done

############################# regression tasks #############################

# ================================== visionandtouch ==================================
dataset="visionandtouch"
for lambda_syn in ${LAMBDAS}; do
for seed in {42..46}; do
      "${PYTHON}" main_multibench_reg.py \
            seed=${seed} \
            trainer.strategy=auto \
            trainer.default_root_dir="${ROOT_DIR}" \
            trainer.accelerator=gpu \
            trainer.devices=1 \
            data.data_module.dataset=${dataset} \
            +data.data_module.synfonce_k_step=${SYNFONCE_K_STEP} \
            model="synfonce" \
            model.model.encoder.embed_dim=128 \
            linear_probing.use_sklearn=true \
            linear_probing._target_=evaluation.linear_probe_reg.LinearProbingRegCallback \
            ~linear_probing.fastsearch \
            optim.lr=1e-4 \
            model.model.loss_kwargs.temperature=0.1 \
            model.model.loss_kwargs.mask_lambda=1 \
            model.model.synfonce_temperature=0.1 \
            model.model.lambda_syn=${lambda_syn} \
            +model.model.encoder.mask_ratio=0.5 \
            +model.model.encoder.num_mask=4 \
            +model.model.loss_kwargs.weights="[1,1,1,1,5]" \
            +synfonce_reference.negative_sampler="random_pairs" \
            +synfonce_reference.k_step=${SYNFONCE_K_STEP} \
            +synfonce_reference.temperature=0.1 \
            +synfonce_reference.mask_ratio=0.5 \
            +synfonce_reference.num_mask=4 \
            +synfonce_reference.mask_lambda=1 \
            +synfonce_reference.weights="[1,1,1,1,5]" \
            +exp_name=lambda_${lambda_syn}_seed_${seed}
done
done
