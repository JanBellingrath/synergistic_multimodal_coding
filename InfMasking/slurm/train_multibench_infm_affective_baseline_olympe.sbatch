#!/bin/bash
#SBATCH -J infm_mb_aff
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=17
#SBATCH --ntasks-per-core=1
#SBATCH --gres=gpu:1
#SBATCH --mem=64000
#SBATCH --time=72:00:00
#SBATCH -o /tmpdir/%u/logs/%x_%j.out
#SBATCH -e /tmpdir/%u/logs/%x_%j.err

set -euo pipefail

module purge
module load conda/24.11.1

export SRUN_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK}
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export TMPDIR=/tmpdir/$USER/tmp
export XDG_CACHE_HOME=/tmpdir/$USER/cache/xdg
export TORCH_HOME=/tmpdir/$USER/cache/torch
export HF_HOME=/tmpdir/$USER/cache/huggingface
export TRANSFORMERS_CACHE=/tmpdir/$USER/cache/huggingface/transformers
export WANDB_DIR=/tmpdir/$USER/cache/wandb

mkdir -p /tmpdir/$USER/{logs,tmp,runs}
mkdir -p /tmpdir/$USER/cache/{xdg,torch,huggingface,wandb}

cd /users/p26021/bellingr/InfMasking

PYTHON=/tmpdir/$USER/conda/envs/multimodal/bin/python
ROOT_DIR=/tmpdir/$USER/runs/infmasking_multibench_affective_baseline

echo "JOBID=$SLURM_JOB_ID"
echo "NODELIST=$SLURM_NODELIST"
hostname
module list || true
"$PYTHON" --version
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi || true

run_one () {
  local dataset="$1"
  local seed="$2"
  shift 2
  echo "[baseline] dataset=${dataset} seed=${seed}"
  srun --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK}" \
    "$PYTHON" main_multibench.py \
    seed="${seed}" \
    trainer.strategy=auto \
    trainer.default_root_dir="${ROOT_DIR}" \
    trainer.accelerator=gpu \
    trainer.devices=1 \
    data.data_module.dataset="${dataset}" \
    model="infmasking" \
    "$@" \
    +exp_name="seed_${seed}"
}

for seed in {42..46}; do
  run_one "mosi" "${seed}" \
    optim.lr=1e-3 \
    model.model.loss_kwargs.temperature=0.1 \
    model.model.loss_kwargs.mask_lambda=0.25 \
    +model.model.encoder.mask_ratio=0.8 \
    +model.model.encoder.num_mask=5
done

for seed in {42..46}; do
  run_one "humor" "${seed}" \
    optim.lr=1e-3 \
    model.model.loss_kwargs.temperature=0.05 \
    model.model.loss_kwargs.mask_lambda=2 \
    +model.model.encoder.mask_ratio=0.5 \
    +model.model.encoder.num_mask=4 \
    +model.model.loss_kwargs.weights="[1,1,1,1,5]"
done

for seed in {42..46}; do
  run_one "sarcasm" "${seed}" \
    optim.weight_decay=5e-2 \
    optim.lr=1e-3 \
    model.model.loss_kwargs.temperature=0.05 \
    model.model.loss_kwargs.mask_lambda=1 \
    +model.model.encoder.mask_ratio=0.5 \
    +model.model.encoder.num_mask=5
done

sleep 10
jobinfo || true
