#!/bin/bash
#SBATCH -J repro_mosi_ddp
#SBATCH -N 1
#SBATCH -n 4
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=9
#SBATCH --ntasks-per-core=1
#SBATCH --gres=gpu:4
#SBATCH --mem=370000
#SBATCH --time=04:00:00
#SBATCH -o /tmpdir/%u/logs/%x_%j.out
#SBATCH -e /tmpdir/%u/logs/%x_%j.err

set -euo pipefail

module purge
module load conda/24.11.1

export OMP_NUM_THREADS=9
export MKL_NUM_THREADS=9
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
ROOT_DIR=/tmpdir/$USER/runs/infmasking_multibench_mosi_seed42_ddp_repro

echo "JOBID=$SLURM_JOB_ID"
echo "NODELIST=$SLURM_NODELIST"
hostname
module list || true
"$PYTHON" --version
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi || true

srun --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK}" \
  "$PYTHON" main_multibench.py \
  seed=42 \
  trainer.strategy=ddp_find_unused_parameters_false \
  trainer.default_root_dir="${ROOT_DIR}" \
  trainer.accelerator=gpu \
  trainer.devices=auto \
  data.data_module.dataset=mosi \
  model=infmasking \
  optim.lr=1e-3 \
  model.model.loss_kwargs.temperature=0.1 \
  model.model.loss_kwargs.mask_lambda=0.25 \
  +model.model.encoder.mask_ratio=0.8 \
  +model.model.encoder.num_mask=5 \
  +exp_name=seed_42_ddp

sleep 10
jobinfo || true
