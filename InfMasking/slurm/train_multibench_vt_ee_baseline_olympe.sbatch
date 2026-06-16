#!/bin/bash
#SBATCH -J infm_vt_ee
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=17
#SBATCH --ntasks-per-core=1
#SBATCH --gres=gpu:1
#SBATCH --mem=64000
#SBATCH --time=72:00:00
#SBATCH --array=0-4%2
#SBATCH -o /tmpdir/%u/logs/%x_%A_%a.out
#SBATCH -e /tmpdir/%u/logs/%x_%A_%a.err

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
ROOT_DIR=/tmpdir/$USER/runs/infmasking_multibench_vt_ee_baseline
DATASET=visionandtouch
SEEDS=(42 43 44 45 46)

if (( SLURM_ARRAY_TASK_ID >= ${#SEEDS[@]} )); then
  echo "Array task ${SLURM_ARRAY_TASK_ID} outside configured seed count; exiting."
  exit 0
fi

seed=${SEEDS[$SLURM_ARRAY_TASK_ID]}

echo "JOBID=$SLURM_JOB_ID"
echo "ARRAY_JOB_ID=$SLURM_ARRAY_JOB_ID"
echo "ARRAY_TASK_ID=$SLURM_ARRAY_TASK_ID"
echo "NODELIST=$SLURM_NODELIST"
echo "[baseline] dataset=${DATASET} seed=${seed}"
hostname
module list || true
"$PYTHON" --version
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi || true

srun --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK}" \
  "$PYTHON" main_multibench_reg.py \
    seed="${seed}" \
    trainer.strategy=ddp_find_unused_parameters_false \
    trainer.default_root_dir="${ROOT_DIR}" \
    trainer.accelerator=gpu \
    trainer.devices=1 \
    data.data_module.dataset="${DATASET}" \
    model="infmasking" \
    model.model.encoder.embed_dim=128 \
    linear_probing.use_sklearn=true \
    linear_probing._target_=evaluation.linear_probe_reg.LinearProbingRegCallback \
    ~linear_probing.fastsearch \
    optim.lr=1e-4 \
    model.model.loss_kwargs.temperature=0.1 \
    model.model.loss_kwargs.mask_lambda=1 \
    +model.model.encoder.mask_ratio=0.5 \
    +model.model.encoder.num_mask=4 \
    +model.model.loss_kwargs.weights="[1,1,1,1,5]" \
    +exp_name="seed_${seed}"

sleep 10
jobinfo || true
