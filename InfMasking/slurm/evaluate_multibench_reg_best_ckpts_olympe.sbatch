#!/bin/bash
#SBATCH -J eval_mb_reg
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=17
#SBATCH --ntasks-per-core=1
#SBATCH --gres=gpu:1
#SBATCH --mem=64000
#SBATCH --time=24:00:00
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

mkdir -p /tmpdir/$USER/{logs,tmp,results,runs}
mkdir -p /tmpdir/$USER/cache/{xdg,torch,huggingface,wandb}

cd /users/p26021/bellingr/InfMasking

PYTHON=/tmpdir/$USER/conda/envs/multimodal/bin/python

echo "JOBID=$SLURM_JOB_ID"
echo "NODELIST=$SLURM_NODELIST"
hostname
module list || true
"$PYTHON" --version
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi || true

srun --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK}" \
  "$PYTHON" run_scripts/evaluate_multibench_reg_best_ckpts.py \
    --repo-root /users/p26021/bellingr/InfMasking \
    --python "$PYTHON" \
    --baseline-root /tmpdir/$USER/runs/infmasking_multibench_vt_ee_baseline \
    --synfonce-root /tmpdir/$USER/runs/synfonce_multibench_vt_ee \
    --output-root /tmpdir/$USER/runs/multibench_reg_best_ckpt_test_eval \
    --result-dir /tmpdir/$USER/results/multibench_reg_best_ckpt_test_eval \
    "$@"

sleep 10
jobinfo || true
