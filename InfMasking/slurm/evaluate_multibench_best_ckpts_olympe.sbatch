#!/bin/bash
#SBATCH -J eval_mb_ckpt
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=17
#SBATCH --ntasks-per-core=1
#SBATCH --gres=gpu:1
#SBATCH --mem=64000
#SBATCH --time=08:00:00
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

mkdir -p /tmpdir/$USER/{logs,tmp,runs,results}
mkdir -p /tmpdir/$USER/cache/{xdg,torch,huggingface,wandb}

cd /users/p26021/bellingr/InfMasking

PYTHON=${PYTHON:-/tmpdir/$USER/conda/envs/multimodal/bin/python}
DATASETS=${DATASETS:-mosi}
MODELS=${MODELS:-"infmasking synfonce"}
LAMBDAS=${LAMBDAS:-}
EVAL_TAG=${EVAL_TAG:-mosi_current}
RESULT_DIR=${RESULT_DIR:-/tmpdir/$USER/results/multibench_best_ckpt_test_eval/${EVAL_TAG}}
OUTPUT_ROOT=${OUTPUT_ROOT:-/tmpdir/$USER/runs/multibench_best_ckpt_test_eval/${EVAL_TAG}}
BASELINE_ROOT=${BASELINE_ROOT:-/tmpdir/$USER/runs/infmasking_multibench_affective_baseline}
SYNFONCE_ROOT=${SYNFONCE_ROOT:-/tmpdir/$USER/runs/synfonce_multibench_affective}
SYNFONCE_K_STEP=${SYNFONCE_K_STEP:-9}

echo "JOBID=$SLURM_JOB_ID"
echo "NODELIST=$SLURM_NODELIST"
echo "DATASETS=$DATASETS"
echo "MODELS=$MODELS"
echo "LAMBDAS=${LAMBDAS:-<discover>}"
echo "RESULT_DIR=$RESULT_DIR"
hostname
module list || true
"$PYTHON" --version
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi || true

DATASET_ARGS=($DATASETS)
MODEL_ARGS=($MODELS)

CMD=(
  "$PYTHON"
  run_scripts/evaluate_multibench_best_ckpts.py
  --repo-root /users/p26021/bellingr/InfMasking
  --python "$PYTHON"
  --datasets "${DATASET_ARGS[@]}"
  --models "${MODEL_ARGS[@]}"
  --baseline-root "$BASELINE_ROOT"
  --synfonce-root "$SYNFONCE_ROOT"
  --output-root "$OUTPUT_ROOT"
  --result-dir "$RESULT_DIR"
  --synfonce-k-step "$SYNFONCE_K_STEP"
)

if [[ -n "$LAMBDAS" ]]; then
  LAMBDA_ARGS=($LAMBDAS)
  CMD+=(--lambdas "${LAMBDA_ARGS[@]}")
fi

srun --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK}" "${CMD[@]}"

sleep 10
jobinfo || true
