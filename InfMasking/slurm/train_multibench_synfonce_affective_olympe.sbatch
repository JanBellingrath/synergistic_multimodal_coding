#!/bin/bash
#SBATCH -J synf_mb_aff
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=17
#SBATCH --ntasks-per-core=1
#SBATCH --gres=gpu:1
#SBATCH --mem=64000
#SBATCH --time=72:00:00
#SBATCH --array=0-44%4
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
ROOT_DIR=/tmpdir/$USER/runs/synfonce_multibench_affective
SYNFONCE_K_STEP=${SYNFONCE_K_STEP:-9}

DATASETS=(mosi humor sarcasm)
LAMBDAS=(${LAMBDAS:-0.25 0.5 1.0})
SEEDS=(42 43 44 45 46)

N_DATASETS=${#DATASETS[@]}
N_LAMBDAS=${#LAMBDAS[@]}
N_SEEDS=${#SEEDS[@]}
N_TASKS=$((N_DATASETS * N_LAMBDAS * N_SEEDS))

if (( SLURM_ARRAY_TASK_ID >= N_TASKS )); then
  echo "Array task ${SLURM_ARRAY_TASK_ID} outside configured sweep size ${N_TASKS}; exiting."
  exit 0
fi

dataset_idx=$((SLURM_ARRAY_TASK_ID / (N_LAMBDAS * N_SEEDS)))
rem=$((SLURM_ARRAY_TASK_ID % (N_LAMBDAS * N_SEEDS)))
lambda_idx=$((rem / N_SEEDS))
seed_idx=$((rem % N_SEEDS))

dataset=${DATASETS[$dataset_idx]}
lambda_syn=${LAMBDAS[$lambda_idx]}
seed=${SEEDS[$seed_idx]}

echo "JOBID=$SLURM_JOB_ID"
echo "ARRAY_JOB_ID=$SLURM_ARRAY_JOB_ID"
echo "ARRAY_TASK_ID=$SLURM_ARRAY_TASK_ID"
echo "NODELIST=$SLURM_NODELIST"
echo "[synfonce] dataset=${dataset} lambda_syn=${lambda_syn} seed=${seed}"
hostname
module list || true
"$PYTHON" --version
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi || true

COMMON_ARGS=(
  seed="${seed}"
  trainer.strategy=auto
  trainer.default_root_dir="${ROOT_DIR}"
  trainer.accelerator=gpu
  trainer.devices=1
  data.data_module.dataset="${dataset}"
  +data.data_module.synfonce_k_step="${SYNFONCE_K_STEP}"
  model="synfonce"
  optim.lr=1e-3
  model.model.lambda_syn="${lambda_syn}"
  +synfonce_reference.negative_sampler="random_pairs"
  +synfonce_reference.k_step="${SYNFONCE_K_STEP}"
  +exp_name="lambda_${lambda_syn}_seed_${seed}"
)

case "${dataset}" in
  mosi)
    DATASET_ARGS=(
      model.model.loss_kwargs.temperature=0.1
      model.model.loss_kwargs.mask_lambda=0.25
      model.model.synfonce_temperature=0.1
      +model.model.encoder.mask_ratio=0.8
      +model.model.encoder.num_mask=5
      +synfonce_reference.temperature=0.1
      +synfonce_reference.mask_ratio=0.8
      +synfonce_reference.num_mask=5
      +synfonce_reference.mask_lambda=0.25
    )
    ;;
  humor)
    DATASET_ARGS=(
      model.model.loss_kwargs.temperature=0.05
      model.model.loss_kwargs.mask_lambda=2
      model.model.synfonce_temperature=0.05
      +model.model.encoder.mask_ratio=0.5
      +model.model.encoder.num_mask=4
      +model.model.loss_kwargs.weights="[1,1,1,1,5]"
      +synfonce_reference.temperature=0.05
      +synfonce_reference.mask_ratio=0.5
      +synfonce_reference.num_mask=4
      +synfonce_reference.mask_lambda=2
      +synfonce_reference.weights="[1,1,1,1,5]"
    )
    ;;
  sarcasm)
    DATASET_ARGS=(
      optim.weight_decay=5e-2
      model.model.loss_kwargs.temperature=0.05
      model.model.loss_kwargs.mask_lambda=1
      model.model.synfonce_temperature=0.05
      +model.model.encoder.mask_ratio=0.5
      +model.model.encoder.num_mask=5
      +synfonce_reference.temperature=0.05
      +synfonce_reference.mask_ratio=0.5
      +synfonce_reference.num_mask=5
      +synfonce_reference.mask_lambda=1
    )
    ;;
  *)
    echo "Unknown dataset: ${dataset}" >&2
    exit 2
    ;;
esac

srun --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK}" \
  "$PYTHON" main_multibench.py "${COMMON_ARGS[@]}" "${DATASET_ARGS[@]}"

sleep 10
jobinfo || true
