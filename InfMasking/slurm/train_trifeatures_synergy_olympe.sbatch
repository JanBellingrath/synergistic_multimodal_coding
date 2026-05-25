#!/bin/bash
#SBATCH -J tri_syn
#SBATCH -N 1
#SBATCH -n 9
#SBATCH --ntasks-per-node=9
#SBATCH --ntasks-per-core=1
#SBATCH --gres=gpu:1
#SBATCH --mem=64000
#SBATCH --time=07:15:00
#SBATCH --array=0-9%2
#SBATCH --export=NONE
#SBATCH -o /tmpdir/%u/logs/infmasking_trifeatures/%x_%A_%a.out
#SBATCH -e /tmpdir/%u/logs/infmasking_trifeatures/%x_%A_%a.err

set -euo pipefail

export GROUPE="${GROUPE:-$(id -gn)}"

for v in CONDA_DEFAULT_ENV CONDA_PREFIX CONDA_PROMPT_MODIFIER CONDA_PYTHON_EXE CONDA_SHLVL CONDA_EXE _CE_M _CE_CONDA; do
  unset "$v" 2>/dev/null || true
done

source /etc/profile.d/modules.sh 2>/dev/null || true
module purge
module load conda/24.11.1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate multimodal

export SLURM_EXPORT_ENV=ALL

export HYDRA_FULL_ERROR=1

export TMPDIR=/tmpdir/$USER/tmp
export XDG_CACHE_HOME=/tmpdir/$USER/cache/xdg
export TORCH_HOME=/tmpdir/$USER/cache/torch
export HF_HOME=/tmpdir/$USER/cache/huggingface
export TRANSFORMERS_CACHE=/tmpdir/$USER/cache/huggingface/transformers
export WANDB_DIR=/tmpdir/$USER/cache/wandb
export PIP_CACHE_DIR=/tmpdir/$USER/cache/pip

export WANDB_PROJECT="${WANDB_PROJECT:-infmasking_trifeatures}"
export WANDB_ENTITY="${WANDB_ENTITY:-vanrullen-lab}"
export WANDB_DIR=/tmpdir/$USER/cache/wandb
export WANDB_MODE="${WANDB_MODE:-offline}"
export WANDB__DISABLE_STATS=true
export WANDB_CONSOLE=off
export WANDB__DISABLE_META=true
export WANDB__DISABLE_GIT=true
export WANDB_INIT_TIMEOUT=30
export REPRO_ES_MONITOR="${REPRO_ES_MONITOR:-acc1_synergy}"

export OMP_NUM_THREADS=9
export MKL_NUM_THREADS=9

REPO_DIR=/tmpdir/$USER/repos/InfMasking
RUN_ROOT=/tmpdir/$USER/runs/infmasking_trifeatures
RESULTS_DIR=/tmpdir/$USER/results/infmasking_trifeatures

mkdir -p /tmpdir/$USER/logs/infmasking_trifeatures
mkdir -p "$RUN_ROOT"
mkdir -p "$RESULTS_DIR"
mkdir -p "$TMPDIR"
mkdir -p "$XDG_CACHE_HOME" "$TORCH_HOME" "$HF_HOME" "$WANDB_DIR" "$PIP_CACHE_DIR"

cd "$REPO_DIR"

SEEDS=(42 43 44 45 46)

if (( SLURM_ARRAY_TASK_ID < 5 )); then
  MODEL=comm
  SEED=${SEEDS[$SLURM_ARRAY_TASK_ID]}
else
  MODEL=infmasking
  SEED=${SEEDS[$((SLURM_ARRAY_TASK_ID - 5))]}
fi

EXP_NAME=S-${MODEL}-seed_${SEED}

echo "JOB_ID=${SLURM_JOB_ID}"
echo "ARRAY_JOB_ID=${SLURM_ARRAY_JOB_ID}"
echo "ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID}"
echo "MODEL=${MODEL}"
echo "SEED=${SEED}"
echo "EXP_NAME=${EXP_NAME}"
echo "REPO_DIR=${REPO_DIR}"
echo "RUN_ROOT=${RUN_ROOT}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
hostname
module list || true
python --version
nvidia-smi || true
git rev-parse HEAD || true

COMMON_ARGS=(
  seed=${SEED}
  trainer.devices=1
  trainer.strategy=auto
  trainer.max_epochs=100
  trainer.default_root_dir="${RUN_ROOT}"
  +data=trifeatures
  +data.data_module.biased=true
  data.data_module.batch_size=64
  data.data_module.num_workers=9
  +model="${MODEL}"
  model.model.encoder.embed_dim=512
  optim.lr=3e-4
  optim.weight_decay=1e-4
  model.model.loss_kwargs.temperature=0.1
  mode=train
  +exp_name="${EXP_NAME}"
)

if [[ "${MODEL}" == "infmasking" ]]; then
  COMMON_ARGS+=(
    model.model.loss_kwargs.mask_lambda=1
    +model.model.encoder.mask_ratio=0.7
    +model.model.encoder.num_mask=6
  )
fi

PYBIN="$(command -v python)"
echo "PYBIN=${PYBIN}"
srun -n 1 --cpus-per-task=9 --export=ALL "${PYBIN}" main_trifeatures.py "${COMMON_ARGS[@]}"

sleep 10
jobinfo || true
