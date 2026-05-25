#!/bin/bash
#SBATCH -J synf_calib
#SBATCH -N 1
#SBATCH -n 9
#SBATCH --ntasks-per-node=9
#SBATCH --ntasks-per-core=1
#SBATCH --gres=gpu:1
#SBATCH --mem=64000
#SBATCH --time=06:00:00
#SBATCH --array=0-3%2
#SBATCH --export=NONE
#SBATCH -o /tmpdir/%u/logs/infmasking_trifeatures/%x_%A_%a.out
#SBATCH -e /tmpdir/%u/logs/infmasking_trifeatures/%x_%A_%a.err

# Calibration for SynfoNCE production walltime.
# Mirrors the baseline calibration (1-epoch and 5-epoch runs for comm and
# infmasking) but on the SynfoNCE pipeline (k neighbours fetched from the
# preprocessed asset). The wall-clock times are then fed to
# `scripts/calibrate_walltime.py` to derive a production --time value.
#
# Array mapping:
#   0: comm        + 1 epoch
#   1: comm        + 5 epochs
#   2: infmasking  + 1 epoch
#   3: infmasking  + 5 epochs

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

# Disable wandb during calibration; we only care about timing.
export WANDB_MODE=disabled

export OMP_NUM_THREADS=9
export MKL_NUM_THREADS=9
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-max_split_size_mb:128}"

REPO_DIR=/tmpdir/$USER/repos/InfMasking
RUN_ROOT=/tmpdir/$USER/runs/infmasking_trifeatures_synfonce_calib
LOG_DIR=/tmpdir/$USER/logs/infmasking_trifeatures
ASSETS_DIR=/tmpdir/$USER/cache/synfonce

# SynfoNCE hyperparameters under test (must match production).
ASSET_K=${ASSET_K:-8}
K=${K:-2}
LAMBDA_SYN=${LAMBDA_SYN:-0.1}
CONDITIONER_LAYER=${CONDITIONER_LAYER:-avgpool}
ASSET="${ASSETS_DIR}/trifeatures_biased_seed42_k${ASSET_K}_${CONDITIONER_LAYER}.pt"

mkdir -p "$RUN_ROOT" "$LOG_DIR" "$TMPDIR" "$XDG_CACHE_HOME" "$TORCH_HOME" "$HF_HOME" "$WANDB_DIR" "$PIP_CACHE_DIR"
cd "$REPO_DIR"

# Array mapping: 0,1 -> comm; 2,3 -> infmasking
TASK=${SLURM_ARRAY_TASK_ID}
if (( TASK == 0 )); then MODEL=comm;        EPOCHS=1
elif (( TASK == 1 )); then MODEL=comm;       EPOCHS=5
elif (( TASK == 2 )); then MODEL=infmasking; EPOCHS=1
elif (( TASK == 3 )); then MODEL=infmasking; EPOCHS=5
else
  echo "Bad TASK=${TASK}" >&2; exit 1
fi

echo "JOB_ID=${SLURM_JOB_ID}"
echo "ARRAY_JOB_ID=${SLURM_ARRAY_JOB_ID}"
echo "ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID}"
echo "MODEL=${MODEL}"
echo "EPOCHS=${EPOCHS}"
echo "K=${K}"
echo "LAMBDA_SYN=${LAMBDA_SYN}"
echo "ASSET=${ASSET}"
hostname
python --version
nvidia-smi || true
git rev-parse HEAD || true

if [ ! -f "${ASSET}" ]; then
  echo "Missing SynfoNCE asset: ${ASSET}" >&2
  echo "Run preprocess_synfonce_olympe.sbatch first." >&2
  exit 1
fi

EXP_NAME=calib-${MODEL}-ep${EPOCHS}-k${K}-l${LAMBDA_SYN}

# Use /usr/bin/time -v so the per-task wallclock can be parsed downstream.
COMMON_ARGS=(
  seed=42
  trainer.devices=1
  trainer.strategy=auto
  trainer.max_epochs="${EPOCHS}"
  trainer.default_root_dir="${RUN_ROOT}"
  +data=trifeatures_synfonce
  data.data_module.synfonce_assets_path="${ASSET}"
  data.data_module.k="${K}"
  data.data_module.biased=true
  data.data_module.batch_size=64
  data.data_module.num_workers=9
  +model="${MODEL}_synfonce"
  model.model.encoder.embed_dim=512
  model.model.lambda_syn="${LAMBDA_SYN}"
  model.model.loss_kwargs.temperature=0.1
  model.model.synfonce_temperature=0.1
  optim.lr=3e-4
  optim.weight_decay=1e-4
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
srun -n 1 --cpus-per-task=9 --export=ALL \
  /usr/bin/time -v "${PYBIN}" main_trifeatures_synfonce.py "${COMMON_ARGS[@]}"

sleep 10
jobinfo || true
