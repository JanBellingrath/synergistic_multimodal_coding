#!/bin/bash
#SBATCH -J synf_tri
#SBATCH -N 1
#SBATCH -n 9
#SBATCH --ntasks-per-node=9
#SBATCH --ntasks-per-core=1
#SBATCH --gres=gpu:1
#SBATCH --mem=64000
#SBATCH --time=72:00:00
#SBATCH --array=0-9%2
#SBATCH --export=NONE
#SBATCH -o /tmpdir/%u/logs/infmasking_trifeatures/%x_%A_%a.out
#SBATCH -e /tmpdir/%u/logs/infmasking_trifeatures/%x_%A_%a.err

# Production training for SynfoNCE on bimodal Trifeatures (synergy regime).
# The setup mirrors the baseline `train_trifeatures_synergy_olympe.sbatch`
# bit-for-bit (same seeds, same encoders, same projection head, same fusion
# config, same optimizer, same batch_size, same num_workers, same data module
# seed, same biased=true, same temperature, same callbacks, same early
# stopping monitor) plus:
#   * the SynfoNCE-aware data module (explicit neighbour fetcher)
#   * the SynfoNCE-wrapped pl_module (CombinedLoss = L_base + lambda_syn * L_SynfoNCE)
#
# Array mapping:
#   tasks 0..4 -> comm        with seeds 42..46
#   tasks 5..9 -> infmasking  with seeds 42..46
# exp_name pattern matches the baseline so live_status.sh / summarize work,
# but the directory tree is segregated under ${MODEL_NAME}_SynfoNCE/.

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
# Reduce CUDA allocator fragmentation: the SynfoNCE pool size varies per batch
# (depends on KNN dedup), so the default caching allocator over-reserves and
# fragments. 128 MB blocks empirically reduce peak GPU memory by ~10-15%.
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-max_split_size_mb:128}"

REPO_DIR=/tmpdir/$USER/repos/InfMasking
RUN_ROOT=/tmpdir/$USER/runs/infmasking_trifeatures
RESULTS_DIR=/tmpdir/$USER/results/infmasking_trifeatures
ASSETS_DIR=/tmpdir/$USER/cache/synfonce

# SynfoNCE hyperparameters (Section 9 of spec, conservative initial choice).
# ASSET_K: which precomputed asset to load (built once, k=8 by default).
# K:       runtime k actually used at training (<= ASSET_K). Truncated from the
#          stored top-k KNN. Default 4 keeps pool size <= 64*(1+2*4)=576 samples
#          on top of B=64 anchors, which fits comfortably on V100 (16 GB) with
#          embed_dim=512 fusion. Increase only after memory-profiling a run.
ASSET_K=${ASSET_K:-8}
K=${K:-2}
LAMBDA_SYN=${LAMBDA_SYN:-0.1}
SYN_TEMP=${SYN_TEMP:-0.1}
CONDITIONER_LAYER=${CONDITIONER_LAYER:-avgpool}
ASSET="${ASSETS_DIR}/trifeatures_biased_seed42_k${ASSET_K}_${CONDITIONER_LAYER}.pt"

mkdir -p /tmpdir/$USER/logs/infmasking_trifeatures
mkdir -p "$RUN_ROOT" "$RESULTS_DIR" "$TMPDIR" "$XDG_CACHE_HOME" "$TORCH_HOME" "$HF_HOME" "$WANDB_DIR" "$PIP_CACHE_DIR"

cd "$REPO_DIR"

if [ ! -f "${ASSET}" ]; then
  echo "Missing SynfoNCE asset: ${ASSET}" >&2
  echo "Run preprocess_synfonce_olympe.sbatch first (sbatch dependency)." >&2
  exit 1
fi

SEEDS=(42 43 44 45 46)
if (( SLURM_ARRAY_TASK_ID < 5 )); then
  MODEL=comm
  SEED=${SEEDS[$SLURM_ARRAY_TASK_ID]}
else
  MODEL=infmasking
  SEED=${SEEDS[$((SLURM_ARRAY_TASK_ID - 5))]}
fi

# Exp name pattern: S-synfonce-{model}-seed_{seed} (mirrors baseline but tagged).
EXP_NAME=S-synfonce-${MODEL}-seed_${SEED}

echo "JOB_ID=${SLURM_JOB_ID}"
echo "ARRAY_JOB_ID=${SLURM_ARRAY_JOB_ID}"
echo "ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID}"
echo "MODEL=${MODEL}"
echo "SEED=${SEED}"
echo "EXP_NAME=${EXP_NAME}"
echo "ASSET_K=${ASSET_K}  K=${K}  LAMBDA_SYN=${LAMBDA_SYN}  SYN_TEMP=${SYN_TEMP}"
echo "ASSET=${ASSET}"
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
  +data=trifeatures_synfonce
  data.data_module.synfonce_assets_path="${ASSET}"
  data.data_module.k="${K}"
  data.data_module.biased=true
  data.data_module.batch_size=64
  data.data_module.num_workers=9
  data.data_module.seed=42
  data.data_module.share_attr=shape
  data.data_module.unique_attr=texture
  data.data_module.synergy_attr=[texture,color]
  data.data_module.max_size=10000
  data.data_module.num_per_combination=3
  +model="${MODEL}_synfonce"
  model.model.encoder.embed_dim=512
  model.model.lambda_syn="${LAMBDA_SYN}"
  model.model.synfonce_temperature="${SYN_TEMP}"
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
srun -n 1 --cpus-per-task=9 --export=ALL "${PYBIN}" main_trifeatures_synfonce.py "${COMMON_ARGS[@]}"

sleep 10
jobinfo || true
