#!/bin/bash
#SBATCH -J synf_pre
#SBATCH -N 1
#SBATCH -n 9
#SBATCH --ntasks-per-node=9
#SBATCH --ntasks-per-core=1
#SBATCH --mem=32000
#SBATCH --time=00:45:00
#SBATCH --export=NONE
#SBATCH -o /tmpdir/%u/logs/infmasking_trifeatures/%x_%j.out
#SBATCH -e /tmpdir/%u/logs/infmasking_trifeatures/%x_%j.err

# SynfoNCE preprocessing on CPU: builds the frozen-AlexNet conditioner
# embeddings (U1, U2) and KNN tables for bimodal Trifeatures. This is a
# one-shot job: the artifact is reused by all training/eval tasks because
# the dataset rng (`data.data_module.seed=42`) is fixed across the model
# seed grid 42..46.
#
# Runs on the `mono` QOS to NOT compete with the baseline volta jobs.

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

export OMP_NUM_THREADS=9
export MKL_NUM_THREADS=9

REPO_DIR=/tmpdir/$USER/repos/InfMasking
ASSETS_DIR=/tmpdir/$USER/cache/synfonce
LOG_DIR=/tmpdir/$USER/logs/infmasking_trifeatures

mkdir -p "$ASSETS_DIR" "$LOG_DIR" "$TMPDIR" "$XDG_CACHE_HOME" "$TORCH_HOME" "$HF_HOME"
cd "$REPO_DIR"

# Hyperparameters of the asset that need to match the training config bit-for-bit.
# These mirror the baseline + the user's "Shared" block (seed=42, biased=true,
# max_size=10000, share=shape, unique=texture, synergy=[texture, color]).
SEED=${SEED:-42}
K=${K:-64}                                 # number of conditional neighbours per modality
CONDITIONER_LAYER=${CONDITIONER_LAYER:-avgpool}
ASSET="${ASSETS_DIR}/trifeatures_biased_seed${SEED}_k${K}_${CONDITIONER_LAYER}.pt"

echo "JOB_ID=${SLURM_JOB_ID}"
echo "ASSET=${ASSET}"
hostname
python --version
git rev-parse HEAD || true

if [ -f "${ASSET}" ]; then
  echo "[synfonce.preprocess] Reusing existing asset: ${ASSET}"
else
  PYBIN="$(command -v python)"
  srun -n 1 --cpus-per-task=9 --export=ALL "${PYBIN}" -m synfonce.preprocess \
    --output "${ASSET}" \
    --split train \
    --biased \
    --share-attr shape --unique-attr texture --synergy-attr texture color \
    --max-size 10000 --num-per-combination 3 \
    --seed "${SEED}" \
    --k "${K}" \
    --conditioner-layer "${CONDITIONER_LAYER}" \
    --conditioner-weights IMAGENET1K_V1 \
    --batch-size 128 \
    --num-workers 4 \
    --device cpu
fi

ls -l "${ASSET}" || true
sleep 5
jobinfo || true
