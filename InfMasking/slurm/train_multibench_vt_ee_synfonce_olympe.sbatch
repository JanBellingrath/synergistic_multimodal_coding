#!/bin/bash
#SBATCH -J synf_vt_ee
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=17
#SBATCH --ntasks-per-core=1
#SBATCH --gres=gpu:1
#SBATCH --mem=64000
#SBATCH --time=100:00:00
#SBATCH --array=0-14%1
#SBATCH -o /tmpdir/%u/logs/%x_%A_%a.out
#SBATCH -e /tmpdir/%u/logs/%x_%A_%a.err

set -euo pipefail

module purge
module load conda/24.11.1

export SRUN_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK}
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK}

export REPO_ROOT=/users/p26021/bellingr/InfMasking
JOB_TAG="${SLURM_ARRAY_JOB_ID:-manual}_${SLURM_ARRAY_TASK_ID:-0}_${SLURM_JOB_ID:-local}"
JOB_TMP="/tmpdir/$USER/tmp/job_${JOB_TAG}"

export TMPDIR="${JOB_TMP}"
export TEMP="${JOB_TMP}"
export TMP="${JOB_TMP}"
export XDG_CACHE_HOME=/tmpdir/$USER/cache/xdg
export TORCH_HOME=/tmpdir/$USER/cache/torch
export HF_HOME=/tmpdir/$USER/cache/huggingface
export TRANSFORMERS_CACHE=/tmpdir/$USER/cache/huggingface/transformers
export WANDB_DIR="/tmpdir/$USER/cache/wandb/job_${JOB_TAG}"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
# Lustre/NFS: avoid HDF5 file-locking issues under heavy multiprocess reads.
export HDF5_USE_FILE_LOCKING=FALSE

mkdir -p /tmpdir/$USER/{logs,runs}
mkdir -p "${JOB_TMP}" "${WANDB_DIR}"
mkdir -p /tmpdir/$USER/cache/{xdg,torch,huggingface,wandb}
trap 'rm -rf "${JOB_TMP}" "${WANDB_DIR}"' EXIT

cd "${REPO_ROOT}"

PYTHON=/tmpdir/$USER/conda/envs/multimodal/bin/python
ROOT_DIR=/tmpdir/$USER/runs/synfonce_multibench_vt_ee
SYNFONCE_K_STEP=${SYNFONCE_K_STEP:-9}
DATASET=visionandtouch
LAMBDAS=(${LAMBDAS:-0.25 0.5 1.0})
SEEDS=(42 43 44 45 46)

N_LAMBDAS=${#LAMBDAS[@]}
N_SEEDS=${#SEEDS[@]}
N_TASKS=$((N_LAMBDAS * N_SEEDS))

if (( SLURM_ARRAY_TASK_ID >= N_TASKS )); then
  echo "Array task ${SLURM_ARRAY_TASK_ID} outside configured sweep size ${N_TASKS}; exiting."
  exit 0
fi

lambda_idx=$((SLURM_ARRAY_TASK_ID / N_SEEDS))
seed_idx=$((SLURM_ARRAY_TASK_ID % N_SEEDS))
lambda_syn=${LAMBDAS[$lambda_idx]}
seed=${SEEDS[$seed_idx]}

echo "JOBID=$SLURM_JOB_ID"
echo "ARRAY_JOB_ID=$SLURM_ARRAY_JOB_ID"
echo "ARRAY_TASK_ID=$SLURM_ARRAY_TASK_ID"
echo "NODELIST=$SLURM_NODELIST"
echo "[synfonce] dataset=${DATASET} lambda_syn=${lambda_syn} seed=${seed}"
echo "REPO_ROOT=${REPO_ROOT}"
echo "TMPDIR=${TMPDIR}"
echo "PYTHONPATH=${PYTHONPATH}"
hostname
module list || true
"$PYTHON" --version
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi || true

# Preflight: verify repo import path and one V&T h5 read from a dataloader worker context.
"$PYTHON" - <<'PY'
import os
import sys
from pathlib import Path

sys.path.insert(0, os.environ["REPO_ROOT"])
from run_scripts.pin_repo_path import pin_repo_path

repo_s = pin_repo_path(os.environ["REPO_ROOT"])

import dataset.multibench as mb
assert Path(mb.__file__).resolve().parent.parent == Path(repo_s).resolve(), (
    mb.__file__,
    repo_s,
)

from dataset.robotics.multimodal_manipulation import MultimodalManipulationDataset, ProcessForce, ProcessImage
from torchvision.transforms import Compose

repo = Path(repo_s)
catalog_path = repo / "dataset" / "catalog.json"
import json
with open(catalog_path) as f:
    root = json.load(f)["visionandtouch"]["path"]
ds = MultimodalManipulationDataset(
    root,
    split="train",
    task="ee_yaw_next",
    modalities=("image", "force"),
    transform=Compose([ProcessForce(32, "force", tanh=True), ProcessImage(128)]),
)
X, y = ds[0]
print(f"[preflight] ok repo={repo_s} dataset={mb.__file__} sample shapes={[getattr(x, 'shape', type(x)) for x in X]} target={y.shape}")
PY

srun --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK}" \
  env \
    REPO_ROOT="${REPO_ROOT}" \
    TMPDIR="${JOB_TMP}" \
    TEMP="${JOB_TMP}" \
    TMP="${JOB_TMP}" \
    WANDB_DIR="${WANDB_DIR}" \
    PYTHONPATH="${REPO_ROOT}" \
    HDF5_USE_FILE_LOCKING=FALSE \
  "$PYTHON" run_scripts/launch_multibench_reg.py \
    seed="${seed}" \
    trainer.strategy=auto \
    trainer.default_root_dir="${ROOT_DIR}" \
    trainer.accelerator=gpu \
    trainer.devices=1 \
    data.data_module.dataset="${DATASET}" \
    data.data_module.num_workers=4 \
    +data.data_module.synfonce_k_step="${SYNFONCE_K_STEP}" \
    model="synfonce" \
    model.model.encoder.embed_dim=128 \
    linear_probing.use_sklearn=true \
    linear_probing._target_=evaluation.linear_probe_reg.LinearProbingRegCallback \
    ~linear_probing.fastsearch \
    optim.lr=1e-4 \
    model.model.loss_kwargs.temperature=0.1 \
    model.model.loss_kwargs.mask_lambda=1 \
    model.model.synfonce_temperature=0.1 \
    model.model.lambda_syn="${lambda_syn}" \
    +model.model.encoder.mask_ratio=0.5 \
    +model.model.encoder.num_mask=4 \
    +model.model.loss_kwargs.weights="[1,1,1,1,5]" \
    +synfonce_reference.negative_sampler="random_pairs" \
    +synfonce_reference.k_step="${SYNFONCE_K_STEP}" \
    +synfonce_reference.temperature=0.1 \
    +synfonce_reference.mask_ratio=0.5 \
    +synfonce_reference.num_mask=4 \
    +synfonce_reference.mask_lambda=1 \
    +synfonce_reference.weights="[1,1,1,1,5]" \
    +exp_name="lambda_${lambda_syn}_seed_${seed}"

sleep 10
jobinfo || true
