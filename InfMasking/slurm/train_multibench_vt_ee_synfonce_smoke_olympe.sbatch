#!/bin/bash
#SBATCH -J synf_vt_smoke
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=17
#SBATCH --ntasks-per-core=1
#SBATCH --gres=gpu:1
#SBATCH --mem=64000
#SBATCH --time=02:00:00
#SBATCH -o /tmpdir/%u/logs/%x_%j.out
#SBATCH -e /tmpdir/%u/logs/%x_%j.err

set -euo pipefail

module purge
module load conda/24.11.1

export SRUN_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK}
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK}

export REPO_ROOT=/users/p26021/bellingr/InfMasking
JOB_TAG="smoke_${SLURM_JOB_ID:-local}"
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
export HDF5_USE_FILE_LOCKING=FALSE

mkdir -p /tmpdir/$USER/{logs,runs}
mkdir -p "${JOB_TMP}" "${WANDB_DIR}"
mkdir -p /tmpdir/$USER/cache/{xdg,torch,huggingface,wandb}
trap 'rm -rf "${JOB_TMP}" "${WANDB_DIR}"' EXIT

cd "${REPO_ROOT}"

PYTHON=/tmpdir/$USER/conda/envs/multimodal/bin/python
ROOT_DIR=/tmpdir/$USER/runs/synfonce_multibench_vt_ee_smoke
DATASET=visionandtouch
SEED=42
LAMBDA_SYN=0.25

echo "JOBID=$SLURM_JOB_ID"
echo "[smoke] dataset=${DATASET} lambda_syn=${LAMBDA_SYN} seed=${SEED} max_epochs=1"
echo "REPO_ROOT=${REPO_ROOT}"
echo "TMPDIR=${TMPDIR}"
hostname

"$PYTHON" - <<'PY'
import os
import sys
from pathlib import Path

sys.path.insert(0, os.environ["REPO_ROOT"])
from run_scripts.pin_repo_path import pin_repo_path

repo_s = pin_repo_path(os.environ["REPO_ROOT"])
import dataset.multibench as mb
assert Path(mb.__file__).resolve().parent.parent == Path(repo_s).resolve()

from dataset.robotics.multimodal_manipulation import MultimodalManipulationDataset, ProcessForce, ProcessImage
from torchvision.transforms import Compose
import json

repo = Path(repo_s)
with open(repo / "dataset" / "catalog.json") as f:
    root = json.load(f)["visionandtouch"]["path"]
ds = MultimodalManipulationDataset(
    root,
    split="train",
    task="ee_yaw_next",
    modalities=("image", "force"),
    transform=Compose([ProcessForce(32, "force", tanh=True), ProcessImage(128)]),
)
X, y = ds[0]
print(f"[preflight] ok repo={repo_s} dataset={mb.__file__} target={y.shape}")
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
    seed="${SEED}" \
    trainer.max_epochs=1 \
    trainer.strategy=auto \
    trainer.default_root_dir="${ROOT_DIR}" \
    trainer.accelerator=gpu \
    trainer.devices=1 \
    data.data_module.dataset="${DATASET}" \
    data.data_module.num_workers=4 \
    +data.data_module.synfonce_k_step=9 \
    model="synfonce" \
    model.model.encoder.embed_dim=128 \
    linear_probing.use_sklearn=true \
    linear_probing._target_=evaluation.linear_probe_reg.LinearProbingRegCallback \
    ~linear_probing.fastsearch \
    optim.lr=1e-4 \
    model.model.loss_kwargs.temperature=0.1 \
    model.model.loss_kwargs.mask_lambda=1 \
    model.model.synfonce_temperature=0.1 \
    model.model.lambda_syn="${LAMBDA_SYN}" \
    +model.model.encoder.mask_ratio=0.5 \
    +model.model.encoder.num_mask=4 \
    +model.model.loss_kwargs.weights="[1,1,1,1,5]" \
    +synfonce_reference.negative_sampler="random_pairs" \
    +synfonce_reference.k_step=9 \
    +synfonce_reference.temperature=0.1 \
    +synfonce_reference.mask_ratio=0.5 \
    +synfonce_reference.num_mask=4 \
    +synfonce_reference.mask_lambda=1 \
    +synfonce_reference.weights="[1,1,1,1,5]" \
    +exp_name="smoke_lambda_${LAMBDA_SYN}_seed_${SEED}"

echo "[smoke] completed successfully"
jobinfo || true
