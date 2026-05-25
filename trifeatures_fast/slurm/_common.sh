#!/bin/bash
# Common setup for trifeatures_fast Slurm jobs on CALMIP-Olympe.
#
# Source-this-file pattern: every sbatch script sources this after the
# #SBATCH directives. Centralised here so we only touch one file when the
# environment shifts (new conda env name, etc.).

set -euo pipefail

export GROUPE="${GROUPE:-$(id -gn)}"

# Drop stale conda env vars from the submitting shell.
for v in CONDA_DEFAULT_ENV CONDA_PREFIX CONDA_PROMPT_MODIFIER CONDA_PYTHON_EXE \
         CONDA_SHLVL CONDA_EXE _CE_M _CE_CONDA; do
  unset "$v" 2>/dev/null || true
done

source /etc/profile.d/modules.sh 2>/dev/null || true
module purge
module load conda/24.11.1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate multimodal

# Re-export everything for steps that respect SLURM_EXPORT_ENV.
export SLURM_EXPORT_ENV=ALL

# Caches on scratch (/tmpdir).
export TMPDIR=/tmpdir/$USER/tmp
export XDG_CACHE_HOME=/tmpdir/$USER/cache/xdg
export TORCH_HOME=/tmpdir/$USER/cache/torch
export HF_HOME=/tmpdir/$USER/cache/huggingface
export PIP_CACHE_DIR=/tmpdir/$USER/cache/pip
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$TORCH_HOME" "$HF_HOME" "$PIP_CACHE_DIR"

# CPU thread limits (less than 18 per CALMIP HPC spec).
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-8}

# Paths that all trifeatures_fast jobs use.
export TRIFEAT_FAST_REPO="${TRIFEAT_FAST_REPO:-/tmpdir/$USER/repos/trifeatures_fast}"
export TRIFEAT_FAST_CACHE="${TRIFEAT_FAST_CACHE:-/tmpdir/$USER/cache/trifeatures_fast}"
export TRIFEAT_FAST_RESULTS="${TRIFEAT_FAST_RESULTS:-/tmpdir/$USER/results/trifeatures_fast}"
export TRIFEAT_ROOT="${TRIFEAT_ROOT:-/tmpdir/$USER/data/trifeatures_3combi}"
mkdir -p "$TRIFEAT_FAST_CACHE" "$TRIFEAT_FAST_RESULTS"
mkdir -p "/tmpdir/$USER/logs/trifeatures_fast"

cd "$TRIFEAT_FAST_REPO"
export PYTHONPATH="$TRIFEAT_FAST_REPO:${PYTHONPATH:-}"
