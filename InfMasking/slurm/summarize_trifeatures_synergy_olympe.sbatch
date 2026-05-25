#!/bin/bash
#SBATCH -J tri_sum
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --mem=4000
#SBATCH --time=00:10:00
#SBATCH --export=NONE
#SBATCH -o /tmpdir/%u/logs/infmasking_trifeatures/%x_%j.out
#SBATCH -e /tmpdir/%u/logs/infmasking_trifeatures/%x_%j.err

set -euo pipefail

for v in CONDA_DEFAULT_ENV CONDA_PREFIX CONDA_PROMPT_MODIFIER CONDA_PYTHON_EXE CONDA_SHLVL CONDA_EXE _CE_M _CE_CONDA; do
  unset "$v" 2>/dev/null || true
done

source /etc/profile.d/modules.sh 2>/dev/null || true
module purge
module load conda/24.11.1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate multimodal

export SLURM_EXPORT_ENV=ALL

cd /tmpdir/$USER/repos/InfMasking
python scripts/summarize_trifeatures_synergy.py

# also push any remaining offline wandb runs (login/data nodes have internet
# but compute jobs do not, so we sync from the front-end shell instead).
# This step runs on a compute node and will gracefully no-op if it cannot
# reach api.wandb.ai.
WANDB_ROOT=/tmpdir/$USER/cache/wandb/wandb
if compgen -G "$WANDB_ROOT/offline-run-*" > /dev/null; then
  for d in "$WANDB_ROOT"/offline-run-*; do
    timeout 60 wandb sync "$d" 2>&1 | tail -5 || true
  done
fi
