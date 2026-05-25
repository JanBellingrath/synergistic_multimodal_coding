#!/bin/bash
#SBATCH -J synf_sum
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --mem=4000
#SBATCH --time=00:10:00
#SBATCH --export=NONE
#SBATCH -o /tmpdir/%u/logs/infmasking_trifeatures/%x_%j.out
#SBATCH -e /tmpdir/%u/logs/infmasking_trifeatures/%x_%j.err

# Read eval logs and write CSVs/MD comparing SynfoNCE vs baseline.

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

REPO_DIR=/tmpdir/$USER/repos/InfMasking
cd "$REPO_DIR"

echo "JOB_ID=${SLURM_JOB_ID}"
hostname
python --version

PYBIN="$(command -v python)"
srun -n 1 --export=ALL "${PYBIN}" scripts/summarize_trifeatures_synfonce.py

sleep 5
jobinfo || true
