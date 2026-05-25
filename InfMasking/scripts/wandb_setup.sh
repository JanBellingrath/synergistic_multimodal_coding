#!/bin/bash
# One-time wandb login on the Olympe login node.
#   1. Run this on a login node only (it is interactive).
#   2. Paste your API key when prompted (https://wandb.ai/authorize).
#   3. The key is written to ~/.netrc, which is on /users/$GROUPE/$USER
#      and therefore mounted on compute nodes — no further setup needed.

set -euo pipefail

module purge
module load conda/24.11.1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate multimodal

echo "Logging in to wandb (interactive). Paste your API key when prompted."
wandb login

echo
echo "Verifying credentials..."
python - <<'PY'
import os
import netrc
n = os.path.expanduser("~/.netrc")
try:
    nr = netrc.netrc(n)
    hosts = list(nr.hosts.keys())
    print(f"~/.netrc OK (hosts: {hosts})")
except Exception as e:
    raise SystemExit(f"~/.netrc problem: {e}")

import wandb
print("wandb version:", wandb.__version__)
PY

echo
echo "Done. Suggested env vars for Slurm scripts:"
echo "    export WANDB_PROJECT=infmasking_trifeatures"
echo "    export WANDB_ENTITY=bellingrathjanerik"
