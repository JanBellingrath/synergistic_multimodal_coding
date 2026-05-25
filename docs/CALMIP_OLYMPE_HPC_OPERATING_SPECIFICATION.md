# CALMIP Olympe HPC Operating Specification for Code Agents

## Scope

This document defines how a code agent must use the CALMIP **Olympe** HPC system for general computational work: storage, environment setup, Slurm scheduling, GPU use, logging, runtime estimation, and result archiving.

This document is intentionally experiment-independent. Do not add experiment-specific assumptions here.

## Authority hierarchy

When operating on Olympe, use this priority order:

1. Current CALMIP Olympe documentation.
2. Values observed on the live system through `module avail`, `squeue`, `scontrol`, `jobinfo`, `quota`, and `lfs quota`.
3. Project-specific README or environment files.
4. General HPC conventions.

If live system output conflicts with this document, record the conflict and follow the live system.

---

# 1. Olympe system facts

Olympe has three relevant compute-node classes:

| Node type | Hardware | Use |
|---|---:|---|
| Standard CPU node | 36 CPU cores, 192 GB RAM | CPU jobs |
| Volta GPU node | 36 CPU cores, 4 NVIDIA V100 GPUs, 384 GB RAM | GPU jobs |
| Mesca high-memory node | 36 CPU cores, 1536 GB RAM | large-memory CPU jobs |

CALMIP documents 360 standard nodes, 12 Volta GPU nodes, and 2 Mesca nodes. Each standard and GPU node has 36 CPU cores; Volta nodes have 4 NVIDIA V100 GPUs. :contentReference[oaicite:0]{index=0}

Implication for the agent:

- A normal single-GPU deep learning job should request **1 GPU**, **less than 18 CPU cores**, and an explicit memory amount.
- A job using more than 18 cores or more than 2 GPUs is treated as a larger allocation and may reserve exclusive resources.
- Do not request whole nodes unless the code actually uses them.

---

# 2. Login-node policy

## 2.1 Login command

The usual SSH endpoint is:

```bash
ssh -X <username>@olympe.calmip.univ-toulouse.fr
```

From unauthorized networks, CALMIP requires VPN access. CALMIP’s connection page states that after login the user arrives on a front-end/login node, and that all computation or performance testing must use Slurm. ([Calmip][1])

## 2.2 What is allowed on login/front-end nodes

Allowed:

```text
- edit files
- inspect small logs
- submit jobs with sbatch
- check jobs with squeue, scontrol, jobinfo
- transfer files
- compile or install code
- run small tests/debugging checks
- manage archives between /tmpdir and /store
```

Forbidden:

```text
- production training
- long preprocessing
- benchmarking
- heavy CPU or GPU computation
- large-scale data conversion
- anything that should be a Slurm job
```

CALMIP’s front-end page states that login nodes are `olympelogin1`, `olympelogin2`, or `olympelogin3`; file transfer, compilation, installation, small tests, and debugging are allowed, but launching calculations is not. ([Calmip][2])

## 2.3 Agent rule

Before running any command expected to take more than a few minutes or use significant CPU/GPU, the agent must create and submit a Slurm script instead.

---

# 3. Storage model

Olympe has three primary storage spaces.

| Space   | Path                   | Compute-node access | Purpose                                           | Persistence |
| ------- | ---------------------- | ------------------: | ------------------------------------------------- | ----------- |
| Home    | `/users/$GROUPE/$USER` |                 Yes | configs, source code, small scripts               | backed up   |
| Scratch | `/tmpdir/$USER`        |                 Yes | active computation, datasets, checkpoints, caches | temporary   |
| Store   | `/store/$GROUPE/$USER` |                  No | persistent archives and final results             | persistent  |

CALMIP states that `/users` and `/tmpdir` are mounted on front-end and compute nodes, whereas `/store` is mounted only on front-end nodes. ([Calmip][3])

## 3.1 `$GROUPE` detection

The agent must not assume `$GROUPE` is exported. At session start, run:

```bash
echo "USER=$USER"
echo "GROUPE=${GROUPE:-}"
id
id -gn
groups
```

If `$GROUPE` is empty, infer a candidate with:

```bash
export GROUPE="$(id -gn)"
```

Then verify that the expected directories exist:

```bash
ls -ld /users/${GROUPE}/${USER} || true
ls -ld /store/${GROUPE}/${USER} || true
ls -ld /tmpdir/${USER} || true
```

If `/store/${GROUPE}/${USER}` does not exist with the inferred group, inspect `groups` and choose the project group that matches the CALMIP allocation.

## 3.2 `/users/$GROUPE/$USER`

Use home for:

```text
- shell config
- SSH keys
- small helper scripts
- small Slurm templates
- small source-code repos, if they fit
- minimal conda metadata if unavoidable
```

Do not use home for:

```text
- datasets
- checkpoints
- large logs
- HuggingFace/Torch/W&B caches
- many small generated files
- conda package caches
```

CALMIP documents `/users/$GROUPE/$USER` as NFS, 5 GB per user, daily-backed-up, mounted on front-ends and compute nodes, and intended for configuration files and program sources. ([Calmip][3])

Check home quota:

```bash
quota
```

## 3.3 `/tmpdir/$USER`

Use scratch for:

```text
- active code checkouts if the repo is large
- active datasets
- temporary generated datasets
- training outputs
- checkpoints during jobs
- logs during jobs
- library/model caches
- temporary files
```

CALMIP describes `/tmpdir` as a high-capacity, high-performance temporary space suitable for files read or created by calculations and accessible from front-ends, compute nodes, and graphics nodes. ([Calmip][4])

Important properties:

```text
- Path: /tmpdir/$USER
- Type: Lustre scratch
- Shared size: 1.5 PB
- Not backed up
- Files not accessed for 100 days are deleted automatically
```

These properties are listed in CALMIP’s Olympe disk-space table. ([Calmip][3])

Recommended tree:

```bash
mkdir -p /tmpdir/$USER/repos
mkdir -p /tmpdir/$USER/data
mkdir -p /tmpdir/$USER/runs
mkdir -p /tmpdir/$USER/logs
mkdir -p /tmpdir/$USER/cache/xdg
mkdir -p /tmpdir/$USER/cache/torch
mkdir -p /tmpdir/$USER/cache/huggingface
mkdir -p /tmpdir/$USER/cache/wandb
mkdir -p /tmpdir/$USER/tmp
```

Check scratch quota:

```bash
lfs quota -h -u ${USER} /tmpdir
lfs quota -h -g ${GROUPE} /tmpdir
cat /users/${GROUPE}/espace.tmpdir
```

CALMIP gives these commands for inspecting `/tmpdir` usage and group quotas. ([Calmip][5])

Find old files:

```bash
find /tmpdir/${USER} -user ${USER} -type f -atime +100 -ctime +100 -print0
/usr/local/bin/list_my_old_files
```

CALMIP provides both commands for identifying files older than the scratch retention period. ([Calmip][5])

## 3.4 `/store/$GROUPE/$USER`

Use store for:

```text
- compressed final run archives
- final tables and reports
- selected final model checkpoints
- reproducibility notes
- outputs that must survive scratch cleanup
```

Do not use store for:

```text
- active job output
- temporary files
- per-step checkpoints
- caches
- datasets accessed directly by compute jobs
- many small unarchived files
```

CALMIP states that `/store/${GROUPE}/${USER}` is the persistent project storage and is accessible from front-ends, but not from compute or visualization nodes. ([Calmip][6])

Check store usage:

```bash
cat /users/${GROUPE}/espace.store
```

CALMIP recommends checking `/store` usage through this file and archiving outputs to reduce file count. ([Calmip][5])

Agent rule:

```text
A compute job must not read from or write to /store. Stage inputs to /tmpdir before the job. Archive outputs to /store only after the job has finished, from a login/front-end node.
```

---

# 4. Data lifecycle

## 4.1 Standard lifecycle

Use this lifecycle for every project:

```text
1. Put code in /tmpdir/$USER/repos or, if small, /users/$GROUPE/$USER/repos.
2. Put active datasets in /tmpdir/$USER/data.
3. Put active run outputs in /tmpdir/$USER/runs.
4. Put Slurm logs in /tmpdir/$USER/logs.
5. After successful runs, select what matters.
6. Archive selected outputs from /tmpdir to /store on the front-end.
7. Retrieve archives from /store to the local workstation with rsync.
8. Remove unnecessary files from /tmpdir.
```

CALMIP’s lifecycle page gives the same operational model: archive result directories from `/tmpdir` to `/store`, restore archived data back into `/tmpdir`, and retrieve persistent data from `/store` with `rsync`. ([Calmip][7])

## 4.2 Archive result directory

From a login/front-end node:

```bash
export RUN_NAME="example_run"
tar -c --totals -z \
  -C /tmpdir/${USER}/runs \
  -f /store/${GROUPE}/${USER}/${RUN_NAME}.tgz \
  "${RUN_NAME}/"
```

CALMIP’s documented compressed archive pattern is `tar -c --totals -z -C /tmpdir/${USER} -f /store/${GROUPE}/${USER}/archive.tgz dossier_resultat/`. ([Calmip][7])

## 4.3 Archive large datasets without compression

For large datasets where compression wastes time:

```bash
export DATASET_NAME="dataset_name"
tar -c --totals \
  -C /tmpdir/${USER}/data \
  -f /store/${GROUPE}/${USER}/${DATASET_NAME}.tar \
  "${DATASET_NAME}/"
```

CALMIP recommends omitting compression for datasets to optimize transfer time. ([Calmip][7])

## 4.4 Restore archive to scratch

```bash
mkdir -p /tmpdir/${USER}/restored

tar -x --totals -z \
  -C /tmpdir/${USER}/restored \
  -f /store/${GROUPE}/${USER}/example_run.tgz
```

For uncompressed archives:

```bash
mkdir -p /tmpdir/${USER}/data

tar -x --totals \
  -C /tmpdir/${USER}/data \
  -f /store/${GROUPE}/${USER}/dataset_name.tar
```

CALMIP documents both restore patterns. ([Calmip][7])

## 4.5 Retrieve results to local workstation

From the local workstation:

```bash
rsync -a --info=progress2 --partial \
  <username>@olympe.calmip.univ-toulouse.fr:/store/${GROUPE}/${USER}/example_run.tgz \
  ./example_run.tgz
```

For directories:

```bash
rsync -a --info=progress2 --partial \
  <username>@olympe.calmip.univ-toulouse.fr:/store/${GROUPE}/${USER}/reports/ \
  ./reports/
```

CALMIP recommends `rsync -a --info=progress2 --partial` and warns that the trailing slash matters for resumable directory transfers. ([Calmip][7])

---

# 5. Software environments

## 5.1 Module baseline

Every interactive setup session and every Slurm script must start from a clean module state:

```bash
module purge
module list
```

Then load only required modules.

## 5.2 Conda module

CALMIP provides Miniconda and environment templates. Load conda as:

```bash
module purge
module load conda/24.11.1
conda env list
```

CALMIP documents this exact conda loading pattern and states that they install Miniconda plus several typical environments. ([Calmip][8])

## 5.3 Existing Python/PyTorch modules

Before creating a custom environment, inspect available modules:

```bash
module avail python
module avail pytorch
module avail cuda
module avail conda
```

CALMIP documents Python modules such as `python/3.11.3-no-intel`, `python/3.9.5-no-intel`, and `python/3.8.5-no-intel`, and shows cloning them via `conda create -n MyNewEnv --clone ...`. ([Calmip][9])

CALMIP documents PyTorch modules including `pytorch/2.0.1-no-intel`; to clone this environment, they show `module load conda/24.11.1`, then `conda create -n MyNewEnv --clone pytorch-2.0.1-no-intel`. ([Calmip][10])

## 5.4 Environment strategy

Use this decision rule:

```text
If the project can run on CALMIP's existing PyTorch/Python stack:
    clone the CALMIP-provided environment.
Else:
    create a project-specific conda environment from environment.yml.
```

### Option A: clone provided PyTorch environment

```bash
module purge
module load conda/24.11.1
conda create -n my_project_env --clone pytorch-2.0.1-no-intel
conda activate my_project_env
```

### Option B: create from project environment file

```bash
module purge
module load conda/24.11.1
cd /tmpdir/$USER/repos/<project>
conda env create -f environment.yml
conda activate <env_name>
```

If `conda env create` is slow or downloads heavily, prefer running it during a short interactive allocation rather than stressing the login node.

## 5.5 Pip/conda install order

If both conda and pip are needed:

```text
1. Install conda packages first.
2. Install pip packages second.
3. Record pip-only additions in a reproducibility file.
```

Do not randomly upgrade core packages such as PyTorch, CUDA, NumPy, or Lightning unless the project requires it.

## 5.6 Cache policy

Do not allow ML caches to fill `$HOME`.

Add these to Slurm scripts and optionally to project launcher scripts:

```bash
export TMPDIR=/tmpdir/$USER/tmp
export XDG_CACHE_HOME=/tmpdir/$USER/cache/xdg
export TORCH_HOME=/tmpdir/$USER/cache/torch
export HF_HOME=/tmpdir/$USER/cache/huggingface
export TRANSFORMERS_CACHE=/tmpdir/$USER/cache/huggingface/transformers
export WANDB_DIR=/tmpdir/$USER/cache/wandb
export PIP_CACHE_DIR=/tmpdir/$USER/cache/pip
```

After environment creation or large installs, clean caches:

```bash
conda clean -a -y
pip cache purge || true
```

CALMIP warns that conda/pip caches can fill the home directory and documents conda environment management through the conda module. ([Calmip][8])

---

# 6. Slurm scheduling model

Olympe uses Slurm. CALMIP states that job routing depends on requested resources such as memory, CPU count, and time limit, and that queues are called QOS. ([Calmip][11])

## 6.1 Queue/QOS thresholds

Important Olympe QOS classes:

| QOS      |  Cores | Nodes | GPUs | Max walltime | Jobs/user |         RAM | Partition |
| -------- | -----: | ----: | ---: | -----------: | --------: | ----------: | --------- |
| `mono`   |    <18 |     1 |    0 |         400h |     3 max |   96 GB max | Shared    |
| `nœud`   |     36 |     1 |    0 |         250h |     2 max |      180 GB | Exclusive |
| `mesca`  |   1–18 |     1 |    0 |         100h |     1 max |  740 GB max | mesca     |
| `voltam` |   1–18 |     1 |  1–2 |         100h |     4 max |  180 GB max | volta     |
| `volta`  | 18–396 |   1–6 | 1–44 |         100h |     2 max | 370 GB/node | volta     |

This table is taken from CALMIP’s Olympe queue organization page; CALMIP notes that values may evolve with system operation. ([Calmip][11])

## 6.2 CPU routing

Use `mono`-style resources for small CPU jobs:

```text
<18 cores, <96 GB RAM, 0 GPUs, 1 node
```

CALMIP states that CPU jobs below 18 cores and below 96 GB RAM on one node are shared through QOS `mono`; jobs above 18 cores receive full nodes. ([Calmip][11])

## 6.3 GPU routing

Use `voltam`-style resources for normal single-GPU or two-GPU jobs:

```text
1–18 cores, 1 node, 1–2 GPUs, <=180 GB RAM
```

CALMIP states that GPU jobs with less than 18 cores, less than 96 GB RAM on one node, and fewer than 2 GPUs are shared through QOS `voltam`; jobs with more than 18 cores and/or more than 2 GPUs receive exclusive Volta resources. ([Calmip][11])

Practical agent rule:

```text
For most ML jobs, default to:
- 1 node
- 1 GPU
- 9 CPU tasks or 1 task with 8–16 CPUs, depending on framework
- explicit memory below 96 GB if possible
- walltime estimated empirically
```

## 6.4 Memory request is mandatory

Every Slurm job must specify `--mem`.

CALMIP explicitly warns that for GPU jobs, if memory is not specified, Slurm assigns the full node memory, which reserves the full node and therefore all 4 GPUs even when only one GPU was explicitly requested. ([Calmip][12])

Use:

```bash
#SBATCH --mem=64000
```

or:

```bash
#SBATCH --mem=20G
```

Prefer MB for consistency with CALMIP examples.

## 6.5 Walltime matters

Every Slurm job must specify `--time`.

CALMIP states that `time` is optional but important, because correct runtime estimates improve the chance that the job runs sooner. ([Calmip][12])

Use:

```bash
#SBATCH --time=HH:MM:SS
```

or:

```bash
#SBATCH --time=D-HH:MM:SS
```

---

# 7. Accounting/resource-cost model

For GPU jobs in shared Volta mode, CALMIP accounts usage as:

```text
GPU_count × 33 × used_walltime
```

The coefficient `33` converts GPU hours into normalized CPU hours. ([Calmip][13])

For exclusive CPU nodes above 18 cores, accounting is:

```text
node_count × 36 cores × used_walltime
```

CALMIP documents this formula for reservations above 18 cores. ([Calmip][13])

Agent implication:

```text
Request only the GPUs, cores, RAM, and walltime actually needed. Over-requesting increases queue time and allocation cost.
```

---

# 8. Core Slurm commands

Submit:

```bash
sbatch job.sbatch
```

Check own jobs:

```bash
squeue -u $USER
```

Check all running jobs:

```bash
squeue -t RUNNING
```

Inspect a job:

```bash
scontrol show job $JOBID
```

Cancel:

```bash
scancel $JOBID
```

CALMIP documents these commands for launching, monitoring, inspecting, and stopping Olympe jobs. ([Calmip][14])

For detailed postmortem information:

```bash
jobinfo <jobid>
```

CALMIP recommends `jobinfo <jobid>` and says it can be used at the end of an `sbatch` script to provide useful support/debugging information. ([Calmip][15])

At the end of every Slurm script, include:

```bash
sleep 10
jobinfo || true
```

The sleep is useful because accounting information can lag slightly at job end.

---

# 9. Interactive allocations

Use interactive allocations only for debugging, smoke tests, GPU visibility checks, and environment validation.

## 9.1 CPU interactive

```bash
salloc -N 1 -n 5 --ntasks-per-node=5 --ntasks-per-core=1 --mem=10000 --time=01:00:00
squeue -u $USER
ssh $SLURM_NODELIST
```

## 9.2 GPU interactive

```bash
salloc -N 1 -n 9 --ntasks-per-node=9 --ntasks-per-core=1 \
  --gres=gpu:1 --mem=20000 --time=01:00:00

squeue -u $USER
ssh $SLURM_NODELIST
```

CALMIP’s GPU reservation example uses one node, nine compute cores/tasks, `--gres=gpu:1`, 20 GB memory, and one hour. ([Calmip][12])

Critical rule:

```text
After salloc, the agent must SSH to $SLURM_NODELIST before running computations.
```

CALMIP explicitly warns that after `salloc`, the user is not automatically connected to the allocated node; if commands are launched immediately, they run on the front-end. ([Calmip][16])

End interactive allocation:

```bash
exit
scancel $SLURM_JOBID
```

---

# 10. GPU rules

## 10.1 Do not set `CUDA_VISIBLE_DEVICES`

Never do this in user scripts:

```bash
export CUDA_VISIBLE_DEVICES=...
```

CALMIP explicitly states that `CUDA_VISIBLE_DEVICES` is set by Slurm and must not be modified by the user or application. ([Calmip][12])

## 10.2 Check GPU visibility inside jobs

Include this diagnostic in GPU preflight jobs:

```bash
nvidia-smi

python - <<'PY'
import os
print("CUDA_VISIBLE_DEVICES:", os.environ.get("CUDA_VISIBLE_DEVICES"))
try:
    import torch
    print("torch:", torch.__version__)
    print("cuda available:", torch.cuda.is_available())
    print("cuda device count:", torch.cuda.device_count())
    if torch.cuda.is_available():
        print("device 0:", torch.cuda.get_device_name(0))
except Exception as e:
    print("torch check failed:", repr(e))
PY
```

## 10.3 Single-GPU default

For ordinary deep learning scripts:

```bash
#SBATCH -N 1
#SBATCH -n 9
#SBATCH --ntasks-per-node=9
#SBATCH --ntasks-per-core=1
#SBATCH --gres=gpu:1
#SBATCH --mem=64000
#SBATCH --time=...
```

This follows CALMIP’s one-GPU pattern and avoids accidental full-node reservation. ([Calmip][12])

## 10.4 Multi-GPU jobs

Only request multiple GPUs if the code actually launches distributed training.

For 4 GPUs on one node:

```bash
#SBATCH -N 1
#SBATCH -n 36
#SBATCH --ntasks-per-node=36
#SBATCH --ntasks-per-core=1
#SBATCH --gres=gpu:4
#SBATCH --mem=370000
#SBATCH --time=...
```

CALMIP’s multi-GPU example uses full Volta nodes with 36 tasks per node and `--gres=gpu:4` per node. ([Calmip][12])

The agent must verify that the training command uses one of:

```text
- torchrun
- PyTorch Lightning DDP
- MPI-aware launcher
- another explicit multi-GPU mechanism
```

Do not request multiple GPUs for a program that only sees or uses one GPU.

---

# 11. Slurm script templates

## 11.1 CPU template: small sequential or multithreaded job

Use for CPU-only Python scripts, preprocessing, or analysis.

```bash
#!/bin/bash
#SBATCH -J cpu_job
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=5
#SBATCH --threads-per-core=1
#SBATCH --mem=10000
#SBATCH --time=01:00:00
#SBATCH -o /tmpdir/%u/logs/%x_%j.out
#SBATCH -e /tmpdir/%u/logs/%x_%j.err

set -euo pipefail

module purge
module load conda/24.11.1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate my_env

export SRUN_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK}
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK}

export TMPDIR=/tmpdir/$USER/tmp
export XDG_CACHE_HOME=/tmpdir/$USER/cache/xdg
mkdir -p /tmpdir/$USER/{logs,tmp,cache,runs}

cd /tmpdir/$USER/repos/my_project

echo "JOBID=$SLURM_JOB_ID"
echo "NODELIST=$SLURM_NODELIST"
hostname
module list || true
python --version

srun python script.py --output_dir /tmpdir/$USER/runs/${SLURM_JOB_NAME}_${SLURM_JOB_ID}

sleep 10
jobinfo || true
```

CALMIP’s less-than-18-core page shows both MPI-style and multithreaded examples and explicitly sets `SRUN_CPUS_PER_TASK` and `OMP_NUM_THREADS` for multithreaded jobs. ([Calmip][17])

## 11.2 GPU template: standard single-GPU job

```bash
#!/bin/bash
#SBATCH -J gpu_job
#SBATCH -N 1
#SBATCH -n 9
#SBATCH --ntasks-per-node=9
#SBATCH --ntasks-per-core=1
#SBATCH --gres=gpu:1
#SBATCH --mem=64000
#SBATCH --time=12:00:00
#SBATCH -o /tmpdir/%u/logs/%x_%j.out
#SBATCH -e /tmpdir/%u/logs/%x_%j.err

set -euo pipefail

module purge
module load conda/24.11.1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate my_env

export OMP_NUM_THREADS=9
export MKL_NUM_THREADS=9
export TMPDIR=/tmpdir/$USER/tmp
export XDG_CACHE_HOME=/tmpdir/$USER/cache/xdg
export TORCH_HOME=/tmpdir/$USER/cache/torch
export HF_HOME=/tmpdir/$USER/cache/huggingface
export TRANSFORMERS_CACHE=/tmpdir/$USER/cache/huggingface/transformers
export WANDB_DIR=/tmpdir/$USER/cache/wandb

mkdir -p /tmpdir/$USER/{logs,tmp,runs}
mkdir -p /tmpdir/$USER/cache/{xdg,torch,huggingface,wandb}

cd /tmpdir/$USER/repos/my_project

echo "JOBID=$SLURM_JOB_ID"
echo "NODELIST=$SLURM_NODELIST"
hostname
module list || true
python --version
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi

RUN_DIR=/tmpdir/$USER/runs/${SLURM_JOB_NAME}_${SLURM_JOB_ID}
mkdir -p "$RUN_DIR"

srun python train.py --output_dir "$RUN_DIR"

sleep 10
jobinfo || true
```

## 11.3 Job-array template

Use for independent repeated runs.

```bash
#!/bin/bash
#SBATCH -J array_job
#SBATCH -N 1
#SBATCH -n 9
#SBATCH --ntasks-per-node=9
#SBATCH --ntasks-per-core=1
#SBATCH --gres=gpu:1
#SBATCH --mem=64000
#SBATCH --time=12:00:00
#SBATCH --array=0-9%2
#SBATCH -o /tmpdir/%u/logs/%x_%A_%a.out
#SBATCH -e /tmpdir/%u/logs/%x_%A_%a.err

set -euo pipefail

module purge
module load conda/24.11.1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate my_env

export TMPDIR=/tmpdir/$USER/tmp
export XDG_CACHE_HOME=/tmpdir/$USER/cache/xdg
export TORCH_HOME=/tmpdir/$USER/cache/torch
mkdir -p /tmpdir/$USER/{logs,tmp,runs,cache}

cd /tmpdir/$USER/repos/my_project

TASK_ID=${SLURM_ARRAY_TASK_ID}
RUN_DIR=/tmpdir/$USER/runs/${SLURM_JOB_NAME}_${SLURM_ARRAY_JOB_ID}_${TASK_ID}
mkdir -p "$RUN_DIR"

echo "ARRAY_JOB_ID=$SLURM_ARRAY_JOB_ID"
echo "ARRAY_TASK_ID=$SLURM_ARRAY_TASK_ID"
echo "RUN_DIR=$RUN_DIR"
nvidia-smi

srun python run_one.py --task_id "$TASK_ID" --output_dir "$RUN_DIR"

sleep 10
jobinfo || true
```

Rules for arrays:

```text
- Use arrays only for independent runs.
- Use %N throttling to avoid submitting too many simultaneous jobs.
- Each array task must write to a unique output directory.
- Never let array tasks share a checkpoint directory.
```

---

# 12. Runtime estimation protocol

The agent must not request large production walltimes from guesses.

## 12.1 Calibration procedure

For a new workload:

```text
1. Run a tiny functional smoke test.
2. Run a short calibration job.
3. Inspect used walltime and memory with jobinfo.
4. Estimate full runtime.
5. Submit production job with 20–30% margin.
```

## 12.2 Recommended empirical estimator

For epoch-based ML:

```text
T_startup ≈ T_1_epoch
T_epoch_steady ≈ (T_5_epoch - T_1_epoch) / 4
T_full ≈ T_startup + (N_epochs - 1) × T_epoch_steady
T_request ≈ 1.25 × T_full
```

For step-based ML:

```text
T_step_steady ≈ measured_seconds / measured_steps
T_full ≈ T_startup + remaining_steps × T_step_steady
T_request ≈ 1.25 × T_full
```

For data preprocessing:

```text
T_per_item ≈ measured_seconds / measured_items
T_full ≈ T_per_item × total_items
T_request ≈ 1.25 × T_full
```

## 12.3 Calibration resources

The calibration job should request the same resource class as production, but shorter walltime. For a future one-GPU production job:

```bash
#SBATCH --gres=gpu:1
#SBATCH -n 9
#SBATCH --mem=<same_or_slightly_lower_than_expected>
#SBATCH --time=01:00:00
```

## 12.4 What to record

Every calibration run must produce a small report:

```text
- date/time
- hostname
- Slurm job id
- node list
- requested time
- used walltime
- requested memory
- max memory used from jobinfo
- GPU model from nvidia-smi
- software environment
- git commit
- command line
- estimated full runtime
- recommended production walltime
```

`jobinfo` is the preferred Olympe-specific postmortem tool and reports reserved walltime, used walltime, CPU time, and related job information. ([Calmip][15])

---

# 13. Monitoring and diagnostics

## 13.1 During job

```bash
squeue -u $USER
scontrol show job $JOBID
```

CALMIP documents `squeue -u $USER` for job status and `scontrol show job $JOBID` for detailed state, runtime, time limit, submit time, start time, and node list. ([Calmip][14])

## 13.2 After job

```bash
jobinfo <jobid>
```

Also inspect logs:

```bash
less /tmpdir/$USER/logs/<jobname>_<jobid>.out
less /tmpdir/$USER/logs/<jobname>_<jobid>.err
```

## 13.3 Standard failure classification

On failure, classify the failure before patching code:

| Symptom                      | Likely cause                                                | First action                        |
| ---------------------------- | ----------------------------------------------------------- | ----------------------------------- |
| Job never starts             | resource request too large, QOS limit, maintenance          | `scontrol show job $JOBID`          |
| `OUT_OF_MEMORY` or killed    | RAM too low                                                 | increase `--mem`, reduce batch size |
| CUDA OOM                     | GPU memory too low                                          | reduce batch size/model size        |
| Cannot see GPU               | wrong job type, missing GPU request, env issue              | verify `--gres=gpu:1`, `nvidia-smi` |
| `/store` path missing in job | job ran on compute node                                     | stage data to `/tmpdir`             |
| Home quota exceeded          | caches/checkpoints in home                                  | move caches to `/tmpdir`, clean     |
| Import error                 | missing env package                                         | install minimal package, record     |
| Timeout                      | walltime underestimated                                     | recalibrate and resubmit            |
| Runs on login node           | forgot `ssh $SLURM_NODELIST` after `salloc` or ran directly | stop and use Slurm correctly        |

---

# 14. Preflight scripts

## 14.1 Directory bootstrap

Run on front-end:

```bash
#!/bin/bash
set -euo pipefail

export GROUPE="${GROUPE:-$(id -gn)}"

mkdir -p /tmpdir/$USER/repos
mkdir -p /tmpdir/$USER/data
mkdir -p /tmpdir/$USER/runs
mkdir -p /tmpdir/$USER/logs
mkdir -p /tmpdir/$USER/tmp
mkdir -p /tmpdir/$USER/cache/{xdg,torch,huggingface,wandb,pip}

mkdir -p /store/${GROUPE}/${USER}/archives
mkdir -p /store/${GROUPE}/${USER}/reports

echo "USER=$USER"
echo "GROUPE=$GROUPE"
echo "HOME=$HOME"
echo "TMPDIR=/tmpdir/$USER"
echo "STORE=/store/${GROUPE}/${USER}"

quota || true
lfs quota -h -u ${USER} /tmpdir || true
cat /users/${GROUPE}/espace.tmpdir || true
cat /users/${GROUPE}/espace.store || true
```

## 14.2 GPU preflight job

```bash
#!/bin/bash
#SBATCH -J preflight_gpu
#SBATCH -N 1
#SBATCH -n 9
#SBATCH --ntasks-per-node=9
#SBATCH --ntasks-per-core=1
#SBATCH --gres=gpu:1
#SBATCH --mem=20000
#SBATCH --time=00:20:00
#SBATCH -o /tmpdir/%u/logs/%x_%j.out
#SBATCH -e /tmpdir/%u/logs/%x_%j.err

set -euo pipefail

module purge
module load conda/24.11.1
source "$(conda info --base)/etc/profile.d/conda.sh"

echo "JOBID=$SLURM_JOB_ID"
echo "NODELIST=$SLURM_NODELIST"
hostname
module list || true

echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi || true

conda env list || true

python - <<'PY'
import os, sys
print("python:", sys.version)
print("CUDA_VISIBLE_DEVICES:", os.environ.get("CUDA_VISIBLE_DEVICES"))
try:
    import torch
    print("torch:", torch.__version__)
    print("cuda available:", torch.cuda.is_available())
    print("cuda count:", torch.cuda.device_count())
    if torch.cuda.is_available():
        print("device 0:", torch.cuda.get_device_name(0))
except Exception as e:
    print("torch check failed:", repr(e))
PY

sleep 10
jobinfo || true
```

Submit:

```bash
sbatch preflight_gpu.sbatch
squeue -u $USER
```

---

# 15. Reproducibility files

For each project, create:

```text
REPRO/
  OLYMPE_SYSTEM.md
  ENVIRONMENT.md
  COMMANDS.md
  JOBS.tsv
  FAILURES.md
  PATCHES.md
```

## 15.1 `OLYMPE_SYSTEM.md`

Include:

```text
- date
- hostname
- login node
- $USER
- $GROUPE
- output of module avail for relevant modules
- storage paths used
```

## 15.2 `ENVIRONMENT.md`

Include:

```text
- conda module version
- environment creation command
- conda env export --from-history
- pip freeze, if pip was used
- CUDA/PyTorch versions
```

## 15.3 `COMMANDS.md`

Include exact commands used for:

```text
- setup
- smoke tests
- calibration
- production jobs
- evaluation
- archiving
```

## 15.4 `JOBS.tsv`

Columns:

```text
job_id
job_name
date
git_commit
command
nodes
ntasks
cpus_per_task
gpus
mem
requested_time
used_walltime
max_mem
state
output_dir
archive_path
```

## 15.5 `FAILURES.md`

For each failure:

```text
- job id
- symptom
- probable cause
- evidence
- minimal fix
- whether scientific code changed
```

## 15.6 `PATCHES.md`

Record:

```text
- file changed
- reason
- diff summary
- whether change is operational or scientific
```

Rule:

```text
Operational patches are allowed when necessary. Scientific/model-code patches require explicit approval unless the user already requested debugging of that code.
```

---

# 16. Project setup workflow

For a new project, the agent must follow this sequence.

## Step 1: Identify machine and variables

```bash
hostname
echo "USER=$USER"
echo "GROUPE=${GROUPE:-}"
id
groups
echo "HOME=$HOME"
ls -ld /tmpdir/$USER || true
ls -ld /store/${GROUPE:-$(id -gn)}/$USER || true
```

## Step 2: Create directory tree

```bash
export GROUPE="${GROUPE:-$(id -gn)}"

mkdir -p /tmpdir/$USER/{repos,data,runs,logs,tmp}
mkdir -p /tmpdir/$USER/cache/{xdg,torch,huggingface,wandb,pip}
mkdir -p /store/${GROUPE}/${USER}/{archives,reports}
```

## Step 3: Put code in scratch

Preferred:

```bash
cd /tmpdir/$USER/repos
git clone <repo_url>
cd <repo_name>
git rev-parse HEAD
```

Alternative for small stable code:

```bash
mkdir -p /users/${GROUPE}/${USER}/repos
cd /users/${GROUPE}/${USER}/repos
git clone <repo_url>
```

If the repo writes outputs relative to itself, prefer `/tmpdir` so it does not fill home.

## Step 4: Create or activate environment

```bash
module purge
module load conda/24.11.1
conda env list
```

Then choose clone or custom environment.

## Step 5: Run preflight

Submit a GPU or CPU preflight job depending on project type.

## Step 6: Run smoke test

Use the same resource class as production but tiny workload.

## Step 7: Run calibration

Measure walltime and memory.

## Step 8: Submit production

Use empirically estimated walltime and explicit memory.

## Step 9: Archive selected outputs

From front-end only.

## Step 10: Clean scratch

Remove unnecessary intermediate files.

---

# 17. Agent decision rules

## 17.1 Where to put things

| Item                      | Location                               |
| ------------------------- | -------------------------------------- |
| `.bashrc`, SSH config     | `/users/$GROUPE/$USER`                 |
| Small Slurm templates     | `/users/$GROUPE/$USER/slurm_templates` |
| Large repo                | `/tmpdir/$USER/repos`                  |
| Active dataset            | `/tmpdir/$USER/data`                   |
| Active checkpoints        | `/tmpdir/$USER/runs`                   |
| Slurm logs                | `/tmpdir/$USER/logs`                   |
| Torch/HF/W&B caches       | `/tmpdir/$USER/cache`                  |
| Final archive             | `/store/$GROUPE/$USER/archives`        |
| Final CSV/Markdown report | `/store/$GROUPE/$USER/reports`         |

## 17.2 How much to request

Default choices:

| Workload                         | Slurm resources                                                |
| -------------------------------- | -------------------------------------------------------------- |
| Small CPU script                 | `-N 1 -n 1 --cpus-per-task=1–5 --mem=4–16G`                    |
| CPU preprocessing, multithreaded | `-N 1 -n 1 --cpus-per-task=5–18 --mem=<measured>`              |
| Single-GPU ML                    | `-N 1 -n 9 --gres=gpu:1 --mem=20–96G`                          |
| Two-GPU ML                       | `-N 1 -n 18 --gres=gpu:2 --mem=<measured, <=180G if possible>` |
| Full-node GPU                    | `-N 1 -n 36 --gres=gpu:4 --mem=370G`                           |
| High-memory CPU                  | Mesca, only if normal nodes cannot fit                         |

Do not exceed `voltam` thresholds unless necessary.

## 17.3 When to use interactive allocation

Use interactive allocation for:

```text
- package import debugging
- GPU visibility test
- tiny forward pass
- checking data paths
- verifying conda environment
```

Do not use interactive allocation for:

```text
- full training
- multi-hour jobs
- large parameter sweeps
```

## 17.4 When to contact support

First ask me before contacting support. Always. This is important.

---

# 18. Hard prohibitions

The agent must never:

```text
- run production computation on login/front-end nodes
- write compute-job outputs directly to /store
- assume /store exists on compute nodes
- omit --mem from Slurm scripts
- omit --time from production Slurm scripts
- manually set CUDA_VISIBLE_DEVICES
- use /users for datasets, checkpoints, or caches
- let multiple array jobs write to one output directory
- request 4 GPUs unless the code is verified to use 4 GPUs
- leave important results only in /tmpdir
- modify scientific code to fix an operational HPC issue without recording it
```

These prohibitions follow from CALMIP’s documented front-end, storage, GPU reservation, and Slurm behavior: computation must go through Slurm, `/store` is front-end only, GPU jobs require explicit memory to avoid accidental full-node allocation, and `CUDA_VISIBLE_DEVICES` is controlled by Slurm. ([Calmip][1])

---

# 19. Minimal command reference

```bash
# login
ssh -X <username>@olympe.calmip.univ-toulouse.fr

# load conda
module purge
module load conda/24.11.1
conda env list

# submit job
sbatch job.sbatch

# monitor jobs
squeue -u $USER
scontrol show job $JOBID

# cancel job
scancel $JOBID

# inspect completed job
jobinfo <jobid>

# quotas
quota
lfs quota -h -u ${USER} /tmpdir
lfs quota -h -g ${GROUPE} /tmpdir
cat /users/${GROUPE}/espace.tmpdir
cat /users/${GROUPE}/espace.store

# archive result
tar -c --totals -z \
  -C /tmpdir/${USER}/runs \
  -f /store/${GROUPE}/${USER}/archives/run_name.tgz \
  run_name/

# retrieve from local workstation
rsync -a --info=progress2 --partial \
  <username>@olympe.calmip.univ-toulouse.fr:/store/${GROUPE}/${USER}/archives/run_name.tgz \
  ./run_name.tgz
```

---

# 20. Final operating principle

Use `/tmpdir` as the active filesystem, `/store` as the persistent archive, Slurm as the only mechanism for computation, and empirical calibration as the basis for resource requests. The agent should treat resource requests as part of the experiment design: they must be explicit, measured, reproducible, and minimal.

The most important corrections relative to a generic HPC workflow are: **do not use `/store` from jobs**, **always set `--mem`**, **do not change `CUDA_VISIBLE_DEVICES`**, and **after `salloc`, SSH into `$SLURM_NODELIST` before running anything**.
::contentReference[oaicite:40]{index=40}

[1]: https://www.calmip.univ-toulouse.fr/espace-utilisateurs/doc-technique-olympe/se-connecter?utm_source=chatgpt.com "Se connecter | Calmip"
[2]: https://www.calmip.univ-toulouse.fr/espace-utilisateurs/doc-technique-olympe/lancer-un-calcul/la-frontale-de-connexion?utm_source=chatgpt.com "La frontale de connexion | Calmip"
[3]: https://www.calmip.univ-toulouse.fr/espace-utilisateurs/doc-technique-olympe/lespace-disque "L’espace-disque | Calmip"
[4]: https://www.calmip.univ-toulouse.fr/espace-utilisateurs/doc-technique-olympe/lespace-disque/lespace-disque-tmpdir "L’espace-disque /tmpdir | Calmip"
[5]: https://www.calmip.univ-toulouse.fr/espace-utilisateurs/doc-technique-olympe/lespace-disque/comment-gerer-ses-espaces-de-stockage "Comment gérer ses espaces de stockage | Calmip"
[6]: https://www.calmip.univ-toulouse.fr/espace-utilisateurs/doc-technique-olympe/lespace-disque/lespace-disque/store "L’espace-disque /store | Calmip"
[7]: https://www.calmip.univ-toulouse.fr/espace-utilisateurs/doc-technique-olympe/lespace-disque/le-cycle-de-vie-de-la-donnee-sur-olympe "Le cycle de vie de la donnée sur Olympe | Calmip"
[8]: https://www.calmip.univ-toulouse.fr/espace-utilisateurs/doc-technique-olympe/les-logiciels-installes/conda "conda | Calmip"
[9]: https://www.calmip.univ-toulouse.fr/espace-utilisateurs/doc-technique-olympe/les-logiciels-installes/python "python | Calmip"
[10]: https://www.calmip.univ-toulouse.fr/espace-utilisateurs/doc-technique-olympe/les-logiciels-installes/pytorch "pytorch | Calmip"
[11]: https://www.calmip.univ-toulouse.fr/espace-utilisateurs/doc-technique-olympe/lancer-un-calcul/organisation-des-files-dattente "Organisation des files d’attente | Calmip"
[12]: https://www.calmip.univ-toulouse.fr/espace-utilisateurs/doc-technique-olympe/lancer-un-calcul/reservation-des-noeuds-gpu "Réservation des noeuds GPU | Calmip"
[13]: https://www.calmip.univ-toulouse.fr/node/1016 "L’accounting | Calmip"
[14]: https://www.calmip.univ-toulouse.fr/espace-utilisateurs/doc-technique-olympe/lancer-un-calcul-sur-olympe/pour-lancer-et-suivre-ses-calculs-sur-olympe "Pour lancer et suivre ses calculs sur Olympe | Calmip"
[15]: https://www.calmip.univ-toulouse.fr/espace-utilisateurs/doc-technique-olympe/lancer-un-calcul/obtenir-des-informations-sur-un-job "Obtenir des informations sur un job | Calmip"
[16]: https://www.calmip.univ-toulouse.fr/node/1008 "Réservation interactive en batch | Calmip"
[17]: https://www.calmip.univ-toulouse.fr/espace-utilisateurs/doc-technique-olympe/lancer-un-calcul/script-slurm-pour-une-reservation-de-moins-de-18-coeurs "Script SLURM pour une réservation de MOINS de 18 cœurs | Calmip"
