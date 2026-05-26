#!/bin/bash
# Full-node 4xV100 DDP ablation runner for trifeatures_fast.
#
# Allocates one full Volta node (36 cores, 4 GPUs, ~370 GB RAM, CALMIP
# QoS ``volta``) and launches 4 Python processes (one per GPU) via
# ``srun``.  Each process runs the same ``scripts/run_ablation.py``
# cell sequence; the DDP wiring inside ``trifeatures_fast.train.train``
# all-gathers anchor embeddings across ranks for the base loss and
# shards the per-epoch permutation so anchors do not overlap.
#
# Why DDP for the *remaining* cells (L4_img128, L5_img224,
# repro_alexnet)? Those configs OOM at 16 GB single-GPU; running them
# at the original global batch (256) requires per-rank batches of 64
# which fit comfortably on a V100 once the work is split four ways.
# See ``REPRO/OLYMPE_RUNTIME_NOTES.md`` for the size analysis.
#
# Submit examples:
#   sbatch slurm/ablation_ddp.sbatch
#   sbatch --export=CELLS="L4_img128",EPOCHS=50 slurm/ablation_ddp.sbatch
#   sbatch --export=CELLS="L4_img128 L5_img224 repro_alexnet",EPOCHS=50,SKIP_REPRO=0 \
#          slurm/ablation_ddp.sbatch
#
#SBATCH -J trif_ablate_ddp
#SBATCH -N 1
#SBATCH -n 4
#SBATCH --ntasks-per-node=4
#SBATCH --ntasks-per-core=1
#SBATCH --cpus-per-task=9
#SBATCH --gres=gpu:4
#SBATCH --mem=370000
#SBATCH --time=20:00:00
#SBATCH --export=NONE
#SBATCH -o /tmpdir/%u/logs/trifeatures_fast/%x_%j.out
#SBATCH -e /tmpdir/%u/logs/trifeatures_fast/%x_%j.err

source "/tmpdir/$USER/repos/trifeatures_fast/slurm/_common.sh"

# Inputs and outputs (each can be overridden via sbatch --export=).
ASSET="${ASSET:-$TRIFEAT_FAST_CACHE/asset_k64.pt}"
OUT_DIR="${OUT_DIR:-$TRIFEAT_FAST_RESULTS/ablation_ddp_$(date +%Y%m%d_%H%M%S)}"
EPOCHS="${EPOCHS:-50}"
BATCH_SIZE="${BATCH_SIZE:-256}"
SKIP_BASELINE="${SKIP_BASELINE:-1}"   # default: L0 already known from earlier sweep
SKIP_REPRO="${SKIP_REPRO:-0}"
CELLS="${CELLS:-L4_img128 L5_img224 repro_alexnet}"

EXTRA=""
if [[ "$SKIP_BASELINE" != "0" ]]; then EXTRA="$EXTRA --skip-baseline"; fi
if [[ "$SKIP_REPRO"    != "0" ]]; then EXTRA="$EXTRA --skip-repro";    fi
if [[ -n "$CELLS"               ]]; then EXTRA="$EXTRA --cells $CELLS"; fi

mkdir -p "$OUT_DIR"
LOG_FILE="${OUT_DIR}/ablation_ddp.log"

echo "JOBID=$SLURM_JOB_ID"
echo "NODELIST=$SLURM_NODELIST"
hostname
nvidia-smi || true

# DDP rendezvous: every rank needs the same MASTER_ADDR / MASTER_PORT.
export MASTER_ADDR
MASTER_ADDR=$(scontrol show hostname "$SLURM_NODELIST" | head -n1)
export MASTER_PORT=${MASTER_PORT:-29500}
export NCCL_DEBUG=${NCCL_DEBUG:-WARN}
# Do NOT set CUDA_VISIBLE_DEVICES (CALMIP spec): Slurm controls it.

# srun launches one Python process per task (= per GPU).  Each task
# inherits SLURM_PROCID (-> RANK), SLURM_LOCALID (-> LOCAL_RANK), and
# SLURM_NTASKS (-> WORLD_SIZE).  ``--distributed`` tells the cells'
# train() to wrap the model in DDP and turn on the all-gather inside
# the base loss.
srun --kill-on-bad-exit=1 \
     bash -c '
       export RANK=$SLURM_PROCID
       export LOCAL_RANK=$SLURM_LOCALID
       export WORLD_SIZE=$SLURM_NTASKS
       python -u scripts/run_ablation.py \
         --root "'"$TRIFEAT_ROOT"'" \
         --asset "'"$ASSET"'" \
         --out "'"$OUT_DIR"'" \
         --epochs "'"$EPOCHS"'" \
         --batch-size "'"$BATCH_SIZE"'" \
         --distributed '"$EXTRA"'
     ' 2>&1 | tee "$LOG_FILE"

sleep 10
jobinfo || true
