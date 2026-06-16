#!/bin/bash
#SBATCH -J eval_mosi_ddp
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
export TMPDIR=/tmpdir/$USER/tmp
export XDG_CACHE_HOME=/tmpdir/$USER/cache/xdg
export TORCH_HOME=/tmpdir/$USER/cache/torch
export HF_HOME=/tmpdir/$USER/cache/huggingface
export TRANSFORMERS_CACHE=/tmpdir/$USER/cache/huggingface/transformers
export WANDB_DIR=/tmpdir/$USER/cache/wandb

mkdir -p /tmpdir/$USER/{logs,tmp,runs,results}
mkdir -p /tmpdir/$USER/cache/{xdg,torch,huggingface,wandb}

cd /users/p26021/bellingr/InfMasking

PYTHON=/tmpdir/$USER/conda/envs/multimodal/bin/python
RUN_DIR=/tmpdir/$USER/runs/infmasking_multibench_mosi_seed42_ddp_repro/InfMasking/mosi/seed_42_ddp
RESULT_DIR=/tmpdir/$USER/results/multibench_repro_gap/mosi_seed42_ddp
OUTPUT_ROOT=/tmpdir/$USER/runs/multibench_repro_gap_eval/mosi_seed42_ddp
mkdir -p "$RESULT_DIR"

echo "JOBID=$SLURM_JOB_ID"
echo "NODELIST=$SLURM_NODELIST"
echo "RUN_DIR=$RUN_DIR"
hostname
module list || true
"$PYTHON" --version
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi || true

CKPT=$("$PYTHON" - "$RUN_DIR" <<'PY'
import re
import sys
from pathlib import Path

run_dir = Path(sys.argv[1])
ckpts = list(run_dir.glob("logs/version_*/checkpoints/*.ckpt"))
if not ckpts:
    raise SystemExit(f"no checkpoints found under {run_dir}")

def acc(path):
    match = re.search(r"acc1=([0-9.]+)\.ckpt$", path.name)
    return float(match.group(1)) if match else float("-inf")

print(max(ckpts, key=acc))
PY
)

echo "CKPT=$CKPT"

srun --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK}" \
  "$PYTHON" main_multibench.py \
  seed=42 \
  mode=test \
  trainer.strategy=auto \
  trainer.default_root_dir="${OUTPUT_ROOT}" \
  trainer.accelerator=gpu \
  trainer.devices=1 \
  data.data_module.dataset=mosi \
  model=infmasking \
  optim.lr=1e-3 \
  model.model.loss_kwargs.temperature=0.1 \
  model.model.loss_kwargs.mask_lambda=0.25 \
  +model.model.encoder.mask_ratio=0.8 \
  +model.model.encoder.num_mask=5 \
  "+ckpt_path='${CKPT}'" \
  +exp_name=infmasking_mosi_seed42_ddp 2>&1 | tee "$RESULT_DIR/test.log"

"$PYTHON" - "$CKPT" "$RESULT_DIR/test.log" "$RESULT_DIR/results.tsv" <<'PY'
import re
import sys
from pathlib import Path

ckpt = sys.argv[1]
log_path = Path(sys.argv[2])
out_path = Path(sys.argv[3])
text = log_path.read_text(errors="ignore")
val = re.search(r"acc1=([0-9.]+)\.ckpt$", ckpt)
probe = re.findall(r"Linear probe \(mosi\): acc1=([0-9.]+)\s+acc5=([0-9.]+)\s+roc_auc=([0-9.]+)", text)
if not probe:
    raise SystemExit("could not parse test Linear probe line")
test_acc1, test_acc5, test_auc = probe[-1]
out_path.write_text(
    "model\tdataset\tseed\tval_acc1\ttest_acc1\ttest_acc5\ttest_roc_auc\tckpt_path\tlog_path\n"
    + "\t".join([
        "infmasking_ddp",
        "mosi",
        "42",
        val.group(1) if val else "nan",
        test_acc1,
        test_acc5,
        test_auc,
        ckpt,
        str(log_path),
    ])
    + "\n"
)
print(out_path)
PY

sleep 10
jobinfo || true
