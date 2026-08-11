#!/bin/bash
# UR-FUNNY Stage-two with lever-2 objective settings (stronger keep + syn warmup
# + earlier probe early-stop). Reuses masked-pad Stage-one ckpts and assets when
# their SHA matches; otherwise rebuilds assets.
#
# Defaults:
#   beta_keep=0.5
#   lambda_syn_warmup_epochs=10, lambda_syn_start=0.0, lambda_syn=1.0
#   early_stopping_patience=5

set -euo pipefail

CODE_DIR="${CODE_DIR:-/home/janerik/synergistic_multimodal_coding/InfMasking}"
BASELINE="${BASELINE:-/home/janerik/runs/infmasking_multibench_affective_baseline_masked_pad}"
ROOT="${ROOT:-/home/janerik/runs/synfonce_stage2_urfunny_masked_pad_keep_warmup}"
ASSETS_ROOT="${ASSETS_ROOT:-/home/janerik/runs/synfonce_stage2_urfunny_masked_pad}"
SEEDS="${SEEDS:-42 43 44 45 46}"
VARIANT="${VARIANT:-text_conditioned}"
LAUNCH="${CODE_DIR}/run_scripts/launch_synfonce_stage2_affect_one.sh"

EXTRA_HYDRA="${EXTRA_HYDRA:-objective.beta_keep=0.5 objective.lambda_syn_warmup_epochs=10 objective.lambda_syn_start=0.0 objective.lambda_syn=1.0 early_stopping_patience=5}"
export EXTRA_HYDRA

best_stage1_ckpt() {
  local seed="$1"
  local d="${BASELINE}/InfMasking/humor/seed_${seed}"
  python3 - <<PY
from pathlib import Path
import re
root = Path("${d}")
best = None
for c in root.glob("logs/**/checkpoints/*.ckpt"):
    m = re.search(r"acc1=([0-9.]+)", c.name)
    if not m:
        continue
    a = float(m.group(1).rstrip("."))
    if best is None or a > best[0]:
        best = (a, str(c))
print(best[1] if best else "")
PY
}

resolve_stage1_ckpt() {
  local seed="$1"
  local man="${ASSETS_ROOT}/manifests/stage1_humor_seed_${seed}.json"
  local tm="${ASSETS_ROOT}/seed_${seed}/text_conditioned/train_meta.json"
  if [[ -f "${tm}" ]]; then
    python3 -c "import json; print(json.load(open('${tm}'))['stage1_checkpoint'])"
    return
  fi
  if [[ -f "${man}" ]]; then
    python3 -c "import json; print(json.load(open('${man}'))['checkpoint_path'])"
    return
  fi
  best_stage1_ckpt "${seed}"
}

mkdir -p "${ROOT}/logs" /tmp/mplcache

echo "[$(date -u +%H:%M:%SZ)] UR-FUNNY keep/warmup Stage-two under ${ROOT}"
echo "  EXTRA_HYDRA=${EXTRA_HYDRA}"
echo "  seeds=${SEEDS}"

for SEED in ${SEEDS}; do
  DONE_MARKER="${ROOT}/seed_${SEED}/${VARIANT}/STAGE2_DONE"
  WAIT_FOR="${BASELINE}/InfMasking/humor/seed_${SEED}/STAGE1_DONE"
  ASSETS_SRC="${ASSETS_ROOT}/seed_${SEED}/assets/stage2_assets.pt"
  ASSETS_DST="${ROOT}/seed_${SEED}/assets/stage2_assets.pt"

  if [[ -f "${DONE_MARKER}" ]]; then
    echo "[$(date -u +%H:%M:%SZ)] Skip seed=${SEED} (found ${DONE_MARKER})"
    continue
  fi

  echo "[$(date -u +%H:%M:%SZ)] Waiting for Stage-one: ${WAIT_FOR}"
  while [[ ! -f "${WAIT_FOR}" ]]; do
    sleep 60
  done

  STAGE1_CKPT="$(resolve_stage1_ckpt "${SEED}")"
  if [[ -z "${STAGE1_CKPT}" || ! -f "${STAGE1_CKPT}" ]]; then
    STAGE1_CKPT="$(best_stage1_ckpt "${SEED}")"
  fi
  if [[ -z "${STAGE1_CKPT}" || ! -f "${STAGE1_CKPT}" ]]; then
    echo "ERROR: no stage1 ckpt for seed=${SEED}" >&2
    exit 1
  fi
  echo "[$(date -u +%H:%M:%SZ)] Stage1 ckpt: ${STAGE1_CKPT}"

  mkdir -p "${ROOT}/seed_${SEED}/assets"
  OVERWRITE_ASSETS=false
  if [[ -f "${ASSETS_SRC}" ]]; then
    # Reuse assets only if they match the chosen stage1 SHA.
    MATCH="$(python3 - <<PY
import hashlib, torch
from pathlib import Path
ckpt = Path("${STAGE1_CKPT}")
h = hashlib.sha256()
with open(ckpt, "rb") as f:
    for chunk in iter(lambda: f.read(1 << 20), b""):
        h.update(chunk)
want = h.hexdigest()
blob = torch.load("${ASSETS_SRC}", map_location="cpu", weights_only=False)
got = (blob.get("meta") or {}).get("stage1_checkpoint_sha256")
print("1" if got == want else "0")
PY
)"
    if [[ "${MATCH}" == "1" ]]; then
      ln -sfn "${ASSETS_SRC}" "${ASSETS_DST}"
      if [[ -f "${ASSETS_SRC%.pt}.preprocess_report.json" ]]; then
        ln -sfn "${ASSETS_SRC%.pt}.preprocess_report.json" \
          "${ROOT}/seed_${SEED}/assets/stage2_assets.preprocess_report.json"
      fi
      echo "[$(date -u +%H:%M:%SZ)] Linked matching assets from ${ASSETS_SRC}"
    else
      echo "[$(date -u +%H:%M:%SZ)] Assets SHA mismatch — will rebuild for seed=${SEED}"
      rm -f "${ASSETS_DST}" "${ROOT}/seed_${SEED}/assets/stage2_assets.preprocess_report.json"
      OVERWRITE_ASSETS=true
      STAGE1_CKPT="$(best_stage1_ckpt "${SEED}")"
      echo "[$(date -u +%H:%M:%SZ)] Rebuilding against best Stage1: ${STAGE1_CKPT}"
    fi
  else
    OVERWRITE_ASSETS=true
    STAGE1_CKPT="$(best_stage1_ckpt "${SEED}")"
  fi

  echo "[$(date -u +%H:%M:%SZ)] Starting Stage-two urfunny seed=${SEED} → ${ROOT}"
  BENCHMARK=urfunny \
    SEED="${SEED}" \
    VARIANT="${VARIANT}" \
    BASELINE="${BASELINE}" \
    ROOT="${ROOT}" \
    ASSETS="${ASSETS_DST}" \
    STAGE1_CKPT="${STAGE1_CKPT}" \
    OVERWRITE_ASSETS="${OVERWRITE_ASSETS}" \
    CODE_DIR="${CODE_DIR}" \
    SKIP_COMPLETED=1 \
    EXTRA_HYDRA="${EXTRA_HYDRA}" \
    bash "${LAUNCH}" \
    2>&1 | tee -a "${ROOT}/logs/seed_${SEED}_${VARIANT}.out"
done

echo "[$(date -u +%H:%M:%SZ)] All keep/warmup UR-FUNNY Stage-two seeds finished under ${ROOT}"
