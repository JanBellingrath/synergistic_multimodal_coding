#!/bin/bash
# MOSI Stage-two ablations (sequential queue). Continues on per-seed failure.
#
# Wave 1 (separate ROOT trees; one factor each vs masked-pad text baseline):
#   continuation   — lambda_base=0.25, beta_keep=0.5
#   soft_contrast  — T=0.1, lambda_syn=0.5
#   vision         — vision_conditioned (dir=1)
#   symmetric      — both directions (dir=1,2)
#
# Wave 2 (mech-diag levers):
#   real_pair      — candidate_mode=real_pair, text_conditioned (routing test)
#   keep_desat     — beta_keep=1.5, lambda_syn=0.25, T=0.15
#   temp02         — temperature=0.2 alone
#
# Wave 3 (vision strengthen + multi-metric selection):
#   vision_mm      — vision + full multi-metric logging/ckpts (no ES; selection study)
#   vision_keep    — vision + beta_keep=1.0
#   vision_desat   — vision + T=0.1
#   vision_keep15  — vision + beta_keep=1.5
#
# Env:
#   BASELINE, ASSETS_ROOT, SEEDS, CODE_DIR, ABLATIONS (space-separated names)

set -uo pipefail

CODE_DIR="${CODE_DIR:-/home/janerik/synergistic_multimodal_coding/InfMasking}"
BASELINE="${BASELINE:-/home/janerik/runs/infmasking_multibench_affective_baseline_masked_pad}"
ASSETS_ROOT="${ASSETS_ROOT:-/home/janerik/runs/synfonce_stage2_mosi_masked_pad}"
CAMPAIGN_ROOT="${CAMPAIGN_ROOT:-/home/janerik/runs/synfonce_stage2_mosi_masked_pad_ablations}"
SEEDS="${SEEDS:-42 43 44 45 46}"
ABLATIONS="${ABLATIONS:-continuation soft_contrast vision symmetric}"
LAUNCH="${CODE_DIR}/run_scripts/launch_synfonce_stage2_affect_one.sh"

best_stage1_ckpt() {
  local seed="$1"
  local d="${BASELINE}/InfMasking/mosi/seed_${seed}"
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
  local tm="${ASSETS_ROOT}/seed_${seed}/text_conditioned/train_meta.json"
  local man="${ASSETS_ROOT}/manifests/stage1_mosi_seed_${seed}.json"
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

ablation_spec() {
  # Sets: ROOT VARIANT EXTRA_HYDRA LABEL
  local name="$1"
  case "${name}" in
    continuation)
      ROOT="${CAMPAIGN_ROOT}/continuation"
      VARIANT="text_conditioned"
      EXTRA_HYDRA="objective.lambda_base=0.25 objective.beta_keep=0.5"
      LABEL="stage1-continuation (lambda_base=0.25, beta_keep=0.5, Syn on)"
      ;;
    soft_contrast)
      ROOT="${CAMPAIGN_ROOT}/soft_contrast"
      VARIANT="text_conditioned"
      EXTRA_HYDRA="objective.temperature=0.1 objective.lambda_syn=0.5"
      LABEL="soft contrast (T=0.1, lambda_syn=0.5)"
      ;;
    vision)
      ROOT="${CAMPAIGN_ROOT}/vision"
      VARIANT="vision_conditioned"
      EXTRA_HYDRA=""
      LABEL="vision_conditioned (enabled_directions=[1])"
      ;;
    symmetric)
      ROOT="${CAMPAIGN_ROOT}/symmetric"
      VARIANT="symmetric"
      EXTRA_HYDRA=""
      LABEL="symmetric (enabled_directions=[1,2])"
      ;;
    real_pair)
      ROOT="${CAMPAIGN_ROOT}/real_pair"
      VARIANT="text_conditioned"
      EXTRA_HYDRA="objective.candidate_mode=real_pair"
      LABEL="real_pair candidates (text_conditioned; routing hypothesis)"
      ;;
    keep_desat)
      ROOT="${CAMPAIGN_ROOT}/keep_desat"
      VARIANT="text_conditioned"
      EXTRA_HYDRA="objective.beta_keep=1.5 objective.lambda_syn=0.25 objective.temperature=0.15"
      LABEL="keep+desaturate (beta_keep=1.5, lambda_syn=0.25, T=0.15)"
      ;;
    temp02)
      ROOT="${CAMPAIGN_ROOT}/temp02"
      VARIANT="text_conditioned"
      EXTRA_HYDRA="objective.temperature=0.2"
      LABEL="temperature=0.2 alone (Syn saturation isolate)"
      ;;
    vision_mm)
      ROOT="${CAMPAIGN_ROOT}/vision_mm"
      VARIANT="vision_conditioned"
      # Full epochs so Acc-2 / MAE / Inf-bal peaks are not cut by Acc-7 early stop.
      EXTRA_HYDRA="checkpoint_metrics=all early_stopping_patience=0"
      LABEL="vision + multi-metric ckpts (all metrics logged; no early stop)"
      ;;
    vision_keep)
      ROOT="${CAMPAIGN_ROOT}/vision_keep"
      VARIANT="vision_conditioned"
      EXTRA_HYDRA="objective.beta_keep=1.0 checkpoint_metrics=all early_stopping_patience=0"
      LABEL="vision + stronger keep (beta_keep=1.0)"
      ;;
    vision_desat)
      ROOT="${CAMPAIGN_ROOT}/vision_desat"
      VARIANT="vision_conditioned"
      EXTRA_HYDRA="objective.temperature=0.1 checkpoint_metrics=all early_stopping_patience=0"
      LABEL="vision + mild Syn desaturation (T=0.1)"
      ;;
    vision_keep15)
      ROOT="${CAMPAIGN_ROOT}/vision_keep15"
      VARIANT="vision_conditioned"
      EXTRA_HYDRA="objective.beta_keep=1.5 checkpoint_metrics=all early_stopping_patience=0"
      LABEL="vision + stronger keep (beta_keep=1.5)"
      ;;
    *)
      echo "Unknown ablation=${name}" >&2
      return 1
      ;;
  esac
}

link_or_rebuild_assets() {
  local seed="$1"
  local root="$2"
  local stage1_ckpt="$3"
  local assets_src="${ASSETS_ROOT}/seed_${seed}/assets/stage2_assets.pt"
  local assets_dst="${root}/seed_${seed}/assets/stage2_assets.pt"
  mkdir -p "${root}/seed_${seed}/assets"
  OVERWRITE_ASSETS=false
  if [[ -f "${assets_src}" ]]; then
    local match
    match="$(python3 - <<PY
import hashlib, torch
from pathlib import Path
ckpt = Path("${stage1_ckpt}")
h = hashlib.sha256()
with open(ckpt, "rb") as f:
    for chunk in iter(lambda: f.read(1 << 20), b""):
        h.update(chunk)
want = h.hexdigest()
blob = torch.load("${assets_src}", map_location="cpu", weights_only=False)
got = (blob.get("meta") or {}).get("stage1_checkpoint_sha256")
print("1" if got == want else "0")
PY
)"
    if [[ "${match}" == "1" ]]; then
      ln -sfn "${assets_src}" "${assets_dst}"
      if [[ -f "${assets_src%.pt}.preprocess_report.json" ]]; then
        ln -sfn "${assets_src%.pt}.preprocess_report.json" \
          "${root}/seed_${seed}/assets/stage2_assets.preprocess_report.json"
      fi
      echo "[$(date -u +%H:%M:%SZ)] Linked assets from ${assets_src}"
    else
      echo "[$(date -u +%H:%M:%SZ)] Assets SHA mismatch — will rebuild for seed=${seed}"
      rm -f "${assets_dst}" "${root}/seed_${seed}/assets/stage2_assets.preprocess_report.json"
      OVERWRITE_ASSETS=true
      stage1_ckpt="$(best_stage1_ckpt "${seed}")"
    fi
  else
    OVERWRITE_ASSETS=true
    stage1_ckpt="$(best_stage1_ckpt "${seed}")"
  fi
  STAGE1_CKPT="${stage1_ckpt}"
  ASSETS_DST="${assets_dst}"
}

mkdir -p "${CAMPAIGN_ROOT}/logs" /tmp/mplcache
FAILURES=0
RAN=0

echo "[$(date -u +%H:%M:%SZ)] MOSI stage-2 ablation queue under ${CAMPAIGN_ROOT}"
echo "  ablations=${ABLATIONS}"
echo "  seeds=${SEEDS}"
echo "  assets_root=${ASSETS_ROOT}"

for ABL in ${ABLATIONS}; do
  if ! ablation_spec "${ABL}"; then
    FAILURES=$((FAILURES + 1))
    continue
  fi
  mkdir -p "${ROOT}/logs"
  cat >"${ROOT}/EXPERIMENT.md" <<EOF
# MOSI Stage-2 ablation: ${ABL}

${LABEL}

Compared to \`synfonce_stage2_mosi_masked_pad\` text_conditioned defaults
(\`lambda_base=0\`, \`lambda_syn=1\`, \`beta_keep=0.1\`, \`T=0.05\`, dir=[2]).

| | this run |
|---|---|
| VARIANT | \`${VARIANT}\` |
| EXTRA_HYDRA | \`${EXTRA_HYDRA:-none}\` |
| seeds | ${SEEDS} |
| stage1 | masked-pad InfMasking MOSI |
| assets | reuse/link from \`${ASSETS_ROOT}\` when SHA matches |

Queue continues on seed error.
EOF

  echo
  echo "======== ABLATION=${ABL} → ${ROOT} (${LABEL}) ========"

  for SEED in ${SEEDS}; do
    DONE_MARKER="${ROOT}/seed_${SEED}/${VARIANT}/STAGE2_DONE"
    FAIL_MARKER="${ROOT}/seed_${SEED}/${VARIANT}/STAGE2_FAIL"
    WAIT_FOR="${BASELINE}/InfMasking/mosi/seed_${SEED}/STAGE1_DONE"

    if [[ -f "${DONE_MARKER}" ]]; then
      echo "[$(date -u +%H:%M:%SZ)] Skip ${ABL} seed=${SEED} (STAGE2_DONE)"
      continue
    fi
    if [[ -f "${FAIL_MARKER}" && "${RETRY_FAILED:-0}" != "1" ]]; then
      echo "[$(date -u +%H:%M:%SZ)] Skip ${ABL} seed=${SEED} (STAGE2_FAIL; set RETRY_FAILED=1 to retry)"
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
      mkdir -p "${ROOT}/seed_${SEED}/${VARIANT}"
      date -u +"%Y-%m-%dT%H:%M:%SZ missing_stage1" >"${FAIL_MARKER}"
      FAILURES=$((FAILURES + 1))
      continue
    fi

    link_or_rebuild_assets "${SEED}" "${ROOT}" "${STAGE1_CKPT}"
    # link_or_rebuild_assets may refresh STAGE1_CKPT / ASSETS_DST / OVERWRITE_ASSETS

    echo "[$(date -u +%H:%M:%SZ)] Starting ${ABL} seed=${SEED} → ${ROOT}"
    RAN=$((RAN + 1))
    set +e
    BENCHMARK=mosi \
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
      2>&1 | tee -a "${ROOT}/logs/seed_${SEED}_${VARIANT}.out" \
            -a "${CAMPAIGN_ROOT}/logs/queue.out"
    ec=${PIPESTATUS[0]}
    set -u
    if [[ "${ec}" -ne 0 ]]; then
      echo "[$(date -u +%H:%M:%SZ)] FAIL ${ABL} seed=${SEED} exit=${ec} — continuing queue" >&2
      mkdir -p "${ROOT}/seed_${SEED}/${VARIANT}"
      date -u +"%Y-%m-%dT%H:%M:%SZ exit=${ec}" >"${FAIL_MARKER}"
      FAILURES=$((FAILURES + 1))
    else
      rm -f "${FAIL_MARKER}"
    fi
  done
done

echo
echo "[$(date -u +%H:%M:%SZ)] Ablation queue finished under ${CAMPAIGN_ROOT}"
echo "  attempted_or_resumed_runs≈${RAN}  failures=${FAILURES}"
# Exit 0 so supervisord treats completion as expected (failed seeds marked STAGE2_FAIL).
exit 0
