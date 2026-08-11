#!/bin/bash
# Test-evaluate SynFoNCE MOSEI runs that have checkpoints but no report yet.
#
# PYTHON=python3 ACCELERATOR=gpu DEVICES=1 bash run_scripts/eval_pending_synfonce_mosei.sh

set -euo pipefail

dataset="mosei"
SYNFONCE_K_STEP=${SYNFONCE_K_STEP:-9}
PYTHON=${PYTHON:-python3}
ROOT_DIR=${ROOT_DIR:-"${PWD}/runs/mosei_coral_protocol"}
LOG_DIR=${LOG_DIR:-"${ROOT_DIR}/command_logs"}
REPORT_DIR=${REPORT_DIR:-"${ROOT_DIR}/reports"}
TRAINER_STRATEGY=${TRAINER_STRATEGY:-ddp_find_unused_parameters_false}
ACCELERATOR=${ACCELERATOR:-auto}
DEVICES=${DEVICES:-auto}

mkdir -p "${LOG_DIR}" "${REPORT_DIR}"

best_ckpt_for_exp() {
      local ckpt_dir="$1"
      local best=""
      local best_acc="-1"
      local f acc
      for f in "${ckpt_dir}"/*.ckpt; do
            [[ -f "${f}" ]] || continue
            [[ "$(basename "${f}")" == "last.ckpt" ]] && continue
            if [[ "$(basename "${f}")" =~ acc1=([0-9]+(\.[0-9]+)?) ]]; then
                  acc="${BASH_REMATCH[1]}"
                  if awk -v a="${acc}" -v b="${best_acc}" 'BEGIN { exit !(a > b) }'; then
                        best_acc="${acc}"
                        best="${f}"
                  fi
            fi
      done
      if [[ -z "${best}" && -f "${ckpt_dir}/last.ckpt" ]]; then
            best="${ckpt_dir}/last.ckpt"
      fi
      echo "${best}"
}

eval_run() {
      local lambda_syn="$1"
      local seed="$2"
      local exp_name="mosei_coral_protocol_synfonce_lambda_${lambda_syn}_seed_${seed}"
      local report_file="${REPORT_DIR}/${exp_name}.txt"
      local run_base="${ROOT_DIR}/SynFoNCE/${dataset}/${exp_name}"
      local ckpt_dir="${run_base}/logs/version_0/checkpoints"
      local train_log="${LOG_DIR}/${exp_name}_train.log"
      local test_log="${LOG_DIR}/${exp_name}_test.log"
      local command_file="${LOG_DIR}/${exp_name}.commands.txt"
      local best_ckpt

      if [[ -f "${report_file}" ]]; then
            echo "[skip] ${exp_name}: report exists"
            return 0
      fi
      if [[ ! -d "${ckpt_dir}" ]]; then
            echo "[skip] ${exp_name}: no checkpoints"
            return 0
      fi

      best_ckpt=$(best_ckpt_for_exp "${ckpt_dir}")
      if [[ -z "${best_ckpt}" ]]; then
            echo "[skip] ${exp_name}: no usable checkpoint"
            return 0
      fi

      echo "[test] ${exp_name} using ${best_ckpt}"

      test_cmd=(
            "${PYTHON}" main_multibench.py
            mode=test
            "+ckpt_path='${best_ckpt}'"
            seed="${seed}"
            trainer.strategy="${TRAINER_STRATEGY}"
            trainer.accelerator="${ACCELERATOR}"
            trainer.devices="${DEVICES}"
            trainer.default_root_dir="${ROOT_DIR}"
            trainer.max_epochs=100
            data.data_module.dataset="${dataset}"
            data.data_module.batch_size=64
            +data.data_module.synfonce_k_step="${SYNFONCE_K_STEP}"
            model="synfonce"
            optim.lr=3e-4
            model.model.loss_kwargs.temperature=0.1
            model.model.loss_kwargs.mask_lambda=1
            model.model.synfonce_temperature=0.1
            model.model.lambda_syn="${lambda_syn}"
            +model.model.encoder.mask_ratio=0.7
            +model.model.encoder.num_mask=6
            +synfonce_reference.negative_sampler="random_pairs"
            +synfonce_reference.k_step="${SYNFONCE_K_STEP}"
            +synfonce_reference.temperature=0.1
            +synfonce_reference.mask_ratio=0.7
            +synfonce_reference.num_mask=6
            +synfonce_reference.mask_lambda=1
            +protocol="coral_mosei_hyperparams_synfonce_extension"
            +exp_name="${exp_name}"
      )

      printf '\ntest: ' >> "${command_file}"
      printf '%q ' "${test_cmd[@]}" >> "${command_file}"
      printf '\n' >> "${command_file}"
      TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 "${test_cmd[@]}" 2>&1 | tee "${test_log}"

      "${PYTHON}" scripts/report_mosei.py single \
            --method "SynFoNCE" \
            --protocol "COrAL-protocol SynFoNCE extension" \
            --seed "${seed}" \
            --lambda-syn "${lambda_syn}" \
            --synfonce-k-step "${SYNFONCE_K_STEP}" \
            --negative-sampler "random_pairs" \
            --root-dir "${ROOT_DIR}" \
            --data-path "dataset/mosei/mosei_senti_data.pkl" \
            --epochs 100 \
            --batch-size 64 \
            --lr 3e-4 \
            --weight-decay 1e-2 \
            --temperature 0.1 \
            --mask-lambda 1 \
            --mask-ratio 0.7 \
            --num-mask 6 \
            --command-file "${command_file}" \
            --train-log "${train_log}" \
            --test-log "${test_log}" \
            --ckpt-path "${best_ckpt}" \
            --output "${report_file}"
}

for seed in 41 42 43 44 45; do
      eval_run 0.25 "${seed}"
done

if compgen -G "${REPORT_DIR}/mosei_coral_protocol_synfonce_lambda_*_seed_*.txt" > /dev/null; then
      "${PYTHON}" scripts/report_mosei.py aggregate \
            --method "SynFoNCE" \
            --protocol "COrAL-protocol SynFoNCE extension" \
            --reports "${REPORT_DIR}"/mosei_coral_protocol_synfonce_lambda_*_seed_*.txt \
            --output "${REPORT_DIR}/mosei_coral_protocol_synfonce_summary.txt"
fi

echo "[done] pending SynFoNCE test evaluation complete"
