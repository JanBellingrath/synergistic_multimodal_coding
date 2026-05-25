#!/bin/bash
#SBATCH -J trif_validate
#SBATCH -N 1
#SBATCH -n 9
#SBATCH --ntasks-per-node=9
#SBATCH --ntasks-per-core=1
#SBATCH --gres=gpu:1
#SBATCH --mem=32000
#SBATCH --time=01:30:00
#SBATCH --export=NONE
#SBATCH -o /tmpdir/%u/logs/trifeatures_fast/%x_%j.out
#SBATCH -e /tmpdir/%u/logs/trifeatures_fast/%x_%j.err

source "/tmpdir/$USER/repos/trifeatures_fast/slurm/_common.sh"

# Validation must run all steps regardless of an individual step failing.
# _common.sh set `-euo pipefail`; relax those here.
set +e +o pipefail

VAL_DIR="${VAL_DIR:-$TRIFEAT_FAST_RESULTS/validation_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$VAL_DIR"
echo "[validation] outputs -> $VAL_DIR"

set -x

# --- Step 1: GPU-side loss equivalence tests ---
echo "=== STEP 1: loss equivalence (InfMasking + SynfoNCE) ==="
python tests/test_infmasking_loss_equivalence.py 2>&1 | tee "$VAL_DIR/loss_infmasking_equiv.log"
python tests/test_synfonce_loss_equivalence.py 2>&1 | tee "$VAL_DIR/loss_synfonce_equiv.log"

# --- Step 2: idx_pairs equivalence (CPU, but re-record here for the bundle) ---
echo "=== STEP 2: idx_pairs equivalence ==="
python tests/test_idx_pairs_equivalence.py 2>&1 | tee "$VAL_DIR/idx_pairs_equiv.log"

# --- Step 3: train the small conditioner once ---
echo "=== STEP 3: train conditioner ==="
python scripts/train_conditioner.py \
    --root "$TRIFEAT_ROOT" \
    --output "$TRIFEAT_FAST_CACHE/conditioner.pt" \
    --epochs 10 --seed 42 2>&1 | tee "$VAL_DIR/conditioner.log"

# --- Step 4: build the SynfoNCE asset ---
echo "=== STEP 4: build SynfoNCE asset ==="
python scripts/run_preprocess.py \
    --root "$TRIFEAT_ROOT" \
    --conditioner "$TRIFEAT_FAST_CACHE/conditioner.pt" \
    --output "$TRIFEAT_FAST_CACHE/asset_k64.pt" \
    --k 64 --seed 42 2>&1 | tee "$VAL_DIR/preprocess.log"

# --- Step 5: step-time benchmark ---
echo "=== STEP 5: step-time benchmark (target < 80 ms/step on V100) ==="
python scripts/benchmark_step.py \
    --root "$TRIFEAT_ROOT" \
    --asset "$TRIFEAT_FAST_CACHE/asset_k64.pt" \
    --warmup 20 --measure 100 \
    --out "$VAL_DIR/benchmark_step.json" \
    2>&1 | tee "$VAL_DIR/benchmark_step.log"

# --- Step 6: end-to-end 50-epoch synergy sanity run (full small_cnn + IM + SynfoNCE) ---
echo "=== STEP 6: end-to-end 50-epoch sanity run ==="
python scripts/run_train.py \
    --root "$TRIFEAT_ROOT" \
    --asset "$TRIFEAT_FAST_CACHE/asset_k64.pt" \
    --log-dir "$VAL_DIR/single_50ep" \
    --run-name "sanity_smallcnn_IM_syn0.1_seed42" \
    --epochs 50 --lambda-syn 0.1 --seed 42 \
    --probe-every 5 \
    2>&1 | tee "$VAL_DIR/sanity_50ep.log"

# --- Step 7: quick overfitting-hypothesis sweep (2x2x2 = 8 configs, seeds 42/43) ---
echo "=== STEP 7: quick overfitting-hypothesis sweep ==="
python scripts/run_sweep.py \
    --root "$TRIFEAT_ROOT" \
    --asset "$TRIFEAT_FAST_CACHE/asset_k64.pt" \
    --out "$VAL_DIR/sweep" \
    --epochs 50 \
    --quick \
    2>&1 | tee "$VAL_DIR/sweep.log"

echo "=== ALL DONE ==="
echo "[validation] $VAL_DIR"
ls -la "$VAL_DIR"
