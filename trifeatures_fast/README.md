# Trifeatures-Fast

A parsimonious, single-GPU reimplementation of the **SynfoNCE / InfMasking**
training pipeline on the bimodal Trifeatures benchmark.

The upstream pipeline (`InfMasking/`) runs at ~17 s / step on 4 GPUs with an
AlexNet encoder at 224x224 plus a 512-d transformer fusion and a K=64 KNN
neighbour pool. This rewrite keeps the **math identical** (InfMasking +
SynfoNCE losses, lambda warmup, conditional candidate-set semantics) but:

- swaps the encoder for a small CNN (~700k params, 64x64),
- preloads all 3000 PNGs on the GPU as one tensor,
- reduces `num_mask` from 6 to 2 and samples `K_step` of 8 from a K=64 pool,
- drops Lightning / Hydra / DDP / Wandb-online,
- replaces the SGD logistic-regression probe with `sklearn` liblinear LR
  (closed-form-quick).

A full 50-epoch run on biased Trifeatures finishes in ~2-5 minutes on a
single V100, and a 6-config x 5-seed ablation sweep finishes in roughly an
hour in one process (no Slurm overhead between configs).

See [`DEVIATIONS.md`](DEVIATIONS.md) for the precise mapping back to the
upstream `InfMasking/synfonce/...` files and what changes.

## Layout

```
trifeatures_fast/    -- the python package
  data.py            -- preloaded GPU image tensor + idx_pairs + KNN sampler
  encoder.py         -- SmallCNN (configurable width / depth / image size)
  fusion.py          -- tiny transformer fusion with InfMasking masking
  projection.py      -- 3-layer MLP head
  infmasking_loss.py -- math from losses/infmasking_loss.py
  synfonce_loss.py   -- math from synfonce/loss.py
  combined_loss.py   -- base + lambda(epoch) * synfonce
  conditioner.py     -- small frozen CNN feature extractor for KNN
  preprocess.py      -- build U_d + KNN tables -> .pt asset
  probe.py           -- liblinear logreg probes (share / unique{1,2} / synergy)
  configs.py         -- @dataclass configs
  train.py           -- single-GPU training loop
  sweep.py           -- in-process sweep
scripts/             -- CLI entry points (train conditioner / preprocess / train / sweep)
slurm/               -- CALMIP-Olympe sbatch files
tests/               -- numerical-equivalence tests vs upstream
```

## Quickstart

```bash
# 1. Train the small conditioner once (one-off, ~30 s).
python scripts/train_conditioner.py \
    --output /tmpdir/$USER/cache/trifeatures_fast/conditioner.pt

# 2. Build the SynfoNCE KNN asset once.
python scripts/run_preprocess.py \
    --conditioner /tmpdir/$USER/cache/trifeatures_fast/conditioner.pt \
    --output /tmpdir/$USER/cache/trifeatures_fast/asset_k64.pt \
    --k 64

# 3. Train one config.
python scripts/run_train.py \
    --asset /tmpdir/$USER/cache/trifeatures_fast/asset_k64.pt \
    --epochs 50 --lambda-syn 0.1 --seed 42

# 4. Run the full ablation sweep in one process.
python scripts/run_sweep.py \
    --asset /tmpdir/$USER/cache/trifeatures_fast/asset_k64.pt \
    --out /tmpdir/$USER/results/trifeatures_fast/sweep_v0
```

### SynfoNCE negative sampler

`scripts/run_train.py` and `TrainConfig` expose a `--negative-sampler` flag
with two values:

* `knn` (default): the preserved upstream sampler. Negatives come from the
  conditioner-space KNN tables stored in the asset.
* `relational_invalid`: negatives are sampled from the per-anchor pool of
  pair indices whose synergy attribute on the opposite side **breaks** the
  deterministic synergy relation `f` (so `r(x_c, x_o^-) = 0`, while
  positives keep `r(x_c, x_o^+) = 1`). This is the minimal rule-breaking
  sampler from the SynfoNCE spec; it ignores the asset's KNN tables and
  only requires `idx_pairs` + `correlated_feature_pairs`.

The same flag was also added to the upstream `InfMasking/synfonce/` package
(`SynfoNCECollator(negative_sampler=...)` and
`TrifeaturesSynfoNCEDataModule(negative_sampler=...)`); see
[`../InfMasking/synfonce/README.md`](../InfMasking/synfonce/README.md).

A structural test
(`tests/test_relational_invalid_sampler.py`) verifies on a synthetic
dataset that every contrast set contains rule-valid positives and
rule-invalid negatives. The same assertion runs once on the first
SynfoNCE training step.

## CALMIP / Olympe

Source on `/tmpdir/$USER/repos/trifeatures_fast/`, symlinked from
`~/trifeatures_fast`. Asset and conditioner caches on
`/tmpdir/$USER/cache/trifeatures_fast/`. Training submitted via the
sbatch files in `slurm/`. Archive results to `/store/$GROUPE/$USER/...`
from a login node after the job completes; see
[`docs/CALMIP_OLYMPE_HPC_OPERATING_SPECIFICATION.md`](../docs/CALMIP_OLYMPE_HPC_OPERATING_SPECIFICATION.md).
