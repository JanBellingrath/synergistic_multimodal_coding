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
- drops Lightning / Hydra / Wandb-online (DDP is optional, default off; see "Multi-GPU"),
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
  train.py           -- training loop (single-GPU by default; optional DDP)
  distributed.py     -- optional DDP helpers (init, gather-with-grad, rank)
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

## Frozen pretrained encoder (synergy-only sampler path)

To isolate the synergy term, keep the unimodal encoder fixed across runs.
The encoder is pretrained ONCE with supervised CE on Trifeatures
attributes (shape / color / texture, 10 classes each); downstream
multimodal training (CoMM / InfMasking / SynfoNCE) sees only the
adapter / fusion / projection / critic as trainable parameters.

```bash
# 1. (One-off) Pretrain the AlexNet encoder on Trifeatures attributes.
#    Matches InfMasking synfonce/train_conditioner: full AlexNet classifier
#    trunk (4096-d heads), mild RRC aug (no colour jitter), lr=1e-3,
#    100 epochs.  Exports backbone.features only + accuracy metadata.
sbatch slurm/pretrain_encoder.sbatch
# or (interactive):
python scripts/pretrain_encoder.py \
    --save-path /tmpdir/$USER/cache/trifeatures_fast/pretrained_encoder.pt \
    --epochs 50

# 2. (Optional, one-off) Build a pre-augmented latent cache so the frozen
#    encoder forward is paid once.  Each train image gets K_AUG augmented
#    views encoded through the frozen encoder; train.py then gathers two
#    random views per step instead of running the CNN.
sbatch --export=ENCODER=/tmpdir/$USER/cache/trifeatures_fast/pretrained_encoder.pt,K_AUG=16 \
    slurm/build_latent_cache.sbatch

# 3. Run the synergy-only multimodal training with frozen encoder + cache.
#    `negative_sampler=synthetic_relational` pins all marginals; only the
#    synergy-constitutive feature varies between positive / negative pairs.
python scripts/run_train.py \
    --pretrained-encoder /tmpdir/$USER/cache/trifeatures_fast/pretrained_encoder.pt \
    --share-encoder --freeze-encoder \
    --latent-cache /tmpdir/$USER/cache/trifeatures_fast/latent_cache.pt \
    --negative-sampler synthetic_relational \
    --image-size 224 --encoder-name alexnet \
    --embed-dim 512 --n-heads 8 --proj-hidden 512 --proj-out 256 \
    --epochs 50 --lambda-syn 0.1 --seed 42
```

Notes
-----
* ``--share-encoder`` makes both modalities use the SAME encoder instance
  (the supervised pretraining sees the image, not which modality slot it
  later represents).
* ``--freeze-encoder`` sets ``requires_grad=False`` and forces the encoder
  into permanent eval mode (the override survives ``model.train()``).
* ``--latent-cache`` is optional: without it, the frozen encoder runs at
  every step (slow but valid).  With it, encoder forwards are skipped and
  the cache is gathered + fed through the trainable patch adapter.
* The synergy-only sampler ``synthetic_relational`` is the recommended
  pairing here: pool positions share image indices, so the cache lookup
  is also dedupe-friendly (same anchor + synthetic negatives -> same
  picked view -> identical augmentation pinning).
* The base loss can be turned off (``--disable-base-loss``) to train on
  pure SynfoNCE / synergy-NCE; CoMM and InfMasking remain available via
  the existing ``--no-infmasking`` flag.

## Multi-GPU (optional)

Single-GPU is the default and the math is unchanged from earlier
versions of this repo.  When you have multiple GPUs available
(``torchrun --nproc-per-node=N`` or ``srun --ntasks=N``), pass
``--distributed`` and ``train()`` will:

* initialise an NCCL process group, pin each rank to its own GPU;
* wrap the model in ``DistributedDataParallel`` (with optional
  ``SyncBatchNorm``);
* shard each epoch's anchor permutation across ranks (no overlap);
* tell ``CoMMLoss`` / ``InfMaskingLoss`` to ``all_gather`` embeddings
  across ranks before the contrastive math — bit-for-bit identical to
  upstream ``InfMasking/losses/{comm,infmasking}_loss.py``;
* keep ``SynfoNCELoss`` rank-local (matches upstream
  ``synfonce/README.md``);
* run probing and CSV / JSON writes on rank 0 only.

The ``--batch-size`` flag always denotes the **global** batch.  Per-rank
batch is ``batch_size // world_size``.

Example (4 GPUs on one Volta node, sbatch wrapper provided):

```bash
sbatch --export=CELLS="L4_img128 L5_img224 repro_alexnet",BATCH_SIZE=128 \
       slurm/ablation_ddp.sbatch
```

Internally the sbatch launches one Python process per GPU via ``srun``,
exporting ``RANK``, ``LOCAL_RANK``, and ``WORLD_SIZE`` from the Slurm
environment.

## CALMIP / Olympe

Source on `/tmpdir/$USER/repos/trifeatures_fast/`, symlinked from
`~/trifeatures_fast`. Asset and conditioner caches on
`/tmpdir/$USER/cache/trifeatures_fast/`. Training submitted via the
sbatch files in `slurm/`. Archive results to `/store/$GROUPE/$USER/...`
from a login node after the job completes; see
[`docs/CALMIP_OLYMPE_HPC_OPERATING_SPECIFICATION.md`](../docs/CALMIP_OLYMPE_HPC_OPERATING_SPECIFICATION.md).
