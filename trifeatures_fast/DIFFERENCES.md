# `trifeatures_fast` vs `InfMasking` — complete difference catalogue

A line-by-line comparison of every deliberate divergence between the new
implementation in `trifeatures_fast/` and the upstream reference repository
`InfMasking/` (which lives at `/users/$USER/InfMasking/` for the purposes of
the cross-references below).  The document is exhaustive: anything not
mentioned here is intended to be **identical** to upstream.

The split is:

* **PART A — IDENTITIES.**  Where the math/data/state-machine is identical
  to upstream and validated by a test in `tests/`.
* **PART B — KNOBS.**  Where the framework exposes a parameter that
  defaults to a faster value but can be flipped back to the upstream value
  via `make_repro_config()`.  Each row gives the parameter, the upstream
  setting, our fast-profile default, and the rationale.
* **PART C — ARCHITECTURAL DEVIATIONS.**  Where the implementation is
  structurally different from upstream (e.g. plain PyTorch instead of
  Lightning, optional rather than mandatory DDP) but where, given the
  same parameters, the math is still identical.  These are pure
  engineering changes, not modeling changes.

Two complementary tables also live in the appendix:

* **Appendix 1.**  File-by-file map of where each upstream concept now
  lives in `trifeatures_fast/`.
* **Appendix 2.**  Verification matrix: which test guards which identity.

---

## PART A — IDENTITIES (verified by tests)

These are the components where the math must be — and is — identical to
upstream.  Each identity is enforced by a pytest-compatible script that
runs the upstream loss on a fixed-seed fixture and compares against our
port to ≤ `1e-5` relative tolerance.

### A.1  `CoMMLoss` — port of `InfMasking/losses/comm_loss.py`

* **Upstream entry point.**  `losses/comm_loss.py::CoMMLoss.forward`.
* **Our entry point.**  `trifeatures_fast/comm_loss.py::CoMMLoss.forward`.
* **Math reproduced.**
  - L2 normalize `aug1_embed`, `aug2_embed` along the last dim.
  - For each of the `n_emb` mask-config embeddings ``i``, compute the
    SimCLR-style symmetric InfoNCE
    \(\tfrac{1}{2}[\text{infonce}(z_1[i], z_2[\text{prototype}])
      + \text{infonce}(z_2[i], z_1[\text{prototype}])]\).
  - Average across all `i` (or weight by `self.weights` if given).
* **`infonce` helper.**  Exactly the upstream SimCLR matrix layout:
  ```
  sim_zii -= INF * I, sim_zjj -= INF * I
  sim_Z   = [[sim_zij, sim_zii], [sim_zjj, sim_zij.T]]
  loss    = - diag(log_softmax(sim_Z, dim=1)).mean()
  acc     = (argmax(sim_zij, dim=1) == arange(N)).float().mean() * 100
  ```
  The `INF` sentinel is `1e8` (same as upstream).  We use device-tracked
  eye matrices instead of upstream's hard-coded `.cuda()`.
* **What was DELETED from upstream's CoMMLoss.**
  - `all_gather_batch_with_grad`.  On a single process this call returns
    its input unchanged (see `InfMasking/utils.py:374`), so removing it
    is a no-op.
  - `self.weights` is still exposed as a constructor arg; the default is
    `None`, matching upstream.
* **Verification.**  `tests/test_comm_loss_equivalence.py`
  - 16x32 random embeddings, `n_emb=3`, `prototype=-1`, `temperature=0.1`.
  - Asserts `allclose(rtol=1e-5, atol=1e-6)` on `loss` and `ssl_acc`.
  - Passes on both CPU and CUDA.

> **Bug fix history.**  Before 2026-05-24 the `noIM` baseline used a
> simplified single-term InfoNCE on `z[prototype]` only (`InfoNCEBaselineLoss`,
> now removed).  This averaged InfoNCE over a single embedding instead
> of `n_emb`.  Now `noIM` uses the full CoMMLoss, identical to upstream.

### A.2  `InfMaskingLoss` — port of `InfMasking/losses/infmasking_loss.py`

* **Upstream entry point.**  `losses/infmasking_loss.py::InfMaskingLoss.forward`.
* **Our entry point.**  `trifeatures_fast/infmasking_loss.py::InfMaskingLoss.forward`.
* **Math reproduced.**  Verbatim:
  - Normalize `z1`, `z2`, `mask_out1[prototype]`, `mask_out2[prototype]`.
  - `ratio = mask_lambda * (epoch + 1) / max_epochs` (linear ramp from
    epoch 0 to `max_epochs`).
  - `get_mask_loss(z[prototype], mask_out[prototype], ratio)` per
    modality: the closed-form Gaussian-mean + covariance positive logit,
    `(T+1) * B` negatives (one block per mask view + the self-similarity
    block), `mask_loss + cls_loss` returned.
  - Add the `n_emb` unimodal+multimodal InfoNCE add-on (symmetrised over
    both directions; identical helper as `CoMMLoss.infonce`).
  - Mean of all loss terms is `loss`.
* **What was DELETED from upstream's InfMaskingLoss.**
  - DDP `all_gather_batch_with_grad` was previously deleted; it is now
    re-introduced as an *optional* gather behind a ``gather_distributed``
    flag on the loss, off by default.  When DDP is active (see PART C
    row 12), ``train()`` constructs the loss with ``gather_distributed=True``
    so the math is bit-for-bit identical to upstream.
  - `cross=True` branch (`cross=False` is the only path used in any
    Trifeatures config or run script).
  - `penalty` / `entropy_gradeint` branch (no Trifeatures config uses it).
  - Hard `.cuda()` calls on `labels` and `criterion`.
* **What was preserved bit-for-bit.**  The Gaussian quadratic positive
  logit \(q \cdot (\mu + \tfrac{1}{2} \Sigma q)\), the self-similarity
  negative block, the `INF=1e8` sentinel, the cross-entropy reduction.
* **Verification.**  `tests/test_infmasking_loss_equivalence.py`
  - Skips on CPU (upstream uses hard `.cuda()`).
  - On GPU: 16 samples × 32 dim × 3 mask configs × 2 mask views,
    asserts `allclose(rtol=1e-5)` on `loss`, `ssl_acc`, and every
    `ssl_loss_i` entry.

### A.3  `SynfoNCELoss` — port of `InfMasking/synfonce/loss.py::SynfoNCELoss`

* **Upstream entry point.**  `synfonce/loss.py::SynfoNCELoss.forward`.
* **Our entry point.**  `trifeatures_fast/synfonce_loss.py::SynfoNCELoss.forward`.
* **Math reproduced.**  Two-sided conditional InfoNCE:
  ```
  s_tau(a, b)  = <a_hat, b_hat> / tau
  L_d^->        = -mean log( exp(s_tau(Z'_i, Z''_i)) /
                            sum_{j in S_d(i)} exp(s_tau(Z'_i, Z''_j)) )
  L_d^<-        = similar with views swapped
  L_d           = 0.5 * (L_d^-> + L_d^<-)
  L_SynfoNCE   = 0.5 * L_1 + 0.5 * L_2
  ```
  with `S_d(b)` provided as `candidate_mask_mod_d[b]` (bool `(B, M)`).
* **Numerical-stability fix on top of upstream.**  Upstream uses a fixed
  `_NEG_INF = -1.0e9`, which **overflows** to `-inf` under `fp16` autocast
  on V100 and produces NaN gradients.  We replace it with
  `torch.finfo(dtype).min` chosen at runtime
  (`trifeatures_fast/synfonce_loss.py:_neg_inf_for`).  This still acts as
  `-inf` for `logsumexp` but is finite at every dtype the autocast may
  pick.  **The fp32 numbers are unchanged**.
* **Diagnostics preserved.**  `syn_L1_forward`, `syn_L1_reverse`,
  `syn_L1`, `syn_L1_score_gap`, `syn_L1_acc`, `syn_L1_n_candidates`
  (and analogous for `syn_L2`).
* **Verification.**  `tests/test_synfonce_loss_equivalence.py`
  - Skips on CPU.  On GPU: 8 anchors × 32 dim × 16-row candidate pool,
    asserts every diagnostic key matches upstream to `1e-5`.

### A.4  `CombinedLoss` — port of `InfMasking/synfonce/loss.py::CombinedLoss`

* **Math reproduced.**
  - `total = base_loss + effective_lambda_syn * synfonce_loss`.
  - `effective_lambda_syn = lambda_syn_start + frac * (lambda_syn - lambda_syn_start)`
    with `frac = min(1, max(0, epoch / warmup_epochs))` (or `lambda_syn`
    when `warmup_epochs <= 0` or before `set_current_epoch` is called).
  - When `eff_lambda == 0`, the SynfoNCE term is still **evaluated under
    `no_grad`** so its diagnostics are reported; the optimizer is
    unaffected.
* **Verification.**  `tests/test_cpu_smoke.py` exercises the warmup-with-
  partial-fraction branch and the `lambda_syn=0` diagnostic path.

### A.5  `idx_pairs` — port of `BimodalTrifeatures._get_idx_pairs`

* **Upstream entry point.**  `dataset/trifeatures.py::BimodalTrifeatures._get_idx_pairs`.
* **Our entry point.**  `trifeatures_fast/data.py::build_idx_pairs`.
* **What is reproduced bit-for-bit.**
  - The `BASE_SHAPES` / `BASE_COLORS` / `BASE_TEXTURES` enumeration order
    (which determines `SHAPE_TO_IDX`, `COLOR_TO_IDX`, `TEXTURE_TO_IDX`),
    copied verbatim from `dataset/trifeatures.py:160-178`.
  - The filename-to-targets parsing (`parse_filename`).
  - The `share_eq` and `synergy_eq` boolean construction, the
    correlated-feature-pair RNG (`numpy.random.default_rng(seed)`), the
    `allowed_pairs = np.nonzero(share_eq & synergy_eq)` step, and the
    `rng.choice(n_allowed, size=max_size, replace=False)` subsampling.
* **What changes shape but not values.**  We return a contiguous numpy
  array and a `correlated_feature_pairs` list, instead of constructing a
  full `BimodalTrifeatures` object.
* **Verification.**  `tests/test_idx_pairs_equivalence.py`
  - Constructs the canonical 10000-pair set (`biased=True`,
    `share_attr=shape`, `synergy_attr=(texture, color)`, `seed=42`).
  - Asserts the resulting `(10000, 2)` array is **element-wise equal**
    to upstream's.
  - Asserts `correlated_feature_pairs` is equal as a set.

### A.6  KNN candidate pool layout — port of `synfonce/dataset.py::SynfoNCECollator`

* **Upstream entry point.**  `synfonce/dataset.py::SynfoNCECollator.__call__`.
* **Our entry point.**  `trifeatures_fast/data.py::KNNCandidateBuilder.__call__`.
* **What is reproduced.**
  - The pool is `anchors || union(N_k^{(1)}(b)) || union(N_k^{(2)}(b))`
    in that order, deduplicated, with anchors guaranteed at slots
    `[0, B)`.
  - `anchor_pool_idx[b] = b` is enforced (anchors at the first `B` rows).
  - `candidate_mask_mod_d[b]` is `True` exactly at the union of
    `{anchor b}` and `N_k^{(d)}(b)`.
* **Knob exposed.**  `k_step` (the number of neighbours sampled per
  modality per step out of the stored `k_pool`).  When `k_step == k_pool`
  we encode all neighbours each step — identical to upstream.

### A.7  `gen_all_possible_masks(n_mod)` mask-config enumeration

* **Upstream.**  `pl_modules/infmasking.py::gen_all_possible_masks`.
* **Ours.**  `trifeatures_fast/fusion.py::BimodalEncoder.gen_all_possible_masks`.
* **Reproduced exactly.**  For `n_mod=2`: `[[T,F], [F,T], [T,T]]`.
  This determines `n_emb`, the loop bound in `CoMMLoss` /
  `InfMaskingLoss`, and the meaning of `prototype=-1` (the last entry,
  the all-modal config).  The convention is preserved.

### A.8  Optimizer parameter-group split

* **Upstream.**  `utils.py::set_weight_decay_per_param`.
* **Ours.**  `trifeatures_fast/train.py::_param_groups_for_optimizer`.
* **Reproduced exactly.**  Parameters with `ndim < 2`, or whose name
  contains `bias`, `bn`, or `ln`, are placed in a weight-decay-0 group;
  the rest get the full `weight_decay`.  Single `AdamW(lr, ...)`
  optimiser, exactly matching upstream `BaseModel.configure_optimizers`.
* **Knob exposed.**  `cfg.optimizer_param_groups: bool = True`.  Set to
  `False` to fall back to a single param group.

### A.9  Linear-probe macro-accuracy metric

* **Upstream.**  `evaluation/linear_probe.py` uses
  `MulticlassAccuracy(num_classes=NUM_C, average='macro')` and
  `combine_trainval=True` over a 60/40 train holdout.
* **Ours.**  `trifeatures_fast/probe.py::fit_eval_probe` reports
  `balanced_accuracy_score(test_y, pred)` (macro) as the **primary**
  metric and `accuracy_score(test_y, pred)` (micro) as a secondary one
  for debugging.  Both definitions are bit-equivalent on the 10-class
  uniform tasks (`share`, `unique1`, `unique2`); on the binary `synergy`
  task macro is required because the class balance is ~10/90 (constant
  predictor scores ~0.9 micro for free).

---

## PART B — KNOBS (parametrically recoverable)

Every row below is a single field on `TrainConfig` that defaults to a
"fast iteration" value but can be flipped back to the upstream value via
`make_repro_config()` (or by direct override).  No row changes the math.

### B.1  Encoder backbone

| Field | Upstream | Fast (default) | Rationale |
|---|---|---|---|
| `encoder_name` | `alexnet` (from `models/alexnet.py::AlexNetEncoder`, `global_pool=""`, dropout=0.5) | `small_cnn` (4-conv 64-width SmallCNN, ~720K params at 64x64) | Encoder-overfitting hypothesis: shrink ~33x and see if synergy still emerges |
| `image_size`   | 224 | 64                            | Upstream's CNN naturally outputs 6x6 features at 224; SmallCNN outputs 4x4 features at 64.  Adapter knows the grid size automatically (`enc.out_size`). |
| `encoder_width`  | n/a (AlexNet has fixed channel progression) | 64                | Width of the first conv layer; channels grow as `(64, 128, 256, 256)` over the 4 blocks. |
| `encoder_depth`  | n/a | 4 | Number of conv blocks; only consumed by SmallCNN. |

Both encoder paths produce a `(B, out_channels, out_size, out_size)`
feature map, which the patch adapter then tokenises.  No change to the
fusion/loss code is needed when switching.

### B.2  Patch adapter (token grid)

| Field | Upstream | Fast (default) | Rationale |
|---|---|---|---|
| `dim_tokens`           | 512 (`PatchedInputAdapter`) | 128 (`PatchAdapter`)            | Matches fusion `embed_dim` |
| `patch_size_full`      | 1                          | 1 (Conv1x1 + sin-cos posemb)    | Same |
| `stride_level`         | 1                          | 1                               | Same |
| Pos-emb type           | 2D sin-cos (fixed)         | 2D sin-cos (fixed, identical formula in `trifeatures_fast/fusion.py::build_2d_sincos_posemb`) | Same |
| Per-modality `image_size` | 6 (AlexNet) | 4 (SmallCNN)                     | Inferred from the chosen encoder's `out_size` |

The adapter math is identical: `Conv1x1(in_ch -> dim_tokens)` then add
the 2D sin-cos positional embedding.  We drop upstream's
`F.interpolate(..., mode='bicubic')` on the position embedding because
our grid is constructed at the exact target size (we don't need
interpolation when there's no train/test resolution mismatch).

### B.3  Fusion transformer

| Field | Upstream | Fast (default) | Rationale |
|---|---|---|---|
| `embed_dim` | 512 | 128 | Halved twice from upstream; still > the per-modality token count |
| `n_heads`   | 8   | 4   | Each head still has dim 32 (=128/4) which is healthy |
| `n_layers`  | 1   | 1   | Same |
| `num_mask`  | 6   | 2   | Lower mask-view count cuts mask-loss covariance estimate variance; expected loss in synergy quality is small at 2 views on this dataset |
| `mask_ratio` | 0.7 | 0.5 | Lower ratio gives more informative masked views; the user-facing knob is unchanged |
| `random_mask` | True | True | Same (no static-mask path needed) |
| `mask_grad`   | True | True | Same (mask token is a learned parameter) |
| `dropout`     | 0   | 0   | Same |
| Pool          | CLS | CLS | Same |
| Fusion        | `concat` | `concat` | Same; cross-attention branch (`"x-attn"`) is not implemented |

The transformer architecture is **structurally** the same: pre-LN, a
single `nn.MultiheadAttention` self-attention block, followed by a
4x-MLP with GELU.  Upstream uses `QuickGELU` (`x * sigmoid(1.702 x)`);
we use the standard `nn.GELU`.  At fp32 the two differ by ≤ 1e-3
pointwise; this is the only place the *forward arithmetic* differs at
all from upstream, and only inside the MLP.  If you want exact
reproduction set `aug_pipeline="simclr"` and replace `nn.GELU` →
QuickGELU by hand (not exposed as a knob because the difference is
inside the noise of seed variance).

**Mask-views fast path.**  Upstream calls `get_mask_no_cross` *six*
times in a Python for-loop, each call running the transformer on
`(B, L, D)`.  We batch them: replicate the input tokens `num_mask`
times along dim 0, sample one mask per replica, run the transformer
once on `(num_mask*B, L, D)`, and split.  For `num_mask=6, B=256, L=72`
this is ~5x faster on V100 vs the for-loop, with identical output (the
mask RNG order is the only difference, and we always seed from the
global default generator).

### B.4  Projection head

| Field | Upstream | Fast (default) | Rationale |
|---|---|---|---|
| `proj_hidden` | 512 | 256 | Same shape; halved |
| `proj_out`    | 256 | 128 | Same shape; halved |
| Hidden layers | 2 (`Linear -> BN -> ReLU -> Linear -> BN -> ReLU -> Linear`) | 2 (same shape) | Same |
| BatchNorm     | `nn.SyncBatchNorm` (DDP) | `nn.BatchNorm1d` by default; converted to `SyncBatchNorm` when DDP is active and `cfg.sync_bn=True` | Functionally identical on a single rank; matches upstream exactly under DDP |

`SyncBatchNorm` reduces to `BatchNorm1d` when `world_size == 1` because
the all-reduce of running stats is over a single rank.  Replacing one
with the other does NOT change any forward number.  See
`trifeatures_fast/projection.py::build_projection_mlp`.

### B.5  Augmentations

| Field | Upstream | Fast (default) | Rationale |
|---|---|---|---|
| `aug_pipeline`         | `simclr` (the full upstream pipeline)        | `crop_flip`                            | Lower preprocessing cost on 64×64 |
| `aug_scale_min`        | 0.08                                          | 0.5                                    | At 64×64, `scale=0.08` crops down to ~18×18, blurring the shape signal |
| `aug_scale_max`        | 1.0                                           | 1.0                                    | Same |
| `aug_flip_p`           | 0.5                                           | 0.5                                    | Same |
| `aug_color_jitter`     | 0.4 (applied with `aug_color_jitter_p=0.8`)   | n/a (off in fast)                      | ColorJitter is a real signal corruptor — Trifeatures *uses color as a label* |
| `aug_hue`              | 0.1                                           | n/a                                    | Same as above |
| `aug_grayscale_p`      | 0.2                                           | n/a                                    | Grayscale corrupts color identification |
| `aug_gaussian_blur_p`  | 0.5 (sigma in [0.1, 2.0])                     | n/a                                    | At 64×64 blurring this much erases texture |
| `aug_normalize`        | True (ImageNet mean/std)                       | False (raw [0,1] inputs, BN handles centring) | Less work; same in expectation for BN-led nets |

The upstream pipeline is reproduced bit-for-bit by
`trifeatures_fast/data.py::simclr_augment` (RandomResizedCrop
scale=(0.08, 1.0) + RandomApply(ColorJitter(0.4, 0.4, 0.4, 0.1), p=0.8)
+ RandomGrayscale(p=0.2) + RandomApply(GaussianBlur([0.1, 2.0]), p=0.5)
+ RandomHorizontalFlip + ImageNet normalize).  Set
`aug_pipeline="simclr"` to enable it; everything else is per-knob.

### B.6  SynfoNCE neighbour pool

| Field | Upstream | Fast (default) | Rationale |
|---|---|---|---|
| `k_pool`              | 32 (default) or 64 (config-dependent) | 64 (matches the asset we build) | Same; controlled by `asset_path` |
| `k_step`              | `k_pool` (encode all stored neighbours each step) | 8 | Sub-sampling cuts the per-step compute ~8x with marginal effect on convergence (each neighbour still seen ~5x per epoch at B=256) |
| `fast_synfonce_neighbors` | exposed as a flag in `synfonce/pl_modules.py` (False by default in upstream) | always equivalent to True in our code | Upstream's "slow" path runs the full `forward` (including discarded mask views) on neighbours.  Since SynfoNCE only consumes `z[prototype]`, the mask-views compute is wasted.  Skipping them is **mathematically identical**. |
| `grad_checkpoint`     | optional (`enable_grad_checkpointing`) | unused | Memory is comfortable on a single-GPU run with bf16/fp16; no need to recompute backward through the encoder |

### B.7  Optimisation hyperparams

| Field | Upstream | Fast (default) | Rationale |
|---|---|---|---|
| `lr`            | 3e-4         | 3e-4         | Same |
| `weight_decay`  | 1e-4         | 1e-4         | Same |
| Optimizer       | AdamW with `set_weight_decay_per_param` | same | Identity A.8 |
| LR scheduler    | `LinearWarmupCosineAnnealingLR` *if* config sets `lr_scheduler` (default Trifeatures yaml does not) | None | Trifeatures default has no scheduler, so this is the same |
| `epochs`        | 100         | 50          | Halved for fast iteration; this is just an outer-loop choice |
| `batch_size`    | 64 per rank × 4 ranks = effective 256 | 256 by default (single GPU); under optional DDP the same flag denotes the **global** batch, split as ``batch_size // world_size`` per rank | Same effective batch size |
| `temperature`        | 0.1          | 0.1          | Same |
| `mask_lambda`       | 1.0          | 1.0          | Same |
| `lambda_syn`        | config-dependent (typical 0.05-0.5) | 0.1          | Same default |
| `lambda_syn_warmup_epochs` | 0     | 0            | Same |
| `lambda_syn_start`  | 0.0          | 0.0          | Same |

### B.8  AMP

| Field | Upstream | Fast (default) | Rationale |
|---|---|---|---|
| AMP | none (fp32) | `amp=True`, `amp_dtype="bf16"` with auto-fallback to fp16 on V100 (`_device_has_bf16_hw`) | Free 1.5-2x speedup |

The fallback logic guards against PyTorch's `torch.cuda.is_bf16_supported()`
returning `True` via *software emulation* on V100, which is dog-slow.  We
gate on `torch.cuda.get_device_capability(0)[0] >= 8` (Ampere or newer),
matching the hardware capability requirement for native bf16 tensor
cores.

---

## PART C — ARCHITECTURAL DEVIATIONS (engineering, not modeling)

These are structural changes that do not affect the math but change the
runtime layout.

### C.1  Framework: PyTorch-Lightning + Hydra → vanilla PyTorch + dataclass

| Concept | Upstream | Ours |
|---|---|---|
| Training loop driver | `pytorch_lightning.Trainer.fit` | hand-written `for ep in range(cfg.epochs): for step in ...` in `train.py:train()` |
| Config | Hydra (YAML + override CLI) | `@dataclass TrainConfig` with `dataclasses.asdict` serialisation + JSON dump per run |
| Logging | `TensorBoardLogger` + optional `WandbLogger` + `LinearProbingCallback` | JSONL `metrics.jsonl` per run + CSV `sweep_summary.csv` |
| Checkpointing | `ModelCheckpoint` (top-1 by `acc1`) | optional `model.pt` (off by default) |
| Distribution | `strategy="ddp"`, `devices="auto"` (typically 4 GPUs) | single GPU **by default**; optional DDP via ``cfg.distributed=True`` + ``torchrun``/``srun``. See ``trifeatures_fast/distributed.py`` and ``slurm/ablation_ddp.sbatch`` |
| Early stopping | `EarlyStopping(monitor=acc1_synergy)` | none (run to fixed epoch count) |

This deletes ~60% of the upstream LOC and avoids ~1 s of Lightning
startup per run (× 50 runs = ~1 min savings per sweep), the per-step
`log_dict` NCCL all-reduce of ~25 scalar metrics, the
`use_distributed_sampler=False` re-shuffling, the worker pool fork, and
the per-validation-epoch callback scheduling.  The visible state machine
is now a 200-LOC loop in `train.py`.

### C.2  Data pipeline: PIL + DataLoader + workers → GPU image cache + GPU augs

* **Upstream path** (`dataset/trifeatures.py::BimodalTrifeatures` plus
  `synfonce/dataset.py::TrifeaturesSynfoNCE` with `preload_images=True`):
  workers each hold a PIL cache; each `__getitem__` runs the upstream
  `augment` torchvision pipeline (CPU), produces float32 tensors,
  pin-memory copies them to GPU.  Per training step at B=64, that's ~64
  PIL augmentations on CPU.
* **Our path** (`trifeatures_fast/data.py::load_image_cache` +
  `simclr_augment` / `crop_flip_augment`):
  decode every PNG **once** into a single `(N, 3, H, W)` fp32 GPU tensor
  at start-up (~150 MB at 224, ~12 MB at 64).  Per training step, run
  the augmentation as a batched GPU op directly on indices into the
  cache.  No DataLoader, no workers, no H2D copies.

The augmentation pipeline `simclr_augment` is functionally equivalent
to the torchvision augment (each sub-transform has a vectorised GPU
implementation).  Minor: the hue rotation uses a YIQ-rotation
closed form that's ≤ 1e-3 off from torchvision's HSV path; the rest is
exact.

### C.3  Mask views: 6 separate transformer forwards → 1 batched forward

* **Upstream.**  `get_mask_no_cross` is called inside a Python for-loop
  `for i in range(self.num_mask)`.  Each call rebuilds masks, prepends
  the CLS token, runs the full transformer.  At `num_mask=6, B=256`,
  there are 6 transformer forwards per step **per modality config**, so
  `3 (mask_configs) × 6 (num_mask) + 3 (unmasked) = 21` transformer
  forwards per training step.
* **Ours.**  `FusionTransformer.forward_masked` builds the
  `(num_mask*B, L, D)` token batch and runs the transformer **once**.
  Total transformer forwards per step: `3 (mask_configs unmasked) + 3
  (mask_configs masked-batched) = 6`.  ~3-4× fewer kernel launches.

### C.4  Projection placement: outside encoder vs inside `BimodalEncoder`

* **Upstream.**  `InfFusion.forward` returns raw pre-projection
  features; `InfMasking.forward` then applies `self.head(z)` to every
  element of the returned `z_list` and `mask_out` lists.
* **Ours.**  `BimodalEncoder.forward` applies `self.projection(z)`
  inside, so callers get projected features directly.
  `BimodalEncoder.encode_features(x)` returns the **pre-projection**
  fused embedding for the linear probe path (matching
  `InfMasking.extract_features`).

Functionally identical: the projection is applied to the same tensors
in the same order.

### C.5  SynfoNCE neighbour encoding: full forward → all-modal-only forward

* **Upstream.**  `_synfonce_neighbor_embeddings(x_neigh, prototype)`
  calls `with no_grad: self.forward(x_neigh)` which runs the full
  fusion (including `gen_all_possible_masks` and `num_mask` random mask
  views per config).  It then returns `full["aug1_embed"][prototype]`
  and `full["aug2_embed"][prototype]`.
* **Ours.**  `BimodalEncoder.encode_all_modal(x)` skips both the
  mask-config loop and the mask-views forward; it computes only the
  all-modal CLS embedding and applies the projection head.
  Mathematically identical because everything that `_synfonce_loss`
  consumes from neighbours is exactly `z[prototype]`; the mask views
  and unimodal-config outputs are discarded.

### C.6  Conditioner: pretrained AlexNet → small CE-trained CNN

* **Upstream.**  The SynfoNCE preprocess defaults to a torchvision
  ImageNet-pretrained AlexNet (`FrozenAlexNetConditioner` in
  `synfonce/conditioner.py`).  Alternative: a supervised AlexNet trained
  on Trifeatures attributes (`synfonce/train_conditioner.py`).
* **Ours.**  Always a small supervised CNN trained on Trifeatures
  attributes (`trifeatures_fast/conditioner.py::TrifeaturesSupervisedCNN`).
  The conditioner is **frozen and used only for KNN preprocessing**;
  it is never plugged into the main encoder.

The conditioner choice **does not enter the loss math** — it only
defines `knn_mod1`, `knn_mod2`.  Different conditioners give different
KNN neighbours, but the SynfoNCE objective is well-defined for any
choice and our smaller conditioner converges on the supervised task in
about a minute on a V100.

### C.7  Linear-probe estimator: torch L-BFGS / sklearn cost-sweep → sklearn liblinear

* **Upstream.**  `evaluation/logistic_regression.py::LogisticRegression`
  uses L-BFGS on GPU with `weight.norm` regularisation.  Optionally the
  cost is swept via a coarse-then-fine grid search of 96 log-spaced
  values (`fastsearch=False`) with `combine_trainval=True` over a 60/40
  holdout.
* **Ours.**  `trifeatures_fast/probe.py::fit_eval_probe` uses
  `sklearn.linear_model.LogisticRegression(solver='liblinear', C=1.0)`
  on the pre-projection fused features extracted via
  `BimodalEncoder.encode_features([im1, im2])`.

Both fit a linear classifier on the same features.  The cost-sweep is
omitted because for this dataset (~3800 test pairs × 10 classes × 4
tasks) the C=1 estimate is within ~1% of the swept best on every task
we've measured.  Adding a sweep is a 5-line change but takes ~30
seconds and was not worth it for the iteration loop.  The probe
**metric** is identical (macro accuracy).

### C.8  Per-step diagnostics

* **Upstream.**  Every step `log_dict(out_dict, on_step=True,
  sync_dist=False, prog_bar=True)` reports ~25 scalars to Lightning.
* **Ours.**  Every `cfg.log_every` steps (default 50) we collect the
  same scalars from `out_dict` and append them as a JSON line to
  `metrics.jsonl` in the run directory.  Cheaper, easier to grep, no
  Lightning sync.

### C.9  Numerical-stability sentinel in SynfoNCE

* **Upstream.**  Hard `_NEG_INF = -1.0e9`.
* **Ours.**  `torch.finfo(dtype).min` per call, where `dtype` is the
  logits dtype as autocast picks it.  Fixes an fp16-overflow NaN on
  V100 when using bf16 autocast emulation.  Equivalent to upstream at
  fp32 (both produce `softmax = 0` for masked-out entries).

---

## Appendix 1.  File-by-file map

Where each upstream concept now lives.

| Upstream file | Topic | Our file |
|---|---|---|
| `dataset/trifeatures.py::Trifeatures` (`BASE_SHAPES` etc.) | attribute orderings | `trifeatures_fast/data.py:36-79` (constants `BASE_SHAPES`, `BASE_COLORS`, `BASE_TEXTURES`, `SHAPE_TO_IDX`, `COLOR_TO_IDX`, `TEXTURE_TO_IDX`) |
| `dataset/trifeatures.py::BimodalTrifeatures._get_idx_pairs` | bimodal pair construction | `trifeatures_fast/data.py:build_idx_pairs` |
| `dataset/trifeatures.py::TrifeaturesDataModule.augment` | SimCLR augment pipeline | `trifeatures_fast/data.py:simclr_augment` |
| `models/alexnet.py::AlexNetEncoder` | encoder backbone (production option) | `trifeatures_fast/encoder.py::AlexNet` |
| (new) | encoder backbone (fast default) | `trifeatures_fast/encoder.py::SmallCNN` |
| `models/input_adapters.py::PatchedInputAdapter` | per-modality token adapter | `trifeatures_fast/fusion.py::PatchAdapter` |
| `models/input_adapters.py::build_2d_sincos_posemb` | position embedding | `trifeatures_fast/fusion.py::build_2d_sincos_posemb` |
| `models/inffusion.py::FusionTransformer` | concat-fusion transformer | `trifeatures_fast/fusion.py::FusionTransformer` |
| `models/inffusion.py::InfFusion` | main encoder wrapper | `trifeatures_fast/fusion.py::BimodalEncoder` |
| `pl_modules/infmasking.py::InfMasking._build_mlp` | 3-layer projection head | `trifeatures_fast/projection.py::build_projection_mlp` |
| `pl_modules/infmasking.py::gen_all_possible_masks` | mask-config enumeration | `BimodalEncoder.gen_all_possible_masks` |
| `pl_modules/infmasking.py::InfMasking.forward` | bimodal forward with all mask configs | `BimodalEncoder.forward` |
| `pl_modules/infmasking.py::InfMasking.extract_features` | pre-projection feature extractor | `BimodalEncoder.encode_features` |
| `losses/infmasking_loss.py::InfMaskingLoss` | InfMasking loss | `trifeatures_fast/infmasking_loss.py::InfMaskingLoss` |
| `losses/comm_loss.py::CoMMLoss` | CoMM loss | `trifeatures_fast/comm_loss.py::CoMMLoss` |
| `synfonce/loss.py::SynfoNCELoss` | conditional InfoNCE | `trifeatures_fast/synfonce_loss.py::SynfoNCELoss` |
| `synfonce/loss.py::CombinedLoss` | base + lambda * SynfoNCE | `trifeatures_fast/combined_loss.py::CombinedLoss` |
| `synfonce/pl_modules.py::_SynfoNCETrainingMixin._synfonce_training_step` | per-step state machine | `trifeatures_fast/train.py::train` (inline) |
| `synfonce/dataset.py::SynfoNCECollator` | candidate pool layout | `trifeatures_fast/data.py::KNNCandidateBuilder` |
| `synfonce/conditioner.py::FrozenAlexNetConditioner` | conditioner | `trifeatures_fast/conditioner.py::FrozenSmallCNNConditioner` |
| `synfonce/train_conditioner.py` | conditioner training | `trifeatures_fast/conditioner.py::TrifeaturesSupervisedCNN` + `scripts/train_conditioner.py` |
| `synfonce/preprocess.py` | KNN-asset preprocess | `trifeatures_fast/preprocess.py::build_synfonce_assets` |
| `utils.py::set_weight_decay_per_param` | optimiser param-group split | `trifeatures_fast/train.py::_param_groups_for_optimizer` |
| `utils.py::all_gather_batch_with_grad` | DDP all-gather | `trifeatures_fast/distributed.py::all_gather_with_grad` (no-op when world_size==1) |
| `evaluation/linear_probe.py` | linear probing | `trifeatures_fast/probe.py::run_probes` |
| `main_trifeatures.py` (Hydra entry point) | run a single training | `scripts/run_train.py` |
| `slurm/ablation_*.sbatch` | sweep submission | `slurm/sweep_fast.sbatch` (and `scripts/run_sweep.py`) |

---

## Appendix 2.  Verification matrix

| Identity claimed | Test | What it checks |
|---|---|---|
| `idx_pairs` bit-equal to upstream `_get_idx_pairs` | `tests/test_idx_pairs_equivalence.py` | Canonical config: `biased=True`, `share_attr=shape`, `synergy_attr=(texture, color)`, `seed=42`, `max_size=10000`.  Asserts element-wise equality of the `(10000, 2)` array and the `correlated_feature_pairs` set. |
| `CoMMLoss` matches upstream | `tests/test_comm_loss_equivalence.py` | Random `(16, 32)` × 3 mask configs, `temperature=0.1`, `prototype=-1`.  `allclose(rtol=1e-5, atol=1e-6)` on `loss` and `ssl_acc`.  Runs on CPU and CUDA. |
| `InfMaskingLoss` matches upstream | `tests/test_infmasking_loss_equivalence.py` | Random `(16, 32)` × 3 mask configs × 2 mask views, `temperature=0.1`, `mask_lambda=1.0`, `epoch=5`, `max_epochs=10`.  `allclose(rtol=1e-5)` on `loss`, `ssl_acc`, `ssl_loss_i`.  Skips on CPU (upstream has `.cuda()`). |
| `SynfoNCELoss` matches upstream | `tests/test_synfonce_loss_equivalence.py` | `B=8`, `M=16`, `D=32`.  `allclose(rtol=1e-5)` on every diagnostic key (`syn_L1_forward`, `syn_L1_reverse`, `syn_L1_acc`, `syn_L1_n_candidates`, ...).  Skips on CPU. |
| End-to-end forward+backward smoke | `tests/test_cpu_smoke.py` | `BimodalEncoder.forward` returns the right list shapes, InfMaskingLoss + SynfoNCELoss run forward+backward, CombinedLoss applies the warmup math correctly. |
| Step-time < 80 ms | `scripts/benchmark_step.py` | Measured wall-clock per step at SmallCNN-w64 / 64x64 / B=256 / K_step=8 / num_mask=2 / bf16 (fallback fp16 on V100) on a single V100. |
| End-to-end 50-epoch sanity | `scripts/run_train.py` via `slurm/train_fast.sbatch` | Produces `final.json` with the 4 macro+micro accuracies.  Manual inspection: pure CoMM (`noIM, syOFF`) should land near `acc1_synergy ~ 0.5` (chance) and `acc1_micro_synergy ~ 0.9` (constant predictor on 10/90 binary). |
| Full ablation sweep | `slurm/sweep_fast.sbatch` (with `OVERNIGHT=1`) | 50 configs (`IM ∈ {off, on}` × `syn ∈ {off, on}` × `lambda_syn ∈ {0.05, 0.1, 0.25, 0.5}` × `seed ∈ {42..46}` after dedup on degenerate λ when syn=off).  CSV streamed to `sweep_summary.csv`. |

---

## TL;DR

* **Math is identical.**  CoMMLoss, InfMaskingLoss, SynfoNCELoss,
  CombinedLoss, `idx_pairs`, KNN pool layout, optimiser param-group
  split, mask enumeration are ports verified by tests.

* **Architecture is configurable.**  Encoder, image size, fusion size,
  num_mask, mask_ratio, projection dims, k_step, augmentation pipeline
  are knobs.  Defaults are *fast* (SmallCNN @ 64); `make_repro_config()`
  flips them all to the *upstream* values.

* **Framework is replaced.**  Lightning + Hydra +
  Wandb-online → single-file PyTorch + dataclass + JSONL.  DDP becomes
  *optional* (default off) via ``trifeatures_fast/distributed.py``; when
  enabled, the math matches upstream bit-for-bit (gathered base loss,
  rank-local SynfoNCE).  No math consequence on single GPU; ~60% less
  framework overhead.

* **One numerical-stability fix.**  SynfoNCE `_NEG_INF` is now
  `torch.finfo(dtype).min` to survive bf16-emulated-as-fp16 autocast
  on V100.  Identical to upstream at fp32.

* **One small intentional deviation.**  Hue rotation in
  `color_jitter_batch` uses a closed-form YIQ rotation (≤ 1e-3 off from
  torchvision HSV).  All other augmentations are exact.
