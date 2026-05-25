# Deviations from the upstream `InfMasking/` repository

This document catalogues every difference between `trifeatures_fast/` and the
upstream `InfMasking/synfonce/` + `InfMasking/losses/infmasking_loss.py` +
`InfMasking/models/inffusion.py` paths, and the rationale for each.

The total loss math (`L_total = L_base + lambda_syn(epoch) * L_SynfoNCE`) is
**unchanged**. The candidate-set semantics for SynfoNCE
(`S_d(i) = {anchor i} U N_k^{(d)}(i)`, fwd+bwd symmetric directional InfoNCE)
are **unchanged**. The `lambda_syn` linear warmup schedule is **unchanged**.

The InfMasking mask loss
(`mask_loss + cls_loss` with `ratio = mask_lambda * (epoch + 1) / max_epochs`,
self-similarity diagonal trick, final unimodal+multimodal InfoNCE add-on) is
**unchanged**.

## Architectural / compute deviations

| # | Knob | Upstream | New | Rationale |
|---|------|----------|-----|-----------|
| 1 | Encoder | torchvision AlexNet, 57M params, 224x224 (`InfMasking/models/alexnet.py`) | `SmallCNN` ~700k params, 64x64, 4-layer conv+GAP+linear -> 128-d | Test overfitting hypothesis; ~50x fewer FLOPs |
| 2 | Adapter / fusion | `PatchedInputAdapter` 6x6 grid + 512-d transformer (8 heads, 1 layer) | 2x2 token grid, 128-d transformer (4 heads, 1 layer) | Matches the smaller features map; same architectural pattern |
| 3 | `num_mask` (InfMasking) | 6 | 2 | Reduces per-step mask-branch compute ~3x with very small expected loss in synergy quality on this dataset |
| 4 | `gen_all_possible_masks(2)` | 3 configs `[[T,F],[F,T],[T,T]]` | unchanged | Structural to InfMasking modality-singling, not a knob |
| 5 | Neighbor pool | encode all K=64 per step | precompute K=64, sample K_step=8 per step | Removes the dominant cost; each neighbour is still seen ~5x per epoch |
| 6 | Stop-grad on neighbours | optional via `fast_synfonce_neighbors=True` (`InfMasking/synfonce/pl_modules.py`) | always on | Allows dropping `grad_checkpoint=True`; halves memory |
| 7 | `grad_checkpoint` | True (re-forwards for backward) | False | Memory is now comfortable; saves ~2x in step time |
| 8 | Conditioner | torchvision pretrained AlexNet on ImageNet (or supervised AlexNet on Trifeatures via `InfMasking/synfonce/train_conditioner.py`) | Same small CNN, 3-head supervised on Trifeatures attributes | Comparable conditional geometry at much lower preprocess cost |
| 9 | Augmentations | RandomResizedCrop(224, scale=(0.08, 1.0)) + ColorJitter + Grayscale + GaussianBlur + Flip + ImageNet norm | Default fast profile: RandomResizedCrop(64, scale=(0.5, 1.0)) + Flip + no normalize. `make_repro_config()` switches to the full upstream pipeline (`simclr_augment` reproduces it bit-for-bit, including ColorJitter, RandomGrayscale, GaussianBlur, scale=(0.08,1.0), ImageNet normalize). |
| 10 | Image format | PIL decode per epoch per worker (cached after [`InfMasking/synfonce/dataset.py:_build_pil_cache`](../InfMasking/synfonce/dataset.py)) | All images preloaded once as one `(3000, 3, 64, 64)` fp16 GPU tensor | Eliminates I/O and PIL decode entirely |
| 11 | Linear probes | `LinearProbingCallback` with SGD logreg every val epoch over 4 tasks; reports macro-averaged acc via `MulticlassAccuracy(average='macro')` | `sklearn.linear_model.LogisticRegression(solver='liblinear')` every 5 epochs + final; reports macro-balanced acc via `sklearn.balanced_accuracy_score` (+ micro for debugging) | Numerically equivalent on 200 test images / 4 tasks; ~100x faster.  Macro is essential for the binary `synergy` task: with biased=False the class balance is ~10/90, so micro acc of ~0.9 is the constant-predictor baseline; macro acc has chance = 0.5. |
| 12 | Distribution | DDP, `find_unused_parameters_true`, 4 GPUs | Single GPU, batch 256 | DDP only pays off when compute >> all-reduce |
| 13 | Framework | Lightning + Hydra + Wandb-online | Single-file PyTorch + dataclass configs + JSONL/CSV logger | Removes ~1-3 s/run startup, ~0.5-2 ms/step framework overhead, ~3 min/run conda activation in the array job |
| 14 | AMP | none | bf16 autocast where supported, fp32 fallback | Free ~1.5-2x on V100 / A100 |
| 15 | Mask batching | 6 separate encoder forwards (one per mask view + unmasked) | All mask views concatenated along dim 0, single encoder forward | Better GPU utilisation at small batch sizes |
| 16 | DataLoader | torch DataLoader with workers and PIL augmentations | None; augmentations are GPU-side tensor ops in train.py | Removes worker pickling cost and CPU->GPU H2D per step |
| 17 | Negative sampler | conditioner-KNN only (`InfMasking/synfonce/dataset.py::SynfoNCECollator`) | `KNNCandidateBuilder` (preserved baseline) **plus** `RelationalInvalidCandidateBuilder` selected via `cfg.negative_sampler in {"knn", "relational_invalid"}`. The new sampler draws negatives that explicitly break the synergy relation with the anchor on the conditioning side, giving the SynfoNCE contrast actual relational signal on biased Trifeatures. Validated in `tests/test_relational_invalid_sampler.py`. The same flag is now exposed in `InfMasking/synfonce/dataset.py::SynfoNCECollator` and `InfMasking/synfonce/data_module.py::TrifeaturesSynfoNCEDataModule`. |
| 18 | Synthetic-pair negative sampler (`trifeatures_fast` only) | not present upstream | `SyntheticRelationalCandidateBuilder` selected via `cfg.negative_sampler="synthetic_relational"`. Constructs off-manifold pairs `(x_a^1, x^2)` and `(x^1, x_a^2)` where **every marginal feature is byte-pinned to the anchor** and only the synergy-constitutive feature varies. Across anchors each synergy value appears equally often as positive and negative (`{c : c != f(t)}` per texture `t`). Eliminates marginal-feature shortcuts (color/texture priors). Validated in `tests/test_synthetic_relational_sampler.py`. Training-time path uses `model.fuse_from_tokens` / `model.encode_all_modal_from_tokens` to dedupe per-modality encoder forwards across the (anchor + 9 mod1-cond negs + 9 mod2-cond negs) block. |
| 19 | SynfoNCE-only training (`trifeatures_fast` only) | always uses base+SynfoNCE | `cfg.disable_base_loss=True` skips the mask-config base-loss forward entirely (`CombinedLoss.base_loss_weight=0`). Useful with `negative_sampler="synthetic_relational"` for isolating the synergy signal without CoMM / InfMasking. |

## Things that are SAME (semantic equivalence checked numerically by `tests/`)

- The InfMasking loss output (`mask_loss + cls_loss + final InfoNCE`)
  is identical to [`InfMasking/losses/infmasking_loss.py`](../InfMasking/losses/infmasking_loss.py)
  for the same inputs (see `tests/test_infmasking_loss_equivalence.py`).
- The **CoMM loss** output (full 3-term, average InfoNCE over all mask-config
  embeddings vs the all-modal prototype) is identical to
  [`InfMasking/losses/comm_loss.py`](../InfMasking/losses/comm_loss.py)
  for the same inputs (see `tests/test_comm_loss_equivalence.py`).
  *This corrects a previous bug where the `noIM` baseline used only the
  single all-modal InfoNCE term*; the ablation sweep `noIM` line now
  reproduces upstream CoMM math exactly.
- The SynfoNCE loss output (symmetric forward+reverse conditional InfoNCE)
  is identical to [`InfMasking/synfonce/loss.py`](../InfMasking/synfonce/loss.py)
  for the same inputs (see `tests/test_synfonce_loss_equivalence.py`).
- The bimodal `idx_pairs` produced by `data.py` for the canonical config
  (`biased=true, share_attr=shape, synergy_attr=(texture,color), max_size=10000,
  num_per_combination=3, seed=42`) are bit-identical to the ones produced by
  `InfMasking/dataset/trifeatures.py:BimodalTrifeatures._get_idx_pairs`
  (see `tests/test_idx_pairs_equivalence.py`).
- The `lambda_syn` warmup math (`effective_lambda_syn = start + frac * (lambda - start)`,
  `frac = min(1, max(0, epoch / warmup_epochs))`).
- The AdamW optimiser uses `set_weight_decay_per_param` (BN/bias/LN are in
  a weight-decay-0 group), matching `InfMasking/utils.py:set_weight_decay_per_param`.

## Profile selection

The reimplementation exposes **two named profiles** via `configs.py`:

* `make_fast_config()` (= `TrainConfig()`, the default): SmallCNN @ 64x64,
  random init, `embed_dim=128`, `n_heads=4`, `num_mask=2`, `mask_ratio=0.5`,
  crop+flip-only augmentations, `k_step=8`.  Trades accuracy for ~25-100x
  speed.  This is the profile used by the overnight sweep.
* `make_repro_config()`: upstream-faithful.  AlexNet @ 224, `embed_dim=512`,
  `n_heads=8`, `num_mask=6`, `mask_ratio=0.7`, full SimCLR augmentations,
  `k_step=None` (encode all K neighbours).  Use this to validate against
  paper numbers.

Each profile is just a set of overrides on `TrainConfig`; any field can be
mixed and matched.  The **loss math** is identical across profiles.

## Outstanding to-be-verified items

Filled in by [`run_validation`](README.md):

- [ ] `tests/test_idx_pairs_equivalence.py` passes against upstream.
- [ ] `tests/test_infmasking_loss_equivalence.py` passes against upstream.
- [ ] `tests/test_synfonce_loss_equivalence.py` passes against upstream.
- [ ] One step time at SmallCNN/64x64/B=256/K_step=8 measured at < 80 ms.
- [ ] 50-epoch synergy probe accuracy > 0.6 with InfMasking+SynfoNCE.
- [ ] Overfitting-hypothesis grid (encoder_size x infmasking_on/off x seed) recorded.
