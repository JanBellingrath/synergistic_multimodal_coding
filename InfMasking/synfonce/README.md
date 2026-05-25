# SynfoNCE: conditional synergy-biased contrastive regularizer

This subpackage is a **modular, parsimonious** addition to the InfMasking
repository. It is implemented entirely under `synfonce/` plus a handful of
new Hydra configs (`configs/model/{comm,infmasking}_synfonce.yaml`,
`configs/data/trifeatures_synfonce.yaml`,
`configs/train_trifeatures_synfonce.yaml`) and one entry point
(`main_trifeatures_synfonce.py`). **No existing repo file is modified or
deleted.**

The total loss trained is

    L_total = L_base + lambda_syn * L_SynfoNCE,
    L_base in {L_CoMM, L_InfMasking}.

The SynfoNCE term shifts pressure away from redundancy and toward residual
information by contrasting positives against negatives that are similar under
a frozen pretrained AlexNet conditioner (one per modality). See the
specification for the full derivation; relevant section numbers below.

## Package contents

| File                            | Role                                                                       |
| ------------------------------- | -------------------------------------------------------------------------- |
| `conditioner.py`                | Frozen pretrained AlexNet feature extractor (Section 6).                   |
| `preprocess.py`                 | Offline script: builds `U_d` and `KNN_d` tables (Sections 6, 8.1).         |
| `dataset.py`                    | Index-aware Trifeatures subclass + explicit-neighbour collator (8.2-8.3).  |
| `data_module.py`                | Lightning DataModule wrapping the existing Trifeatures pipeline.           |
| `loss.py`                       | `SynfoNCELoss` (Section 5) and `CombinedLoss` wrapper (Section 8.5).       |
| `pl_modules.py`                 | `CoMMSynfoNCE` / `InfMaskingSynfoNCE` thin Lightning subclasses.            |

### Negative samplers

`SynfoNCECollator` exposes a `negative_sampler` flag (added Section 8.3
extension; **does not** modify the upstream KNN behaviour):

* `"knn"` (default): the original conditioner-KNN sampler. Preserved as a
  baseline for ablation. Bit-for-bit equivalent to the original collator.
* `"relational_invalid"`: for each anchor/conditioning side, the sampler
  draws negatives uniformly from pair indices ``j`` that break the synergy
  relation with the anchor:

      r(x_c^a, x_o^+) = 1     (positive: the anchor's own pair, valid by
                                construction in the biased regime)
      r(x_c^a, x_o^-) = 0     (negative: f(t_a) != c_j  for mod1-conditioning,
                                f^{-1}(c_a) != t_j  for mod2-conditioning)

  This is the **minimal** rule-breaking sampler: it does not over-control
  any nuisance attribute beyond the synergy side that defines `r`. The
  asset's KNN tables are ignored in this mode (we still load the asset for
  the `idx_pairs` alignment check). Sampling is with replacement from the
  per-anchor invalid pool. A one-shot `assert_contrast_set_validity`
  structural check runs on the first batch.

  Validation tests live in `synfonce/_relational_sampler_test.py` and use
  a synthetic 200-pair fake dataset so no real Trifeatures PNGs are
  required.

## Workflow

### 1. Preprocess static conditional geometry

Compute the frozen AlexNet embeddings `u_1, u_2` and KNN tables once per
configuration of the dataset. The artifact path encodes a fingerprint of
all the choices that affect the geometry (split, biased flag, attributes,
max_size, seed, conditioner layer, k, etc.).

```bash
python -m synfonce.preprocess \
    --output /tmpdir/$USER/cache/synfonce/trifeatures_biased_seed42_k32.pt \
    --split train \
    --biased \
    --share-attr shape --unique-attr texture --synergy-attr texture color \
    --max-size 10000 --num-per-combination 3 \
    --seed 42 --k 32 \
    --conditioner-layer avgpool
```

The dataset kwargs must match the training config bit-for-bit; otherwise
sample IDs will misalign and the training will raise an error at startup
(`assert_idx_pairs_aligned`).

### 2. Train with the SynfoNCE term

```bash
python main_trifeatures_synfonce.py \
    seed=42 \
    +data=trifeatures_synfonce \
    data.data_module.synfonce_assets_path=/tmpdir/$USER/cache/synfonce/trifeatures_biased_seed42_k32.pt \
    data.data_module.k=32 \
    data.data_module.biased=true \
    +model=comm_synfonce \
    model.model.encoder.embed_dim=512 \
    model.model.lambda_syn=0.1 \
    mode=train \
    +exp_name=SYN-seed_42-k32-l0.1
```

Swap `+model=comm_synfonce` for `+model=infmasking_synfonce` for the
InfMasking-based variant. The provided `run_scripts/trifeatures_synfonce_run.sh`
wraps both preprocessing and training.

### 3. Hyperparameter ranges (Section 9)

| Parameter           | Suggested values                            |
| ------------------- | ------------------------------------------- |
| `lambda_syn`        | 0, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0         |
| `k` (neighbours)    | 8, 16, 32, 64                               |
| `synfonce_temperature` | 0.05, 0.1, 0.2                           |

`lambda_syn=0` reproduces the baseline up to numerical noise (extra neighbour
forwards are still performed but their loss is detached).

## Diagnostics (Section 10)

The training step logs (per step):

* `base_loss`, `syn_loss`, total `loss`,
* `syn_L1`, `syn_L1_forward`, `syn_L1_reverse`,
* `syn_L2`, `syn_L2_forward`, `syn_L2_reverse`,
* `syn_L1_score_gap`, `syn_L2_score_gap`,
* `syn_L1_acc`, `syn_L2_acc`,
* `syn_L1_n_candidates`, `syn_L2_n_candidates`,
* `pool_size`, `batch_size`, `lambda_syn`.

These cover the candidate-set size, positive-vs-negative score gap, and
retrieval accuracy *inside* the conditional candidate set.

## Caveats / assumptions

* Distributed training: the base CoMM/InfMasking loss still uses
  `all_gather_batch_with_grad`. The SynfoNCE term does **not** gather across
  ranks because that would mix candidate sets between anchors on different
  GPUs and break the per-anchor `S_d(i)` semantics. Use single-GPU jobs or
  accept that effective batch behaviour differs.
* Validation/test/linear-probe use the *original* CoMM/InfMasking pipeline
  (`BimodalTrifeaturesMMSSL`), so downstream metrics remain directly comparable
  to the upstream numbers reported in the README.
* The frozen AlexNet conditioner is loaded with ImageNet-1k pretrained weights
  (`AlexNet_Weights.IMAGENET1K_V1`). An untrained conditioner is intentionally
  disallowed in code (see `conditioner.py`); use it only as a *negative
  control* ablation by patching that check.

## CALMIP Olympe notes

The package is HPC-friendly. Recommended Slurm settings for one preprocessing
job and one training job follow `docs/CALMIP_OLYMPE_HPC_OPERATING_SPECIFICATION.md`:

* Preprocess: CPU node or 1 V100, `--mem=32G`, `~10-20 min` for the default
  10K-sample Trifeatures setup.
* Train (CoMM/InfMasking + SynfoNCE): 1 V100, `--mem=64G`, `--time=06:00:00`
  for 100 epochs at `batch_size=64`, `k=32`. The pool size grows roughly as
  `B*(1+2k)` after deduplication, so reduce `batch_size` proportionally if you
  raise `k`.

Stage data and assets under `/tmpdir/$USER/...`; archive trained checkpoints
to `/store/$GROUPE/$USER/...` from a login node *after* the Slurm job
terminates.
