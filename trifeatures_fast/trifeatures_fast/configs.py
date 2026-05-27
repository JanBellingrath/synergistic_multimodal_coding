"""Plain dataclass configs (no Hydra).

The **defaults** are the *fast iteration* profile: SmallCNN @ 64x64, random
init, trained from scratch.  This is the deliberate deviation from upstream
that tests the over-parameterised-AlexNet hypothesis.

The **loss math** (CoMMLoss, InfMaskingLoss, SynfoNCELoss, CombinedLoss) is
preserved bit-for-bit and is validated by the equivalence tests.

Two named profiles bracket the speed/architecture tradeoff:

* ``make_fast_config()``  (the default ``TrainConfig()``):  SmallCNN @ 64x64,
  ``num_mask=2``, ``mask_ratio=0.5``, ``embed_dim=128``, ``n_heads=4``,
  crop+flip-only augmentations, smaller projection, ``k_step=8``.  50-200x
  faster than the AlexNet baseline.

* ``make_repro_config()`` : **upstream-faithful**.  Encoder = AlexNet,
  image size = 224, ``num_mask=6``, ``mask_ratio=0.7``, ``embed_dim=512``,
  ``n_heads=8``, full SimCLR augmentations, 512->256 projection, AdamW with
  weight-decay-per-param-group split, ``k_step = k_pool``.  Reproduces
  ``InfMasking/configs/.../infmasking.yaml`` overridden by
  ``run_scripts/trifeatures_run.sh`` *exactly*.  Use this profile to
  validate against the upstream paper numbers.

Sweep can mix-and-match: any field can be overridden after picking a profile.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Optional, Tuple


def _default_trifeatures_root() -> str:
    user = os.environ.get("USER", "user")
    env = os.environ.get("TRIFEAT_ROOT")
    if env:
        return env
    return f"/tmpdir/{user}/data/trifeatures_3combi"


@dataclass
class TrainConfig:
    # ----- paths -----
    root: str = field(default_factory=_default_trifeatures_root)
    asset_path: Optional[str] = None
    log_dir: str = "./runs/trifeat_fast_default"

    # ----- reproducibility -----
    seed: int = 42

    # ----- optimisation -----
    epochs: int = 50
    batch_size: int = 256
    lr: float = 3e-4
    weight_decay: float = 1e-4
    optimizer_param_groups: bool = True  # upstream: BN/bias/LN -> no weight decay

    # ----- image / augmentation -----
    # Default: small images + crop+flip-only.  Switch to the upstream-faithful
    # ``simclr`` pipeline + image_size=224 via ``make_repro_config()``.
    image_size: int = 64
    aug_pipeline: str = "crop_flip"     # one of {"simclr", "crop_flip", "none"}
    aug_scale_min: float = 0.5
    aug_scale_max: float = 1.0
    aug_flip_p: float = 0.5
    aug_color_jitter: float = 0.4       # only used by aug_pipeline="simclr"
    aug_hue: float = 0.1
    aug_color_jitter_p: float = 0.8
    aug_grayscale_p: float = 0.2
    aug_gaussian_blur_p: float = 0.5
    aug_gaussian_blur_sigma: Tuple[float, float] = (0.1, 2.0)
    # Whether to apply ImageNet mean/std (upstream default).  Off by default
    # for the fast profile (raw [0,1] -> centre the input around 0.5 manually
    # or let BN handle it); on for the repro profile.
    aug_normalize: bool = False

    # ----- encoder -----
    encoder_name: str = "small_cnn"     # one of {"small_cnn", "alexnet"}
    encoder_width: int = 64             # only used by small_cnn
    encoder_depth: int = 4              # only used by small_cnn

    # ----- fusion (fast iteration defaults; flip via make_repro_config) -----
    embed_dim: int = 128
    n_heads: int = 4
    n_layers: int = 1
    num_mask: int = 2
    mask_ratio: float = 0.5
    fusion_dropout: float = 0.0

    # ----- projection head (fast iteration defaults) -----
    proj_hidden: int = 256
    proj_out: int = 128

    # ----- losses -----
    temperature: float = 0.1
    mask_lambda: float = 1.0
    infmasking_enabled: bool = True

    # ----- SynfoNCE -----
    synfonce_enabled: bool = True
    lambda_syn: float = 0.1
    lambda_syn_warmup_epochs: int = 0
    lambda_syn_start: float = 0.0
    synfonce_temperature: Optional[float] = None  # None -> same as temperature
    # k_step: None means "encode all K neighbours per step" (upstream).
    # An explicit int sub-samples K_step of K per anchor (fast iteration).
    # Default = 8 (fast); set to ``None`` in ``make_repro_config`` to use
    # the full K_pool of the asset.
    k_step: Optional[int] = 8
    # SynfoNCE negative sampler. One of:
    #   - "knn"                  : draw negatives via conditioner-space KNN
    #                              (the preserved baseline; requires an asset).
    #   - "relational_invalid"   : pick an existing training pair j whose
    #                              synergy attribute breaks the relation with
    #                              the anchor. Marginals are NOT pinned.
    #   - "synthetic_relational" : construct synthetic pairs with every
    #                              attribute pinned to the anchor EXCEPT the
    #                              synergy-constitutive feature on one side.
    #                              Across anchors each synergy value appears
    #                              equally often as positive and negative.
    #                              Eliminates marginal-feature shortcuts; the
    #                              asset's KNN tables are ignored.
    negative_sampler: str = "knn"
    # Sub-mode for ``synthetic_relational``: which direction of negatives to
    # build. ``"both"`` (default) constructs 2 * (num_vals - 1) negatives per
    # anchor (mod1-cond + mod2-cond). ``"mod1"`` only varies mod2, ``"mod2"``
    # only varies mod1.
    synthetic_directions: str = "both"
    # Sub-mode for ``synthetic_relational``: whether to pin the
    # non-conditioning side's marginal attributes (shape + the other
    # synergy attribute) to the anchor's values. True (default) is the
    # original behaviour validated by ``test_synthetic_relational_sampler.py``
    # -- every marginal except the synergy-constitutive feature on the
    # varying side is byte-identical to the anchor. False relaxes this:
    # the varying side's marginal attributes are sampled uniformly across
    # the dataset, with one negative per "wrong" synergy value on that
    # side (so the pool size is unchanged). False negatives are still
    # excluded by construction (the relation-required synergy value on
    # the varying side is never sampled), so positives remain unique.
    synthetic_pin_marginals: bool = True
    # If True, set the base-loss contribution to total to zero (SynfoNCE-only
    # training). The base loss is still computed when reachable (it touches
    # the same parameters), but its mask-config forward is skipped entirely
    # for ``synthetic_relational + disable_base_loss`` to save compute.
    disable_base_loss: bool = False

    # ----- bimodal pair construction (must match asset) -----
    share_attr: str = "shape"
    unique_attr: str = "texture"
    synergy_attr: Tuple[str, str] = ("texture", "color")
    biased: bool = True
    max_size: int = 10000

    # ----- linear probing -----
    probe_every: int = 5
    probe_final: bool = True
    probe_only_final: bool = False    # skip intermediate probes (sweep mode)
    probe_C: float = 1.0
    probe_max_iter: int = 1000

    # ----- AMP / device -----
    amp: bool = True
    amp_dtype: str = "bf16"   # "bf16", "fp16", or "off"
    device: str = "cuda"

    # ----- pretrained unimodal encoder (frozen multimodal training) -----
    # When ``pretrained_encoder_path`` is set, the encoder weights at that
    # path (saved by :mod:`trifeatures_fast.pretrain_encoder`) are loaded
    # into both modality slots; the patch adapter, fusion transformer,
    # projection head, and any critic remain freshly initialised + trainable.
    #
    # ``share_encoder``: when True, mod1 and mod2 point to the SAME nn.Module
    # instance (typical for the supervised-CE pretrained backbone, where
    # "modality" is just an input slot).
    # ``freeze_encoder``: when True, the encoder parameters are
    # ``requires_grad=False`` and the module is forced into ``eval()`` mode
    # for the entire run.
    # ``latent_cache_path``: when set, every encoder forward at training
    # time is replaced by a lookup into this cache (built once via
    # ``scripts/build_latent_cache.py``). Requires
    # ``pretrained_encoder_path`` and is most efficient under the
    # ``synthetic_relational`` sampler where many pool positions share the
    # same image index.
    pretrained_encoder_path: Optional[str] = None
    share_encoder: bool = False
    freeze_encoder: bool = False
    latent_cache_path: Optional[str] = None

    # ----- logging -----
    log_every: int = 50
    save_model: bool = False  # off by default; turn on to keep weights
    run_name: Optional[str] = None


def make_fast_config(**overrides) -> TrainConfig:
    """Return a TrainConfig with the *fast iteration* defaults.

    Same as ``TrainConfig()`` (the dataclass defaults already are fast).
    Use this profile when you want a 50-epoch run to finish in 2-5 minutes.
    The combined-loss math is **identical** to upstream; only the
    encoder/transformer/augmentation knobs are relaxed.
    """
    cfg = TrainConfig()
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg


def make_repro_config(**overrides) -> TrainConfig:
    """Upstream-faithful defaults (AlexNet + SimCLR augs + 512-d transformer).

    Use this profile to reproduce ``InfMasking/configs/...`` numbers exactly.
    """
    cfg = TrainConfig(
        epochs=100,
        image_size=224,
        aug_pipeline="simclr",
        aug_scale_min=0.08,
        aug_normalize=True,
        encoder_name="alexnet",
        embed_dim=512,
        n_heads=8,
        num_mask=6,
        mask_ratio=0.7,
        proj_hidden=512,
        proj_out=256,
        k_step=None,  # encode all K neighbours per step (upstream)
    )
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg


@dataclass
class SweepConfig:
    """Grid sweep over the axes we actually want to ablate."""
    base: TrainConfig = field(default_factory=make_fast_config)
    encoder_sizes: Tuple[str, ...] = ("small_cnn",)
    encoder_widths: Tuple[int, ...] = (64,)
    infmasking_options: Tuple[bool, ...] = (False, True)
    synfonce_options: Tuple[bool, ...] = (False, True)
    lambda_syn_values: Tuple[float, ...] = (0.05, 0.1, 0.25, 0.5)
    seeds: Tuple[int, ...] = (42, 43, 44, 45, 46)
    out_dir: str = "./runs/sweep_default"
    # When False, each run logs linear-probe scores every ``probe_every`` epochs
    # (plus the final epoch) into ``metrics.jsonl``.
    probe_only_final: bool = True


def maybe_make_run_dir(cfg: TrainConfig) -> str:
    """Resolve the run directory, creating it if needed."""
    if cfg.run_name is None:
        bits = [
            f"enc-{cfg.encoder_name}-w{cfg.encoder_width}",
            f"im-{'IM' if cfg.infmasking_enabled else 'noIM'}",
            f"sy-{cfg.lambda_syn:.3f}" if cfg.synfonce_enabled else "sy-off",
            f"k-{cfg.k_step if cfg.k_step is not None else 'all'}",
            f"seed-{cfg.seed}",
        ]
        cfg = TrainConfig(**{**cfg.__dict__, "run_name": "_".join(bits)})
    run_dir = os.path.join(cfg.log_dir, cfg.run_name)
    os.makedirs(run_dir, exist_ok=True)
    return run_dir
