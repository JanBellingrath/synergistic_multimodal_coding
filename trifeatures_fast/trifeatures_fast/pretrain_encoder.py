"""Supervised pretraining of the unimodal image encoder on Trifeatures.

The user goal: instead of training the unimodal encoder jointly with the
downstream multimodal CoMM / InfMasking / SynfoNCE objective, pretrain a
single AlexNet (or any encoder we expose via :func:`make_encoder`) once with
3-way supervised cross-entropy on the Trifeatures attributes
(shape / color / texture, 10 classes each), freeze it, and reuse it across
many downstream multimodal runs.

Design choices
--------------
* **Single encoder, shared by both modalities.**  At downstream time we
  insert the same encoder instance for ``mod1`` and ``mod2``; this matches
  the upstream design where both ``AlexNetEncoder`` instances are
  architecturally identical, and reflects that supervised pretraining sees
  every Trifeatures image once (regardless of which modality it later
  represents).
* **Encoder = backbone only.**  We save just the spatial-feature trunk
  (e.g. ``torchvision.alexnet.features``).  The classification head used at
  pretraining time is discarded; downstream trains its own
  patch-adapter + fusion + projection on top.  The state-dict layout is
  exactly what ``make_encoder(name, ...).load_state_dict()`` accepts, so
  loading at downstream time is a one-liner.
* **AlexNet CE pretrain matches ``synfonce/train_conditioner.py``.**  The
  default ``head_mode="classifier4096"`` trains the full torchvision AlexNet
  through the 4096-d classifier trunk (heads on top of that), with mild
  RandomResizedCrop (no colour jitter).  Only ``backbone.features`` is saved
  for downstream (same tensor the fusion encoder consumes).  The legacy
  ``head_mode="spatial"`` path (features + 256-d bottleneck) is kept for
  ablations.

Output payload
--------------
The saved ``.pt`` file is a dict with::

    {
      "encoder_state_dict": OrderedDict(...),    # backbone-only
      "encoder_name": str,                        # for make_encoder()
      "encoder_kwargs": dict,                     # idem
      "image_size": int,
      "metadata": {test_acc_*, train_acc_*, params, history, ...},
      "config": asdict(PretrainConfig),
    }

so reloading is::

    obj = torch.load(path, map_location="cpu")
    enc = make_encoder(obj["encoder_name"], **obj["encoder_kwargs"])
    enc.load_state_dict(obj["encoder_state_dict"])
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from trifeatures_fast.data import (
    crop_flip_augment,
    labels_from_filenames,
    load_image_cache,
    normalize_imagenet,
    random_resized_crop_flip,
    simclr_augment,
)
from trifeatures_fast.encoder import make_encoder


# ---------------------------------------------------------------------------
# Pretrain config (separate dataclass; orthogonal to TrainConfig).
# ---------------------------------------------------------------------------

@dataclass
class PretrainConfig:
    # ----- paths -----
    root: str = field(default_factory=lambda: os.environ.get(
        "TRIFEAT_ROOT",
        f"/tmpdir/{os.environ.get('USER', 'user')}/data/trifeatures_3combi"))
    save_path: str = field(default_factory=lambda:
        f"/tmpdir/{os.environ.get('USER', 'user')}/cache/trifeatures_fast/pretrained_encoder.pt")
    log_dir: str = "./runs/pretrain_encoder"

    # ----- encoder -----
    encoder_name: str = "alexnet"          # passed to make_encoder()
    encoder_dropout: float = 0.5            # AlexNet only
    encoder_width: int = 64                 # SmallCNN only
    encoder_depth: int = 4                  # SmallCNN only

    # ----- classifier head -----
    # ``classifier4096``: InfMasking ``TrifeaturesAlexNet`` (features+avgpool+
    #   classifier[:6] -> 4096-d, three heads).  Best for CE on attributes.
    # ``spatial``: legacy Flatten(256*6*6) -> 256-d -> three heads (ablation).
    head_mode: str = "classifier4096"
    head_latent_dim: int = 512              # spatial mode only
    head_dropout: float = 0.5

    # ----- image / augmentation -----
    image_size: int = 224
    # ``mild_crop``: upstream conditioner (RRC 0.7-1.0, no colour jitter/flip).
    aug_pipeline: str = "mild_crop"         # simclr | crop_flip | mild_crop | none
    aug_scale_min: float = 0.7
    aug_scale_max: float = 1.0
    aug_flip_p: float = 0.0
    aug_color_jitter: float = 0.4
    aug_color_jitter_p: float = 0.8
    aug_hue: float = 0.1
    aug_grayscale_p: float = 0.2
    aug_gaussian_blur_p: float = 0.5
    aug_gaussian_blur_sigma: Tuple[float, float] = (0.1, 2.0)
    aug_normalize: bool = True

    # ----- optimisation -----
    seed: int = 42
    epochs: int = 100
    batch_size: int = 128
    lr: float = 1e-3
    weight_decay: float = 1e-4
    loss_mean: bool = True                  # average the three CE terms (upstream)
    lr_scheduler: str = "cosine"            # cosine | none

    # ----- AMP / device -----
    amp: bool = True
    amp_dtype: str = "bf16"                 # {"bf16", "fp16", "off"}
    device: str = "cuda"

    # ----- logging -----
    log_every: int = 50
    eval_every: int = 1
    eval_max_aug: int = 0                   # 0 = no aug at eval (centre-crop)


def make_repro_pretrain_config(**overrides) -> PretrainConfig:
    """AlexNet @ 224 + mild-crop CE (matches synfonce/train_conditioner)."""
    return PretrainConfig(**overrides)


# ---------------------------------------------------------------------------
# Pretrain models (two head modes; same forward signature).
# ---------------------------------------------------------------------------

class TrifeaturesAlexNetPretrain(nn.Module):
    """Port of ``InfMasking/synfonce/train_conditioner.TrifeaturesAlexNet``."""

    NUM_CLASSES = 10

    def __init__(self, dropout: float = 0.5) -> None:
        super().__init__()
        from torchvision.models import alexnet
        self.backbone = alexnet(weights=None, dropout=dropout)
        self.encoder = self.backbone.features
        self.shape_head = nn.Linear(4096, self.NUM_CLASSES)
        self.color_head = nn.Linear(4096, self.NUM_CLASSES)
        self.texture_head = nn.Linear(4096, self.NUM_CLASSES)

    def _trunk4096(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone.features(x)
        feats = self.backbone.avgpool(feats)
        feats = torch.flatten(feats, 1)
        for layer in list(self.backbone.classifier.children())[:6]:
            feats = layer(feats)
        return feats

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self._trunk4096(x)
        return self.shape_head(z), self.color_head(z), self.texture_head(z)


class PretrainSpatialHeadModel(nn.Module):
    """Legacy: spatial feature maps -> bottleneck -> three heads."""

    NUM_CLASSES = 10

    def __init__(
        self,
        encoder_name: str = "alexnet",
        encoder_kwargs: Optional[dict] = None,
        latent_dim: int = 512,
        head_dropout: float = 0.5,
    ) -> None:
        super().__init__()
        self.encoder_name = encoder_name
        self.encoder_kwargs = dict(encoder_kwargs or {})
        self.encoder = make_encoder(encoder_name, **self.encoder_kwargs)
        feat_dim = int(self.encoder.out_channels) * int(self.encoder.out_size) ** 2
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(head_dropout),
            nn.Linear(feat_dim, latent_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(head_dropout),
        )
        self.shape_head = nn.Linear(latent_dim, self.NUM_CLASSES)
        self.color_head = nn.Linear(latent_dim, self.NUM_CLASSES)
        self.texture_head = nn.Linear(latent_dim, self.NUM_CLASSES)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.classifier(self.encoder(x))
        return self.shape_head(z), self.color_head(z), self.texture_head(z)


# Back-compat alias.
PretrainEncoderModel = PretrainSpatialHeadModel


def build_pretrain_model(cfg: PretrainConfig, encoder_kwargs: dict) -> nn.Module:
    if cfg.encoder_name in ("alexnet", "alexnet_like"):
        if cfg.head_mode == "classifier4096":
            return TrifeaturesAlexNetPretrain(dropout=cfg.encoder_dropout)
        if cfg.head_mode == "spatial":
            return PretrainSpatialHeadModel(
                encoder_name=cfg.encoder_name,
                encoder_kwargs=encoder_kwargs,
                latent_dim=cfg.head_latent_dim,
                head_dropout=cfg.head_dropout,
            )
        raise ValueError(f"Unknown head_mode: {cfg.head_mode!r}")
    if cfg.encoder_name == "small_cnn":
        return PretrainSpatialHeadModel(
            encoder_name="small_cnn",
            encoder_kwargs=encoder_kwargs,
            latent_dim=cfg.head_latent_dim,
            head_dropout=cfg.head_dropout,
        )
    raise ValueError(f"Unknown encoder_name: {cfg.encoder_name!r}")


# ---------------------------------------------------------------------------
# Augmentation dispatch (mirrors train.py::_augment_two_views, but single-view).
# ---------------------------------------------------------------------------

def _ce_loss(ls, lc, lt, y: torch.Tensor, cfg: PretrainConfig) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    cs = F.cross_entropy(ls, y[:, 0])
    cc = F.cross_entropy(lc, y[:, 1])
    ct = F.cross_entropy(lt, y[:, 2])
    loss = (cs + cc + ct) / 3.0 if cfg.loss_mean else (cs + cc + ct)
    return loss, cs, cc, ct


def _augment_single_view(images: torch.Tensor, cfg: PretrainConfig) -> torch.Tensor:
    if cfg.aug_pipeline == "mild_crop":
        x = random_resized_crop_flip(
            images, cfg.image_size,
            scale=(cfg.aug_scale_min, cfg.aug_scale_max),
            flip_p=cfg.aug_flip_p,
        )
        if cfg.aug_normalize:
            x = normalize_imagenet(x)
        return x
    if cfg.aug_pipeline == "simclr":
        return simclr_augment(
            images, cfg.image_size,
            crop_scale=(cfg.aug_scale_min, cfg.aug_scale_max),
            color_jitter=cfg.aug_color_jitter,
            color_jitter_p=cfg.aug_color_jitter_p,
            hue=cfg.aug_hue,
            grayscale_p=cfg.aug_grayscale_p,
            gaussian_blur_p=cfg.aug_gaussian_blur_p,
            gaussian_blur_sigma=cfg.aug_gaussian_blur_sigma,
            flip_p=cfg.aug_flip_p,
            normalize=cfg.aug_normalize,
        )
    if cfg.aug_pipeline == "crop_flip":
        return crop_flip_augment(
            images, cfg.image_size,
            crop_scale=(cfg.aug_scale_min, cfg.aug_scale_max),
            flip_p=cfg.aug_flip_p,
            normalize=cfg.aug_normalize,
        )
    if cfg.aug_pipeline == "none":
        from trifeatures_fast.data import center_crop_resize
        v = center_crop_resize(images, cfg.image_size)
        if cfg.aug_normalize:
            v = normalize_imagenet(v)
        return v
    raise ValueError(f"Unknown aug_pipeline: {cfg.aug_pipeline!r}")


# ---------------------------------------------------------------------------
# AMP autocast (mirrors train.py).
# ---------------------------------------------------------------------------

def _device_has_bf16_hw() -> bool:
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability(0)
    return major >= 8


def _make_autocast(cfg: PretrainConfig):
    from contextlib import nullcontext
    if not cfg.amp or cfg.amp_dtype == "off":
        return (lambda: nullcontext()), False
    if cfg.amp_dtype == "bf16":
        if not _device_has_bf16_hw():
            return (lambda: torch.cuda.amp.autocast(dtype=torch.float16)), True
        return (lambda: torch.cuda.amp.autocast(dtype=torch.bfloat16)), False
    if cfg.amp_dtype == "fp16":
        return (lambda: torch.cuda.amp.autocast(dtype=torch.float16)), True
    raise ValueError(f"Unknown amp_dtype: {cfg.amp_dtype!r}")


# ---------------------------------------------------------------------------
# Evaluation: clean centre-crop forward + per-attribute accuracies.
# ---------------------------------------------------------------------------

@torch.no_grad()
def _evaluate(model: PretrainEncoderModel,
              images: torch.Tensor,
              labels: torch.Tensor,
              image_size: int,
              normalize: bool,
              batch_size: int = 256) -> Tuple[float, float, float]:
    from trifeatures_fast.data import center_crop_resize
    model.eval()
    N = images.shape[0]
    a_s = a_c = a_t = 0
    for s in range(0, N, batch_size):
        e = min(s + batch_size, N)
        x = images[s:e].float()
        x = center_crop_resize(x, image_size)
        if normalize:
            x = normalize_imagenet(x)
        ls, lc, lt = model(x)
        y = labels[s:e]
        a_s += (ls.argmax(1) == y[:, 0]).sum().item()
        a_c += (lc.argmax(1) == y[:, 1]).sum().item()
        a_t += (lt.argmax(1) == y[:, 2]).sum().item()
    return a_s / N, a_c / N, a_t / N


# ---------------------------------------------------------------------------
# Build the encoder kwargs dict for ``make_encoder``.
# ---------------------------------------------------------------------------

def _encoder_kwargs_from_cfg(cfg: PretrainConfig) -> dict:
    if cfg.encoder_name == "small_cnn":
        return dict(image_size=cfg.image_size,
                    width=cfg.encoder_width, depth=cfg.encoder_depth)
    if cfg.encoder_name in ("alexnet", "alexnet_like"):
        return dict(image_size=cfg.image_size, dropout=cfg.encoder_dropout)
    return dict(image_size=cfg.image_size)


# ---------------------------------------------------------------------------
# Main entry point.
# ---------------------------------------------------------------------------

def pretrain_encoder(cfg: PretrainConfig) -> Dict:
    """Run supervised CE pretraining and return a metrics dict.

    Side effect: writes ``cfg.save_path`` (the encoder backbone state-dict +
    metadata) and ``{cfg.log_dir}/metrics.jsonl`` + ``{cfg.log_dir}/final.json``.
    """
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    os.makedirs(cfg.log_dir, exist_ok=True)
    os.makedirs(os.path.dirname(cfg.save_path) or ".", exist_ok=True)

    device = cfg.device
    print(f"[pretrain] loading data from {cfg.root}")
    images_train, names_train = load_image_cache(
        cfg.root, "train", image_size=cfg.image_size,
        device=device, dtype=torch.float32)
    images_test, names_test = load_image_cache(
        cfg.root, "test", image_size=cfg.image_size,
        device=device, dtype=torch.float32)
    labels_train = torch.from_numpy(labels_from_filenames(names_train)).to(device)
    labels_test = torch.from_numpy(labels_from_filenames(names_test)).to(device)
    print(f"[pretrain] train={images_train.shape} test={images_test.shape}")

    encoder_kwargs = _encoder_kwargs_from_cfg(cfg)
    model = build_pretrain_model(cfg, encoder_kwargs).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[pretrain] model = {cfg.encoder_name} head_mode={cfg.head_mode} "
          f"(image_size={cfg.image_size}) params={n_params} aug={cfg.aug_pipeline}")

    opt = torch.optim.AdamW(model.parameters(),
                            lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = None
    if cfg.lr_scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=max(1, cfg.epochs))
    elif cfg.lr_scheduler != "none":
        raise ValueError(f"Unknown lr_scheduler: {cfg.lr_scheduler!r}")
    make_autocast, use_scaler = _make_autocast(cfg)
    scaler = torch.cuda.amp.GradScaler() if use_scaler else None

    log_path = os.path.join(cfg.log_dir, "metrics.jsonl")
    log_fp = open(log_path, "w", buffering=1)

    def log(d):
        log_fp.write(json.dumps(d) + "\n")

    history = []
    N_train = images_train.shape[0]
    steps_per_epoch = max(1, N_train // cfg.batch_size)
    global_step = 0
    t_start = time.time()

    best_overall = -1.0
    best_payload = None
    for ep in range(cfg.epochs):
        model.train()
        perm = torch.randperm(N_train, device=device)
        total_loss = 0.0
        loss_s = loss_c = loss_t = 0.0
        for step in range(steps_per_epoch):
            s = step * cfg.batch_size
            e = s + cfg.batch_size
            idx = perm[s:e]
            x = images_train.index_select(0, idx)
            x = _augment_single_view(x, cfg)
            y = labels_train.index_select(0, idx)

            with make_autocast():
                ls, lc, lt = model(x)
                loss, cs, cc, ct = _ce_loss(ls, lc, lt, y, cfg)

            if not torch.isfinite(loss):
                print(f"[pretrain] non-finite loss at step={global_step}, exiting.")
                raise RuntimeError("non-finite loss")

            opt.zero_grad(set_to_none=True)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                opt.step()

            total_loss += float(loss.item())
            loss_s += float(cs.item()); loss_c += float(cc.item()); loss_t += float(ct.item())

            if global_step % cfg.log_every == 0:
                log({"step": global_step, "epoch": ep,
                     "loss": float(loss.item()),
                     "loss_shape": float(cs.item()),
                     "loss_color": float(cc.item()),
                     "loss_texture": float(ct.item())})
            global_step += 1

        avg = total_loss / max(steps_per_epoch, 1)
        if (ep + 1) % cfg.eval_every == 0 or ep == cfg.epochs - 1:
            a_s, a_c, a_t = _evaluate(
                model, images_test, labels_test,
                image_size=cfg.image_size,
                normalize=cfg.aug_normalize,
                batch_size=cfg.batch_size)
            tr_a_s, tr_a_c, tr_a_t = _evaluate(
                model, images_train, labels_train,
                image_size=cfg.image_size,
                normalize=cfg.aug_normalize,
                batch_size=cfg.batch_size)
            elapsed = time.time() - t_start
            overall = (a_s + a_c + a_t) / 3.0
            row = dict(
                epoch=ep, loss=avg,
                loss_shape=loss_s / max(steps_per_epoch, 1),
                loss_color=loss_c / max(steps_per_epoch, 1),
                loss_texture=loss_t / max(steps_per_epoch, 1),
                test_acc_shape=a_s, test_acc_color=a_c, test_acc_texture=a_t,
                test_acc_overall=overall,
                train_acc_shape=tr_a_s, train_acc_color=tr_a_c, train_acc_texture=tr_a_t,
                elapsed_s=elapsed,
            )
            history.append(row)
            log({"epoch_eval": row})
            print(f"[pretrain] ep={ep:03d} loss={avg:.4f} "
                  f"test_acc s/c/t = {a_s:.3f}/{a_c:.3f}/{a_t:.3f} (overall {overall:.3f}) "
                  f"train_acc s/c/t = {tr_a_s:.3f}/{tr_a_c:.3f}/{tr_a_t:.3f} "
                  f"elapsed={elapsed:.1f}s")
            if overall > best_overall:
                best_overall = overall
                best_payload = {
                    "encoder_state_dict": model.encoder.state_dict(),
                    "encoder_name": cfg.encoder_name,
                    "encoder_kwargs": encoder_kwargs,
                    "image_size": cfg.image_size,
                    "metadata": {
                        "test_acc_shape": float(a_s),
                        "test_acc_color": float(a_c),
                        "test_acc_texture": float(a_t),
                        "test_acc_overall": float(overall),
                        "train_acc_shape": float(tr_a_s),
                        "train_acc_color": float(tr_a_c),
                        "train_acc_texture": float(tr_a_t),
                        "best_test_acc_overall": float(best_overall),
                        "best_epoch": int(ep),
                        "encoder_params": int(sum(
                            p.numel() for p in model.encoder.parameters())),
                        "total_params": int(n_params),
                        "head_mode": cfg.head_mode,
                        "aug_pipeline": cfg.aug_pipeline,
                        "aug_normalize": cfg.aug_normalize,
                    },
                    "config": asdict(cfg),
                }
        else:
            print(f"[pretrain] ep={ep:03d} loss={avg:.4f}")

        if scheduler is not None:
            scheduler.step()

    # Final evaluation.
    a_s, a_c, a_t = _evaluate(model, images_test, labels_test,
                              image_size=cfg.image_size,
                              normalize=cfg.aug_normalize,
                              batch_size=cfg.batch_size)
    tr_a_s, tr_a_c, tr_a_t = _evaluate(model, images_train, labels_train,
                                       image_size=cfg.image_size,
                                       normalize=cfg.aug_normalize,
                                       batch_size=cfg.batch_size)
    overall = (a_s + a_c + a_t) / 3.0

    payload = {
        "encoder_state_dict": model.encoder.state_dict(),
        "encoder_name": cfg.encoder_name,
        "encoder_kwargs": encoder_kwargs,
        "image_size": cfg.image_size,
        "metadata": {
            "test_acc_shape": float(a_s),
            "test_acc_color": float(a_c),
            "test_acc_texture": float(a_t),
            "test_acc_overall": float(overall),
            "train_acc_shape": float(tr_a_s),
            "train_acc_color": float(tr_a_c),
            "train_acc_texture": float(tr_a_t),
            "best_test_acc_overall": float(best_overall),
            "encoder_params": int(sum(p.numel() for p in model.encoder.parameters())),
            "total_params": int(n_params),
            "epochs": int(cfg.epochs),
            "wallclock_s": time.time() - t_start,
            "head_mode": cfg.head_mode,
            "aug_pipeline": cfg.aug_pipeline,
            "aug_normalize": cfg.aug_normalize,
        },
        "config": asdict(cfg),
        "history": history,
    }
    save_payload = best_payload if best_payload is not None else payload
    save_payload = dict(save_payload)
    save_payload["history"] = history
    save_payload["metadata"] = dict(save_payload.get("metadata", {}))
    save_payload["metadata"]["epochs"] = int(cfg.epochs)
    save_payload["metadata"]["wallclock_s"] = time.time() - t_start
    save_payload["metadata"]["final_test_acc_shape"] = float(a_s)
    save_payload["metadata"]["final_test_acc_color"] = float(a_c)
    save_payload["metadata"]["final_test_acc_texture"] = float(a_t)
    save_payload["metadata"]["final_test_acc_overall"] = float(overall)
    torch.save(save_payload, cfg.save_path)
    with open(os.path.join(cfg.log_dir, "final.json"), "w") as f:
        json.dump(save_payload["metadata"], f, indent=2)
    log_fp.close()
    print(f"[pretrain] saved encoder to {cfg.save_path}")
    print(f"[pretrain] FINAL test acc shape/color/texture = "
          f"{a_s:.3f} / {a_c:.3f} / {a_t:.3f} (overall {overall:.3f})")
    return save_payload["metadata"]


# ---------------------------------------------------------------------------
# Loader: read a pretrained checkpoint and instantiate a fresh encoder.
# ---------------------------------------------------------------------------

def load_pretrained_encoder(path: str, map_location: str = "cpu") -> nn.Module:
    """Reload the pretrained encoder backbone (no classification head).

    The returned module has ``out_channels`` and ``out_size`` attributes (so it
    drops in for ``make_encoder`` downstream) and is in ``eval()`` mode.

    The caller is responsible for freezing parameters via
    ``for p in enc.parameters(): p.requires_grad_(False)`` and for keeping
    the module in eval mode (see :class:`BimodalEncoder.train` override).
    """
    obj = torch.load(path, map_location=map_location)
    if "encoder_state_dict" not in obj:
        raise RuntimeError(
            f"load_pretrained_encoder: checkpoint at {path!r} has no "
            f"'encoder_state_dict' key (got keys {list(obj.keys())}).")
    enc_name = obj.get("encoder_name", "alexnet")
    enc_kwargs = dict(obj.get("encoder_kwargs", {}))
    enc = make_encoder(enc_name, **enc_kwargs)
    missing, unexpected = enc.load_state_dict(obj["encoder_state_dict"], strict=True)
    if missing or unexpected:
        raise RuntimeError(
            f"load_pretrained_encoder: state_dict mismatch (missing={missing}, "
            f"unexpected={unexpected})")
    enc.eval()
    return enc
