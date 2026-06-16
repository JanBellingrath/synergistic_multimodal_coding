#!/usr/bin/env python3
"""One-batch smoke checks for the Vision&Touch EE regression benchmark.

Run from the InfMasking repository root after ``dataset/catalog.json`` points to
the directory that directly contains the triangle-real-data ``.h5`` files:

    python run_scripts/visionandtouch_ee_smoke.py
"""

from pathlib import Path
import sys

import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate


DATASET = "visionandtouch"
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))


def _compose_cfg(batch_size: int, k_step: int):
    config_dir = REPO_ROOT / "configs"
    overrides = [
        f"data.data_module.dataset={DATASET}",
        f"data.data_module.batch_size={batch_size}",
        "data.data_module.num_workers=0",
        "model=synfonce",
        "model.model.encoder.embed_dim=128",
        f"+data.data_module.synfonce_k_step={k_step}",
    ]
    with initialize_config_dir(version_base=None, config_dir=str(config_dir)):
        return compose(config_name="train_multibench", overrides=overrides)


def _assert_shape(name: str, tensor: torch.Tensor, expected):
    shape = tuple(tensor.shape)
    if shape != expected:
        raise AssertionError(f"{name}: expected {expected}, got {shape}")


def main():
    batch_size = 2
    k_step = 2
    cfg = _compose_cfg(batch_size=batch_size, k_step=k_step)
    dataset_cfg = cfg[DATASET]

    supervised = instantiate(
        cfg.data.data_module,
        model="Sup",
        modalities=dataset_cfg["modalities"],
        task=dataset_cfg["task"],
    )
    X, y = next(iter(supervised.train_dataloader()))
    image, force = X
    _assert_shape("supervised image", image, (batch_size, 3, 128, 128))
    _assert_shape("supervised force", force, (batch_size, 32, 6))
    _assert_shape("supervised target", y, (batch_size, 4))

    ssl = instantiate(
        cfg.data.data_module,
        model=cfg.model.name,
        modalities=dataset_cfg["modalities"],
        task=dataset_cfg["task"],
        synfonce_seed=cfg.seed,
        **dataset_cfg["kwargs"],
    )
    batch = next(iter(ssl.train_dataloader()))
    B = int(batch["batch_size"])
    M = int(batch["pool_size"])
    if B != batch_size:
        raise AssertionError(f"SynFoNCE batch_size: expected {batch_size}, got {B}")
    if M < B:
        raise AssertionError(f"SynFoNCE pool_size must be >= batch_size, got {M} < {B}")

    x1_image, x1_force = batch["x1"]
    _assert_shape("SynFoNCE x1 image anchors", x1_image[:B], (B, 3, 128, 128))
    _assert_shape("SynFoNCE x1 force anchors", x1_force[:B], (B, 32, 6))
    _assert_shape("candidate_mask_mod1", batch["candidate_mask_mod1"], (B, M))
    _assert_shape("candidate_mask_mod2", batch["candidate_mask_mod2"], (B, M))

    print(
        "[visionandtouch-ee smoke] ok "
        f"supervised=image{tuple(image.shape)} force{tuple(force.shape)} target{tuple(y.shape)} "
        f"synfonce_pool={M}"
    )


if __name__ == "__main__":
    main()
