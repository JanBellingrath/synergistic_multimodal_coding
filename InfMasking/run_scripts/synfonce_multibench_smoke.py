"""One-batch smoke checks for SynFoNCE MultiBench.

Run from the InfMasking repository root after `dataset/catalog.json` points to
the processed MultiBench files:

    python run_scripts/synfonce_multibench_smoke.py --datasets mosi humor sarcasm mimic visionandtouch
"""

import argparse
from pathlib import Path

import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf


EXPECTED_FEATURE_DIMS = {
    "mimic": [(5,), (24, 12)],
    "mosi": [20, 300],
    "humor": [371, 300],
    "sarcasm": [371, 300],
    "visionandtouch": [(3, 128, 128), (32, 6)],
}


def _compose_cfg(dataset: str, batch_size: int, k_step: int):
    repo_root = Path(__file__).resolve().parents[1]
    config_dir = repo_root / "configs"
    overrides = [
        "model=synfonce",
        f"data.data_module.dataset={dataset}",
        f"data.data_module.batch_size={batch_size}",
        "data.data_module.num_workers=0",
        f"+data.data_module.synfonce_k_step={k_step}",
        "trainer.accelerator=cpu",
        "trainer.devices=1",
    ]
    if dataset == "mimic":
        overrides.append("model.model.encoder.embed_dim=512")
    elif dataset == "visionandtouch":
        overrides.append("model.model.encoder.embed_dim=128")

    with initialize_config_dir(version_base=None, config_dir=str(config_dir)):
        return compose(config_name="train_multibench", overrides=overrides)


def _check_raw_shapes(dataset: str, x1, batch_size: int):
    expected = EXPECTED_FEATURE_DIMS[dataset]
    if len(x1) != len(expected):
        raise AssertionError(f"{dataset}: expected {len(expected)} modalities, got {len(x1)}")

    for mod_idx, (x, exp) in enumerate(zip(x1, expected)):
        shape = tuple(x[:batch_size].shape)
        if dataset in {"mimic", "visionandtouch"}:
            if shape[1:] != exp:
                raise AssertionError(
                    f"{dataset} modality {mod_idx}: expected raw shape [B, {exp}], got {shape}")
        elif shape[-1] != exp:
            raise AssertionError(
                f"{dataset} modality {mod_idx}: expected feature dim {exp}, got {shape}")


def _to_device(value, device):
    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, list):
        return [_to_device(v, device) for v in value]
    if isinstance(value, tuple):
        return tuple(_to_device(v, device) for v in value)
    if isinstance(value, dict):
        return {k: _to_device(v, device) for k, v in value.items()}
    return value


def _run_dataset(dataset: str, batch_size: int, k_step: int, device: torch.device):
    cfg = _compose_cfg(dataset, batch_size, k_step)
    print(f"[smoke] dataset={dataset}")
    print(OmegaConf.to_yaml(cfg.model))

    encoders = instantiate(cfg[dataset]["encoders"])
    adapters = instantiate(cfg[dataset]["adapters"])
    model = instantiate(
        cfg.model.model,
        optim_kwargs=cfg.optim,
        encoder={"encoders": encoders, "input_adapters": adapters},
    )
    model.set_current_epoch(0)
    model.set_total_epochs(1)
    model.to(device)
    model.eval()

    data_module = instantiate(
        cfg.data.data_module,
        model=cfg.model.name,
        modalities=cfg[dataset]["modalities"],
        task=cfg[dataset]["task"],
        synfonce_seed=cfg.seed,
        **cfg[dataset]["kwargs"],
    )
    batch = next(iter(data_module.train_dataloader()))
    batch = _to_device(batch, device)

    B = int(batch["batch_size"])
    M = int(batch["pool_size"])
    if B != batch_size:
        raise AssertionError(f"{dataset}: expected batch size {batch_size}, got {B}")
    if M < B:
        raise AssertionError(f"{dataset}: pool size {M} is smaller than anchor batch {B}")
    if batch["candidate_mask_mod1"].shape != (B, M):
        raise AssertionError(f"{dataset}: candidate_mask_mod1 has wrong shape")
    if batch["candidate_mask_mod2"].shape != (B, M):
        raise AssertionError(f"{dataset}: candidate_mask_mod2 has wrong shape")

    _check_raw_shapes(dataset, batch["x1"], B)

    with torch.no_grad():
        anchor_outputs = model.forward([x[:B] for x in batch["x1"]],
                                       [x[:B] for x in batch["x2"]])
        prototype = anchor_outputs["prototype"]
        z1 = anchor_outputs["aug1_embed"][prototype]
        z2 = anchor_outputs["aug2_embed"][prototype]
        if M > B:
            neigh_outputs = model.forward([x[B:] for x in batch["x1"]],
                                          [x[B:] for x in batch["x2"]])
            z1 = torch.cat([z1, neigh_outputs["aug1_embed"][prototype]], dim=0)
            z2 = torch.cat([z2, neigh_outputs["aug2_embed"][prototype]], dim=0)

        syn_outputs = {
            "z_view1": z1,
            "z_view2": z2,
            "anchor_pool_idx": batch["anchor_pool_idx"],
            "candidate_mask_mod1": batch["candidate_mask_mod1"],
            "candidate_mask_mod2": batch["candidate_mask_mod2"],
        }
        out = None
        if device.type == "cuda":
            out = model.loss(anchor_outputs, syn_outputs)
            base = model.loss.base_loss(anchor_outputs)
            old_lambda = model.loss.lambda_syn
            model.loss.lambda_syn = 0.0
            out_zero = model.loss(anchor_outputs, syn_outputs)
            model.loss.lambda_syn = old_lambda
            if not torch.allclose(out_zero["loss"], base["loss"], atol=1e-6, rtol=1e-5):
                raise AssertionError(f"{dataset}: lambda_syn=0 does not recover base loss")
            if old_lambda != 0.0 and torch.allclose(out["loss"], base["loss"], atol=1e-6, rtol=1e-5):
                raise AssertionError(f"{dataset}: lambda_syn={old_lambda} did not change total loss")

    expected_embed = 512 if dataset == "mimic" else 128 if dataset == "visionandtouch" else 40
    if anchor_outputs["aug1_embed"][prototype].shape != (B, 256):
        raise AssertionError(
            f"{dataset}: projected anchor shape should be [B, 256], got "
            f"{tuple(anchor_outputs['aug1_embed'][prototype].shape)}")
    fused, _ = model.encoder([x[:B] for x in batch["x1"]])
    if fused.shape != (B, expected_embed):
        raise AssertionError(
            f"{dataset}: fused shape should be [B, {expected_embed}], got {tuple(fused.shape)}")
    if out is not None:
        for key, value in out.items():
            if torch.is_tensor(value) and value.ndim != 0:
                raise AssertionError(f"{dataset}: log value {key} is not scalar: {tuple(value.shape)}")

    loss_msg = "loss=skipped_cpu"
    if out is not None:
        loss_msg = f"loss={float(out['loss']):.4f}"
    print(
        f"[smoke] ok dataset={dataset} raw={[tuple(x[:B].shape) for x in batch['x1']]} "
        f"fused={tuple(fused.shape)} projected={tuple(z1.shape)} {loss_msg}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+",
                        default=["mosi", "humor", "sarcasm", "mimic"])
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--k-step", type=int, default=2)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested, but CUDA is not available")
    if device.type == "cpu":
        print("[smoke] CPU mode: checking shapes only; InfMaskingLoss uses CUDA internally.")

    for dataset in args.datasets:
        if dataset not in EXPECTED_FEATURE_DIMS:
            raise ValueError(f"Unsupported smoke dataset: {dataset}")
        _run_dataset(dataset, args.batch_size, args.k_step, device)


if __name__ == "__main__":
    main()
