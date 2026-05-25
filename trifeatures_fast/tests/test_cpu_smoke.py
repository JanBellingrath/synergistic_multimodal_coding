"""CPU smoke test: exercises the whole pipeline on a tiny fixture.

No upstream dependency, no GPU, no data on disk.  Validates that:
* BimodalEncoder.forward returns the expected list shapes,
* InfMaskingLoss runs forward + backward without errors and produces a
  finite scalar,
* SynfoNCELoss runs forward + backward on a small candidate pool,
* CombinedLoss combines them with lambda warmup.
"""

from __future__ import annotations

import os
import sys

import torch


_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


def main() -> int:
    torch.manual_seed(0)
    B, M = 4, 10
    image_size = 32
    embed_dim = 32

    from trifeatures_fast.fusion import build_default_bimodal_encoder
    from trifeatures_fast.infmasking_loss import InfMaskingLoss
    from trifeatures_fast.synfonce_loss import SynfoNCELoss
    from trifeatures_fast.combined_loss import CombinedLoss

    model = build_default_bimodal_encoder(
        image_size=image_size,
        encoder_kwargs=dict(image_size=image_size, width=16, depth=3,
                            strides=(2, 2, 2)),
        embed_dim=embed_dim,
        n_heads=4,
        n_layers=1,
        num_mask=2,
        proj_hidden=64,
        proj_out=embed_dim,
    )
    print(f"model params = {sum(p.numel() for p in model.parameters())}")

    x_mod1 = torch.randn(M, 3, image_size, image_size)
    x_mod2 = torch.randn(M, 3, image_size, image_size)

    # Forward with the canonical all-mask-configs.
    all_masks = model.gen_all_possible_masks(2)
    z1, m_out1 = model([x_mod1, x_mod2], mask_modalities=all_masks)
    z2, m_out2 = model([x_mod1, x_mod2], mask_modalities=all_masks)
    print(f"z1: list of {len(z1)}, each {tuple(z1[0].shape)}")
    print(f"m_out1: list of {len(m_out1)}, inner {len(m_out1[0])}")
    assert len(z1) == 3 and z1[0].shape == (M, embed_dim)
    assert len(m_out1) == 3 and len(m_out1[0]) == 2 and m_out1[0][0].shape == (M, embed_dim)

    # InfMasking loss
    base_loss = InfMaskingLoss(temperature=0.1, mask_lambda=1.0)
    out = base_loss({
        "aug1_embed": [z1_[:B] for z1_ in z1],
        "aug2_embed": [z2_[:B] for z2_ in z2],
        "mask_out1": [[m[:B] for m in lst] for lst in m_out1],
        "mask_out2": [[m[:B] for m in lst] for lst in m_out2],
        "prototype": -1,
        "epoch": 0,
        "max_epochs": 10,
    })
    print(f"infmasking loss = {out['loss'].item():.4f}")
    out["loss"].backward()
    print("infmasking forward+backward OK")

    # SynfoNCE loss
    syn_loss = SynfoNCELoss(temperature=0.1)
    cm1 = torch.zeros(B, M, dtype=torch.bool)
    cm2 = torch.zeros(B, M, dtype=torch.bool)
    for b in range(B):
        cm1[b, b] = True
        cm2[b, b] = True
        cm1[b, B + (b % (M - B))] = True
        cm2[b, B + ((b + 1) % (M - B))] = True
    z1p = z1[-1].detach().clone().requires_grad_()
    z2p = z2[-1].detach().clone().requires_grad_()
    syn_out = syn_loss(z1p, z2p, torch.arange(B), cm1, cm2)
    print(f"synfonce loss = {syn_out['loss'].item():.4f}  "
          f"L1={syn_out['syn_L1'].item():.4f}  L2={syn_out['syn_L2'].item():.4f}")
    syn_out["loss"].backward()
    print("synfonce forward+backward OK")

    # CombinedLoss
    combined = CombinedLoss(base_loss=base_loss, synfonce_loss=syn_loss,
                            lambda_syn=0.1, lambda_syn_warmup_epochs=2,
                            lambda_syn_start=0.0)
    combined.set_current_epoch(1)
    eff = combined.effective_lambda_syn()
    print(f"effective lambda_syn @ epoch 1 (warmup 2) = {eff:.4f}")
    assert 0.0 < eff < 0.1, f"expected partial warmup, got {eff}"

    print("OK: CPU smoke test passed.")
    return 0


def test_cpu_smoke():
    assert main() == 0


if __name__ == "__main__":
    sys.exit(main())
