"""Mathematical tests for structured stage-two SynFoNCE loss."""

from __future__ import annotations

import math

import torch

from synfonce.stage2.loss import StructuredSynFoNCELoss, structured_synfonce_direction


def _hand_loss(z1, z2, pos, tau):
    """Hand-computed symmetric structured InfoNCE for one direction."""
    z1n = torch.nn.functional.normalize(z1, dim=-1)
    z2n = torch.nn.functional.normalize(z2, dim=-1)
    B, C, _ = z1n.shape
    losses = []
    for direction in ((z1n, z2n), (z2n, z1n)):
        q_src, keys = direction
        row_losses = []
        for b in range(B):
            q = q_src[b, pos[b]]
            logits = (keys[b] @ q) / tau
            log_prob = logits[pos[b]] - torch.logsumexp(logits, dim=0)
            row_losses.append(-log_prob)
        losses.append(torch.stack(row_losses).mean())
    return 0.5 * (losses[0] + losses[1])


def test_matches_hand_computed():
    torch.manual_seed(0)
    B, C, D = 2, 3, 4
    z1 = torch.randn(B, C, D)
    z2 = torch.randn(B, C, D)
    pos = torch.tensor([0, 2])
    tau = 0.1
    out = structured_synfonce_direction(z1, z2, pos, tau, prefix="syn_L1")
    hand = _hand_loss(z1, z2, pos, tau)
    assert torch.allclose(out["loss"], hand, atol=1e-5)


def test_arbitrary_positive_positions():
    torch.manual_seed(1)
    B, C, D = 3, 4, 5
    z1 = torch.randn(B, C, D)
    z2 = torch.randn(B, C, D)
    for pos_val in range(C):
        pos = torch.full((B,), pos_val)
        out = structured_synfonce_direction(z1, z2, pos, 0.2, prefix="t")
        hand = _hand_loss(z1, z2, pos, 0.2)
        assert torch.allclose(out["loss"], hand, atol=1e-5)


def test_forward_reverse_symmetric():
    torch.manual_seed(2)
    z1 = torch.randn(2, 3, 4)
    z2 = torch.randn(2, 3, 4)
    pos = torch.tensor([1, 0])
    out = structured_synfonce_direction(z1, z2, pos, 0.1, prefix="syn_L1")
    assert torch.allclose(
        out["loss"],
        0.5 * (out["syn_L1_forward"] + out["syn_L1_reverse"]),
        atol=1e-6,
    )


def test_direction_weight_normalization():
    torch.manual_seed(3)
    z = {
        1: {
            "z_view1": torch.randn(2, 3, 4),
            "z_view2": torch.randn(2, 3, 4),
            "positive_index": torch.tensor([0, 1]),
        },
        2: {
            "z_view1": torch.randn(2, 3, 4),
            "z_view2": torch.randn(2, 3, 4),
            "positive_index": torch.tensor([2, 0]),
        },
    }
    loss_mod = StructuredSynFoNCELoss(
        temperature=0.1,
        direction_weights=(1.0, 3.0),
        enabled_directions=(1, 2),
    )
    out = loss_mod(z)
    assert math.isclose(float(out["alpha_1"]), 0.25, abs_tol=1e-6)
    assert math.isclose(float(out["alpha_2"]), 0.75, abs_tol=1e-6)

    # Single direction → alpha=1
    loss1 = StructuredSynFoNCELoss(enabled_directions=(1,))
    out1 = loss1({1: z[1]})
    assert math.isclose(float(out1["alpha_1"]), 1.0, abs_tol=1e-6)


def test_masked_candidates_ignored():
    torch.manual_seed(4)
    B, C, D = 1, 3, 4
    z1 = torch.randn(B, C, D)
    z2 = torch.randn(B, C, D)
    pos = torch.tensor([0])
    # Mask out candidate 2 entirely
    mask = torch.tensor([[True, True, False]])
    out_masked = structured_synfonce_direction(
        z1, z2, pos, 0.1, candidate_mask=mask, prefix="m"
    )
    # Equivalent to using only first two candidates with pos=0
    out_trunc = structured_synfonce_direction(
        z1[:, :2], z2[:, :2], pos, 0.1, prefix="t"
    )
    assert torch.allclose(out_masked["loss"], out_trunc["loss"], atol=1e-5)


def test_large_logits_stable():
    torch.manual_seed(5)
    z1 = torch.randn(2, 4, 8) * 50
    z2 = torch.randn(2, 4, 8) * 50
    pos = torch.tensor([0, 3])
    out = structured_synfonce_direction(z1, z2, pos, 0.05, prefix="b")
    assert torch.isfinite(out["loss"])

    # AMP-style float16 path
    if torch.cuda.is_available():
        z1h = z1.half().cuda()
        z2h = z2.half().cuda()
        posh = pos.cuda()
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            out_h = structured_synfonce_direction(z1h, z2h, posh, 0.05, prefix="h")
        assert torch.isfinite(out_h["loss"].float())


if __name__ == "__main__":
    test_matches_hand_computed()
    test_arbitrary_positive_positions()
    test_forward_reverse_symmetric()
    test_direction_weight_normalization()
    test_masked_candidates_ignored()
    test_large_logits_stable()
    print("test_loss OK")
