"""Tests for weighted InfoNCE and same-label oracle helpers."""

from __future__ import annotations

import torch

from synfonce.stage2.loss import _directional_structured_loss
from synfonce.stage2.sampling import same_label_candidate_weights


def test_unit_weights_match_unweighted():
    torch.manual_seed(0)
    B, C, D = 3, 4, 5
    q = torch.randn(B, D)
    keys = torch.randn(B, C, D)
    pos = torch.tensor([0, 2, 1])
    tau = 0.1
    a = _directional_structured_loss(q, keys, pos, tau)
    w = torch.ones(B, C)
    b = _directional_structured_loss(q, keys, pos, tau, candidate_weights=w)
    assert torch.allclose(a["loss"], b["loss"], atol=1e-5)


def test_alpha_zero_masks_same_label_effect():
    torch.manual_seed(1)
    # Hand-built: one positive, one same-label neg, one diff neg.
    q = torch.tensor([[1.0, 0.0]])
    keys = torch.tensor(
        [
            [
                [1.0, 0.0],  # pos
                [0.9, 0.1],  # same-label-ish high sim
                [0.0, 1.0],  # diff
            ]
        ]
    )
    pos = torch.tensor([0])
    w = torch.tensor([[1.0, 0.0, 1.0]])  # drop middle
    out = _directional_structured_loss(q, keys, pos, 0.5, candidate_weights=w)
    # Softmax mass on masked column must be ~0
    assert float(out["probs"][0, 1]) < 1e-6
    assert float(out["probs"][0, 0] + out["probs"][0, 2]) > 0.99


def test_same_label_candidate_weights():
    ids = torch.tensor([[10, 11, 12], [20, 21, 22]])
    pos = torch.tensor([0, 1])
    labels = {10: 0, 11: 0, 12: 1, 20: 1, 21: 1, 22: 0}
    # dense list
    lab = [0] * 23
    for k, v in labels.items():
        lab[k] = v
    w = same_label_candidate_weights(ids, pos, lab, alpha=0.5)
    assert float(w[0, 0]) == 1.0
    assert float(w[0, 1]) == 0.5  # same as anchor 10
    assert float(w[0, 2]) == 1.0  # different
    assert float(w[1, 1]) == 1.0  # positive
    assert float(w[1, 0]) == 0.5  # 20 same as 21
    assert float(w[1, 2]) == 1.0


if __name__ == "__main__":
    test_unit_weights_match_unweighted()
    test_alpha_zero_masks_same_label_effect()
    test_same_label_candidate_weights()
    print("ok")
