"""Tiny end-to-end synthetic smoke test for the SynfoNCE additions.

This file is intentionally not a pytest suite; it is a single script that
exercises the loss + collator + a stripped-down CoMM-like forward to make
sure shapes and gradients are wired correctly. It is safe to delete.

Run:
    python -m synfonce._smoke_test
"""

from __future__ import annotations

import torch
from torch import nn

from synfonce.loss import SynfoNCELoss, CombinedLoss


def _normalize(x: torch.Tensor) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def test_synfonce_loss_shapes() -> None:
    torch.manual_seed(0)
    B, M, D, k = 4, 16, 8, 3
    z1 = _normalize(torch.randn(M, D, requires_grad=True))
    z2 = _normalize(torch.randn(M, D, requires_grad=True))
    anchor_pool_idx = torch.arange(B, dtype=torch.long)
    # Make per-anchor candidate masks: anchor itself + 3 random pool slots.
    cm1 = torch.zeros(B, M, dtype=torch.bool)
    cm2 = torch.zeros(B, M, dtype=torch.bool)
    rng = torch.Generator().manual_seed(42)
    for b in range(B):
        cm1[b, b] = True
        cm2[b, b] = True
        # Pick k random non-anchor pool positions.
        candidates = torch.randperm(M - 1, generator=rng)[:k]
        for c in candidates:
            cm1[b, c + (c >= b)] = True
            cm2[b, c + (c >= b)] = True
    loss_fn = SynfoNCELoss(temperature=0.1)
    out = loss_fn(z1, z2, anchor_pool_idx, cm1, cm2)
    assert "loss" in out
    assert "syn_L1" in out and "syn_L2" in out
    assert "syn_L1_forward" in out and "syn_L1_reverse" in out
    assert out["loss"].requires_grad
    out["loss"].backward()
    print(f"SynfoNCELoss: loss={out['loss'].item():.4f}  "
          f"L1={out['syn_L1'].item():.4f}  L2={out['syn_L2'].item():.4f}  "
          f"acc1={out['syn_L1_acc'].item():.1f}%  "
          f"score_gap1={out['syn_L1_score_gap'].item():.3f}  "
          f"n_cand1={out['syn_L1_n_candidates'].item():.1f}")


def test_combined_loss_lambda_zero_reproduces_base() -> None:
    """When lambda_syn = 0, the gradient must be exactly the base-loss gradient."""

    class _ToyBase(nn.Module):
        def forward(self, outputs):
            z1 = outputs["aug1_embed"][0]
            z2 = outputs["aug2_embed"][0]
            sim = (z1 * z2).sum(dim=-1).mean()
            return {"loss": -sim, "ssl_acc": torch.tensor(0.0)}

    torch.manual_seed(0)
    B, M, D = 3, 9, 4
    z1_full = _normalize(torch.randn(M, D, requires_grad=True))
    z2_full = _normalize(torch.randn(M, D, requires_grad=True))
    base_outputs = {
        "aug1_embed": [z1_full[:B]],
        "aug2_embed": [z2_full[:B]],
        "prototype": 0,
    }

    base = _ToyBase()
    syn = SynfoNCELoss(temperature=0.1)
    combo = CombinedLoss(base_loss=base, synfonce_loss=syn, lambda_syn=0.0)

    cm1 = torch.zeros(B, M, dtype=torch.bool)
    cm2 = torch.zeros(B, M, dtype=torch.bool)
    for b in range(B):
        cm1[b, b] = True; cm2[b, b] = True
        cm1[b, B + b] = True; cm2[b, B + b] = True

    out = combo(base_outputs,
                syn_outputs={
                    "z_view1": z1_full,
                    "z_view2": z2_full,
                    "anchor_pool_idx": torch.arange(B),
                    "candidate_mask_mod1": cm1,
                    "candidate_mask_mod2": cm2,
                })
    # When lambda_syn=0, combined loss == base loss exactly.
    base_only = base(base_outputs)["loss"]
    diff = (out["loss"] - base_only).abs().item()
    print(f"CombinedLoss(lambda=0)  diff_vs_base={diff:.3e}  "
          f"syn_loss_logged={out['syn_loss'].item():.4f}")
    assert diff < 1e-6, f"lambda=0 should reproduce base loss, got diff={diff}"


def test_collator_end_to_end() -> None:
    """A tiny dataset stand-in and the SynfoNCECollator to verify masks/pool."""
    from synfonce.dataset import SynfoNCECollator

    class _ToyTrifeatures:
        """Mimic the (views, idx) contract of TrifeaturesSynfoNCE."""
        def __init__(self, N=12, C=3, H=4, W=4):
            self.N = N
            self.C, self.H, self.W = C, H, W
        def __len__(self):
            return self.N
        def __getitem__(self, i):
            x = torch.full((self.C, self.H, self.W), float(i))
            views = ([x, x + 0.1], [x + 0.2, x + 0.3])
            return views, int(i)

    N, D, k = 12, 4, 2
    knn_mod1 = torch.stack([(torch.arange(N) + j + 1) % N for j in range(k)], dim=1)
    knn_mod2 = torch.stack([(torch.arange(N) + N - j - 1) % N for j in range(k)], dim=1)
    ds = _ToyTrifeatures(N=N)
    collator = SynfoNCECollator(dataset=ds, knn_mod1=knn_mod1, knn_mod2=knn_mod2, k=k)

    # Simulate a batch of B=3 anchor ids: 0, 4, 9.
    samples = [(ds[0][0], 0), (ds[4][0], 4), (ds[9][0], 9)]
    batch = collator(samples)
    B = batch["batch_size"]
    M = batch["pool_size"]
    print(f"Collator: B={B}  M={M}  "
          f"|S1(0)|={batch['candidate_mask_mod1'][0].sum().item()}  "
          f"|S1(1)|={batch['candidate_mask_mod1'][1].sum().item()}  "
          f"|S1(2)|={batch['candidate_mask_mod1'][2].sum().item()}")
    # Each anchor must have its own self in the candidate set.
    for b in range(B):
        assert batch["candidate_mask_mod1"][b, batch["anchor_pool_idx"][b]].item() is True
        assert batch["candidate_mask_mod2"][b, batch["anchor_pool_idx"][b]].item() is True
    # The first B pool slots are anchors.
    assert torch.equal(batch["anchor_pool_idx"], torch.arange(B))
    # The view tensors should have shape (M, C, H, W).
    assert batch["x1"][0].shape[0] == M and batch["x1"][1].shape[0] == M
    assert batch["x2"][0].shape[0] == M and batch["x2"][1].shape[0] == M


def main() -> None:
    test_synfonce_loss_shapes()
    test_combined_loss_lambda_zero_reproduces_base()
    test_collator_end_to_end()
    print("\n[OK] All synfonce smoke tests passed.")


if __name__ == "__main__":
    main()
