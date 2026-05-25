"""Check that our SynfoNCELoss matches upstream on random fixed-seed input."""

from __future__ import annotations

import os
import sys

import torch


_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


def _try_setup_upstream() -> bool:
    try:
        from tests._upstream import add_upstream_to_path
        add_upstream_to_path()
        return True
    except FileNotFoundError as exc:
        print(f"[SKIP] {exc}")
        return False


def main() -> int:
    if not _try_setup_upstream():
        return 0

    torch.manual_seed(0)
    B, M, D = 8, 24, 32   # 8 anchors, 24 pool (8 + 16 unique neighbours).
    device = "cuda" if torch.cuda.is_available() else "cpu"

    z1 = torch.randn(M, D, requires_grad=True, device=device)
    z2 = torch.randn(M, D, requires_grad=True, device=device)
    anchor_pool_idx = torch.arange(B, dtype=torch.long, device=device)

    # Build per-anchor candidate masks: each anchor sees itself + 4 random
    # neighbour pool slots per modality.
    rng = torch.Generator().manual_seed(0)
    cm1 = torch.zeros(B, M, dtype=torch.bool, device=device)
    cm2 = torch.zeros(B, M, dtype=torch.bool, device=device)
    for b in range(B):
        cm1[b, b] = True
        cm2[b, b] = True
        idx1 = (torch.randperm(M - B, generator=rng)[:4] + B).to(device)
        idx2 = (torch.randperm(M - B, generator=rng)[:4] + B).to(device)
        cm1[b, idx1] = True
        cm2[b, idx2] = True

    temperature = 0.1

    # Upstream
    from synfonce.loss import SynfoNCELoss as UpstreamLoss
    up = UpstreamLoss(temperature=temperature)
    up_out = up(z1, z2, anchor_pool_idx, cm1, cm2)

    # Ours
    from trifeatures_fast.synfonce_loss import SynfoNCELoss as OurLoss
    ours = OurLoss(temperature=temperature)
    our_out = ours(z1, z2, anchor_pool_idx, cm1, cm2)

    print(f"upstream loss = {up_out['loss'].item():.6f}")
    print(f"ours     loss = {our_out['loss'].item():.6f}")

    # All scalar diagnostics should match.
    for k in ("loss", "syn_L1", "syn_L2",
              "syn_L1_forward", "syn_L1_reverse",
              "syn_L2_forward", "syn_L2_reverse",
              "syn_L1_score_gap", "syn_L2_score_gap",
              "syn_L1_acc", "syn_L2_acc",
              "syn_L1_n_candidates", "syn_L2_n_candidates"):
        if k not in up_out or k not in our_out:
            print(f"key {k!r} missing on one side, skipping")
            continue
        a = up_out[k]
        b = our_out[k]
        eq = torch.allclose(a, b, rtol=1e-5, atol=1e-6)
        print(f"{k:24s}  upstream={a.item():.6f}  ours={b.item():.6f}  allclose={eq}")
        assert eq, f"SynfoNCELoss mismatch on {k!r}: {a.item()} vs {b.item()}"

    print("OK: SynfoNCELoss agrees with upstream on fixed-seed fixture.")
    return 0


def test_synfonce_loss_equivalence():
    assert main() == 0


if __name__ == "__main__":
    sys.exit(main())
