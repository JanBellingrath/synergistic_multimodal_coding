"""Check that our CoMMLoss matches upstream on random fixed-seed input."""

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
    if not torch.cuda.is_available():
        # Upstream CoMMLoss has no hard `.cuda()` calls (see comm_loss.py),
        # but we still prefer GPU for consistency with InfMaskingLoss tests.
        device = "cpu"
    else:
        device = "cuda"

    torch.manual_seed(0)
    B, D = 16, 32
    n_emb = 3
    temperature = 0.1

    aug1 = [torch.randn(B, D, requires_grad=True, device=device) for _ in range(n_emb)]
    aug2 = [torch.randn(B, D, requires_grad=True, device=device) for _ in range(n_emb)]
    inputs = {
        "aug1_embed": aug1,
        "aug2_embed": aug2,
        "prototype": -1,
    }

    from losses.comm_loss import CoMMLoss as UpstreamLoss
    from trifeatures_fast.comm_loss import CoMMLoss as OurLoss

    up = UpstreamLoss(temperature=temperature).to(device)
    ours = OurLoss(temperature=temperature).to(device)
    up_out = up(inputs)
    our_out = ours(inputs)

    for k in ("loss", "ssl_acc"):
        a = up_out[k]
        b = our_out[k]
        eq = torch.allclose(a, b, rtol=1e-5, atol=1e-6)
        print(f"{k:10s}  upstream={a.item():.6f}  ours={b.item():.6f}  allclose={eq}")
        assert eq, f"CoMMLoss mismatch on {k!r}: {a.item()} vs {b.item()}"
    print("OK: CoMMLoss agrees with upstream on fixed-seed fixture.")
    return 0


def test_comm_loss_equivalence():
    assert main() == 0


if __name__ == "__main__":
    sys.exit(main())
