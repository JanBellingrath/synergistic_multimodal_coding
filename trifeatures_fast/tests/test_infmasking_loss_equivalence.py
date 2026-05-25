"""Check that our InfMaskingLoss matches upstream on random fixed-seed input.

We construct a small fixture (B=8 anchors, D=32, num_mask=2, n_emb=3
mask-config entries) and confirm that the scalar ``loss`` value matches the
upstream ``InfMasking/losses/infmasking_loss.py::InfMaskingLoss`` exactly
(``torch.allclose`` with tight tolerances).

The upstream code uses ``all_gather_batch_with_grad`` which is a no-op in
the single-process case (see ``InfMasking/utils.py``); so for fixed input
tensors the two implementations should agree numerically.
"""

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
    B, D = 8, 32
    num_mask = 2
    n_emb = 3
    epoch = 7
    max_epochs = 100
    temperature = 0.1
    mask_lambda = 0.5

    # The upstream loss has hard-coded .cuda() calls (see
    # InfMasking/losses/infmasking_loss.py:86,89), so we run the comparison
    # on GPU if one is available.  Otherwise skip.
    if not torch.cuda.is_available():
        print("[SKIP] CUDA not available; upstream InfMaskingLoss has hard "
              "`.cuda()` calls and cannot be exercised on CPU.")
        return 0
    device = "cuda"

    # Build matching inputs: lists of (B, D) tensors.
    aug1 = [torch.randn(B, D, requires_grad=True, device=device) for _ in range(n_emb)]
    aug2 = [torch.randn(B, D, requires_grad=True, device=device) for _ in range(n_emb)]
    mask_out1 = [[torch.randn(B, D, requires_grad=True, device=device)
                  for _ in range(num_mask)]
                 for _ in range(n_emb)]
    mask_out2 = [[torch.randn(B, D, requires_grad=True, device=device)
                  for _ in range(num_mask)]
                 for _ in range(n_emb)]

    inputs = {
        "aug1_embed": aug1,
        "aug2_embed": aug2,
        "mask_out1": mask_out1,
        "mask_out2": mask_out2,
        "prototype": -1,
        "epoch": epoch,
        "max_epochs": max_epochs,
    }

    # Upstream
    from losses.infmasking_loss import InfMaskingLoss as UpstreamLoss
    up = UpstreamLoss(temperature=temperature, mask_lambda=mask_lambda)
    up_out = up(inputs)

    # Ours
    from trifeatures_fast.infmasking_loss import InfMaskingLoss as OurLoss
    ours = OurLoss(temperature=temperature, mask_lambda=mask_lambda)
    our_out = ours(inputs)

    rtol = 1e-5
    atol = 1e-6
    for k in ("loss", "ssl_acc"):
        a = up_out[k]
        b = our_out[k]
        eq = torch.allclose(a, b, rtol=rtol, atol=atol)
        print(f"{k:10s}  upstream={a.item():.6f}  ours={b.item():.6f}  allclose={eq}")
        assert eq, f"InfMaskingLoss mismatch on {k!r}: {a.item()} vs {b.item()}"
    print("OK: InfMaskingLoss agrees with upstream on fixed-seed fixture.")
    return 0


def test_infmasking_loss_equivalence():
    assert main() == 0


if __name__ == "__main__":
    sys.exit(main())
