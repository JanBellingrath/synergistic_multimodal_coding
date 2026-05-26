"""CoMM loss, single-GPU port of ``InfMasking/losses/comm_loss.py``.

The math is preserved exactly: for each of the ``n_emb`` mask-config entries
``i`` in ``aug{1,2}_embed``, contrast the unimodal view ``z{1,2}[i]`` against
the multimodal prototype ``z{2,1}[prototype]`` with an InfoNCE term; report
the mean over ``i``.

For the canonical bimodal case ``n_emb == 3``: the three entries are
``(mod1-only, mod2-only, all-modal)``, so the CoMM loss is the average of
three InfoNCE pairs against the all-modal prototype.

This is the loss to use as the **baseline** in the ablation grid (``noIM``).
``InfoNCEBaselineLoss`` (single-term, only on the all-modal slot) was a
simplification and is **not** equivalent.
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


class CoMMLoss(nn.Module):
    """Port of upstream ``CoMMLoss``.

    When ``gather_distributed=False`` (default) runs identically to the
    single-process upstream math.  When ``gather_distributed=True`` and a
    process group is active, the per-mask-config embeddings are gathered
    across ranks before the contrastive matrices are built, exactly
    mirroring ``InfMasking/losses/comm_loss.py`` which calls
    ``all_gather_batch_with_grad(z1 + z2)``.
    """

    def __init__(self, temperature: float = 0.1, weights=None,
                 gather_distributed: bool = False) -> None:
        super().__init__()
        self.temperature = float(temperature)
        self.weights = weights
        self.INF = 1.0e8
        self.gather_distributed = bool(gather_distributed)

    def infonce(self, z1: torch.Tensor, z2: torch.Tensor):
        """SimCLR-style symmetric InfoNCE between two (N, D) embeddings.

        Identical to ``InfMasking/losses/comm_loss.py::CoMMLoss.infonce`` (which
        is itself identical to ``InfMaskingLoss.infonce``).
        """
        N = z1.shape[0]
        device = z1.device
        eye = torch.eye(N, device=device)

        sim_zii = (z1 @ z1.T) / self.temperature
        sim_zjj = (z2 @ z2.T) / self.temperature
        sim_zij = (z1 @ z2.T) / self.temperature

        sim_zii = sim_zii - self.INF * eye
        sim_zjj = sim_zjj - self.INF * eye

        sim_Z = torch.cat([
            torch.cat([sim_zij, sim_zii], dim=1),
            torch.cat([sim_zjj, sim_zij.T], dim=1),
        ], dim=0)
        log_sim_Z = F.log_softmax(sim_Z, dim=1)
        loss = -torch.diag(log_sim_Z).mean()

        with torch.no_grad():
            pred = torch.argmax(sim_zij, dim=1)
            correct = pred.eq(torch.arange(N, device=device)).sum()
            acc = 100.0 * correct / N
        return loss, acc

    def forward(self, outputs: Dict) -> Dict[str, torch.Tensor]:
        z1 = outputs["aug1_embed"]
        z2 = outputs["aug2_embed"]
        prototype = outputs["prototype"]
        assert len(z1) == len(z2)
        n_emb = len(z1)

        z1 = [F.normalize(z, p=2, dim=-1) for z in z1]
        z2 = [F.normalize(z, p=2, dim=-1) for z in z2]

        if self.gather_distributed:
            from trifeatures_fast.distributed import all_gather_with_grad
            merged = all_gather_with_grad(z1 + z2)
            z1, z2 = merged[:n_emb], merged[n_emb:]

        loss_terms = []
        acc_terms = []
        for i in range(n_emb):
            loss1, acc1 = self.infonce(z1[i], z2[prototype])
            loss2, acc2 = self.infonce(z2[i], z1[prototype])
            loss_terms.append((loss1 + loss2) / 2.0)
            acc_terms.append((acc1 + acc2) / 2.0)
        ssl_acc = {f"ssl_acc_{i}": a for i, a in enumerate(acc_terms)}
        ssl_losses = {f"ssl_loss_{i}": l for i, l in enumerate(loss_terms)}

        if self.weights is not None:
            w = torch.tensor(self.weights, device=z1[0].device)
            loss = torch.mean(torch.stack(loss_terms) * w)
        else:
            loss = torch.mean(torch.stack(loss_terms))
        acc = torch.mean(torch.stack(acc_terms))
        return {"loss": loss, "ssl_acc": acc, **ssl_acc, **ssl_losses}

    def __str__(self) -> str:
        return f"CoMMLoss(temp={self.temperature})"
