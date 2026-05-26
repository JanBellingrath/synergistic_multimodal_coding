"""InfMasking loss, single-GPU port of ``InfMasking/losses/infmasking_loss.py``.

The math is preserved exactly: per-direction ``mask_loss + cls_loss`` with
``ratio = mask_lambda * (epoch + 1) / max_epochs``, the self-similarity
diagonal trick on negatives, and the final unimodal+multimodal InfoNCE
add-on.  The only differences from upstream are:

* No DDP ``all_gather_batch_with_grad`` (we already train on one GPU).
* Optional ``cross`` and ``penalty`` (entropy) terms are dropped because
  none of the Trifeatures configs in this repo use them.
* The InfoNCE side-loss device-placement is fixed (no hard ``.cuda()`` calls).
"""

from __future__ import annotations

from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F


class InfMaskingLoss(nn.Module):
    """InfMasking loss with optional DDP all-gather.

    When ``gather_distributed=False`` (default) the math is single-process
    and matches upstream bit-for-bit on one rank.  When
    ``gather_distributed=True`` and a process group is active, the
    per-mask-config embeddings *and* the per-modality mask-view outputs
    are gathered across ranks before the contrastive math, exactly
    mirroring ``InfMasking/losses/infmasking_loss.py``'s
    ``all_gather_batch_with_grad`` calls on ``z1 + z2`` and
    ``mask_out1 + mask_out2``.

    Inputs (``outputs`` dict) mirror ``InfMasking/losses/infmasking_loss.py``:
        ``aug1_embed``, ``aug2_embed``: lists of ``M`` ``(B, D)`` tensors per view.
        ``mask_out1``, ``mask_out2``: lists of lists of ``(B, D)`` tensors;
            we use ``mask_out{1,2}[prototype]`` (length ``num_mask`` each).
        ``prototype``: int (typically ``-1`` for the all-modal entry).
        ``epoch``, ``max_epochs``: ints driving the ``ratio`` schedule.
    """

    def __init__(self, temperature: float = 0.1, mask_lambda: float = 1.0,
                 gather_distributed: bool = False) -> None:
        super().__init__()
        self.temperature = float(temperature)
        self.mask_lambda = float(mask_lambda)
        self.INF = 1.0e8  # match upstream sentinel
        self.gather_distributed = bool(gather_distributed)

    # ------------------------------------------------------------------
    # Building blocks (verbatim math from upstream).
    # ------------------------------------------------------------------

    def infonce(self, z1: torch.Tensor, z2: torch.Tensor):
        """SimCLR-style InfoNCE over a 2N x 2N similarity matrix."""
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

    def get_mask_loss(self, q: torch.Tensor, mask_out: List[torch.Tensor],
                      ratio: float) -> torch.Tensor:
        """Identical to upstream ``InfMaskingLoss.get_mask_loss``."""
        B, E = q.shape
        T = len(mask_out)
        device = q.device

        k_pos = torch.cat(mask_out, dim=0)  # (T*B, E)
        k_new_shape = k_pos.view(T, B, -1)
        k_means = torch.mean(k_new_shape, dim=0, keepdim=True)  # (1, B, E)
        value_minus_mean = k_new_shape - k_means
        # (B, T, E) x (B, E, T) -> (B, E, E)
        v1 = value_minus_mean.permute(1, 0, 2)
        v2 = value_minus_mean.permute(1, 2, 0)
        k_sigma = torch.bmm(v2, v1) / float(T)
        k_sigma = k_sigma * (ratio / self.temperature)

        k_means_b = k_means.squeeze(0)  # (B, E)
        l_pos = torch.einsum(
            "nc,nc->n",
            q,
            k_means_b + 0.5 * torch.bmm(k_sigma, q.unsqueeze(-1)).squeeze(-1),
        ).unsqueeze(-1)  # (B, 1)

        k_neg = torch.stack(mask_out, dim=0)  # (T, B, E)
        l_neg = torch.einsum("be,tne->tbn", q, k_neg)  # (T, B, B)
        eye_inf = self.INF * torch.eye(B, device=device).unsqueeze(0)
        l_neg = l_neg - eye_inf.expand(T, -1, -1)
        l_neg_list = list(torch.unbind(l_neg, dim=0))
        self_sim = torch.einsum("nc,bc->nb", q, q) - self.INF * torch.eye(B, device=device)
        l_neg_list.append(self_sim)
        l_neg_cat = torch.cat(l_neg_list, dim=1)  # (B, (T+1)*B)

        logits = torch.cat([l_pos, l_neg_cat], dim=1)
        logits = logits / self.temperature

        labels = torch.zeros(logits.shape[0], dtype=torch.long, device=device)
        mask_loss = 0.5 * torch.bmm(
            torch.bmm(q.reshape(B, 1, E), k_sigma),
            q.reshape(B, E, 1),
        ).mean() / self.temperature
        cls_loss = F.cross_entropy(logits, labels)
        return mask_loss + cls_loss

    # ------------------------------------------------------------------
    # Main forward.
    # ------------------------------------------------------------------

    def forward(self, outputs: Dict) -> Dict[str, torch.Tensor]:
        z1 = outputs["aug1_embed"]
        z2 = outputs["aug2_embed"]
        prototype = outputs["prototype"]
        mask_out1 = outputs["mask_out1"][prototype]
        mask_out2 = outputs["mask_out2"][prototype]
        epoch = outputs["epoch"]
        max_epochs = outputs["max_epochs"]

        assert len(z1) == len(z2)
        assert len(mask_out1) == len(mask_out2)
        n_emb = len(z1)

        z1 = [F.normalize(z, p=2, dim=-1) for z in z1]
        z2 = [F.normalize(z, p=2, dim=-1) for z in z2]
        mask_out1 = [F.normalize(m, p=2, dim=-1) for m in mask_out1]
        mask_out2 = [F.normalize(m, p=2, dim=-1) for m in mask_out2]

        if self.gather_distributed:
            from trifeatures_fast.distributed import all_gather_with_grad
            merged_z = all_gather_with_grad(z1 + z2)
            z1, z2 = merged_z[:n_emb], merged_z[n_emb:]
            num_mask = len(mask_out1)
            merged_m = all_gather_with_grad(mask_out1 + mask_out2)
            mask_out1 = merged_m[:num_mask]
            mask_out2 = merged_m[num_mask:]

        ratio = self.mask_lambda * ((epoch + 1) * 1.0 / max(max_epochs, 1))
        loss_terms: List[torch.Tensor] = []
        acc_terms: List[torch.Tensor] = []

        # Per-modality mask losses (no cross variant; see DEVIATIONS).
        loss1 = self.get_mask_loss(z1[prototype], mask_out1, ratio)
        loss2 = self.get_mask_loss(z2[prototype], mask_out2, ratio)
        loss_terms.append(loss1)
        loss_terms.append(loss2)

        # Final unimodal + multimodal InfoNCE add-on.
        for i in range(n_emb):
            l3, a1 = self.infonce(z1[i], z2[prototype])
            l4, a2 = self.infonce(z2[i], z1[prototype])
            loss_terms.append((l3 + l4) / 2.0)
            acc_terms.append((a1 + a2) / 2.0)

        ssl_losses = {f"ssl_loss_{i}": l for i, l in enumerate(loss_terms)}
        ssl_acc = {f"ssl_acc_{i}": a for i, a in enumerate(acc_terms)}
        loss = torch.mean(torch.stack(loss_terms))
        acc = torch.mean(torch.stack(acc_terms))

        return {
            "loss": loss,
            "ssl_acc": acc,
            **ssl_acc,
            **ssl_losses,
        }

    def __str__(self) -> str:
        return f"InfMaskingLoss(temp={self.temperature}, mask_lambda={self.mask_lambda})"
