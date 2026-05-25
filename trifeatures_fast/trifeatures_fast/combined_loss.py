"""Combined base + SynfoNCE loss with the lambda_syn warmup schedule.

Mirrors ``InfMasking/synfonce/loss.py::CombinedLoss`` exactly:

    L_total = L_base + effective_lambda_syn(epoch) * L_SynfoNCE

with ``effective_lambda_syn`` linearly ramping from ``lambda_syn_start`` to
``lambda_syn`` over the first ``lambda_syn_warmup_epochs`` epochs.
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn

from trifeatures_fast.synfonce_loss import SynfoNCELoss


class CombinedLoss(nn.Module):
    def __init__(
        self,
        base_loss: nn.Module,
        synfonce_loss: SynfoNCELoss,
        lambda_syn: float,
        lambda_syn_warmup_epochs: int = 0,
        lambda_syn_start: float = 0.0,
        base_loss_weight: float = 1.0,
    ) -> None:
        super().__init__()
        self.base_loss = base_loss
        self.synfonce_loss = synfonce_loss
        self.lambda_syn = float(lambda_syn)
        self.lambda_syn_warmup_epochs = int(lambda_syn_warmup_epochs)
        self.lambda_syn_start = float(lambda_syn_start)
        self.base_loss_weight = float(base_loss_weight)
        self._current_epoch: int = -1

    def set_current_epoch(self, epoch: int) -> None:
        self._current_epoch = int(epoch)

    def effective_lambda_syn(self) -> float:
        if self.lambda_syn_warmup_epochs <= 0 or self._current_epoch < 0:
            return self.lambda_syn
        frac = min(1.0, max(0.0, self._current_epoch / float(
            self.lambda_syn_warmup_epochs)))
        return self.lambda_syn_start + frac * (self.lambda_syn - self.lambda_syn_start)

    def forward(self, base_outputs: Optional[Dict],
                syn_outputs: Optional[Dict] = None) -> Dict[str, torch.Tensor]:
        # If base_outputs is None, the caller short-circuited the base-loss
        # forward (e.g. SynfoNCE-pure mode). Treat the base contribution as
        # zero and skip ``self.base_loss``.
        if base_outputs is None:
            assert syn_outputs is not None, (
                "CombinedLoss: base_outputs=None requires syn_outputs (else "
                "the total loss is identically zero).")
            device = syn_outputs["z_view1"].device
            total = torch.zeros((), device=device)
            result: Dict[str, torch.Tensor] = {
                "base_loss": torch.zeros((), device=device),
            }
        else:
            base_dict = self.base_loss(base_outputs)
            result = {f"base_{k}": v for k, v in base_dict.items()}
            result["base_loss"] = base_dict["loss"]
            total = self.base_loss_weight * base_dict["loss"]

        eff_lambda = self.effective_lambda_syn()

        if syn_outputs is not None and eff_lambda != 0.0:
            syn_dict = self.synfonce_loss(
                z_view1=syn_outputs["z_view1"],
                z_view2=syn_outputs["z_view2"],
                anchor_pool_idx=syn_outputs["anchor_pool_idx"],
                candidate_mask_mod1=syn_outputs["candidate_mask_mod1"],
                candidate_mask_mod2=syn_outputs["candidate_mask_mod2"],
            )
            syn_loss = syn_dict["loss"]
            total = total + eff_lambda * syn_loss
            for k, v in syn_dict.items():
                result[k] = v
            result["syn_loss"] = syn_loss
        elif syn_outputs is not None and eff_lambda == 0.0:
            with torch.no_grad():
                syn_dict = self.synfonce_loss(
                    z_view1=syn_outputs["z_view1"],
                    z_view2=syn_outputs["z_view2"],
                    anchor_pool_idx=syn_outputs["anchor_pool_idx"],
                    candidate_mask_mod1=syn_outputs["candidate_mask_mod1"],
                    candidate_mask_mod2=syn_outputs["candidate_mask_mod2"],
                )
            for k, v in syn_dict.items():
                result[k] = v.detach()
            result["syn_loss"] = syn_dict["loss"].detach()

        result["loss"] = total
        result["lambda_syn"] = torch.as_tensor(self.lambda_syn, device=total.device)
        result["effective_lambda_syn"] = torch.as_tensor(eff_lambda, device=total.device)
        return result

    def __str__(self) -> str:
        return (f"CombinedLoss(base={type(self.base_loss).__name__}, "
                f"syn={self.synfonce_loss}, lambda_syn={self.lambda_syn})")
