"""Complete stage-two objective.

L_stage2 = λ_base L_base + λ_syn(e) L_SynFoNCE + β_keep L_keep
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from synfonce.stage2.contracts import Stage2ObjectiveConfig
from synfonce.stage2.loss import StructuredSynFoNCELoss


def preservation_loss(
    z_theta: torch.Tensor,
    z0: torch.Tensor,
) -> torch.Tensor:
    """L_keep = mean(1 - cos(Z^θ, sg(Z^0)))."""
    z_t = F.normalize(z_theta, dim=-1)
    z_s = F.normalize(z0.detach(), dim=-1)
    return (1.0 - (z_t * z_s).sum(dim=-1)).mean()


class Stage2Objective(nn.Module):
    def __init__(self, cfg: Stage2ObjectiveConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.syn_loss = StructuredSynFoNCELoss(
            temperature=cfg.temperature,
            temperatures=cfg.temperatures,
            direction_weights=cfg.direction_weights,
            enabled_directions=cfg.enabled_directions,
        )
        self._current_epoch: int = -1

    def set_current_epoch(self, epoch: int) -> None:
        self._current_epoch = int(epoch)

    def effective_lambda_syn(self) -> float:
        if self.cfg.lambda_syn_warmup_epochs <= 0 or self._current_epoch < 0:
            return float(self.cfg.lambda_syn)
        frac = min(
            1.0,
            max(0.0, self._current_epoch / float(self.cfg.lambda_syn_warmup_epochs)),
        )
        return float(
            self.cfg.lambda_syn_start
            + frac * (self.cfg.lambda_syn - self.cfg.lambda_syn_start)
        )

    def forward(
        self,
        *,
        syn_directions: Optional[Dict[int, Dict[str, torch.Tensor]]] = None,
        base_loss: Optional[torch.Tensor] = None,
        z_theta: Optional[torch.Tensor] = None,
        z0: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        device = None
        total = None
        out: Dict[str, torch.Tensor] = {}

        # Base
        if self.cfg.lambda_base != 0.0:
            if base_loss is None:
                raise ValueError("lambda_base != 0 requires base_loss")
            term = self.cfg.lambda_base * base_loss
            total = term if total is None else total + term
            out["base_loss"] = base_loss.detach()
            device = base_loss.device
        else:
            out["base_loss"] = torch.tensor(0.0)

        # SynFoNCE
        eff = self.effective_lambda_syn()
        if syn_directions is not None and eff != 0.0:
            syn_out = self.syn_loss(syn_directions)
            term = eff * syn_out["loss"]
            total = term if total is None else total + term
            out.update({k: v for k, v in syn_out.items() if k != "loss"})
            out["syn_loss"] = syn_out["loss"]
            device = syn_out["loss"].device
        elif syn_directions is not None and eff == 0.0:
            with torch.no_grad():
                syn_out = self.syn_loss(syn_directions)
            out.update({k: v.detach() if torch.is_tensor(v) else v for k, v in syn_out.items() if k != "loss"})
            out["syn_loss"] = syn_out["loss"].detach()
            device = syn_out["loss"].device
        else:
            out["syn_loss"] = torch.tensor(0.0)

        # Preservation
        if self.cfg.beta_keep != 0.0:
            if z_theta is None or z0 is None:
                raise ValueError("beta_keep != 0 requires z_theta and z0")
            keep = preservation_loss(z_theta, z0)
            term = self.cfg.beta_keep * keep
            total = term if total is None else total + term
            out["keep_loss"] = keep
            device = keep.device
        else:
            if z_theta is not None and z0 is not None:
                out["keep_loss"] = preservation_loss(z_theta, z0).detach()
            else:
                out["keep_loss"] = torch.tensor(0.0)

        if total is None:
            total = torch.tensor(0.0, requires_grad=True if device is None else False)
            if device is not None:
                total = total.to(device)

        out["loss"] = total
        out["lambda_base"] = torch.as_tensor(self.cfg.lambda_base, device=total.device)
        out["lambda_syn"] = torch.as_tensor(self.cfg.lambda_syn, device=total.device)
        out["effective_lambda_syn"] = torch.as_tensor(eff, device=total.device)
        out["beta_keep"] = torch.as_tensor(self.cfg.beta_keep, device=total.device)
        out["candidate_mode"] = torch.tensor(0.0)  # placeholder for logging side-channel
        return out
