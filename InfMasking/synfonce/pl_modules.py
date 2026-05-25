"""Thin Lightning-module wrappers that add the SynfoNCE term to CoMM/InfMasking.

The wrappers do **not** re-implement the underlying forward pass. They reuse
the upstream ``CoMM`` / ``InfMasking`` ``forward`` (which already produces
``aug1_embed`` / ``aug2_embed`` for every sample in the encoded batch). The
wrappers:

    1. Replace ``self.loss`` with a ``CombinedLoss`` instance wrapping the
       original CoMM/InfMasking loss and a ``SynfoNCELoss``.
    2. Override ``training_step`` to consume the dict batch produced by
       :class:`SynfoNCECollator`: forward all ``M`` samples (anchors + KNN
       neighbours), compute the base loss on the anchor sub-batch only
       (so ``L_base`` is identical to the baseline when ``lambda_syn = 0``),
       and compute the SynfoNCE term on the full pool.

Validation / test / linear-probe paths are inherited from the base class
unchanged.
"""

from __future__ import annotations

import math
import sys
from typing import Dict, List, Optional

import torch

from pl_modules.comm import CoMM
from pl_modules.infmasking import InfMasking
from losses.comm_loss import CoMMLoss
from losses.infmasking_loss import InfMaskingLoss

from synfonce.loss import CombinedLoss, SynfoNCELoss
from synfonce.checkpointed import enable_grad_checkpointing


# ---------------------------------------------------------------------------
# Tensor-list slicing helper.
# ---------------------------------------------------------------------------

def _slice_first(x, idx):
    """Index a tensor (or list/tuple of tensors recursively) along dim 0 by ``idx``."""
    if isinstance(x, torch.Tensor):
        return x[idx]
    if isinstance(x, list):
        return [_slice_first(v, idx) for v in x]
    if isinstance(x, tuple):
        return tuple(_slice_first(v, idx) for v in x)
    return x  # ints, None, etc.


# ---------------------------------------------------------------------------
# Shared training-step / forward logic.
# ---------------------------------------------------------------------------

class _SynfoNCETrainingMixin:
    """Common training-step that supports the SynfoNCE dict batch.

    Mixin: requires the host class to expose ``self.encoder``, ``self.head``,
    ``self.loss`` (a :class:`CombinedLoss`), and a ``forward`` method that
    accepts ``(x1, x2)`` and returns a dict with at least ``aug1_embed``,
    ``aug2_embed``, ``prototype``.
    """

    def _compute_anchor_outputs(self, full_outputs: Dict, anchor_pool_idx: torch.Tensor) -> Dict:
        """Slice every per-sample tensor in ``full_outputs`` down to the anchor block.

        Required keys we handle explicitly:
            - aug1_embed / aug2_embed : list[Tensor(M, D)] -> list[Tensor(B, D)]
            - mask_out1 / mask_out2  : list[list[Tensor(M, D)]] (InfMasking)
            - epoch / max_epochs / prototype: pass-through scalars
        """
        out = {}
        for k, v in full_outputs.items():
            if k in {"prototype", "epoch", "max_epochs"}:
                out[k] = v
            else:
                out[k] = _slice_first(v, anchor_pool_idx)
        return out

    def _synfonce_neighbor_embeddings(
        self,
        x1_neigh: List[torch.Tensor],
        x2_neigh: List[torch.Tensor],
        prototype: int,
    ):
        """Encode no-grad neighbour samples for the SynfoNCE denominator."""
        with torch.no_grad():
            full = self.forward(x1_neigh, x2_neigh)
        return full["aug1_embed"][prototype], full["aug2_embed"][prototype]

    def _synfonce_training_step(self, batch: Dict, batch_idx: int) -> torch.Tensor:
        x1: List[torch.Tensor] = batch["x1"]
        x2: List[torch.Tensor] = batch["x2"]
        anchor_pool_idx: torch.Tensor = batch["anchor_pool_idx"].to(self.device)
        candidate_mask_mod1: torch.Tensor = batch["candidate_mask_mod1"].to(self.device)
        candidate_mask_mod2: torch.Tensor = batch["candidate_mask_mod2"].to(self.device)

        # Encode anchors with gradients; neighbours are no-grad to cap memory.
        B = int(anchor_pool_idx.shape[0])
        M = int(candidate_mask_mod1.shape[1])
        x1_anchor = [t[:B] for t in x1]
        x2_anchor = [t[:B] for t in x2]
        anchor_outputs = self.forward(x1_anchor, x2_anchor)
        prototype = anchor_outputs["prototype"]
        if M > B:
            x1_neigh = [t[B:] for t in x1]
            x2_neigh = [t[B:] for t in x2]
            with torch.no_grad():
                z_view1_neigh, z_view2_neigh = self._synfonce_neighbor_embeddings(
                    x1_neigh, x2_neigh, prototype)
            z_view1_pool = torch.cat(
                [anchor_outputs["aug1_embed"][prototype], z_view1_neigh], dim=0)
            z_view2_pool = torch.cat(
                [anchor_outputs["aug2_embed"][prototype], z_view2_neigh], dim=0)
        else:
            z_view1_pool = anchor_outputs["aug1_embed"][prototype]
            z_view2_pool = anchor_outputs["aug2_embed"][prototype]
        syn_outputs = {
            "z_view1": z_view1_pool,
            "z_view2": z_view2_pool,
            "anchor_pool_idx": anchor_pool_idx,
            "candidate_mask_mod1": candidate_mask_mod1,
            "candidate_mask_mod2": candidate_mask_mod2,
        }

        out_dict = self.loss(anchor_outputs, syn_outputs)

        # Add batch-diagnostic scalars (Section 10).
        with torch.no_grad():
            out_dict["pool_size"] = torch.as_tensor(float(batch["pool_size"]),
                                                    device=self.device)
            out_dict["batch_size"] = torch.as_tensor(float(batch["batch_size"]),
                                                    device=self.device)

        loss = out_dict["loss"]
        if not math.isfinite(loss.item()):
            print(f"Loss is {loss.item()}, stopping training")
            sys.exit(1)
        # Per-step prog-bar logs are rank-local (sync_dist=False) so each
        # training step does NOT trigger ~25 NCCL all-reduce calls. The
        # loss/grads themselves are still synchronised by DDP via the
        # backward pass, so math is unchanged; we only stop syncing the
        # display values across ranks every batch. Epoch-level aggregation
        # of validation metrics keeps sync_dist=True (see ``log_dict`` in
        # ``_validation_or_test_step`` below).
        self.log_dict({k: (v if torch.is_tensor(v) else torch.as_tensor(float(v)))
                       for k, v in out_dict.items()},
                      on_step=True, sync_dist=False, prog_bar=True)
        return loss

    def _validation_or_test_step(self, batch, stage: str) -> torch.Tensor:
        """Validation/test on the vanilla val dataset: only the base loss is reported."""
        outputs = self.forward(*batch)
        # Use the underlying base loss (without SynfoNCE) for clean comparison.
        out_dict = self.loss.base_loss(outputs)
        loss = out_dict["loss"]
        self.log_dict({f"{stage}_{k}": v for k, v in out_dict.items()},
                      on_epoch=True, sync_dist=True, prog_bar=True)
        return loss


# ---------------------------------------------------------------------------
# CoMM + SynfoNCE
# ---------------------------------------------------------------------------

class CoMMSynfoNCE(CoMM, _SynfoNCETrainingMixin):
    """CoMM augmented with a SynfoNCE term."""

    def __init__(
        self,
        encoder,
        projection,
        optim_kwargs: Dict,
        loss_kwargs: Dict,
        lambda_syn: float = 0.1,
        synfonce_temperature: Optional[float] = None,
        grad_checkpoint: bool = False,
        alexnet_segments: int = 4,
        lambda_syn_warmup_epochs: int = 0,
        lambda_syn_start: float = 0.0,
    ) -> None:
        # Construct CoMM as usual; this initializes self.loss to a plain CoMMLoss.
        super().__init__(
            encoder=encoder,
            projection=projection,
            optim_kwargs=optim_kwargs,
            loss_kwargs=loss_kwargs,
        )

        if synfonce_temperature is None:
            # Default to the base contrastive temperature, which keeps both
            # InfoNCE-style heads on the same scale.
            synfonce_temperature = float(loss_kwargs.get("temperature", 0.1))

        base_loss = self.loss  # the CoMMLoss instance already built by super().__init__
        assert isinstance(base_loss, CoMMLoss)
        synfonce_loss = SynfoNCELoss(temperature=synfonce_temperature)
        self.loss = CombinedLoss(
            base_loss=base_loss,
            synfonce_loss=synfonce_loss,
            lambda_syn=lambda_syn,
            lambda_syn_warmup_epochs=lambda_syn_warmup_epochs,
            lambda_syn_start=lambda_syn_start,
        )
        # CoMM does not track epoch in its base class; expose the same hooks
        # InfMasking has so the EpochInfoCallback can drive the SynfoNCE warmup.
        if not hasattr(self, "epoch"):
            self.epoch = -100
        if not hasattr(self, "total_epochs"):
            self.total_epochs = -100

        if grad_checkpoint:
            enable_grad_checkpointing(self.encoder,
                                      alexnet_segments=alexnet_segments)

    def set_current_epoch(self, epoch):
        self.epoch = epoch
        if hasattr(self.loss, "set_current_epoch"):
            self.loss.set_current_epoch(epoch)

    def set_total_epochs(self, total_epochs):
        self.total_epochs = total_epochs

    # PyTorch-Lightning entry points -----------------------------------------
    def training_step(self, batch, batch_idx):
        return self._synfonce_training_step(batch, batch_idx)

    def validation_step(self, batch, batch_idx):
        return self._validation_or_test_step(batch, stage="val")

    def test_step(self, batch, batch_idx):
        return self._validation_or_test_step(batch, stage="test")


# ---------------------------------------------------------------------------
# InfMasking + SynfoNCE
# ---------------------------------------------------------------------------

class InfMaskingSynfoNCE(InfMasking, _SynfoNCETrainingMixin):
    """InfMasking augmented with a SynfoNCE term."""

    def __init__(
        self,
        encoder,
        projection,
        optim_kwargs: Dict,
        loss_kwargs: Dict,
        lambda_syn: float = 0.1,
        synfonce_temperature: Optional[float] = None,
        grad_checkpoint: bool = False,
        alexnet_segments: int = 4,
        fast_synfonce_neighbors: bool = False,
        synfonce_neighbor_chunk_size: int = 0,
        lambda_syn_warmup_epochs: int = 0,
        lambda_syn_start: float = 0.0,
    ) -> None:
        super().__init__(
            encoder=encoder,
            projection=projection,
            optim_kwargs=optim_kwargs,
            loss_kwargs=loss_kwargs,
        )

        if synfonce_temperature is None:
            synfonce_temperature = float(loss_kwargs.get("temperature", 0.1))

        base_loss = self.loss
        assert isinstance(base_loss, InfMaskingLoss)
        synfonce_loss = SynfoNCELoss(temperature=synfonce_temperature)
        self.loss = CombinedLoss(
            base_loss=base_loss,
            synfonce_loss=synfonce_loss,
            lambda_syn=lambda_syn,
            lambda_syn_warmup_epochs=lambda_syn_warmup_epochs,
            lambda_syn_start=lambda_syn_start,
        )
        self.fast_synfonce_neighbors = bool(fast_synfonce_neighbors)
        self.synfonce_neighbor_chunk_size = int(synfonce_neighbor_chunk_size)

        if grad_checkpoint:
            enable_grad_checkpointing(self.encoder,
                                      alexnet_segments=alexnet_segments)

    def set_current_epoch(self, epoch):
        super().set_current_epoch(epoch)
        if hasattr(self.loss, "set_current_epoch"):
            self.loss.set_current_epoch(epoch)

    def _encode_all_modal_unmasked(self, x: List[torch.Tensor]) -> torch.Tensor:
        """All-modal InfFusion embedding without masked-view outputs (neighbours only)."""
        fusion = self.encoder.fusion_transformer
        old_random_mask = getattr(fusion, "random_mask", None)
        if old_random_mask is not None:
            fusion.random_mask = False
        try:
            z, _ = self.encoder(x, mask_modalities=None)
        finally:
            if old_random_mask is not None:
                fusion.random_mask = old_random_mask
        return z

    def _project_all_modal_unmasked(self, x: List[torch.Tensor]) -> torch.Tensor:
        n = int(x[0].shape[0])
        chunk = self.synfonce_neighbor_chunk_size
        if chunk <= 0 or n <= chunk:
            z = self._encode_all_modal_unmasked(x)
        else:
            parts = []
            for start in range(0, n, chunk):
                end = min(start + chunk, n)
                parts.append(self._encode_all_modal_unmasked(
                    [t[start:end] for t in x]))
            z = torch.cat(parts, dim=0)
        return self.head(z)

    def _synfonce_neighbor_embeddings(
        self,
        x1_neigh: List[torch.Tensor],
        x2_neigh: List[torch.Tensor],
        prototype: int,
    ):
        if not self.fast_synfonce_neighbors:
            return _SynfoNCETrainingMixin._synfonce_neighbor_embeddings(
                self, x1_neigh, x2_neigh, prototype)
        if prototype != -1:
            raise ValueError(
                "InfMasking fast SynfoNCE neighbours assume prototype=-1 "
                f"(all-modal fused embedding), got {prototype!r}.")
        return (
            self._project_all_modal_unmasked(x1_neigh),
            self._project_all_modal_unmasked(x2_neigh),
        )

    def training_step(self, batch, batch_idx):
        return self._synfonce_training_step(batch, batch_idx)

    def validation_step(self, batch, batch_idx):
        return self._validation_or_test_step(batch, stage="val")

    def test_step(self, batch, batch_idx):
        return self._validation_or_test_step(batch, stage="test")
