import math
import sys
from typing import Dict, List

import torch

from pl_modules.infmasking import InfMasking
from synfonce.loss import CombinedLoss, SynfoNCELoss


class SynFoNCEModel(InfMasking):
    """InfMasking plus SynFoNCE for MultiBench random-negative experiments.

    The architecture and downstream feature extraction are inherited from
    ``InfMasking``. The training step consumes the SynFoNCE random-pool batch
    format and optimizes:

        L_total = L_InfMasking + lambda_syn * L_SynFoNCE
    """

    def __init__(
        self,
        encoder,
        projection,
        optim_kwargs: Dict,
        loss_kwargs: Dict,
        lambda_syn: float = 1.0,
        synfonce_temperature: float = None,
        lambda_syn_warmup_epochs: int = 0,
        lambda_syn_start: float = 0.0,
    ):
        super().__init__(
            encoder=encoder,
            projection=projection,
            optim_kwargs=optim_kwargs,
            loss_kwargs=loss_kwargs,
        )

        if synfonce_temperature is None:
            synfonce_temperature = float(loss_kwargs.get("temperature", 0.1))

        self.loss = CombinedLoss(
            base_loss=self.loss,
            synfonce_loss=SynfoNCELoss(temperature=synfonce_temperature),
            lambda_syn=lambda_syn,
            lambda_syn_warmup_epochs=lambda_syn_warmup_epochs,
            lambda_syn_start=lambda_syn_start,
        )
        self._logged_first_batch_shapes = False

    def set_current_epoch(self, epoch):
        super().set_current_epoch(epoch)
        if hasattr(self.loss, "set_current_epoch"):
            self.loss.set_current_epoch(epoch)

    @staticmethod
    def _slice_modalities(x: List[torch.Tensor], start: int, end: int = None):
        return [t[start:end] for t in x]

    def _encode_pool_neighbours(self, x1: List[torch.Tensor], x2: List[torch.Tensor], prototype: int):
        with torch.no_grad():
            outputs = self.forward(x1, x2)
        return outputs["aug1_embed"][prototype], outputs["aug2_embed"][prototype]

    def _maybe_log_first_batch_shapes(self, batch, z_view1_pool, z_view2_pool):
        if self._logged_first_batch_shapes:
            return
        self._logged_first_batch_shapes = True

        raw_shapes = [tuple(t.shape) for t in batch["x1"]]
        B, M = batch["candidate_mask_mod1"].shape
        if z_view1_pool.ndim != 2 or z_view2_pool.ndim != 2:
            raise RuntimeError(
                f"Expected projected SynFoNCE embeddings to be 2D, got "
                f"{tuple(z_view1_pool.shape)} and {tuple(z_view2_pool.shape)}.")
        if z_view1_pool.shape != z_view2_pool.shape:
            raise RuntimeError(
                f"SynFoNCE projected view shapes differ: "
                f"{tuple(z_view1_pool.shape)} vs {tuple(z_view2_pool.shape)}.")
        if z_view1_pool.shape[0] != M:
            raise RuntimeError(
                f"Pool embedding rows ({z_view1_pool.shape[0]}) do not match "
                f"candidate mask width ({M}).")
        if int(batch["anchor_pool_idx"].shape[0]) != B:
            raise RuntimeError("anchor_pool_idx length must match candidate mask batch size.")

        print(
            "[SynFoNCE] first batch shapes: "
            f"raw_modalities={raw_shapes}, pool={M}, anchors={B}, "
            f"projected={tuple(z_view1_pool.shape)}")

    def training_step(self, batch, batch_idx):
        x1 = batch["x1"]
        x2 = batch["x2"]
        anchor_pool_idx = batch["anchor_pool_idx"].to(self.device)
        candidate_mask_mod1 = batch["candidate_mask_mod1"].to(self.device)
        candidate_mask_mod2 = batch["candidate_mask_mod2"].to(self.device)

        B = int(anchor_pool_idx.shape[0])
        M = int(candidate_mask_mod1.shape[1])

        x1_anchor = self._slice_modalities(x1, 0, B)
        x2_anchor = self._slice_modalities(x2, 0, B)
        anchor_outputs = self.forward(x1_anchor, x2_anchor)
        prototype = anchor_outputs["prototype"]

        z_view1_pool = anchor_outputs["aug1_embed"][prototype]
        z_view2_pool = anchor_outputs["aug2_embed"][prototype]
        if M > B:
            x1_neigh = self._slice_modalities(x1, B, None)
            x2_neigh = self._slice_modalities(x2, B, None)
            z_view1_neigh, z_view2_neigh = self._encode_pool_neighbours(
                x1_neigh, x2_neigh, prototype)
            z_view1_pool = torch.cat([z_view1_pool, z_view1_neigh], dim=0)
            z_view2_pool = torch.cat([z_view2_pool, z_view2_neigh], dim=0)

        self._maybe_log_first_batch_shapes(batch, z_view1_pool, z_view2_pool)

        syn_outputs = {
            "z_view1": z_view1_pool,
            "z_view2": z_view2_pool,
            "anchor_pool_idx": anchor_pool_idx,
            "candidate_mask_mod1": candidate_mask_mod1,
            "candidate_mask_mod2": candidate_mask_mod2,
        }
        out_dict = self.loss(anchor_outputs, syn_outputs)
        with torch.no_grad():
            out_dict["pool_size"] = torch.as_tensor(float(M), device=self.device)
            out_dict["batch_size"] = torch.as_tensor(float(B), device=self.device)
            out_dict["k_step"] = torch.as_tensor(float(batch.get("k_step", 0)), device=self.device)

        loss = out_dict["loss"]
        if not math.isfinite(loss.item()):
            print("Loss is {}, stopping training".format(loss.item()))
            sys.exit(1)

        self.log_dict(out_dict, on_step=True, sync_dist=True, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        outputs = self.forward(*batch)
        out_dict = self.loss.base_loss(outputs)
        val_loss = out_dict["loss"]
        self.log_dict({"val_%s" % k: v for k, v in out_dict.items()},
                      on_epoch=True, sync_dist=True, prog_bar=True)
        return val_loss

    def test_step(self, batch, batch_idx):
        outputs = self.forward(*batch)
        out_dict = self.loss.base_loss(outputs)
        test_loss = out_dict["loss"]
        self.log_dict({"test_%s" % k: v for k, v in out_dict.items()},
                      on_epoch=True, sync_dist=True)
        return test_loss
