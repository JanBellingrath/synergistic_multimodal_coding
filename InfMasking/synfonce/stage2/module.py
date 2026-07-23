"""Reusable Lightning module logic for stage-two SynFoNCE."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import torch
import torch.nn as nn
from pytorch_lightning import LightningModule

from synfonce.stage2.assets import load_stage2_assets
from synfonce.stage2.candidates import fuse_candidates_for_direction
from synfonce.stage2.contracts import (
    CandidateMode,
    ContrastSpace,
    EncodedModality,
    FrozenFusionBackend,
    NeighborhoodTables,
    PairedDatasetAdapter,
    SamplerBackend,
    Stage2ObjectiveConfig,
)
from synfonce.stage2.diagnostics import condition_only_retrieval
from synfonce.stage2.objective import Stage2Objective, preservation_loss
from synfonce.stage2.sampling import sample_candidate_ids


class Stage2SynFoNCEModule(LightningModule):
    """Train only the fusion module with structured stage-two SynFoNCE."""

    def __init__(
        self,
        backend: FrozenFusionBackend,
        adapter: PairedDatasetAdapter,
        assets_path: str,
        *,
        objective_cfg: Optional[Stage2ObjectiveConfig] = None,
        geometry_K: Optional[int] = None,
        sampler: SamplerBackend = SamplerBackend.ADAPTIVE_KERNEL,
        experiment_seed: int = 0,
        optim_kwargs: Optional[Dict[str, Any]] = None,
        assert_optimizer_params: bool = True,
    ) -> None:
        super().__init__()
        self.backend = backend
        self.adapter = adapter
        self.assets_path = str(assets_path)
        self.objective_cfg = objective_cfg or Stage2ObjectiveConfig()
        self.objective = Stage2Objective(self.objective_cfg)
        self.sampler = sampler
        self.experiment_seed = int(experiment_seed)
        self.optim_kwargs = optim_kwargs or {"lr": 1e-4, "weight_decay": 0.0}
        self.assert_optimizer_params = assert_optimizer_params

        asset = load_stage2_assets(
            self.assets_path,
            expected_dataset_fingerprint=adapter.dataset_fingerprint(),
            expected_sample_signatures=[
                adapter.sample_signature(i) for i in range(len(adapter))
            ],
            expected_modality_names=list(adapter.modality_names),
            required_K=geometry_K,
        )
        self.C1: torch.Tensor = asset["C1"]
        self.C2: torch.Tensor = asset["C2"]
        self.tables_mod1: NeighborhoodTables = asset["tables_mod1"]
        self.tables_mod2: NeighborhoodTables = asset["tables_mod2"]
        self.Z0: Optional[torch.Tensor] = asset.get("Z0")
        self.meta = asset["meta"]
        stored_M = int(self.tables_mod1.neighbor_idx.shape[1])
        self.K = int(geometry_K or self.meta.get("geometry", {}).get("K", min(9, stored_M)))
        if self.K > stored_M:
            raise ValueError(f"K={self.K} exceeds stored M={stored_M}")

        # Freeze after construction; caller may also call freeze explicitly.
        if hasattr(self.backend, "freeze_for_stage2"):
            self._freeze_report = self.backend.freeze_for_stage2()
        else:
            self._freeze_report = None

        self.save_hyperparameters({
            "assets_path": self.assets_path,
            "K": self.K,
            "sampler": self.sampler.value,
            "experiment_seed": self.experiment_seed,
            "objective": {
                "lambda_base": self.objective_cfg.lambda_base,
                "lambda_syn": self.objective_cfg.lambda_syn,
                "beta_keep": self.objective_cfg.beta_keep,
                "temperature": self.objective_cfg.temperature,
                "candidate_mode": self.objective_cfg.candidate_mode.value,
                "contrast_space": self.objective_cfg.contrast_space.value,
                "enabled_directions": list(self.objective_cfg.enabled_directions),
            },
        })

    def train(self, mode: bool = True):  # type: ignore[override]
        super().train(mode)
        if hasattr(self.backend, "train"):
            self.backend.train(mode)  # type: ignore[operator]
        elif hasattr(self.backend, "eval_frozen_modules"):
            self.backend.eval_frozen_modules()
        return self

    def configure_optimizers(self):
        params = [p for p in self.backend.fusion_parameters() if p.requires_grad]
        if self.assert_optimizer_params and self._freeze_report is not None:
            opt_ids = {id(p) for p in params}
            fusion_ids = set(self._freeze_report.fusion_param_ids)
            trainable_ids = set(self._freeze_report.trainable_param_ids)
            if opt_ids != trainable_ids:
                raise AssertionError(
                    "Optimizer params != trainable set: "
                    f"extra={opt_ids - trainable_ids}, missing={trainable_ids - opt_ids}"
                )
            if not opt_ids.issubset(fusion_ids):
                raise AssertionError("Optimizer contains non-fusion parameters")
        opt = torch.optim.AdamW(
            params,
            lr=self.optim_kwargs.get("lr", 1e-4),
            weight_decay=self.optim_kwargs.get("weight_decay", 0.0),
        )
        return opt

    def on_train_epoch_start(self) -> None:
        self.objective.set_current_epoch(int(self.current_epoch))

    def _tables_for_direction(self, direction: int) -> NeighborhoodTables:
        return self.tables_mod1 if direction == 1 else self.tables_mod2

    def _C_for_direction(self, direction: int) -> torch.Tensor:
        return self.C1 if direction == 1 else self.C2

    def training_step(self, batch, batch_idx: int):
        # batch: dict with "anchor_indices": LongTensor (B,)
        if isinstance(batch, dict):
            anchors = [int(i) for i in batch["anchor_indices"].tolist()]
        elif isinstance(batch, (list, tuple)) and len(batch) == 1:
            anchors = [int(i) for i in batch[0].tolist()]
        else:
            anchors = [int(i) for i in batch.tolist()]

        sample_ids = [self.adapter.sample_id(a) for a in anchors]
        epoch = int(self.current_epoch)
        mode = self.objective_cfg.candidate_mode

        syn_directions: Dict[int, Dict[str, torch.Tensor]] = {}
        log_extra: Dict[str, torch.Tensor] = {}

        for d in self.objective_cfg.enabled_directions:
            tables = self._tables_for_direction(d)
            raw_ids = sample_candidate_ids(
                tables,
                anchors,
                self.K,
                backend=self.sampler,
                experiment_seed=self.experiment_seed,
                epoch=epoch,
                sample_ids=sample_ids,
                conditioning_direction=d,
            )
            cand = fuse_candidates_for_direction(
                self.adapter,
                self.backend,
                anchors=anchors,
                candidate_ids_raw=raw_ids,
                conditioning_direction=d,
                mode=mode,
                experiment_seed=self.experiment_seed,
                epoch=epoch,
                sample_ids=sample_ids,
            )
            z1, z2 = cand.z_view1, cand.z_view2
            if self.objective_cfg.contrast_space == ContrastSpace.PROJECTED_ABLATION:
                # Explicit ablation only.
                B, C, _ = z1.shape
                z1 = self.backend.project(z1.reshape(B * C, -1)).view(B, C, -1)
                z2 = self.backend.project(z2.reshape(B * C, -1)).view(B, C, -1)

            syn_directions[d] = {
                "z_view1": z1,
                "z_view2": z2,
                "positive_index": cand.positive_index.to(self.device),
            }
            log_extra[f"dir{d}_n_cand"] = torch.tensor(float(self.K + 1))

            if mode == CandidateMode.REAL_PAIR:
                leak = condition_only_retrieval(
                    self._C_for_direction(d),
                    cand.candidate_ids,
                    cand.positive_index,
                )
                for k, v in leak.items():
                    log_extra[f"dir{d}_{k}"] = v

        # Base loss path (real pairs only); skip when lambda_base=0.
        base_loss = None
        if self.objective_cfg.lambda_base != 0.0:
            base_loss = self._compute_base_on_anchors(anchors, epoch)

        # Preservation on unaugmented anchors
        z_theta, z0 = None, None
        if self.objective_cfg.beta_keep != 0.0 or True:
            z_theta, z0 = self._compute_keep_pair(anchors)
            # Always log keep at init even if beta=0
            pass

        out = self.objective(
            syn_directions=syn_directions,
            base_loss=base_loss,
            z_theta=z_theta,
            z0=z0,
        )
        # Logging
        to_log = {
            "loss": out["loss"],
            "base_loss": out["base_loss"],
            "syn_loss": out["syn_loss"],
            "keep_loss": out["keep_loss"],
            "effective_lambda_syn": out["effective_lambda_syn"],
            "lambda_base": out["lambda_base"],
            "beta_keep": out["beta_keep"],
            "candidate_count": torch.tensor(float(self.K + 1)),
            "valid_syn_anchors": torch.tensor(float(len(anchors))),
            "batch_syn_coverage": torch.tensor(1.0),
        }
        for d in self.objective_cfg.enabled_directions:
            for key in (
                f"syn_L{d}_forward",
                f"syn_L{d}_reverse",
                f"syn_L{d}_acc",
                f"syn_L{d}_score_gap",
                f"syn_L{d}_pos_logit",
                f"syn_L{d}_mean_neg_logit",
            ):
                if key in out:
                    to_log[key] = out[key]
        to_log.update(log_extra)
        if getattr(self, "_trainer", None) is not None or getattr(self, "trainer", None) is not None:
            try:
                self.log_dict(to_log, on_step=True, on_epoch=True, prog_bar=True)
            except Exception:
                pass
        return out["loss"]

    def _compute_base_on_anchors(self, anchors: Sequence[int], epoch: int):
        # Ordinary two-view augmentation path on real pairs.
        v1_m0, v1_m1, v2_m0, v2_m1 = [], [], [], []
        for a in anchors:
            x1, x2 = self.adapter.load_unaugmented(a)
            from synfonce.stage2.repro import augmentation_seed

            s11 = augmentation_seed(
                experiment_seed=self.experiment_seed, epoch=epoch,
                sample_id=self.adapter.sample_id(a), modality=1, view=1,
            )
            s12 = augmentation_seed(
                experiment_seed=self.experiment_seed, epoch=epoch,
                sample_id=self.adapter.sample_id(a), modality=2, view=1,
            )
            s21 = augmentation_seed(
                experiment_seed=self.experiment_seed, epoch=epoch,
                sample_id=self.adapter.sample_id(a), modality=1, view=2,
            )
            s22 = augmentation_seed(
                experiment_seed=self.experiment_seed, epoch=epoch,
                sample_id=self.adapter.sample_id(a), modality=2, view=2,
            )
            v1_m0.append(self.adapter.augment_modality(0, x1, seed=s11))
            v1_m1.append(self.adapter.augment_modality(1, x2, seed=s12))
            v2_m0.append(self.adapter.augment_modality(0, x1, seed=s21))
            v2_m1.append(self.adapter.augment_modality(1, x2, seed=s22))

        b1 = [
            self.adapter.collate_modality(0, v1_m0),
            self.adapter.collate_modality(1, v1_m1),
        ]
        b2 = [
            self.adapter.collate_modality(0, v2_m0),
            self.adapter.collate_modality(1, v2_m1),
        ]
        # Move tensors to device
        def _to_dev(x):
            if isinstance(x, torch.Tensor):
                return x.to(self.device)
            if isinstance(x, list):
                return [_to_dev(t) for t in x]
            return x

        b1, b2 = _to_dev(b1), _to_dev(b2)

        # Prefer InfMasking-style forward if available on wrapped pl module.
        plm = getattr(self.backend, "pl_module", None)
        if plm is not None and hasattr(plm, "forward") and hasattr(plm, "loss"):
            outputs = plm.forward(b1, b2)
            return plm.loss(outputs)["loss"]
        # Synthetic / generic: fuse unaugmented-style via backend.compute_base_loss
        h1a = self.backend.encode_modality(0, b1[0])
        h2a = self.backend.encode_modality(1, b1[1])
        h1b = self.backend.encode_modality(0, b2[0])
        h2b = self.backend.encode_modality(1, b2[1])
        z1 = self.backend.fuse_encoded(h1a, h2a)
        z2 = self.backend.fuse_encoded(h1b, h2b)
        return self.backend.compute_base_loss(z1, z2)["loss"]

    def _compute_keep_pair(self, anchors: Sequence[int]):
        x1s, x2s = [], []
        z0_rows = []
        for a in anchors:
            x1, x2 = self.adapter.load_unaugmented(a)
            x1s.append(x1)
            x2s.append(x2)
            if self.Z0 is not None:
                z0_rows.append(self.Z0[a])
        b1 = self.adapter.collate_modality(0, x1s)
        b2 = self.adapter.collate_modality(1, x2s)
        if isinstance(b1, torch.Tensor):
            b1 = b1.to(self.device)
        if isinstance(b2, torch.Tensor):
            b2 = b2.to(self.device)
        with torch.no_grad():
            h1 = self.backend.encode_modality(0, b1)
            h2 = self.backend.encode_modality(1, b2)
            h1 = EncodedModality(tokens=h1.tokens.detach(), key_padding_mask=h1.key_padding_mask)
            h2 = EncodedModality(tokens=h2.tokens.detach(), key_padding_mask=h2.key_padding_mask)
        z_theta = self.backend.fuse_encoded(h1, h2)
        if z0_rows:
            z0 = torch.stack(z0_rows, dim=0).to(self.device)
        else:
            # Frozen teacher: recompute with no_grad fusion copy semantics
            with torch.no_grad():
                z0 = self.backend.fuse_encoded(h1, h2).detach()
        return z_theta, z0

    def extract_features(self, loader, **kwargs):
        """Pre-projection fused features for linear probing."""
        X, y = [], []
        was_training = self.training
        self.eval()
        for batch in loader:
            if isinstance(batch, (list, tuple)) and len(batch) == 2:
                X_, y_ = batch
            else:
                raise ValueError("Feature loader must yield (X, y)")
            if isinstance(X_, torch.Tensor):
                X_ = [X_]
            X_ = [x.to(self.device) if isinstance(x, torch.Tensor) else x for x in X_]
            with torch.inference_mode():
                h1 = self.backend.encode_modality(0, X_[0])
                h2 = self.backend.encode_modality(1, X_[1])
                z = self.backend.fuse_encoded(h1, h2)
            X.append(z.detach().cpu())
            y.append(y_.detach().cpu() if torch.is_tensor(y_) else torch.as_tensor(y_))
        if was_training:
            self.train()
        return torch.cat(X, dim=0), torch.cat(y, dim=0)


class AnchorIndexDataset(torch.utils.data.Dataset):
    """Minimal dataset yielding training indices for Stage2SynFoNCEModule."""

    def __init__(self, n: int) -> None:
        self.n = int(n)

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int) -> int:
        return int(idx)


def collate_anchor_indices(samples: List[int]) -> Dict[str, torch.Tensor]:
    return {"anchor_indices": torch.tensor(samples, dtype=torch.long)}
