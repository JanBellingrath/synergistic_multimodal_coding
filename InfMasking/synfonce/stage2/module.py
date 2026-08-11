"""Reusable Lightning module logic for stage-two SynFoNCE."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from pytorch_lightning import LightningModule
from torch.utils.data import Sampler

from synfonce.stage2.assets import load_stage2_assets
from synfonce.stage2.candidates import fuse_candidates_for_direction
from synfonce.stage2.contracts import (
    BatchInvarianceError,
    BatchInvariancePolicy,
    CandidateMode,
    CheckpointProvenanceError,
    ContrastSpace,
    EncodedModality,
    FrozenFusionBackend,
    NegativeLabelPolicy,
    NeighborhoodTables,
    PairedDatasetAdapter,
    SamplerBackend,
    Stage2ObjectiveConfig,
)
from synfonce.stage2.diagnostics import condition_only_retrieval
from synfonce.stage2.objective import Stage2Objective
from synfonce.stage2.repro import augmentation_seed
from synfonce.stage2.sampling import sample_candidate_ids, same_label_candidate_weights


def _adapter_int_labels(adapter: PairedDatasetAdapter) -> List[int]:
    """Diagnostic/oracle access to integer task labels (Affect adapters)."""
    labels = getattr(adapter, "_labels", None)
    if labels is None:
        raise AttributeError(
            "Adapter has no _labels; negative_label_policy requires labeled Affect data"
        )
    if bool(getattr(adapter, "_continuous_labels", False)):
        raise ValueError(
            "negative_label_policy requires discrete labels (not continuous MOSI)"
        )
    return [int(y) for y in labels]


def _group_by_compatibility(
    adapter: PairedDatasetAdapter, indices: Sequence[int]
) -> List[List[int]]:
    """Split indices into homogeneous batch-compatibility groups."""
    policy = adapter.batch_invariance_policy
    if policy != BatchInvariancePolicy.EXACT_LENGTH_HOMOGENEOUS_BATCHES:
        return [list(indices)]
    groups: Dict[Any, List[int]] = defaultdict(list)
    for i in indices:
        k = adapter.batch_compatibility_key(int(i))
        if k is None:
            raise BatchInvarianceError(
                "exact_length_homogeneous_batches requires batch_compatibility_key"
            )
        groups[k].append(int(i))
    return list(groups.values())


def _eligible_group_for_anchor(
    adapter: PairedDatasetAdapter, anchor: int, n: int
) -> List[int]:
    """Indices sharing the anchor's eligibility_key (excluding none-unconstrained)."""
    key = adapter.eligibility_key(anchor)
    if key is None:
        return [j for j in range(n) if j != anchor]
    return [
        j for j in range(n) if j != anchor and adapter.eligibility_key(j) == key
    ]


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
        expected_checkpoint_sha256: Optional[str] = None,
        fusion_chunk_size: int = 32,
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
        self.fusion_chunk_size = int(fusion_chunk_size)
        self.expected_checkpoint_sha256 = expected_checkpoint_sha256

        if expected_checkpoint_sha256 is None:
            raise CheckpointProvenanceError(
                "Stage2SynFoNCEModule requires expected_checkpoint_sha256 so "
                "the asset's stage-one checkpoint identity is enforced"
            )

        asset = load_stage2_assets(
            self.assets_path,
            expected_dataset_fingerprint=adapter.dataset_fingerprint(),
            expected_sample_signatures=[
                adapter.sample_signature(i) for i in range(len(adapter))
            ],
            expected_modality_names=list(adapter.modality_names),
            expected_checkpoint_sha256=expected_checkpoint_sha256,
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

        if self.objective_cfg.beta_keep != 0.0 and self.Z0 is None:
            raise ValueError(
                "beta_keep > 0 requires cached stage-one Z0 in the preprocess "
                "asset (or a separate frozen teacher). Refusing a student-as-teacher "
                "fallback that would make L_keep identically zero."
            )

        # Union of valid anchors across enabled directions (for dataset filtering).
        valid_any = torch.zeros(len(adapter), dtype=torch.bool)
        for d in self.objective_cfg.enabled_directions:
            valid_any |= self._tables_for_direction(d).valid_anchor_mask
        self.valid_anchor_indices = valid_any.nonzero(as_tuple=False).view(-1).tolist()
        if not self.valid_anchor_indices:
            raise RuntimeError(
                "No valid stage-two anchors (need >= K eligible neighbors per "
                "enabled direction)"
            )

        if hasattr(self.backend, "freeze_for_stage2"):
            self._freeze_report = self.backend.freeze_for_stage2()
        else:
            self._freeze_report = None

        self.save_hyperparameters({
            "assets_path": self.assets_path,
            "K": self.K,
            "sampler": self.sampler.value,
            "experiment_seed": self.experiment_seed,
            "expected_checkpoint_sha256": expected_checkpoint_sha256,
            "n_valid_anchors": len(self.valid_anchor_indices),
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
        return torch.optim.AdamW(
            params,
            lr=self.optim_kwargs.get("lr", 1e-4),
            weight_decay=self.optim_kwargs.get("weight_decay", 0.0),
        )

    def on_train_epoch_start(self) -> None:
        self.objective.set_current_epoch(int(self.current_epoch))

    def _tables_for_direction(self, direction: int) -> NeighborhoodTables:
        return self.tables_mod1 if direction == 1 else self.tables_mod2

    def _C_for_direction(self, direction: int) -> torch.Tensor:
        return self.C1 if direction == 1 else self.C2

    def training_step(self, batch, batch_idx: int):
        if isinstance(batch, dict):
            anchors_all = [int(i) for i in batch["anchor_indices"].tolist()]
        elif isinstance(batch, (list, tuple)) and len(batch) == 1:
            anchors_all = [int(i) for i in batch[0].tolist()]
        else:
            anchors_all = [int(i) for i in batch.tolist()]

        epoch = int(self.current_epoch)
        mode = self.objective_cfg.candidate_mode
        syn_directions: Dict[int, Dict[str, torch.Tensor]] = {}
        log_extra: Dict[str, torch.Tensor] = {}
        n_valid_total = 0

        for d in self.objective_cfg.enabled_directions:
            tables = self._tables_for_direction(d)
            # Per-direction valid-anchor filter.
            anchors = [
                a for a in anchors_all if bool(tables.valid_anchor_mask[a])
            ]
            n_valid_total += len(anchors)
            log_extra[f"dir{d}_B"] = torch.tensor(float(len(anchors)))

            if len(anchors) == 0:
                # B_d = 0: skip this direction (loss renorms over present dirs).
                continue

            sample_ids = [self.adapter.sample_id(a) for a in anchors]
            elig_per = [
                _eligible_group_for_anchor(self.adapter, a, len(self.adapter))
                for a in anchors
            ]
            oracle_labels = None
            conditioner = None
            if self.sampler == SamplerBackend.OPPOSITE_LABEL_REFILL:
                oracle_labels = _adapter_int_labels(self.adapter)
                conditioner = self._C_for_direction(d)
            raw_ids = sample_candidate_ids(
                tables,
                anchors,
                self.K,
                backend=self.sampler,
                experiment_seed=self.experiment_seed,
                epoch=epoch,
                sample_ids=sample_ids,
                conditioning_direction=d,
                eligible_indices_per_anchor=elig_per,
                labels=oracle_labels,
                conditioner=conditioner,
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
                chunk_size=self.fusion_chunk_size,
            )
            z1, z2 = cand.z_view1, cand.z_view2
            if self.objective_cfg.contrast_space == ContrastSpace.PROJECTED_ABLATION:
                Bb, Cc, _ = z1.shape
                z1 = self.backend.project(z1.reshape(Bb * Cc, -1)).view(Bb, Cc, -1)
                z2 = self.backend.project(z2.reshape(Bb * Cc, -1)).view(Bb, Cc, -1)

            pack: Dict[str, torch.Tensor] = {
                "z_view1": z1,
                "z_view2": z2,
                "positive_index": cand.positive_index.to(self.device),
            }
            policy = self.objective_cfg.negative_label_policy
            if policy != NegativeLabelPolicy.NONE:
                alpha = (
                    0.0
                    if policy == NegativeLabelPolicy.EXCLUDE
                    else float(self.objective_cfg.same_label_negative_weight)
                )
                w = same_label_candidate_weights(
                    cand.candidate_ids,
                    cand.positive_index,
                    _adapter_int_labels(self.adapter),
                    alpha=alpha,
                )
                pack["candidate_weights"] = w.to(self.device)
                with torch.no_grad():
                    pos = cand.positive_index
                    same = []
                    labels = _adapter_int_labels(self.adapter)
                    for b in range(cand.candidate_ids.shape[0]):
                        y_a = int(labels[int(cand.candidate_ids[b, int(pos[b])])])
                        for c in range(cand.candidate_ids.shape[1]):
                            if c == int(pos[b]):
                                continue
                            if int(labels[int(cand.candidate_ids[b, c])]) == y_a:
                                same.append(1.0)
                            else:
                                same.append(0.0)
                    log_extra[f"dir{d}_frac_same_label_negs"] = torch.tensor(
                        float(sum(same) / max(len(same), 1))
                    )
                    log_extra[f"dir{d}_same_label_alpha"] = torch.tensor(float(alpha))
            syn_directions[d] = pack
            log_extra[f"dir{d}_n_cand"] = torch.tensor(float(self.K + 1))

            if mode == CandidateMode.REAL_PAIR:
                leak = condition_only_retrieval(
                    self._C_for_direction(d),
                    cand.candidate_ids,
                    cand.positive_index,
                )
                for k, v in leak.items():
                    log_extra[f"dir{d}_{k}"] = v

        base_loss = None
        if self.objective_cfg.lambda_base != 0.0:
            base_loss = self._compute_base_on_anchors(anchors_all, epoch)

        z_theta, z0 = None, None
        if self.objective_cfg.beta_keep != 0.0:
            z_theta, z0 = self._compute_keep_pair(anchors_all)

        if not syn_directions and base_loss is None and z_theta is None:
            # Entire batch invalid for SynFoNCE and no other terms — zero loss.
            return torch.zeros((), device=self.device, requires_grad=True)

        out = self.objective(
            syn_directions=syn_directions if syn_directions else None,
            base_loss=base_loss,
            z_theta=z_theta,
            z0=z0,
        )
        to_log = {
            "loss": out["loss"],
            "base_loss": out["base_loss"],
            "syn_loss": out["syn_loss"],
            "keep_loss": out["keep_loss"],
            "effective_lambda_syn": out["effective_lambda_syn"],
            "lambda_base": out["lambda_base"],
            "beta_keep": out["beta_keep"],
            "candidate_count": torch.tensor(float(self.K + 1)),
            "valid_syn_anchors": torch.tensor(float(n_valid_total)),
            "batch_syn_coverage": torch.tensor(
                float(n_valid_total) / max(len(anchors_all) * len(self.objective_cfg.enabled_directions), 1)
            ),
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
        try:
            if self._trainer is not None:  # type: ignore[attr-defined]
                self.log_dict(to_log, on_step=True, on_epoch=True, prog_bar=True)
        except Exception:
            pass
        return out["loss"]

    def _compute_base_on_anchors(self, anchors: Sequence[int], epoch: int):
        """Base loss on real pairs, grouped by batch_compatibility_key."""
        groups = _group_by_compatibility(self.adapter, anchors)
        losses = []
        for group in groups:
            losses.append(self._base_loss_homogeneous(group, epoch))
        return torch.stack(losses).mean()

    def _base_loss_homogeneous(self, anchors: Sequence[int], epoch: int):
        v1_m0, v1_m1, v2_m0, v2_m1 = [], [], [], []
        for a in anchors:
            x1, x2 = self.adapter.load_unaugmented(a)
            sid = self.adapter.sample_id(a)
            s11 = augmentation_seed(
                experiment_seed=self.experiment_seed, epoch=epoch,
                sample_id=sid, modality=1, view=1,
            )
            s12 = augmentation_seed(
                experiment_seed=self.experiment_seed, epoch=epoch,
                sample_id=sid, modality=2, view=1,
            )
            s21 = augmentation_seed(
                experiment_seed=self.experiment_seed, epoch=epoch,
                sample_id=sid, modality=1, view=2,
            )
            s22 = augmentation_seed(
                experiment_seed=self.experiment_seed, epoch=epoch,
                sample_id=sid, modality=2, view=2,
            )
            v1_m0.append(self.adapter.augment_modality(0, x1, seed=s11))
            v1_m1.append(self.adapter.augment_modality(1, x2, seed=s12))
            v2_m0.append(self.adapter.augment_modality(0, x1, seed=s21))
            v2_m1.append(self.adapter.augment_modality(1, x2, seed=s22))

        def _to_dev(x):
            if isinstance(x, torch.Tensor):
                return x.to(self.device)
            if isinstance(x, list):
                return [_to_dev(t) for t in x]
            return x

        b1 = _to_dev([
            self.adapter.collate_modality(0, v1_m0),
            self.adapter.collate_modality(1, v1_m1),
        ])
        b2 = _to_dev([
            self.adapter.collate_modality(0, v2_m0),
            self.adapter.collate_modality(1, v2_m1),
        ])

        plm = getattr(self.backend, "pl_module", None)
        if plm is not None and hasattr(plm, "forward") and hasattr(plm, "loss"):
            # InfMasking base loss may depend on current/total epoch counts.
            if hasattr(plm, "set_current_epoch"):
                plm.set_current_epoch(int(epoch))
            if hasattr(plm, "set_total_epochs"):
                total = -100
                try:
                    if self._trainer is not None:  # type: ignore[attr-defined]
                        total = int(self.trainer.max_epochs)
                except Exception:
                    total = -100
                plm.set_total_epochs(total)
            outputs = plm.forward(b1, b2)
            return plm.loss(outputs)["loss"]
        h1a = self.backend.encode_modality(0, b1[0])
        h2a = self.backend.encode_modality(1, b1[1])
        h1b = self.backend.encode_modality(0, b2[0])
        h2b = self.backend.encode_modality(1, b2[1])
        z1 = self.backend.fuse_encoded(h1a, h2a)
        z2 = self.backend.fuse_encoded(h1b, h2b)
        return self.backend.compute_base_loss(z1, z2)["loss"]

    def _compute_keep_pair(self, anchors: Sequence[int]):
        """Preservation using cached Z0; groups by batch_compatibility_key."""
        assert self.Z0 is not None
        groups = _group_by_compatibility(self.adapter, anchors)
        z_theta_parts, z0_parts = [], []
        for group in groups:
            x1s, x2s = [], []
            z0_rows = []
            for a in group:
                x1, x2 = self.adapter.load_unaugmented(a)
                x1s.append(x1)
                x2s.append(x2)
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
                h1 = EncodedModality(
                    tokens=h1.tokens.detach(),
                    key_padding_mask=(
                        None
                        if h1.key_padding_mask is None
                        else h1.key_padding_mask.detach()
                    ),
                )
                h2 = EncodedModality(
                    tokens=h2.tokens.detach(),
                    key_padding_mask=(
                        None
                        if h2.key_padding_mask is None
                        else h2.key_padding_mask.detach()
                    ),
                )
            z_theta_parts.append(self.backend.fuse_encoded(h1, h2))
            z0_parts.append(torch.stack(z0_rows, dim=0).to(self.device))
        return torch.cat(z_theta_parts, dim=0), torch.cat(z0_parts, dim=0)

    def extract_features(self, loader, **kwargs):
        """Pre-projection fused features for linear probing.

        Callers must supply batches that already respect the adapter's
        batch-invariance policy (homogeneous compatibility keys when required).
        """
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
    """Dataset yielding training indices.

    Prefer constructing with ``valid_indices`` so rare/ineligible groups that
    cannot support K negatives are excluded from training.
    """

    def __init__(
        self,
        n: Optional[int] = None,
        valid_indices: Optional[Sequence[int]] = None,
    ) -> None:
        if valid_indices is not None:
            self.indices = [int(i) for i in valid_indices]
        elif n is not None:
            self.indices = list(range(int(n)))
        else:
            raise ValueError("Provide n or valid_indices")

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> int:
        return self.indices[idx]


def collate_anchor_indices(samples: List[int]) -> Dict[str, torch.Tensor]:
    return {"anchor_indices": torch.tensor(samples, dtype=torch.long)}


class CompatibilityBatchSampler(Sampler[List[int]]):
    """Yield mini-batches homogeneous in ``batch_compatibility_key``.

    Used when ``batch_invariance_policy == exact_length_homogeneous_batches``.
    """

    def __init__(
        self,
        adapter: PairedDatasetAdapter,
        indices: Sequence[int],
        batch_size: int,
        *,
        shuffle: bool = True,
        seed: int = 0,
        drop_last: bool = False,
    ) -> None:
        self.adapter = adapter
        self.batch_size = int(batch_size)
        self.shuffle = shuffle
        self.seed = int(seed)
        self.drop_last = drop_last
        self.epoch = 0
        groups: Dict[Any, List[int]] = defaultdict(list)
        for i in indices:
            k = adapter.batch_compatibility_key(int(i))
            if k is None:
                raise BatchInvarianceError(
                    "CompatibilityBatchSampler requires batch_compatibility_key"
                )
            groups[k].append(int(i))
        self.groups = list(groups.values())

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self):
        g = torch.Generator().manual_seed(self.seed + self.epoch)
        group_order = torch.randperm(len(self.groups), generator=g).tolist() if self.shuffle else list(range(len(self.groups)))
        for gi in group_order:
            members = list(self.groups[gi])
            if self.shuffle:
                perm = torch.randperm(len(members), generator=g).tolist()
                members = [members[i] for i in perm]
            for start in range(0, len(members), self.batch_size):
                batch = members[start : start + self.batch_size]
                if len(batch) < self.batch_size and self.drop_last:
                    continue
                yield batch

    def __len__(self) -> int:
        total = 0
        for members in self.groups:
            n = len(members)
            if self.drop_last:
                total += n // self.batch_size
            else:
                total += (n + self.batch_size - 1) // self.batch_size
        return total
