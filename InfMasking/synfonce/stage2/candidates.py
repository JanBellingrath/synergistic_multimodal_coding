"""Candidate construction for stage-two SynFoNCE.

Modes:
  - copy_anchor: same conditioned H_{d,i} for every candidate in the row
  - real_pair: each candidate uses its own conditioned representation
  - prototype: interface only; raises unless shape-compatible averaging is declared
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch

from synfonce.stage2.contracts import (
    CandidateMode,
    EncodedModality,
    FrozenFusionBackend,
    PairedDatasetAdapter,
    UnsupportedCandidateModeError,
)
from synfonce.stage2.diagnostics import assert_copy_anchor_identity
from synfonce.stage2.repro import augmentation_seed, permutation_seed, torch_generator


@dataclass
class CandidateBatch:
    """Structured candidate fusions for one conditioning direction."""

    z_view1: torch.Tensor  # (B, C, D)
    z_view2: torch.Tensor  # (B, C, D)
    positive_index: torch.Tensor  # (B,)
    candidate_ids: torch.Tensor  # (B, C) after permutation
    candidate_mask: Optional[torch.Tensor] = None
    conditioning_direction: int = 1  # 1-indexed
    mode: CandidateMode = CandidateMode.COPY_ANCHOR
    # Optional tensors for leakage asserts
    conditioned_tokens_view1: Optional[torch.Tensor] = None  # (B, C, L, D)
    conditioned_masks_view1: Optional[torch.Tensor] = None


def permute_candidates(
    candidate_ids: torch.Tensor,  # (B, C) with positive at column 0
    *,
    experiment_seed: int,
    epoch: int,
    sample_ids: Sequence[Union[int, str]],
    conditioning_direction: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Independently permute candidate columns per anchor.

    Returns ``(permuted_ids, positive_index)``.
    """
    B, C = candidate_ids.shape
    out = candidate_ids.clone()
    pos = torch.zeros(B, dtype=torch.long)
    for b in range(B):
        seed = permutation_seed(
            experiment_seed=experiment_seed,
            epoch=epoch,
            anchor_sample_id=sample_ids[b],
            conditioning_direction=conditioning_direction,
        )
        g = torch_generator(seed)
        perm = torch.randperm(C, generator=g)
        out[b] = candidate_ids[b, perm]
        # positive was at 0
        pos[b] = int((perm == 0).nonzero(as_tuple=False).item())
    return out, pos


def _encode_ids(
    adapter: PairedDatasetAdapter,
    backend: FrozenFusionBackend,
    modality: int,  # 0-indexed
    ids: Sequence[int],
    *,
    unaugmented: bool,
    experiment_seed: int,
    epoch: int,
    view: int,
    slot_offset: int = 0,
    detach: bool = True,
) -> EncodedModality:
    items = []
    for s, idx in enumerate(ids):
        x1, x2 = adapter.load_unaugmented(int(idx))
        x = x1 if modality == 0 else x2
        if not unaugmented:
            seed = augmentation_seed(
                experiment_seed=experiment_seed,
                epoch=epoch,
                sample_id=adapter.sample_id(int(idx)),
                modality=modality + 1,
                view=view,
                candidate_slot=slot_offset + s,
            )
            x = adapter.augment_modality(modality, x, seed=seed)
        items.append(x)
    batch = adapter.collate_modality(modality, items)
    if isinstance(batch, torch.Tensor):
        # Keep on same device as backend parameters when possible.
        try:
            param = next(backend.parameters())  # type: ignore[attr-defined]
            batch = batch.to(param.device)
        except Exception:
            pass
    ctx = torch.no_grad() if detach else torch.enable_grad()
    with ctx:
        enc = backend.encode_modality(modality, batch)
        if detach:
            enc = EncodedModality(
                tokens=enc.tokens.detach(),
                key_padding_mask=(
                    None
                    if enc.key_padding_mask is None
                    else enc.key_padding_mask.detach()
                ),
            )
    mask = adapter.valid_token_mask(modality, batch)
    if mask is not None and enc.key_padding_mask is None:
        enc.key_padding_mask = mask
    return enc


def _repeat_encoded(enc: EncodedModality, C: int) -> EncodedModality:
    tokens = enc.tokens.unsqueeze(1).expand(-1, C, *enc.tokens.shape[1:]).contiguous()
    # Flatten to (B*C, ...) for fusion, caller handles reshape.
    B = enc.tokens.shape[0]
    flat_tokens = tokens.view(B * C, *enc.tokens.shape[1:])
    flat_mask = None
    if enc.key_padding_mask is not None:
        m = enc.key_padding_mask.unsqueeze(1).expand(-1, C, *enc.key_padding_mask.shape[1:])
        flat_mask = m.contiguous().view(B * C, *enc.key_padding_mask.shape[1:])
    return EncodedModality(tokens=flat_tokens, key_padding_mask=flat_mask)


def fuse_candidates_for_direction(
    adapter: PairedDatasetAdapter,
    backend: FrozenFusionBackend,
    *,
    anchors: Sequence[int],
    candidate_ids_raw: torch.Tensor,  # (B, C) positive at col 0
    conditioning_direction: int,  # 1-indexed
    mode: CandidateMode,
    experiment_seed: int,
    epoch: int,
    sample_ids: Sequence[Union[int, str]],
    chunk_size: int = 0,
    supports_prototype: bool = False,
) -> CandidateBatch:
    """Build permuted structured candidate fusions for both views."""
    if mode == CandidateMode.PROTOTYPE and not supports_prototype:
        raise UnsupportedCandidateModeError(
            "prototype mode requires shape-compatible tokenwise averaging "
            "declared by the dataset/backend; refusing singleton pooled fake"
        )

    permuted_ids, positive_index = permute_candidates(
        candidate_ids_raw,
        experiment_seed=experiment_seed,
        epoch=epoch,
        sample_ids=sample_ids,
        conditioning_direction=conditioning_direction,
    )
    B, C = permuted_ids.shape
    cond_mod = conditioning_direction - 1  # 0-indexed
    other_mod = 1 - cond_mod

    z_views: List[torch.Tensor] = []
    cond_tok_v1 = None
    cond_mask_v1 = None

    for view in (1, 2):
        # Build flat lists of encodings for all (b,c)
        z_list: List[torch.Tensor] = []
        cond_toks_bc: List[torch.Tensor] = []
        cond_masks_bc: List[Optional[torch.Tensor]] = []

        for b in range(B):
            anchor = int(anchors[b])
            row_ids = [int(x) for x in permuted_ids[b].tolist()]

            if mode == CandidateMode.COPY_ANCHOR:
                # Conditioned: encode anchor once, repeat.
                h_cond = _encode_ids(
                    adapter,
                    backend,
                    cond_mod,
                    [anchor],
                    unaugmented=True,
                    experiment_seed=experiment_seed,
                    epoch=epoch,
                    view=view,
                    detach=True,
                )
                # Expand to C
                h_cond_tokens = h_cond.tokens.expand(C, *h_cond.tokens.shape[1:]).contiguous()
                h_cond_mask = None
                if h_cond.key_padding_mask is not None:
                    h_cond_mask = h_cond.key_padding_mask.expand(
                        C, *h_cond.key_padding_mask.shape[1:]
                    ).contiguous()

                # Non-conditioned: encode each candidate with view-specific aug
                h_other = _encode_ids(
                    adapter,
                    backend,
                    other_mod,
                    row_ids,
                    unaugmented=False,
                    experiment_seed=experiment_seed,
                    epoch=epoch,
                    view=view,
                    detach=True,
                )
                # Fuse each candidate with grad through fusion
                for c in range(C):
                    e_cond = EncodedModality(
                        tokens=h_cond_tokens[c : c + 1],
                        key_padding_mask=(
                            None if h_cond_mask is None else h_cond_mask[c : c + 1]
                        ),
                    )
                    e_other = EncodedModality(
                        tokens=h_other.tokens[c : c + 1],
                        key_padding_mask=(
                            None
                            if h_other.key_padding_mask is None
                            else h_other.key_padding_mask[c : c + 1]
                        ),
                    )
                    if cond_mod == 0:
                        z = backend.fuse_encoded(e_cond, e_other)
                    else:
                        z = backend.fuse_encoded(e_other, e_cond)
                    z_list.append(z.squeeze(0))
                    if view == 1:
                        cond_toks_bc.append(e_cond.tokens.squeeze(0))
                        cond_masks_bc.append(
                            None if e_cond.key_padding_mask is None else e_cond.key_padding_mask.squeeze(0)
                        )

            elif mode == CandidateMode.REAL_PAIR:
                h_cond = _encode_ids(
                    adapter,
                    backend,
                    cond_mod,
                    row_ids,
                    unaugmented=True,
                    experiment_seed=experiment_seed,
                    epoch=epoch,
                    view=view,
                    detach=True,
                )
                h_other = _encode_ids(
                    adapter,
                    backend,
                    other_mod,
                    row_ids,
                    unaugmented=False,
                    experiment_seed=experiment_seed,
                    epoch=epoch,
                    view=view,
                    detach=True,
                )
                for c in range(C):
                    e_cond = EncodedModality(
                        tokens=h_cond.tokens[c : c + 1],
                        key_padding_mask=(
                            None
                            if h_cond.key_padding_mask is None
                            else h_cond.key_padding_mask[c : c + 1]
                        ),
                    )
                    e_other = EncodedModality(
                        tokens=h_other.tokens[c : c + 1],
                        key_padding_mask=(
                            None
                            if h_other.key_padding_mask is None
                            else h_other.key_padding_mask[c : c + 1]
                        ),
                    )
                    if cond_mod == 0:
                        z = backend.fuse_encoded(e_cond, e_other)
                    else:
                        z = backend.fuse_encoded(e_other, e_cond)
                    z_list.append(z.squeeze(0))
            else:
                raise UnsupportedCandidateModeError(f"Unsupported mode: {mode}")

        z_mat = torch.stack(z_list, dim=0).view(B, C, -1)
        z_views.append(z_mat)

        if view == 1 and mode == CandidateMode.COPY_ANCHOR and cond_toks_bc:
            # (B*C, ...) -> (B, C, ...)
            tok = torch.stack(cond_toks_bc, dim=0).view(B, C, *cond_toks_bc[0].shape)
            cond_tok_v1 = tok
            if cond_masks_bc[0] is not None:
                cond_mask_v1 = torch.stack(
                    [m for m in cond_masks_bc if m is not None], dim=0
                ).view(B, C, *cond_masks_bc[0].shape)
            assert_copy_anchor_identity(cond_tok_v1, cond_mask_v1)

    return CandidateBatch(
        z_view1=z_views[0],
        z_view2=z_views[1],
        positive_index=positive_index,
        candidate_ids=permuted_ids,
        candidate_mask=None,
        conditioning_direction=conditioning_direction,
        mode=mode,
        conditioned_tokens_view1=cond_tok_v1,
        conditioned_masks_view1=cond_mask_v1,
    )
