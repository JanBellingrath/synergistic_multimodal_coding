"""Candidate construction for stage-two SynFoNCE.

Modes:
  - copy_anchor: same conditioned H_{d,i} for every candidate in the row
  - real_pair: each candidate uses its own conditioned representation
  - prototype: interface only; raises unless shape-compatible averaging is declared

Eligibility (neighborhood membership) and batch compatibility (safe collation)
are distinct. Encoding/fusion groups by ``batch_compatibility_key``, never
assuming eligibility implies compatibility.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch

from synfonce.stage2.contracts import (
    BatchInvarianceError,
    BatchInvariancePolicy,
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
    """Independently permute candidate columns per anchor."""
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
        pos[b] = int((perm == 0).nonzero(as_tuple=False).item())
    return out, pos


def _adapter_key_padding_mask(
    adapter: PairedDatasetAdapter, modality: int, batch: Any
) -> Optional[torch.Tensor]:
    if hasattr(adapter, "key_padding_mask"):
        return adapter.key_padding_mask(modality, batch)
    if hasattr(adapter, "valid_token_mask"):
        # Legacy alias: True = pad / ignore.
        return adapter.valid_token_mask(modality, batch)  # type: ignore[attr-defined]
    return None


def _device_of(backend: FrozenFusionBackend) -> torch.device:
    try:
        return next(backend.parameters()).device  # type: ignore[attr-defined]
    except Exception:
        return torch.device("cpu")


def _encode_ids_grouped(
    adapter: PairedDatasetAdapter,
    backend: FrozenFusionBackend,
    modality: int,
    ids: Sequence[int],
    *,
    unaugmented: bool,
    experiment_seed: int,
    epoch: int,
    view: int,
    slot_offset: int = 0,
    detach: bool = True,
) -> EncodedModality:
    """Encode ids grouped by batch_compatibility_key, then scatter back.

    Does not assume eligibility_key == batch_compatibility_key.
    """
    if len(ids) == 0:
        raise ValueError("empty id list")

    device = _device_of(backend)
    policy = adapter.batch_invariance_policy

    # Build per-id items and compatibility keys.
    items: List[Any] = []
    keys: List[Any] = []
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
        keys.append(adapter.batch_compatibility_key(int(idx)))

    if policy == BatchInvariancePolicy.EXACT_LENGTH_HOMOGENEOUS_BATCHES:
        if any(k is None for k in keys):
            raise BatchInvarianceError(
                "exact_length_homogeneous_batches requires batch_compatibility_key"
            )
        groups: Dict[Any, List[int]] = defaultdict(list)
        for local_i, k in enumerate(keys):
            groups[k].append(local_i)
    else:
        groups = {"__all__": list(range(len(ids)))}

    # Probe first group for shapes.
    token_slots: List[Optional[torch.Tensor]] = [None] * len(ids)
    mask_slots: List[Optional[torch.Tensor]] = [None] * len(ids)

    ctx = torch.no_grad() if detach else torch.enable_grad()
    with ctx:
        for _, local_idxs in groups.items():
            sub_items = [items[i] for i in local_idxs]
            batch = adapter.collate_modality(modality, sub_items)
            if isinstance(batch, torch.Tensor):
                batch = batch.to(device)
            mask = _adapter_key_padding_mask(adapter, modality, batch)
            if mask is not None:
                mask = mask.to(device)
            enc = backend.encode_modality(modality, batch, key_padding_mask=mask)
            # If backend left mask None, install adapter mask.
            if enc.key_padding_mask is None and mask is not None:
                enc = EncodedModality(
                    tokens=enc.tokens,
                    key_padding_mask=mask.to(enc.tokens.device),
                )
            tok = enc.tokens.detach() if detach else enc.tokens
            m = None
            if enc.key_padding_mask is not None:
                m = enc.key_padding_mask.detach() if detach else enc.key_padding_mask
                if m.device != tok.device:
                    m = m.to(tok.device)
            for j, local_i in enumerate(local_idxs):
                token_slots[local_i] = tok[j]
                mask_slots[local_i] = None if m is None else m[j]

    return _stack_encoded_slots(token_slots, mask_slots)


def _stack_encoded_slots(
    token_slots: List[Optional[torch.Tensor]],
    mask_slots: List[Optional[torch.Tensor]],
) -> EncodedModality:
    """Stack per-sample tokens; pad post-encode when lengths differ."""
    tokens_list = [t for t in token_slots if t is not None]
    if not tokens_list:
        raise ValueError("No encoded tokens to stack")
    if tokens_list[0].ndim == 1:
        # Vector tokens (B, D) path — no sequence dim.
        return EncodedModality(tokens=torch.stack(tokens_list, dim=0), key_padding_mask=None)

    lengths = [int(t.shape[0]) for t in tokens_list]
    max_L = max(lengths)
    D = tokens_list[0].shape[-1]
    device = tokens_list[0].device
    dtype = tokens_list[0].dtype
    need_pad = any(L != max_L for L in lengths)

    if not need_pad:
        tokens = torch.stack(tokens_list, dim=0)
        if mask_slots[0] is not None:
            key_mask = torch.stack([m for m in mask_slots if m is not None], dim=0)
        else:
            key_mask = None
        return EncodedModality(tokens=tokens, key_padding_mask=key_mask)

    # Post-encode pad only (unimodal already ran on true length).
    out = torch.zeros(len(tokens_list), max_L, D, device=device, dtype=dtype)
    key_mask = torch.ones(len(tokens_list), max_L, device=device, dtype=torch.bool)
    for i, t in enumerate(tokens_list):
        L = int(t.shape[0])
        out[i, :L] = t
        if mask_slots[i] is not None:
            key_mask[i, :L] = mask_slots[i].bool()
        else:
            key_mask[i, :L] = False
    return EncodedModality(tokens=out, key_padding_mask=key_mask)


def _effective_seq_len(tokens: torch.Tensor, mask: Optional[torch.Tensor]) -> int:
    """True sequence length for one sample (tokens: L×D or D)."""
    if tokens.ndim == 1:
        return 1
    if mask is None:
        return int(tokens.shape[0])
    valid = (~mask.bool()).nonzero(as_tuple=False)
    if valid.numel() == 0:
        return 0
    return int(valid[-1].item()) + 1


def _fuse_flat_chunked(
    backend: FrozenFusionBackend,
    h_left: EncodedModality,
    h_right: EncodedModality,
    *,
    chunk_size: int = 0,
) -> torch.Tensor:
    """Fuse encoded pairs, grouping by (L_left, L_right) when lengths differ.

    Within a length-pair group, optional ``chunk_size`` further batches fusion.
    Gradients are preserved.
    """
    n = h_left.tokens.shape[0]
    if n == 0:
        return h_left.tokens.new_zeros((0, 0))

    # Vector path (no sequence dim).
    if h_left.tokens.ndim == 2 and h_right.tokens.ndim == 2:
        if chunk_size <= 0 or chunk_size >= n:
            return backend.fuse_encoded(h_left, h_right)
        outs = []
        for start in range(0, n, chunk_size):
            stop = min(start + chunk_size, n)
            outs.append(
                backend.fuse_encoded(
                    EncodedModality(h_left.tokens[start:stop], None),
                    EncodedModality(h_right.tokens[start:stop], None),
                )
            )
        return torch.cat(outs, dim=0)

    # Group by ordered pair of effective sequence lengths.
    groups: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    for i in range(n):
        m_l = None if h_left.key_padding_mask is None else h_left.key_padding_mask[i]
        m_r = None if h_right.key_padding_mask is None else h_right.key_padding_mask[i]
        L_l = _effective_seq_len(h_left.tokens[i], m_l)
        L_r = _effective_seq_len(h_right.tokens[i], m_r)
        groups[(L_l, L_r)].append(i)

    out = [None] * n  # type: ignore[var-annotated]
    for (L_l, L_r), idxs in groups.items():
        # Slice to true lengths so fusion never sees cross-length padding.
        left_toks = torch.stack([h_left.tokens[i, :L_l] for i in idxs], dim=0)
        right_toks = torch.stack([h_right.tokens[i, :L_r] for i in idxs], dim=0)
        left_mask = None
        right_mask = None
        if h_left.key_padding_mask is not None:
            left_mask = torch.stack(
                [h_left.key_padding_mask[i, :L_l] for i in idxs], dim=0
            )
        if h_right.key_padding_mask is not None:
            right_mask = torch.stack(
                [h_right.key_padding_mask[i, :L_r] for i in idxs], dim=0
            )

        sub_n = len(idxs)
        step = sub_n if chunk_size <= 0 else min(chunk_size, sub_n)
        for start in range(0, sub_n, step):
            stop = min(start + step, sub_n)
            z = backend.fuse_encoded(
                EncodedModality(
                    left_toks[start:stop],
                    None if left_mask is None else left_mask[start:stop],
                ),
                EncodedModality(
                    right_toks[start:stop],
                    None if right_mask is None else right_mask[start:stop],
                ),
            )
            for j, local in enumerate(range(start, stop)):
                out[idxs[local]] = z[j]

    return torch.stack(out, dim=0)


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
    chunk_size: int = 32,
    supports_prototype: bool = False,
) -> CandidateBatch:
    """Build permuted structured candidate fusions for both views.

    Fusion is batched over the flattened ``(B·C)`` candidates (chunked by
    ``chunk_size``), not one call per ``(b, c)``.
    """
    if mode == CandidateMode.PROTOTYPE and not supports_prototype:
        raise UnsupportedCandidateModeError(
            "prototype mode requires shape-compatible tokenwise averaging "
            "declared by the dataset/backend; refusing singleton pooled fake"
        )
    if len(anchors) == 0:
        empty = torch.zeros(0, candidate_ids_raw.shape[1] if candidate_ids_raw.ndim == 2 else 0, 0)
        return CandidateBatch(
            z_view1=empty,
            z_view2=empty,
            positive_index=torch.zeros(0, dtype=torch.long),
            candidate_ids=candidate_ids_raw.new_zeros((0, 0)),
            conditioning_direction=conditioning_direction,
            mode=mode,
        )

    permuted_ids, positive_index = permute_candidates(
        candidate_ids_raw,
        experiment_seed=experiment_seed,
        epoch=epoch,
        sample_ids=sample_ids,
        conditioning_direction=conditioning_direction,
    )
    B, C = permuted_ids.shape
    cond_mod = conditioning_direction - 1
    other_mod = 1 - cond_mod
    flat_ids = [int(x) for x in permuted_ids.reshape(-1).tolist()]

    z_views: List[torch.Tensor] = []
    cond_tok_v1 = None
    cond_mask_v1 = None

    for view in (1, 2):
        if mode == CandidateMode.COPY_ANCHOR:
            # Encode each anchor once (unaugmented), then expand to C.
            h_cond_anchors = _encode_ids_grouped(
                adapter,
                backend,
                cond_mod,
                list(anchors),
                unaugmented=True,
                experiment_seed=experiment_seed,
                epoch=epoch,
                view=view,
                detach=True,
            )
            # Expand: (B, L, D) -> (B, C, L, D) -> (B*C, L, D)
            tok = h_cond_anchors.tokens.unsqueeze(1).expand(-1, C, *h_cond_anchors.tokens.shape[1:])
            flat_cond_tok = tok.reshape(B * C, *h_cond_anchors.tokens.shape[1:]).contiguous()
            flat_cond_mask = None
            if h_cond_anchors.key_padding_mask is not None:
                m = h_cond_anchors.key_padding_mask.unsqueeze(1).expand(
                    -1, C, *h_cond_anchors.key_padding_mask.shape[1:]
                )
                flat_cond_mask = m.reshape(
                    B * C, *h_cond_anchors.key_padding_mask.shape[1:]
                ).contiguous()

            h_other = _encode_ids_grouped(
                adapter,
                backend,
                other_mod,
                flat_ids,
                unaugmented=False,
                experiment_seed=experiment_seed,
                epoch=epoch,
                view=view,
                detach=True,
            )
            e_cond = EncodedModality(tokens=flat_cond_tok, key_padding_mask=flat_cond_mask)
            e_other = h_other
            if cond_mod == 0:
                z_flat = _fuse_flat_chunked(backend, e_cond, e_other, chunk_size=chunk_size)
            else:
                z_flat = _fuse_flat_chunked(backend, e_other, e_cond, chunk_size=chunk_size)

            if view == 1:
                cond_tok_v1 = flat_cond_tok.view(B, C, *h_cond_anchors.tokens.shape[1:])
                if flat_cond_mask is not None:
                    cond_mask_v1 = flat_cond_mask.view(
                        B, C, *h_cond_anchors.key_padding_mask.shape[1:]  # type: ignore[union-attr]
                    )
                assert_copy_anchor_identity(cond_tok_v1, cond_mask_v1)

        elif mode == CandidateMode.REAL_PAIR:
            h_cond = _encode_ids_grouped(
                adapter,
                backend,
                cond_mod,
                flat_ids,
                unaugmented=True,
                experiment_seed=experiment_seed,
                epoch=epoch,
                view=view,
                detach=True,
            )
            h_other = _encode_ids_grouped(
                adapter,
                backend,
                other_mod,
                flat_ids,
                unaugmented=False,
                experiment_seed=experiment_seed,
                epoch=epoch,
                view=view,
                detach=True,
            )
            if cond_mod == 0:
                z_flat = _fuse_flat_chunked(backend, h_cond, h_other, chunk_size=chunk_size)
            else:
                z_flat = _fuse_flat_chunked(backend, h_other, h_cond, chunk_size=chunk_size)
        else:
            raise UnsupportedCandidateModeError(f"Unsupported mode: {mode}")

        z_views.append(z_flat.view(B, C, -1))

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
