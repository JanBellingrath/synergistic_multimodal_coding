"""Bimodal fusion: token adapter + tiny transformer with InfMasking masking.

Semantics mirror ``InfMasking/models/inffusion.py`` ``InfFusion`` but the
implementation is stripped down to ~250 LOC (vs ~470 LOC upstream), single
GPU, and built around a *batched* mask-views forward (MAE-style) so the
``num_mask`` variants are computed in one transformer call instead of N.

Outputs are identical in *shape* to the upstream ``InfFusion.forward``:

    z:           list of length M = len(list_mask_mod)
                 each element is (B, embed_dim)
    mask_outs:   list of length M
                 each element is itself a list of ``num_mask`` (B, embed_dim)

The InfMasking loss uses ``z[prototype]`` and ``mask_outs[prototype]`` with
``prototype = -1`` (the all-modal entry).  The unimodal entries (z[0], z[1])
are also used inside the loss's final InfoNCE add-on.

Note the projection ``head`` is applied *outside* this module (in
``BimodalEncoder`` below).  This mirrors ``InfMasking/pl_modules/infmasking.py``
``InfMasking.forward``.
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Position embedding (2D sin-cos), single-file copy of upstream's helper.
# ---------------------------------------------------------------------------

def build_2d_sincos_posemb(h: int, w: int, embed_dim: int,
                           temperature: float = 10000.0) -> torch.Tensor:
    """Return ``(1, h*w, embed_dim)`` sin-cos positional embedding."""
    assert embed_dim % 4 == 0
    grid_w = torch.arange(w, dtype=torch.float32)
    grid_h = torch.arange(h, dtype=torch.float32)
    grid_w, grid_h = torch.meshgrid(grid_w, grid_h, indexing="ij")
    pos_dim = embed_dim // 4
    omega = torch.arange(pos_dim, dtype=torch.float32) / pos_dim
    omega = 1.0 / (temperature ** omega)
    out_w = torch.einsum("m,d->md", grid_w.flatten(), omega)
    out_h = torch.einsum("m,d->md", grid_h.flatten(), omega)
    pe = torch.cat([out_w.sin(), out_w.cos(),
                    out_h.sin(), out_h.cos()], dim=1)  # (h*w, embed_dim)
    return pe.unsqueeze(0)


# ---------------------------------------------------------------------------
# Per-modality patch adapter.
# ---------------------------------------------------------------------------

class PatchAdapter(nn.Module):
    """Conv1x1 projection + 2D sin-cos positional embedding.

    Equivalent to ``InfMasking/models/input_adapters.py::PatchedInputAdapter``
    with ``patch_size_full = 1, stride_level = 1, sincos_pos_emb = True``.
    """

    def __init__(self, in_channels: int, dim_tokens: int,
                 grid_size: int) -> None:
        super().__init__()
        self.proj = nn.Conv2d(in_channels, dim_tokens, kernel_size=1)
        pe = build_2d_sincos_posemb(grid_size, grid_size, dim_tokens)
        # Fixed (non-trainable) sin-cos embedding, as in upstream's default.
        self.register_buffer("pos_emb", pe, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W) -> (B, H*W, D)
        B, _, H, W = x.shape
        x = self.proj(x)                           # (B, D, H, W)
        x = x.flatten(2).transpose(1, 2)           # (B, H*W, D)
        return x + self.pos_emb.to(x.dtype)


# ---------------------------------------------------------------------------
# Tiny transformer.
# ---------------------------------------------------------------------------

class ResidualSelfAttn(nn.Module):
    """Pre-LN self-attention block (mirrors upstream's ResidualAttentionBlock)."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout,
                                          batch_first=True)
        self.ln_1 = nn.LayerNorm(d_model)
        self.ln_2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ln_1(x)
        a, _ = self.attn(h, h, h, need_weights=False)
        x = x + a
        x = x + self.mlp(self.ln_2(x))
        return x


class FusionTransformer(nn.Module):
    """Concat-style fusion transformer with a learnable CLS token + mask token.

    Same forward semantics as ``InfMasking/models/inffusion.py::FusionTransformer``
    in the ``fusion='concat', pool='cls', random_mask=True, mask_grad=True``
    configuration we need.

    Two entry points are exposed:
        ``forward_unmasked(tokens)``: returns ``(B, D)``, the CLS embedding
            of the concatenated tokens.
        ``forward_masked(tokens, num_mask, mask_ratio)``: returns a list of
            ``num_mask`` ``(B, D)`` CLS embeddings, each computed under a
            fresh random per-token mask.  All ``num_mask`` views are batched
            in one transformer call.
    """

    def __init__(self, embed_dim: int, n_heads: int, n_layers: int,
                 dropout: float = 0.0) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        self.blocks = nn.ModuleList([
            ResidualSelfAttn(embed_dim, n_heads, dropout=dropout)
            for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(embed_dim)

    @staticmethod
    def _random_mask(B: int, L: int, ratio: float, device, gen=None) -> torch.Tensor:
        """Return ``(B, L, 1)`` float mask: 1 = keep, 0 = mask.

        Matches ``InfMasking/models/inffusion.py::FusionTransformer.random_masking``:
        per-row Top-(L*(1-ratio)) random keep, the rest are masked tokens.
        """
        len_keep = int(L * (1.0 - ratio))
        noise = torch.rand(B, L, device=device, generator=gen)
        ids_shuffle = torch.argsort(noise, dim=1)
        ids_restore = torch.argsort(ids_shuffle, dim=1)
        mask = torch.zeros(B, L, device=device)
        mask[:, :len_keep] = 1.0
        mask = torch.gather(mask, dim=1, index=ids_restore)
        return mask.unsqueeze(-1)  # (B, L, 1)

    def _run(self, tokens: torch.Tensor) -> torch.Tensor:
        """Run blocks + LN + take CLS."""
        cls = self.cls_token.to(tokens.dtype).expand(tokens.size(0), -1, -1)
        x = torch.cat([cls, tokens], dim=1)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        return x[:, 0]

    def forward_unmasked(self, tokens: torch.Tensor) -> torch.Tensor:
        return self._run(tokens)

    def forward_masked(self, tokens: torch.Tensor, num_mask: int,
                       mask_ratio: float) -> List[torch.Tensor]:
        """Compute ``num_mask`` masked CLS embeddings in one batched call."""
        if num_mask <= 0:
            return []
        B, L, D = tokens.shape
        device = tokens.device

        # Build (num_mask * B, L, D) by repeating tokens, then apply a fresh
        # mask per replica.  This is the MAE-batched speedup referenced in
        # ``DEVIATIONS.md`` row 15.
        rep = tokens.unsqueeze(0).expand(num_mask, B, L, D).reshape(num_mask * B, L, D)
        mask = self._random_mask(num_mask * B, L, mask_ratio, device)
        mask_tok = self.mask_token.to(rep.dtype)  # (1, 1, D)
        masked = rep * mask + mask_tok * (1.0 - mask)

        out = self._run(masked)  # (num_mask*B, D)
        # Split back into a list of length num_mask of (B, D) tensors.
        out = out.view(num_mask, B, D)
        return [out[i] for i in range(num_mask)]


# ---------------------------------------------------------------------------
# Bimodal encoder = two backbones + two adapters + one fusion transformer.
# ---------------------------------------------------------------------------

class BimodalEncoder(nn.Module):
    """Two-modality encoder with InfMasking-compatible mask semantics.

    ``forward(x, mask_modalities)`` accepts:
        * x: list of ``num_modalities`` tensors of shape ``(B, 3, H, W)``;
        * mask_modalities: ``None`` (full multimodal), a single list[bool],
          or a list of lists (multiple mask-config evaluations).

    Returns (z_list, mask_outputs_list) as in ``InfFusion.forward``.

    ``project`` (the MLP head) is held by this module and applied *outside* the
    fusion transformer, mirroring ``InfMasking.forward``::

        z = [head(fused) for fused in z]
        mask_out[i] = [head(mz) for mz in mask_out[i]]
    """

    def __init__(
        self,
        encoders: List[nn.Module],
        adapters: List[PatchAdapter],
        fusion: FusionTransformer,
        projection: nn.Module,
        num_mask: int = 2,
        mask_ratio: float = 0.5,
        freeze_encoders: bool = False,
    ) -> None:
        super().__init__()
        assert len(encoders) == len(adapters)
        # ``encoders`` may contain the *same* nn.Module instance twice
        # (shared-encoder case used when loading a pretrained AlexNet
        # supervised on Trifeatures attributes).  ``nn.ModuleList`` records
        # both list slots, but ``named_parameters`` deduplicates on
        # parameter id, so the optimiser sees the shared params only once.
        self.encoders = nn.ModuleList(encoders)
        self.adapters = nn.ModuleList(adapters)
        self.fusion = fusion
        self.projection = projection
        self.num_modalities = len(encoders)
        self.num_mask = int(num_mask)
        self.mask_ratio = float(mask_ratio)
        # When ``freeze_encoders=True`` the encoder backbone is treated as
        # a fixed feature extractor: parameters have ``requires_grad=False``
        # and the module is forced to ``eval()`` mode (so any BN/Dropout in
        # the backbone behaves deterministically).  Calls to
        # ``self.train(mode)`` propagate to fusion/projection but the
        # encoder is overridden back to eval here.
        self.freeze_encoders = bool(freeze_encoders)
        if self.freeze_encoders:
            for enc in self.encoders:
                for p in enc.parameters():
                    p.requires_grad_(False)
                enc.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_encoders:
            for enc in self.encoders:
                enc.eval()
        return self

    @staticmethod
    def gen_all_possible_masks(n_mod: int) -> List[List[bool]]:
        """Same shape as ``InfMasking/pl_modules/infmasking.py::gen_all_possible_masks``.

        For n_mod=2: ``[[T, F], [F, T], [T, T]]``.
        """
        out = [[s == L for s in range(n_mod)] for L in range(n_mod)]
        out.append([True] * n_mod)
        return out

    # ------------------------------------------------------------------
    # Tokenisation: backbones -> spatial features -> adapter tokens.
    # ------------------------------------------------------------------

    def _tokens_per_modality(self, x: List[torch.Tensor]) -> List[torch.Tensor]:
        toks = []
        for enc, adapt, xi in zip(self.encoders, self.adapters, x):
            feats = enc(xi)             # (B, C, H, W)
            toks.append(adapt(feats))   # (B, L, D)
        return toks

    def tokens_from_features(self, feats: List[torch.Tensor]) -> List[torch.Tensor]:
        """Run the per-modality patch adapter on *pre-computed* spatial feature maps.

        Use this when the (frozen) encoder pass has been cached upstream
        (see :class:`trifeatures_fast.latent_cache.LatentCache`): each
        ``feats[d]`` is a ``(B, C, H, W)`` tensor matching the encoder
        output for modality ``d``, and we only run the trainable adapter
        + position embedding on top.
        """
        toks = []
        for adapt, fi in zip(self.adapters, feats):
            toks.append(adapt(fi))
        return toks

    # ------------------------------------------------------------------
    # Main forward.
    # ------------------------------------------------------------------

    def forward(
        self,
        x: List[torch.Tensor],
        mask_modalities: Optional[object] = None,
        do_masking: bool = True,
    ) -> Tuple[List[torch.Tensor], List[List[torch.Tensor]]]:
        # Resolve mask_modalities into list_mask_mod (list of bool-lists) if needed.
        list_mask_mod: Optional[List[List[bool]]]
        if mask_modalities is None:
            list_mask_mod = None
            mask_modalities_flat = [True] * self.num_modalities
        elif isinstance(mask_modalities, list) and len(mask_modalities) > 0 \
                and isinstance(mask_modalities[0], list):
            list_mask_mod = list(mask_modalities)
            mask_modalities_flat = [True] * self.num_modalities
        else:
            list_mask_mod = None
            mask_modalities_flat = list(mask_modalities)

        # Encode + tokenise all modalities present in x.  When the caller passes
        # `list_mask_mod`, x is assumed to contain ALL modalities (upstream
        # semantics).  When the caller passes a flat mask_modalities, x only
        # contains the ones with ``True``.
        toks = self._tokens_per_modality(x)

        if list_mask_mod is None:
            # Single config.  Concat tokens across modalities, run fusion.
            cat_toks = torch.cat(toks, dim=1)
            z = self.fusion.forward_unmasked(cat_toks)
            if do_masking and self.num_mask > 0:
                m_outs = self.fusion.forward_masked(
                    cat_toks, self.num_mask, self.mask_ratio)
            else:
                m_outs = []
            # Apply projection head, mirroring InfMasking.forward.
            z_proj = self.projection(z)
            m_outs_proj = [self.projection(o) for o in m_outs]
            return [z_proj], [m_outs_proj]

        # Multi-config: for each mask_mod, pick the corresponding subset of
        # token tensors and run fusion.
        z_list: List[torch.Tensor] = []
        m_list: List[List[torch.Tensor]] = []
        for mask_mod in list_mask_mod:
            sub_toks = [t for t, m in zip(toks, mask_mod) if m]
            cat_toks = torch.cat(sub_toks, dim=1)
            z = self.fusion.forward_unmasked(cat_toks)
            if do_masking and self.num_mask > 0:
                m_outs = self.fusion.forward_masked(
                    cat_toks, self.num_mask, self.mask_ratio)
            else:
                m_outs = []
            z_list.append(self.projection(z))
            m_list.append([self.projection(o) for o in m_outs])
        return z_list, m_list

    # ------------------------------------------------------------------
    # Convenience for feature extraction (probing / SynfoNCE neighbour pass).
    # ------------------------------------------------------------------

    def encode_all_modal(self, x: List[torch.Tensor]) -> torch.Tensor:
        """Return the projected all-modal fused embedding ``(B, D_proj)``.

        Mask views are not computed; used by the SynfoNCE neighbour-encoder
        pass (always with ``no_grad`` outside).
        """
        toks = self._tokens_per_modality(x)
        cat_toks = torch.cat(toks, dim=1)
        z = self.fusion.forward_unmasked(cat_toks)
        return self.projection(z)

    def encode_features(self, x: List[torch.Tensor]) -> torch.Tensor:
        """Return the pre-projection fused embedding ``(B, embed_dim)``.

        Mirrors ``InfMasking/pl_modules/infmasking.py::InfMasking.extract_features``
        which feeds the *encoder* output (pre-MLP-head) into the linear probe.
        """
        toks = self._tokens_per_modality(x)
        cat_toks = torch.cat(toks, dim=1)
        return self.fusion.forward_unmasked(cat_toks)

    # ------------------------------------------------------------------
    # Token-based entry points (used by the efficient synthetic-pair path
    # and by the latent-cache path). Same return semantics as the
    # encoder-input variants above, but skipping ``_tokens_per_modality``
    # so the caller can supply pre-tokenised modalities directly (e.g.
    # tokens broadcast from the dedupe-by-image step, or tokens computed
    # from cached encoder features via ``tokens_from_features``).
    # ------------------------------------------------------------------

    def tokens_per_modality(self, x: List[torch.Tensor]) -> List[torch.Tensor]:
        """Public alias of ``_tokens_per_modality`` (encoder + adapter)."""
        return self._tokens_per_modality(x)

    def fuse_from_tokens(
        self,
        toks: List[torch.Tensor],
        mask_modalities: Optional[object] = None,
        do_masking: bool = True,
    ) -> Tuple[List[torch.Tensor], List[List[torch.Tensor]]]:
        """Same return as :meth:`forward` but skipping tokenisation.

        ``toks`` is a list of ``(B, L_d, D)`` per-modality token tensors as
        returned by :meth:`tokens_per_modality` or :meth:`tokens_from_features`.
        """
        list_mask_mod: Optional[List[List[bool]]]
        if mask_modalities is None:
            list_mask_mod = None
        elif (isinstance(mask_modalities, list) and len(mask_modalities) > 0
              and isinstance(mask_modalities[0], list)):
            list_mask_mod = list(mask_modalities)
        else:
            list_mask_mod = None

        if list_mask_mod is None:
            cat_toks = torch.cat(toks, dim=1)
            z = self.fusion.forward_unmasked(cat_toks)
            if do_masking and self.num_mask > 0:
                m_outs = self.fusion.forward_masked(
                    cat_toks, self.num_mask, self.mask_ratio)
            else:
                m_outs = []
            return [self.projection(z)], [[self.projection(o) for o in m_outs]]

        z_list: List[torch.Tensor] = []
        m_list: List[List[torch.Tensor]] = []
        for mask_mod in list_mask_mod:
            sub_toks = [t for t, m in zip(toks, mask_mod) if m]
            cat_toks = torch.cat(sub_toks, dim=1)
            z = self.fusion.forward_unmasked(cat_toks)
            if do_masking and self.num_mask > 0:
                m_outs = self.fusion.forward_masked(
                    cat_toks, self.num_mask, self.mask_ratio)
            else:
                m_outs = []
            z_list.append(self.projection(z))
            m_list.append([self.projection(o) for o in m_outs])
        return z_list, m_list

    def encode_all_modal_from_tokens(self, toks: List[torch.Tensor]) -> torch.Tensor:
        """All-modal fused projected embedding from pre-tokenised modalities."""
        cat_toks = torch.cat(toks, dim=1)
        z = self.fusion.forward_unmasked(cat_toks)
        return self.projection(z)


def build_default_bimodal_encoder(
    image_size: int = 64,
    encoder_name: str = "small_cnn",
    encoder_kwargs: Optional[dict] = None,
    embed_dim: int = 128,
    n_heads: int = 4,
    n_layers: int = 1,
    num_mask: int = 2,
    mask_ratio: float = 0.5,
    proj_in: Optional[int] = None,
    proj_hidden: int = 256,
    proj_out: int = 128,
    fusion_dropout: float = 0.0,
    pretrained_encoder_path: Optional[str] = None,
    share_encoder: bool = False,
    freeze_encoder: bool = False,
) -> BimodalEncoder:
    """Convenience constructor for the standard config.

    Defaults match the *fast iteration* profile (SmallCNN @ 64).  Use
    ``make_repro_config`` and pass its fields to override these for an
    upstream-faithful run.

    Pretraining hooks (orthogonal to the loss math)::

        pretrained_encoder_path: load encoder weights from a checkpoint
            saved by :func:`trifeatures_fast.pretrain_encoder.pretrain_encoder`.
            Encoder name / kwargs are read from the checkpoint and override
            ``encoder_name`` / ``encoder_kwargs`` arguments here.
        share_encoder: if True, both modalities point to the SAME encoder
            instance (typical for the supervised-CE pretrained backbone,
            where "modality" is just an input slot).  Adapters remain
            per-modality.
        freeze_encoder: if True, mark all encoder parameters non-trainable
            and force the encoder into ``eval()`` mode permanently.
    """
    from trifeatures_fast.encoder import make_encoder
    from trifeatures_fast.projection import build_projection_mlp

    encoder_kwargs = dict(encoder_kwargs or {})
    encoder_kwargs.setdefault("image_size", image_size)

    if pretrained_encoder_path is not None:
        # Load once and read the canonical encoder name / kwargs from disk.
        from trifeatures_fast.pretrain_encoder import load_pretrained_encoder
        if share_encoder:
            shared = load_pretrained_encoder(pretrained_encoder_path,
                                             map_location="cpu")
            encs = [shared, shared]
        else:
            enc1 = load_pretrained_encoder(pretrained_encoder_path,
                                           map_location="cpu")
            enc2 = load_pretrained_encoder(pretrained_encoder_path,
                                           map_location="cpu")
            encs = [enc1, enc2]
    else:
        if share_encoder:
            shared = make_encoder(encoder_name, **encoder_kwargs)
            encs = [shared, shared]
        else:
            encs = [make_encoder(encoder_name, **encoder_kwargs)
                    for _ in range(2)]

    # Per-modality patch adapters (always trainable; the encoder may be
    # frozen but the adapter has to learn to project encoder features
    # into the shared transformer dim regardless).
    adapters = [PatchAdapter(enc.out_channels, embed_dim, enc.out_size)
                for enc in encs]
    fusion = FusionTransformer(embed_dim, n_heads, n_layers, dropout=fusion_dropout)
    if proj_in is None:
        proj_in = embed_dim
    projection = build_projection_mlp(proj_in, proj_hidden, proj_out)
    return BimodalEncoder(
        encs, adapters, fusion, projection,
        num_mask=num_mask, mask_ratio=mask_ratio,
        freeze_encoders=freeze_encoder,
    )
