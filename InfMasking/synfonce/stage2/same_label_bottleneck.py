"""Same-label negative bottleneck diagnostics for UR-FUNNY stage-two.

Three increasingly decisive tests (see plan / user brief):

1. Repulsive gradient mass ``R_same``, ``G_same``, ``G_diff``.
2. SynFoNCE–humor gradient alignment on fusion parameters.
3. Causal oracle ablations are launched separately via training configs;
   this module provides shared metrics (probe CE, class-separation ``J``).
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from synfonce.stage2.candidates import fuse_candidates_for_direction
from synfonce.stage2.contracts import (
    CandidateMode,
    FrozenFusionBackend,
    NeighborhoodTables,
    PairedDatasetAdapter,
    SamplerBackend,
)
from synfonce.stage2.eval_probe import make_supervised_loader, run_linear_probe
from synfonce.stage2.loss import _normalize
from synfonce.stage2.module import _adapter_int_labels, _eligible_group_for_anchor
from synfonce.stage2.sampling import sample_candidate_ids, same_label_candidate_weights


def class_separation_j(features: torch.Tensor, labels: torch.Tensor) -> float:
    """Fisher-like class separation ``|μ1-μ0|² / (tr Σ0 + tr Σ1)`` for binary labels."""
    feats = features.detach().float().cpu()
    y = labels.detach().long().cpu().view(-1)
    if int(y.unique().numel()) != 2:
        return float("nan")
    classes = sorted(int(c) for c in y.unique().tolist())
    means = []
    traces = []
    for c in classes:
        xc = feats[y == c]
        if xc.shape[0] < 2:
            return float("nan")
        mu = xc.mean(dim=0)
        means.append(mu)
        xc0 = xc - mu
        cov_trace = (xc0 * xc0).sum(dim=1).mean()  # tr(Σ) = E[||x-μ||²]
        traces.append(float(cov_trace))
    diff = means[1] - means[0]
    num = float(diff.pow(2).sum())
    den = traces[0] + traces[1]
    if den <= 0:
        return float("nan")
    return num / den


def probe_metrics(
    extract_fn,
    train_loader: DataLoader,
    eval_loader: DataLoader,
    *,
    fastsearch: bool = False,
) -> Dict[str, float]:
    """Balanced-ish linear probe acc + CE + class-separation J on eval features."""
    scores = run_linear_probe(
        extract_fn,
        train_loader,
        eval_loader,
        probe_val_loader=None,
        use_sklearn=False,
        fastsearch=fastsearch,
    )
    train_feats, train_labels = extract_fn(train_loader)
    eval_feats, eval_labels = extract_fn(eval_loader)
    # Refit the same torch logistic probe path used by evaluate_linear_probe for CE.
    from evaluation.linear_probe import evaluate_linear_probe

    # evaluate_linear_probe returns acc only; compute CE via a quick sklearn fit on CPU.
    from sklearn.linear_model import LogisticRegression
    import numpy as np

    tr_x = train_feats.detach().float().cpu().numpy()
    tr_y = train_labels.detach().long().cpu().numpy().reshape(-1)
    te_x = eval_feats.detach().float().cpu().numpy()
    te_y = eval_labels.detach().long().cpu().numpy().reshape(-1)
    clf = LogisticRegression(max_iter=200, multi_class="auto")
    clf.fit(tr_x, tr_y)
    proba = clf.predict_proba(te_x)
    # Align columns to classes
    classes = list(clf.classes_)
    ce = 0.0
    for i, yi in enumerate(te_y):
        if yi not in classes:
            continue
        col = classes.index(yi)
        p = float(max(proba[i, col], 1e-12))
        ce += -np.log(p)
    ce /= max(len(te_y), 1)
    return {
        "acc1": float(scores.get("acc1", float("nan"))),
        "probe_ce": float(ce),
        "class_separation_j": class_separation_j(eval_feats, eval_labels),
        **{k: float(v) for k, v in scores.items() if k.startswith("acc")},
    }


def _softmax_probs_from_views(
    z_view1: torch.Tensor,
    z_view2: torch.Tensor,
    positive_index: torch.Tensor,
    temperature: float,
    candidate_weights: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return forward/reverse softmax probs over candidates (B, C)."""
    z1 = _normalize(z_view1)
    z2 = _normalize(z_view2)
    B = z1.shape[0]
    arange_b = torch.arange(B, device=z1.device)
    q1 = z1[arange_b, positive_index]
    q2 = z2[arange_b, positive_index]
    logits_f = (z2 * q1.unsqueeze(1)).sum(dim=-1) / temperature
    logits_r = (z1 * q2.unsqueeze(1)).sum(dim=-1) / temperature
    if candidate_weights is not None:
        neg = float(torch.finfo(logits_f.dtype).min)
        w = candidate_weights.to(device=logits_f.device, dtype=logits_f.dtype).clone()
        w[arange_b, positive_index] = 1.0
        log_w = torch.where(w > 0, w.clamp_min(torch.finfo(logits_f.dtype).tiny).log(), torch.full_like(logits_f, neg))
        logits_f = logits_f + log_w
        logits_r = logits_r + log_w
    return torch.softmax(logits_f, dim=1), torch.softmax(logits_r, dim=1)


def repulsive_mass_for_batch(
    probs: torch.Tensor,  # (B, C)
    candidate_ids: torch.Tensor,  # (B, C)
    positive_index: torch.Tensor,  # (B,)
    labels: Sequence[int],
) -> Dict[str, torch.Tensor]:
    """Per-anchor ``R_same``, ``G_same``, ``G_diff`` from softmax probs."""
    B, C = probs.shape
    r_list, g_same, g_diff, p_pos = [], [], [], []
    for b in range(B):
        pos = int(positive_index[b].item())
        y_a = int(labels[int(candidate_ids[b, pos].item())])
        p = probs[b]
        p_ii = float(p[pos].item())
        same_mass = 0.0
        diff_mass = 0.0
        for c in range(C):
            if c == pos:
                continue
            pc = float(p[c].item())
            y_j = int(labels[int(candidate_ids[b, c].item())])
            if y_j == y_a:
                same_mass += pc
            else:
                diff_mass += pc
        denom = same_mass + diff_mass
        r = same_mass / denom if denom > 0 else float("nan")
        r_list.append(r)
        g_same.append(same_mass)
        g_diff.append(diff_mass)
        p_pos.append(p_ii)
    return {
        "R_same": torch.tensor(r_list, dtype=torch.float32),
        "G_same": torch.tensor(g_same, dtype=torch.float32),
        "G_diff": torch.tensor(g_diff, dtype=torch.float32),
        "p_pos": torch.tensor(p_pos, dtype=torch.float32),
    }


@torch.no_grad()
def measure_repulsive_mass(
    adapter: PairedDatasetAdapter,
    backend: FrozenFusionBackend,
    tables: NeighborhoodTables,
    *,
    conditioner: torch.Tensor,
    direction: int,
    sampler: SamplerBackend,
    K: int,
    temperature: float,
    candidate_mode: CandidateMode,
    experiment_seed: int,
    epoch: int = 0,
    max_anchors: int = 256,
    batch_size: int = 16,
    chunk_size: int = 32,
    alpha: float = 1.0,
) -> Dict[str, Any]:
    """Test 1: average ``R_same`` / ``G_*`` over valid anchors."""
    labels = _adapter_int_labels(adapter)
    valid = [i for i in range(len(adapter)) if bool(tables.valid_anchor_mask[i])]
    if max_anchors is not None and len(valid) > max_anchors:
        g = torch.Generator().manual_seed(experiment_seed + 101 * direction + epoch)
        perm = torch.randperm(len(valid), generator=g)[:max_anchors]
        valid = [valid[int(i)] for i in perm.tolist()]

    R_all, Gs_all, Gd_all, Pp_all = [], [], [], []
    frac_same_cand = []
    for start in range(0, len(valid), batch_size):
        anchors = valid[start : start + batch_size]
        sample_ids = [adapter.sample_id(a) for a in anchors]
        elig_per = [_eligible_group_for_anchor(adapter, a, len(adapter)) for a in anchors]
        use_labels = labels if sampler == SamplerBackend.OPPOSITE_LABEL_REFILL else None
        use_C = conditioner if sampler == SamplerBackend.OPPOSITE_LABEL_REFILL else None
        raw = sample_candidate_ids(
            tables,
            anchors,
            K,
            backend=sampler,
            experiment_seed=experiment_seed,
            epoch=epoch,
            sample_ids=sample_ids,
            conditioning_direction=direction,
            eligible_indices_per_anchor=elig_per,
            labels=use_labels,
            conditioner=use_C,
        )
        cand = fuse_candidates_for_direction(
            adapter,
            backend,
            anchors=anchors,
            candidate_ids_raw=raw,
            conditioning_direction=direction,
            mode=candidate_mode,
            experiment_seed=experiment_seed,
            epoch=epoch,
            sample_ids=sample_ids,
            chunk_size=chunk_size,
        )
        w = None
        if alpha != 1.0:
            w = same_label_candidate_weights(
                cand.candidate_ids, cand.positive_index, labels, alpha=alpha
            )
        pf, pr = _softmax_probs_from_views(
            cand.z_view1,
            cand.z_view2,
            cand.positive_index,
            temperature,
            candidate_weights=w,
        )
        # Average forward/reverse masses (symmetric loss).
        for probs in (pf, pr):
            m = repulsive_mass_for_batch(
                probs, cand.candidate_ids, cand.positive_index, labels
            )
            R_all.append(m["R_same"])
            Gs_all.append(m["G_same"])
            Gd_all.append(m["G_diff"])
            Pp_all.append(m["p_pos"])
        # Candidate-set collision rate (unweighted count).
        for b in range(cand.candidate_ids.shape[0]):
            pos = int(cand.positive_index[b])
            y_a = int(labels[int(cand.candidate_ids[b, pos])])
            same = 0
            tot = 0
            for c in range(cand.candidate_ids.shape[1]):
                if c == pos:
                    continue
                tot += 1
                if int(labels[int(cand.candidate_ids[b, c])]) == y_a:
                    same += 1
            frac_same_cand.append(same / max(tot, 1))

    R = torch.cat(R_all)
    Gs = torch.cat(Gs_all)
    Gd = torch.cat(Gd_all)
    Pp = torch.cat(Pp_all)
    return {
        "direction": int(direction),
        "sampler": sampler.value,
        "candidate_mode": candidate_mode.value,
        "epoch": int(epoch),
        "n_anchors": len(valid),
        "K": int(K),
        "temperature": float(temperature),
        "alpha": float(alpha),
        "mean_R_same": float(R.nanmean()),
        "mean_G_same": float(Gs.mean()),
        "mean_G_diff": float(Gd.mean()),
        "mean_p_pos": float(Pp.mean()),
        "mean_frac_same_label_candidates": float(sum(frac_same_cand) / max(len(frac_same_cand), 1)),
        "q50_R_same": float(torch.nanquantile(R, 0.5)),
        "q90_R_same": float(torch.nanquantile(R, 0.9)),
    }


def _fusion_params(backend: FrozenFusionBackend) -> List[torch.nn.Parameter]:
    return [p for p in backend.fusion_parameters() if p.requires_grad]


def _flatten_grads(params: Sequence[torch.nn.Parameter]) -> torch.Tensor:
    chunks = []
    for p in params:
        if p.grad is None:
            chunks.append(torch.zeros(p.numel(), device=p.device, dtype=torch.float32))
        else:
            chunks.append(p.grad.detach().float().reshape(-1))
    if not chunks:
        return torch.zeros(0)
    return torch.cat(chunks, dim=0)


def _zero_grads(params: Sequence[torch.nn.Parameter]) -> None:
    for p in params:
        if p.grad is not None:
            p.grad = None


class _FrozenLinearProbe(torch.nn.Module):
    def __init__(self, weight: torch.Tensor, bias: torch.Tensor):
        super().__init__()
        self.register_buffer("weight", weight.float())
        self.register_buffer("bias", bias.float())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.float() @ self.weight.t() + self.bias


def fit_frozen_humor_probe(
    extract_fn,
    train_loader: DataLoader,
) -> _FrozenLinearProbe:
    """Fit sklearn logistic regression on train features; return frozen torch probe."""
    from sklearn.linear_model import LogisticRegression

    feats, labels = extract_fn(train_loader)
    x = feats.detach().float().cpu().numpy()
    y = labels.detach().long().cpu().numpy().reshape(-1)
    clf = LogisticRegression(max_iter=300, multi_class="auto")
    clf.fit(x, y)
    # Binary or multiclass
    if clf.coef_.shape[0] == 1:
        # sklearn binary: single row; expand to 2-class logits via [0, w]
        w = torch.tensor(clf.coef_, dtype=torch.float32)
        b = torch.tensor(clf.intercept_, dtype=torch.float32)
        # Use 2-row form: class0 = 0, class1 = w·x+b  → CE equivalent up to const
        weight = torch.cat([torch.zeros_like(w), w], dim=0)
        bias = torch.cat([torch.zeros_like(b), b], dim=0)
    else:
        weight = torch.tensor(clf.coef_, dtype=torch.float32)
        bias = torch.tensor(clf.intercept_, dtype=torch.float32)
    return _FrozenLinearProbe(weight, bias)


def measure_gradient_alignment(
    adapter: PairedDatasetAdapter,
    backend: FrozenFusionBackend,
    tables: NeighborhoodTables,
    *,
    conditioner: torch.Tensor,
    direction: int,
    sampler: SamplerBackend,
    K: int,
    temperature: float,
    candidate_mode: CandidateMode,
    experiment_seed: int,
    epoch: int,
    probe: _FrozenLinearProbe,
    val_indices: Sequence[int],
    max_syn_anchors: int = 64,
    chunk_size: int = 32,
) -> Dict[str, Any]:
    """Test 2: ``A_same``, ``A_diff``, and total Syn–task alignment on fusion params."""
    device = next(backend.parameters()).device  # type: ignore[attr-defined]
    labels = _adapter_int_labels(adapter)
    params = _fusion_params(backend)
    if not params:
        raise RuntimeError("No trainable fusion parameters")

    # --- Task gradient on validation unaugmented pairs ---
    _zero_grads(params)
    # Group val indices by compatibility for exact-length fusion.
    groups: Dict[Any, List[int]] = defaultdict(list)
    for i in val_indices:
        groups[adapter.batch_compatibility_key(int(i))].append(int(i))
    task_loss_total = None
    n_task = 0
    for group in groups.values():
        if not group:
            continue
        x1s, x2s, ys = [], [], []
        for i in group:
            a, b = adapter.load_unaugmented(i)
            x1s.append(a)
            x2s.append(b)
            ys.append(labels[i])
        b1 = adapter.collate_modality(0, x1s)
        b2 = adapter.collate_modality(1, x2s)
        if isinstance(b1, torch.Tensor):
            b1 = b1.to(device)
        if isinstance(b2, torch.Tensor):
            b2 = b2.to(device)
        y = torch.tensor(ys, dtype=torch.long, device=device)
        h1 = backend.encode_modality(0, b1)
        h2 = backend.encode_modality(1, b2)
        # Detach encoder path so grads flow only through fusion.
        from synfonce.stage2.contracts import EncodedModality

        h1 = EncodedModality(
            tokens=h1.tokens.detach().requires_grad_(False),
            key_padding_mask=(
                None if h1.key_padding_mask is None else h1.key_padding_mask.detach()
            ),
        )
        h2 = EncodedModality(
            tokens=h2.tokens.detach().requires_grad_(False),
            key_padding_mask=(
                None if h2.key_padding_mask is None else h2.key_padding_mask.detach()
            ),
        )
        z = backend.fuse_encoded(h1, h2)
        logits = probe.to(device)(z)
        loss = F.cross_entropy(logits, y)
        task_loss_total = loss if task_loss_total is None else task_loss_total + loss
        n_task += 1
    assert task_loss_total is not None
    (task_loss_total / max(n_task, 1)).backward()
    g_task = _flatten_grads(params).clone()
    _zero_grads(params)

    # --- SynFoNCE batch ---
    valid = [i for i in range(len(adapter)) if bool(tables.valid_anchor_mask[i])]
    g = torch.Generator().manual_seed(experiment_seed + 17 + epoch)
    if len(valid) > max_syn_anchors:
        perm = torch.randperm(len(valid), generator=g)[:max_syn_anchors]
        anchors = [valid[int(i)] for i in perm.tolist()]
    else:
        anchors = valid
    sample_ids = [adapter.sample_id(a) for a in anchors]
    elig_per = [_eligible_group_for_anchor(adapter, a, len(adapter)) for a in anchors]
    raw = sample_candidate_ids(
        tables,
        anchors,
        K,
        backend=sampler,
        experiment_seed=experiment_seed,
        epoch=epoch,
        sample_ids=sample_ids,
        conditioning_direction=direction,
        eligible_indices_per_anchor=elig_per,
    )
    cand = fuse_candidates_for_direction(
        adapter,
        backend,
        anchors=anchors,
        candidate_ids_raw=raw,
        conditioning_direction=direction,
        mode=candidate_mode,
        experiment_seed=experiment_seed,
        epoch=epoch,
        sample_ids=sample_ids,
        chunk_size=chunk_size,
    )
    z1 = cand.z_view1
    z2 = cand.z_view2
    pos = cand.positive_index.to(device)
    ids = cand.candidate_ids

    z1n = _normalize(z1)
    z2n = _normalize(z2)
    B = z1n.shape[0]
    arange_b = torch.arange(B, device=device)
    q1 = z1n[arange_b, pos]
    q2 = z2n[arange_b, pos]
    logits_f = (z2n * q1.unsqueeze(1)).sum(dim=-1) / temperature
    logits_r = (z1n * q2.unsqueeze(1)).sum(dim=-1) / temperature
    probs_f = torch.softmax(logits_f, dim=1)
    probs_r = torch.softmax(logits_r, dim=1)

    # Build same/diff masks over negatives.
    same_mask = torch.zeros_like(probs_f, dtype=torch.bool)
    diff_mask = torch.zeros_like(probs_f, dtype=torch.bool)
    for b in range(B):
        y_a = int(labels[int(ids[b, int(pos[b])])])
        for c in range(ids.shape[1]):
            if c == int(pos[b]):
                continue
            if int(labels[int(ids[b, c])]) == y_a:
                same_mask[b, c] = True
            else:
                diff_mask[b, c] = True

    # Surrogate losses whose grads match repulsive same/diff score contributions.
    # ∂L/∂s_ij = p_ij/τ for j≠i; we use detached p and score = logit * τ = cosine.
    scores_f = logits_f * temperature
    scores_r = logits_r * temperature

    def _repulsive_proxy(probs, scores, mask):
        # sum p_ij * s_ij over masked negatives (p detached)
        return (probs.detach() * scores * mask.float()).sum() / max(B, 1)

    def _pos_proxy(probs, scores, positive_index):
        # InfoNCE also has (p_ii - 1) * s_ii term; include for total Syn grad check.
        p_ii = probs.detach()[arange_b, positive_index]
        s_ii = scores[arange_b, positive_index]
        return ((p_ii - 1.0) * s_ii).sum() / max(B, 1)

    # Forward+reverse average, matching structured loss.
    L_same = 0.5 * (
        _repulsive_proxy(probs_f, scores_f, same_mask)
        + _repulsive_proxy(probs_r, scores_r, same_mask)
    )
    L_diff = 0.5 * (
        _repulsive_proxy(probs_f, scores_f, diff_mask)
        + _repulsive_proxy(probs_r, scores_r, diff_mask)
    )
    L_pos = 0.5 * (
        _pos_proxy(probs_f, scores_f, pos) + _pos_proxy(probs_r, scores_r, pos)
    )
    # True SynFoNCE loss for total gradient.
    from synfonce.stage2.loss import structured_synfonce_direction

    L_syn = structured_synfonce_direction(
        z1, z2, pos, temperature, prefix="diag"
    )["loss"]

    def _grad_of(loss_term: torch.Tensor) -> torch.Tensor:
        _zero_grads(params)
        loss_term.backward(retain_graph=True)
        return _flatten_grads(params).clone()

    g_same = _grad_of(L_same)
    g_diff = _grad_of(L_diff)
    g_pos = _grad_of(L_pos)
    g_syn = _grad_of(L_syn)

    def _align(a: torch.Tensor, b: torch.Tensor) -> float:
        if a.numel() == 0 or b.numel() == 0:
            return float("nan")
        return float(torch.dot(a, b).item())

    def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
        na = float(a.norm().item())
        nb = float(b.norm().item())
        if na < 1e-12 or nb < 1e-12:
            return float("nan")
        return float(torch.dot(a, b).item() / (na * nb))

    # Mean R_same on this batch for context.
    masses = []
    for probs in (probs_f, probs_r):
        masses.append(
            repulsive_mass_for_batch(probs.detach(), ids, pos.cpu(), labels)["R_same"]
        )
    R_mean = float(torch.cat(masses).nanmean())

    return {
        "direction": int(direction),
        "sampler": sampler.value,
        "candidate_mode": candidate_mode.value,
        "epoch": int(epoch),
        "n_syn_anchors": len(anchors),
        "n_task_groups": n_task,
        "mean_R_same_batch": R_mean,
        "A_same": _align(g_task, g_same),
        "A_diff": _align(g_task, g_diff),
        "A_pos": _align(g_task, g_pos),
        "A_syn": _align(g_task, g_syn),
        "cos_same": _cos(g_task, g_same),
        "cos_diff": _cos(g_task, g_diff),
        "cos_syn": _cos(g_task, g_syn),
        "norm_g_task": float(g_task.norm().item()),
        "norm_g_same": float(g_same.norm().item()),
        "norm_g_diff": float(g_diff.norm().item()),
        "norm_g_syn": float(g_syn.norm().item()),
        "syn_loss": float(L_syn.detach().item()),
    }
