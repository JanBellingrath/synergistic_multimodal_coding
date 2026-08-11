#!/usr/bin/env python3
"""In-depth mechanistic diagnostics for MOSI stage-2 SynFoNCE.

Goes beyond Acc-7 selection mismatch (already established). Quantifies:

A. Offline / cheap
  1. TensorBoard loss geometry: Syn saturation, score gap, keep drift,
     weighted term balance (λ_syn·L_syn vs β_keep·L_keep).
  2. Geometry: ESS, top-M radius, neighbor cosine vs random (from preprocess).
  3. Continuous-sentiment neighborhood contamination (not just polarity):
     |Δy| among top-M / kernel-sampled neighbors; repulsive-mass proxy on
     near-sentiment negatives under InfoNCE at τ.
  4. Probe history: Acc-2 / Acc-7 tradeoff, when Syn saturates vs when Acc-2 drops.
  5. Fusion drift init→selected (relative L2, attn vs mlp).

B. GPU (optional)
  6. Softmax concentration on real fused candidates (effective #competitors).
  7. Z0 fidelity at selected fusion.
  8. Per-sample test ridge residual: who worsens (by |y|, Acc-7 bin, length).
  9. Modality sensitivity under copy_anchor (text-fixed vs vision-fixed).
 10. Gradient scale: ‖∇_θ L_syn‖ vs ‖∇_θ L_keep‖ at init and selected.

Does NOT modify training code. Writes JSON under --out-dir.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

_INF = Path(__file__).resolve().parent.parent
if str(_INF) not in sys.path:
    sys.path.insert(0, str(_INF))

DEFAULT_ROOT = Path("/home/janerik/runs/synfonce_stage2_mosi_masked_pad")
DEFAULT_OUT = Path("outputs/mosi_stage2_mech_diag_v2")


def _write_json(path: Path, blob: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(blob, indent=2) + "\n")


def _ms(xs: Sequence[float]) -> Dict[str, float]:
    a = np.asarray(xs, dtype=np.float64)
    if a.size == 0:
        return {"mean": float("nan"), "std": float("nan"), "n": 0}
    if a.size == 1:
        return {"mean": float(a[0]), "std": 0.0, "n": 1}
    return {"mean": float(a.mean()), "std": float(a.std(ddof=1)), "n": int(a.size)}


def _spearman(x: Sequence[float], y: Sequence[float]) -> Optional[float]:
    if len(x) < 3:
        return None
    a = np.asarray(x, dtype=np.float64)
    b = np.asarray(y, dtype=np.float64)
    ra = a.argsort().argsort().astype(np.float64)
    rb = b.argsort().argsort().astype(np.float64)
    ra -= ra.mean()
    rb -= rb.mean()
    denom = float(np.sqrt((ra * ra).sum() * (rb * rb).sum()))
    if denom == 0:
        return None
    return float((ra * rb).sum() / denom)


def _pearson(x: Sequence[float], y: Sequence[float]) -> Optional[float]:
    if len(x) < 3:
        return None
    a = np.asarray(x, dtype=np.float64)
    b = np.asarray(y, dtype=np.float64)
    a = a - a.mean()
    b = b - b.mean()
    denom = float(np.sqrt((a * a).sum() * (b * b).sum()))
    if denom == 0:
        return None
    return float((a * b).sum() / denom)


def _seed_paths(root: Path, seed: int, variant: str = "text_conditioned") -> Dict[str, Path]:
    sd = root / f"seed_{seed}"
    vd = sd / variant
    return {
        "seed_dir": sd,
        "variant_dir": vd,
        "assets": sd / "assets" / "stage2_assets.pt",
        "preprocess": sd / "assets" / "stage2_assets.preprocess_report.json",
        "train_meta": vd / "train_meta.json",
        "init_fusion": vd / "init_fusion_transformer.pt",
        "selected_fusion": vd / "selected_fusion_transformer.pt",
        "last_fusion": vd / "last_fusion_transformer.pt",
        "tb_dir": vd / "logs" / "version_0",
        "stage2_done": vd / "STAGE2_DONE",
        "log": root / "logs" / f"seed_{seed}_{variant}.out",
    }


# ---------------------------------------------------------------------------
# A1 — TensorBoard loss geometry
# ---------------------------------------------------------------------------


def _tb_series(tb_dir: Path) -> Dict[str, List[float]]:
    if not tb_dir.is_dir():
        return {}
    try:
        from utils import parse_tensorboard
    except Exception:
        return {}
    try:
        dfs = parse_tensorboard(str(tb_dir))
    except Exception:
        return {}
    want = {
        "syn_L2_acc": "syn_L2_acc_epoch",
        "syn_L2_score_gap": "syn_L2_score_gap_epoch",
        "syn_L2_pos_logit": "syn_L2_pos_logit_epoch",
        "syn_L2_mean_neg_logit": "syn_L2_mean_neg_logit_epoch",
        "syn_loss": "syn_loss_epoch",
        "keep_loss": "keep_loss_epoch",
        "loss": "loss_epoch",
        "acc1": "acc1",
        "acc2": "acc2",
        "acc7": "acc7",
    }
    out: Dict[str, List[float]] = {}
    for canon, key in want.items():
        if key in dfs:
            out[canon] = [float(v) for v in dfs[key]["value"].tolist()]
    return out


def analyze_tb(
    series: Dict[str, List[float]],
    *,
    lambda_syn: float = 1.0,
    beta_keep: float = 0.1,
    temperature: float = 0.05,
) -> Dict[str, Any]:
    if not series:
        return {}

    def fl(name: str) -> Optional[List[float]]:
        return series.get(name)

    syn_acc = fl("syn_L2_acc") or []
    gap = fl("syn_L2_score_gap") or []
    pos = fl("syn_L2_pos_logit") or []
    mneg = fl("syn_L2_mean_neg_logit") or []
    syn = fl("syn_loss") or []
    keep = fl("keep_loss") or []
    acc2 = fl("acc2") or []
    acc7 = fl("acc7") or []

    n = max(len(syn_acc), len(syn), len(keep), 1)

    # Weighted term contributions over epochs
    w_syn = [lambda_syn * s for s in syn] if syn else []
    w_keep = [beta_keep * k for k in keep] if keep else []
    ratio = []
    for i in range(min(len(w_syn), len(w_keep))):
        denom = w_syn[i] + w_keep[i]
        ratio.append(w_syn[i] / denom if denom > 1e-12 else float("nan"))

    # Implied cosines: logit = cos / T  ⇒  cos = logit * T
    pos_cos = [p * temperature for p in pos] if pos else []
    mneg_cos = [m * temperature for m in mneg] if mneg else []

    # Softmax concentration proxy assuming 1 pos + K mean-negs equal:
    # p_pos ≈ 1 / (1 + K * exp(-(pos-mneg))) with K=9
    K = 9
    p_pos_proxy = []
    for i in range(min(len(pos), len(mneg))):
        gap_i = pos[i] - mneg[i]
        # careful with overflow
        if gap_i > 40:
            p_pos_proxy.append(1.0)
        else:
            p_pos_proxy.append(float(1.0 / (1.0 + K * math.exp(-gap_i))))

    # When does Acc-2 drop relative to Syn saturation?
    syn_sat_epoch = None
    if syn_acc:
        for i, a in enumerate(syn_acc):
            if a >= 95.0:
                syn_sat_epoch = i
                break
    acc2_drop_epoch = None
    if acc2 and len(acc2) >= 2:
        init_a2 = acc2[0]
        for i, a in enumerate(acc2):
            if a < init_a2 - 0.02:
                acc2_drop_epoch = i
                break

    return {
        "n_epochs_logged": n,
        "syn_L2_acc": {
            "first": syn_acc[0] if syn_acc else None,
            "last": syn_acc[-1] if syn_acc else None,
            "mean": float(np.mean(syn_acc)) if syn_acc else None,
            "min": float(np.min(syn_acc)) if syn_acc else None,
        },
        "syn_L2_score_gap": {
            "first": gap[0] if gap else None,
            "last": gap[-1] if gap else None,
            "mean": float(np.mean(gap)) if gap else None,
            "max": float(np.max(gap)) if gap else None,
        },
        "implied_cosine": {
            "pos_first_last": [pos_cos[0], pos_cos[-1]] if len(pos_cos) >= 2 else pos_cos,
            "mean_neg_first_last": (
                [mneg_cos[0], mneg_cos[-1]] if len(mneg_cos) >= 2 else mneg_cos
            ),
            "note": "cos ≈ logit * temperature (pre-projection L2-normalized Z)",
        },
        "softmax_pos_mass_proxy_K9": {
            "first": p_pos_proxy[0] if p_pos_proxy else None,
            "last": p_pos_proxy[-1] if p_pos_proxy else None,
            "mean": float(np.mean(p_pos_proxy)) if p_pos_proxy else None,
            "claim": (
                "If p_pos≈1 early, Syn gradients on easy negatives vanish; "
                "only near-positive hard negatives get mass."
            ),
        },
        "weighted_terms": {
            "lambda_syn": lambda_syn,
            "beta_keep": beta_keep,
            "w_syn_first_last": [w_syn[0], w_syn[-1]] if len(w_syn) >= 2 else w_syn,
            "w_keep_first_last": [w_keep[0], w_keep[-1]] if len(w_keep) >= 2 else w_keep,
            "syn_fraction_of_active_loss_first_last": (
                [ratio[0], ratio[-1]] if len(ratio) >= 2 else ratio
            ),
            "syn_fraction_mean": float(np.nanmean(ratio)) if ratio else None,
        },
        "keep_drift": {
            "keep_loss_first": keep[0] if keep else None,
            "keep_loss_last": keep[-1] if keep else None,
            "keep_loss_max": float(np.max(keep)) if keep else None,
            "delta_keep": (keep[-1] - keep[0]) if len(keep) >= 2 else None,
        },
        "timing": {
            "syn_acc_ge_95_epoch": syn_sat_epoch,
            "acc2_drop_ge_2pp_epoch": acc2_drop_epoch,
            "syn_saturates_before_acc2_drop": (
                syn_sat_epoch is not None
                and acc2_drop_epoch is not None
                and syn_sat_epoch <= acc2_drop_epoch
            ),
        },
        "corr_acc2_vs_score_gap": _pearson(acc2, gap) if acc2 and gap else None,
        "corr_acc2_vs_keep_loss": _pearson(acc2, keep) if acc2 and keep else None,
        "corr_acc7_vs_score_gap": _pearson(acc7, gap) if acc7 and gap else None,
        "corr_acc2_vs_acc7": _spearman(acc2, acc7) if acc2 and acc7 else None,
    }


# ---------------------------------------------------------------------------
# A2 — Geometry from preprocess
# ---------------------------------------------------------------------------


def geometry_block(preprocess_path: Path) -> Dict[str, Any]:
    if not preprocess_path.is_file():
        return {}
    rep = json.loads(preprocess_path.read_text())
    out: Dict[str, Any] = {
        "n_samples": rep.get("n_samples_after_filtering"),
        "valid_anchor_coverage": rep.get("valid_anchor_coverage"),
    }
    for mod_key, name in (("mod1", "vision"), ("mod2", "text")):
        d = (rep.get("diagnostics") or {}).get(mod_key) or {}
        if not d:
            continue
        out[name] = {
            "realized_ess_mean": (d.get("realized_ess") or {}).get("mean"),
            "topM_cosine_radius_mean": (d.get("topM_cosine_radius") or {}).get("mean"),
            "mean_sampled_neighbor_cosine_sim": d.get("mean_sampled_neighbor_cosine_sim"),
            "mean_random_pair_cosine_sim": d.get("mean_random_pair_cosine_sim"),
            "neighbor_enrichment_vs_random": (
                float(d["mean_sampled_neighbor_cosine_sim"])
                / max(float(d["mean_random_pair_cosine_sim"]), 1e-8)
                if d.get("mean_sampled_neighbor_cosine_sim") is not None
                and d.get("mean_random_pair_cosine_sim") is not None
                else None
            ),
            "kernel_entropy_mean": (d.get("kernel_entropy") or {}).get("mean"),
            "ess_status_counts": d.get("ess_status_counts"),
            "eligible_count_mean": (d.get("eligible_count") or {}).get("mean"),
        }
    return out


# ---------------------------------------------------------------------------
# A3 — Continuous-sentiment neighborhood contamination
# ---------------------------------------------------------------------------


def continuous_neighborhood_stats(
    assets_path: Path,
    labels: np.ndarray,
    *,
    direction: int = 2,
    K: int = 9,
    temperature: float = 0.05,
    max_anchors: int = 1284,
    seed: int = 0,
) -> Dict[str, Any]:
    """Measure |Δy| geometry of conditioner neighborhoods + InfoNCE mass proxy."""
    from synfonce.stage2.assets import load_stage2_assets
    from synfonce.stage2.contracts import SamplerBackend
    from synfonce.stage2.sampling import sample_candidate_ids

    if not assets_path.is_file():
        return {}
    asset = load_stage2_assets(assets_path, required_K=K)
    tables = asset["tables_mod1"] if direction == 1 else asset["tables_mod2"]
    C = asset["C1"] if direction == 1 else asset["C2"]
    C = F.normalize(C.float(), dim=-1)

    valid = [i for i, m in enumerate(tables.valid_anchor_mask.tolist()) if m]
    if max_anchors < len(valid):
        g = torch.Generator().manual_seed(seed)
        perm = torch.randperm(len(valid), generator=g)[:max_anchors]
        valid = [valid[int(i)] for i in perm.tolist()]

    neigh = tables.neighbor_idx  # (N, M)
    sims = tables.neighbor_sim

    abs_dy_topm = []
    same_pol_topm = []
    near_05_topm = []
    near_10_topm = []
    corr_sim_absdy = []

    for a in valid:
        ya = float(labels[a])
        idxs = [int(j) for j in neigh[a].tolist() if int(j) >= 0 and int(j) != a]
        if not idxs:
            continue
        dys = np.abs(labels[idxs] - ya)
        abs_dy_topm.append(float(dys.mean()))
        same_pol_topm.append(float(np.mean((labels[idxs] * ya) > 0) if ya != 0 else np.mean(labels[idxs] == 0)))
        near_05_topm.append(float((dys <= 0.5).mean()))
        near_10_topm.append(float((dys <= 1.0).mean()))
        # sim vs |Δy| within top-M
        srow = sims[a][: len(idxs)].numpy()
        if len(idxs) >= 3:
            c = _pearson(srow.tolist(), dys.tolist())
            if c is not None:
                corr_sim_absdy.append(c)

    # Random-pair baseline
    rng = np.random.default_rng(seed)
    rand_dy = []
    for _ in range(min(4000, len(valid) * 3)):
        i, j = rng.integers(0, len(labels), size=2)
        if i == j:
            continue
        rand_dy.append(abs(float(labels[i] - labels[j])))

    # Sampled K via adaptive kernel
    from synfonce.stage2.adapters.multibench_affect import AffectPairedAdapter
    from synfonce.stage2.affect_specs import MOSI_SPEC
    from synfonce.stage2.module import _eligible_group_for_anchor

    adapter = AffectPairedAdapter(dataset_alias="mosi", split="train", spec=MOSI_SPEC)
    elig_per = [_eligible_group_for_anchor(adapter, a, len(adapter)) for a in valid]
    sample_ids = [adapter.sample_id(a) for a in valid]
    raw = sample_candidate_ids(
        tables,
        valid,
        K,
        backend=SamplerBackend.ADAPTIVE_KERNEL,
        experiment_seed=seed,
        epoch=0,
        sample_ids=sample_ids,
        conditioning_direction=direction,
        eligible_indices_per_anchor=elig_per,
    )
    # raw: (B, K+1) with positive at col 0
    abs_dy_samp = []
    near_05_samp = []
    # Conditioner-space InfoNCE mass on near-sentiment negatives (proxy before fusion)
    mass_near_05 = []
    mass_near_10 = []
    mass_far = []
    hard_neg_frac = []  # fraction of neg softmax mass on top-1 hardest (highest logit)

    for bi, a in enumerate(valid):
        ids = [int(x) for x in raw[bi].tolist()]
        pos = ids[0]
        negs = ids[1:]
        ya = float(labels[pos])
        dys = np.abs(labels[negs] - ya)
        abs_dy_samp.append(float(dys.mean()))
        near_05_samp.append(float((dys <= 0.5).mean()))

        # logits from conditioner cosine / T (proxy for early-training fused scores
        # when fusion ≈ identity-ish on C; not exact but directionally useful)
        qa = C[pos]
        keys = C[ids]
        logits = (keys * qa.unsqueeze(0)).sum(dim=-1) / temperature  # (C,)
        # mask nothing; pos at 0
        probs = torch.softmax(logits, dim=0).numpy()
        neg_probs = probs[1:]
        neg_mass = float(neg_probs.sum()) + 1e-12
        m05 = float(neg_probs[dys <= 0.5].sum() / neg_mass)
        m10 = float(neg_probs[dys <= 1.0].sum() / neg_mass)
        mfar = float(neg_probs[dys > 1.0].sum() / neg_mass)
        mass_near_05.append(m05)
        mass_near_10.append(m10)
        mass_far.append(mfar)
        hard_neg_frac.append(float(neg_probs.max() / neg_mass))

    rand_mean = float(np.mean(rand_dy)) if rand_dy else float("nan")
    return {
        "direction": direction,
        "n_anchors": len(valid),
        "temperature_used_for_mass_proxy": temperature,
        "topM": {
            "mean_abs_dy": float(np.mean(abs_dy_topm)) if abs_dy_topm else None,
            "mean_frac_abs_dy_le_0.5": float(np.mean(near_05_topm)) if near_05_topm else None,
            "mean_frac_abs_dy_le_1.0": float(np.mean(near_10_topm)) if near_10_topm else None,
            "mean_frac_same_polarity": float(np.mean(same_pol_topm)) if same_pol_topm else None,
            "mean_corr_sim_vs_abs_dy": float(np.mean(corr_sim_absdy)) if corr_sim_absdy else None,
            "abs_dy_vs_random_ratio": (
                float(np.mean(abs_dy_topm) / rand_mean) if abs_dy_topm and rand_mean > 0 else None
            ),
        },
        "sampled_K": {
            "mean_abs_dy": float(np.mean(abs_dy_samp)) if abs_dy_samp else None,
            "mean_frac_abs_dy_le_0.5": float(np.mean(near_05_samp)) if near_05_samp else None,
            "abs_dy_vs_random_ratio": (
                float(np.mean(abs_dy_samp) / rand_mean) if abs_dy_samp and rand_mean > 0 else None
            ),
            "mean_neg_softmax_mass_on_abs_dy_le_0.5": float(np.mean(mass_near_05))
            if mass_near_05
            else None,
            "mean_neg_softmax_mass_on_abs_dy_le_1.0": float(np.mean(mass_near_10))
            if mass_near_10
            else None,
            "mean_neg_softmax_mass_on_abs_dy_gt_1.0": float(np.mean(mass_far))
            if mass_far
            else None,
            "mean_hardest_neg_frac_of_neg_mass": float(np.mean(hard_neg_frac))
            if hard_neg_frac
            else None,
        },
        "random_pair_mean_abs_dy": rand_mean,
        "label_stats": {
            "n": int(labels.size),
            "mean": float(labels.mean()),
            "std": float(labels.std()),
            "frac_abs_y_le_0.5": float((np.abs(labels) <= 0.5).mean()),
            "frac_zero": float((labels == 0).mean()),
        },
    }


# ---------------------------------------------------------------------------
# A4 — Probe history timing
# ---------------------------------------------------------------------------


def probe_history_block(meta: Dict[str, Any]) -> Dict[str, Any]:
    hist = list(meta.get("probe_history") or [])
    if not hist:
        return {}
    init = next((h for h in hist if h.get("tag") == "init" or float(h.get("epoch", -1)) < 0), hist[0])
    epochs = [h for h in hist if float(h.get("epoch", -1)) >= 0]
    selected_ep = int(meta.get("best_epoch", -1))
    selected = next((h for h in epochs if int(h.get("epoch", -999)) == selected_ep), None)
    if selected is None and epochs:
        selected = max(epochs, key=lambda h: float(h["acc7"]))

    def row(h: Dict[str, Any]) -> Dict[str, float]:
        return {
            "epoch": float(h.get("epoch", -1)),
            "acc2": float(h["acc2"]),
            "acc5": float(h.get("acc5", float("nan"))),
            "acc7": float(h["acc7"]),
        }

    # First epoch where acc2 drops ≥2pp from init
    drop_ep = None
    for h in epochs:
        if float(h["acc2"]) < float(init["acc2"]) - 0.02:
            drop_ep = int(h["epoch"])
            break

    return {
        "init": row(init),
        "selected": row(selected) if selected else None,
        "n_epochs": len(epochs),
        "first_acc2_drop_ge_2pp_epoch": drop_ep,
        "selected_minus_init": {
            "acc2": float(selected["acc2"]) - float(init["acc2"]) if selected else None,
            "acc7": float(selected["acc7"]) - float(init["acc7"]) if selected else None,
        },
        "acc2_acc7_spearman": _spearman(
            [float(h["acc2"]) for h in epochs],
            [float(h["acc7"]) for h in epochs],
        )
        if len(epochs) >= 3
        else None,
        "best_acc2_is_init": float(init["acc2"])
        >= max(float(h["acc2"]) for h in hist),
    }


# ---------------------------------------------------------------------------
# A5 — Fusion drift
# ---------------------------------------------------------------------------


def fusion_drift(paths: Dict[str, Path]) -> Dict[str, Any]:
    init_p = paths["init_fusion"]
    sel_p = paths["selected_fusion"]
    if not init_p.is_file() or not sel_p.is_file():
        return {}
    init = torch.load(init_p, map_location="cpu", weights_only=False)
    sel = torch.load(sel_p, map_location="cpu", weights_only=False)
    if isinstance(init, dict) and "state_dict" in init:
        init = init["state_dict"]
    if isinstance(sel, dict) and "state_dict" in sel:
        sel = sel["state_dict"]

    sum_f = 0.0
    sum_init = 0.0
    attn_f = mlp_f = other_f = 0.0
    rels = []
    for k in init:
        if k not in sel:
            continue
        a = init[k].float().reshape(-1)
        b = sel[k].float().reshape(-1)
        da = float(torch.norm(a - b).item())
        wa = float(torch.norm(a).item()) + 1e-12
        sum_f += da
        sum_init += wa
        rels.append(da / wa)
        kl = k.lower()
        if "attn" in kl or "self_attn" in kl or "mha" in kl:
            attn_f += da
        elif "linear" in kl or "mlp" in kl or "ff" in kl:
            mlp_f += da
        else:
            other_f += da
    return {
        "sum_frobenius_delta": sum_f,
        "relative_l2": float(sum_f / max(sum_init, 1e-12)),
        "mean_relative_per_tensor": float(np.mean(rels)) if rels else None,
        "attn_frobenius": attn_f,
        "mlp_frobenius": mlp_f,
        "other_frobenius": other_f,
        "attn_fraction": attn_f / max(sum_f, 1e-12),
        "mlp_fraction": mlp_f / max(sum_f, 1e-12),
    }


# ---------------------------------------------------------------------------
# B — GPU diagnostics
# ---------------------------------------------------------------------------


def _load_labels_train() -> np.ndarray:
    from synfonce.stage2.adapters.multibench_affect import AffectPairedAdapter
    from synfonce.stage2.affect_specs import MOSI_SPEC

    ad = AffectPairedAdapter(dataset_alias="mosi", split="train", spec=MOSI_SPEC)
    return np.asarray([float(ad._labels[i]) for i in range(len(ad))], dtype=np.float64)


def _load_backend(stage1_ckpt: str, fusion_path: Optional[Path], device: torch.device):
    from synfonce.stage2.affect_specs import MOSI_SPEC
    from synfonce.stage2.affect_stage1 import load_affect_stage1_checkpoint

    loaded = load_affect_stage1_checkpoint(stage1_ckpt, MOSI_SPEC, strict=True)
    backend = loaded["backend"]
    backend.freeze_for_stage2()
    if fusion_path is not None and fusion_path.is_file():
        sd = torch.load(fusion_path, map_location="cpu", weights_only=False)
        if isinstance(sd, dict) and "state_dict" in sd:
            # may be raw fusion state
            pref_opts = (
                "backend.pl_module.encoder.fusion_transformer.",
                "backend.encoder.fusion_transformer.",
                "encoder.fusion_transformer.",
            )
            cleaned = {}
            for k, v in sd["state_dict"].items():
                for pref in pref_opts:
                    if k.startswith(pref):
                        cleaned[k[len(pref) :]] = v
                        break
            sd = cleaned if cleaned else sd
        backend.encoder.fusion_transformer.load_state_dict(sd, strict=True)
    backend.to(device)
    backend.eval()
    return backend


def _extract_Z(backend, adapter, indices: Sequence[int], device: torch.device, bs: int = 64):
    groups: Dict[Any, List[int]] = defaultdict(list)
    for i in indices:
        groups[adapter.batch_compatibility_key(i)].append(i)
    Z = {}
    for key, group in groups.items():
        for start in range(0, len(group), bs):
            batch_i = group[start : start + bs]
            x1s, x2s = [], []
            for i in batch_i:
                a, b = adapter.load_unaugmented(i)
                x1s.append(a)
                x2s.append(b)
            b1 = adapter.collate_modality(0, x1s)
            b2 = adapter.collate_modality(1, x2s)
            if isinstance(b1, torch.Tensor):
                b1 = b1.to(device)
            if isinstance(b2, torch.Tensor):
                b2 = b2.to(device)
            with torch.inference_mode():
                h1 = backend.encode_modality(0, b1)
                h2 = backend.encode_modality(1, b2)
                z = backend.fuse_encoded(h1, h2).float().cpu()
            for j, i in enumerate(batch_i):
                Z[i] = z[j]
    return Z


def gpu_fused_syn_geometry(
    backend,
    adapter,
    assets_path: Path,
    labels: np.ndarray,
    *,
    device: torch.device,
    temperature: float = 0.05,
    K: int = 9,
    max_anchors: int = 256,
    seed: int = 0,
    direction: int = 2,
) -> Dict[str, Any]:
    """Real fused-candidate Softmax concentration + |Δy| mass (copy_anchor path)."""
    from synfonce.stage2.assets import load_stage2_assets
    from synfonce.stage2.candidates import fuse_candidates_for_direction
    from synfonce.stage2.contracts import CandidateMode, SamplerBackend
    from synfonce.stage2.module import _eligible_group_for_anchor
    from synfonce.stage2.sampling import sample_candidate_ids

    asset = load_stage2_assets(assets_path, required_K=K)
    tables = asset["tables_mod1"] if direction == 1 else asset["tables_mod2"]
    valid = [i for i, m in enumerate(tables.valid_anchor_mask.tolist()) if m]
    g = torch.Generator().manual_seed(seed)
    if max_anchors < len(valid):
        perm = torch.randperm(len(valid), generator=g)[:max_anchors]
        valid = [valid[int(i)] for i in perm.tolist()]

    elig_per = [_eligible_group_for_anchor(adapter, a, len(adapter)) for a in valid]
    sample_ids = [adapter.sample_id(a) for a in valid]
    raw = sample_candidate_ids(
        tables,
        valid,
        K,
        backend=SamplerBackend.ADAPTIVE_KERNEL,
        experiment_seed=seed,
        epoch=0,
        sample_ids=sample_ids,
        conditioning_direction=direction,
        eligible_indices_per_anchor=elig_per,
    )

    # Process in chunks to limit memory
    chunk = 32
    p_pos_all = []
    eff_n_all = []
    mass05 = []
    mass10 = []
    gap_all = []
    syn_acc_flags = []

    for start in range(0, len(valid), chunk):
        anchors = valid[start : start + chunk]
        raw_c = raw[start : start + chunk]
        sids = sample_ids[start : start + chunk]
        cand = fuse_candidates_for_direction(
            adapter,
            backend,
            anchors=anchors,
            candidate_ids_raw=raw_c,
            conditioning_direction=direction,
            mode=CandidateMode.COPY_ANCHOR,
            experiment_seed=seed,
            epoch=0,
            sample_ids=sids,
            chunk_size=32,
        )
        z1 = F.normalize(cand.z_view1.to(device).float(), dim=-1)  # (B,C,D)
        pos_idx = cand.positive_index.to(device)
        B, C, _ = z1.shape
        ar = torch.arange(B, device=device)
        q = z1[ar, pos_idx]
        logits = (z1 * q.unsqueeze(1)).sum(dim=-1) / temperature
        probs = torch.softmax(logits, dim=1)
        p_pos = probs[ar, pos_idx]
        # effective number of competitors: exp(entropy)
        ent = -(probs * (probs.clamp_min(1e-12).log())).sum(dim=1)
        eff_n = ent.exp()
        pred = logits.argmax(dim=1)
        syn_acc_flags.extend((pred == pos_idx).float().cpu().tolist())
        p_pos_all.extend(p_pos.detach().cpu().tolist())
        eff_n_all.extend(eff_n.detach().cpu().tolist())

        # |Δy| mass on negatives
        for bi, a in enumerate(anchors):
            ids = [int(x) for x in cand.candidate_ids[bi].tolist()]
            pi = int(pos_idx[bi].item())
            ya = float(labels[ids[pi]])
            pr = probs[bi].detach().cpu().numpy()
            neg_mass = 0.0
            m05 = m10 = 0.0
            for c, cid in enumerate(ids):
                if c == pi:
                    continue
                dy = abs(float(labels[cid]) - ya)
                neg_mass += float(pr[c])
                if dy <= 0.5:
                    m05 += float(pr[c])
                if dy <= 1.0:
                    m10 += float(pr[c])
            if neg_mass > 0:
                mass05.append(m05 / neg_mass)
                mass10.append(m10 / neg_mass)
            pos_l = float(logits[bi, pi])
            neg_mask = torch.ones(C, dtype=torch.bool, device=device)
            neg_mask[pi] = False
            gap_all.append(pos_l - float(logits[bi][neg_mask].mean()))

    return {
        "n_anchors": len(valid),
        "temperature": temperature,
        "direction": direction,
        "mean_p_pos": float(np.mean(p_pos_all)),
        "median_p_pos": float(np.median(p_pos_all)),
        "frac_p_pos_gt_0.9": float(np.mean([p > 0.9 for p in p_pos_all])),
        "frac_p_pos_gt_0.99": float(np.mean([p > 0.99 for p in p_pos_all])),
        "mean_effective_n_competitors": float(np.mean(eff_n_all)),
        "syn_retrieval_acc": float(np.mean(syn_acc_flags)) * 100.0,
        "mean_score_gap": float(np.mean(gap_all)),
        "mean_neg_mass_on_abs_dy_le_0.5": float(np.mean(mass05)) if mass05 else None,
        "mean_neg_mass_on_abs_dy_le_1.0": float(np.mean(mass10)) if mass10 else None,
    }


def gpu_z0_fidelity(
    backend, adapter, Z0: torch.Tensor, device: torch.device, max_n: int = 512, seed: int = 0
) -> Dict[str, Any]:
    n = len(adapter)
    idx = list(range(n))
    if max_n < n:
        g = torch.Generator().manual_seed(seed)
        idx = [int(i) for i in torch.randperm(n, generator=g)[:max_n].tolist()]
    Z = _extract_Z(backend, adapter, idx, device)
    abs_err = []
    keep = []
    for i in idx:
        z = Z[i]
        z0 = Z0[i].float()
        abs_err.append(float((z - z0).abs().max()))
        keep.append(float(1.0 - F.cosine_similarity(z.unsqueeze(0), z0.unsqueeze(0)).item()))
    return {
        "n": len(idx),
        "mean_max_abs": float(np.mean(abs_err)),
        "max_max_abs": float(np.max(abs_err)),
        "mean_keep_1_minus_cos": float(np.mean(keep)),
        "frac_max_abs_gt_1e-3": float(np.mean([e > 1e-3 for e in abs_err])),
        "frac_max_abs_gt_1e-2": float(np.mean([e > 1e-2 for e in abs_err])),
    }


def gpu_who_worsens(
    stage1_ckpt: str,
    init_fusion: Path,
    selected_fusion: Path,
    *,
    device: torch.device,
    seed: int,
) -> Dict[str, Any]:
    """Per-sample test |residual| change under ridge fit on train (same α grid, pick by val MAE)."""
    from synfonce.stage2.adapters.multibench_affect import AffectPairedAdapter
    from synfonce.stage2.affect_specs import MOSI_SPEC
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    train_ad = AffectPairedAdapter(dataset_alias="mosi", split="train", spec=MOSI_SPEC)
    val_ad = AffectPairedAdapter(dataset_alias="mosi", split="val", spec=MOSI_SPEC)
    test_ad = AffectPairedAdapter(dataset_alias="mosi", split="test", spec=MOSI_SPEC)

    def feats(backend, ad):
        idx = list(range(len(ad)))
        Zmap = _extract_Z(backend, ad, idx, device, bs=64)
        X = torch.stack([Zmap[i] for i in idx], 0).numpy()
        y = np.asarray([float(ad._labels[i]) for i in idx], dtype=np.float64)
        # lengths
        lens = []
        for i in idx:
            x1, _ = ad.load_unaugmented(i)
            if isinstance(x1, torch.Tensor):
                lens.append(int(x1.shape[0]))
            else:
                lens.append(0)
        return X, y, np.asarray(lens)

    b_init = _load_backend(stage1_ckpt, init_fusion, device)
    Xtr_i, ytr, _ = feats(b_init, train_ad)
    Xva_i, yva, _ = feats(b_init, val_ad)
    Xte_i, yte, lens = feats(b_init, test_ad)
    del b_init
    torch.cuda.empty_cache()

    b_sel = _load_backend(stage1_ckpt, selected_fusion, device)
    Xtr_s, _, _ = feats(b_sel, train_ad)
    Xva_s, _, _ = feats(b_sel, val_ad)
    Xte_s, _, _ = feats(b_sel, test_ad)
    del b_sel
    torch.cuda.empty_cache()

    alphas = np.logspace(-6, 3, 16)

    def fit_predict(Xtr, ytr, Xva, yva, Xte):
        best_a, best_mae, best_pipe = None, 1e9, None
        for a in alphas:
            pipe = Pipeline(
                [("scaler", StandardScaler()), ("ridge", Ridge(alpha=float(a), solver="svd"))]
            )
            pipe.fit(Xtr, ytr)
            pred = pipe.predict(Xva)
            mae = float(np.mean(np.abs(pred - yva)))
            if mae < best_mae:
                best_mae, best_a, best_pipe = mae, float(a), pipe
        assert best_pipe is not None
        return best_pipe.predict(Xte), best_a, best_mae

    pred_i, a_i, _ = fit_predict(Xtr_i, ytr, Xva_i, yva, Xte_i)
    pred_s, a_s, _ = fit_predict(Xtr_s, ytr, Xva_s, yva, Xte_s)
    err_i = np.abs(pred_i - yte)
    err_s = np.abs(pred_s - yte)
    d_err = err_s - err_i  # >0 means selected worse

    def bin7(y):
        # standard MOSI 7-class bins
        edges = [-np.inf, -2, -1, 0, 1, 2, 3, np.inf]
        return np.digitize(y, edges[1:-1])

    b7 = bin7(yte)
    abs_y = np.abs(yte)

    def strat(mask):
        if mask.sum() < 5:
            return None
        return {
            "n": int(mask.sum()),
            "mean_d_err": float(d_err[mask].mean()),
            "frac_worsened": float((d_err[mask] > 0).mean()),
            "mean_err_init": float(err_i[mask].mean()),
            "mean_err_sel": float(err_s[mask].mean()),
        }

    by_abs = {
        "neutral_|y|<0.5": strat(abs_y < 0.5),
        "mild_0.5<=|y|<1.5": strat((abs_y >= 0.5) & (abs_y < 1.5)),
        "strong_|y|>=1.5": strat(abs_y >= 1.5),
    }
    by_bin7 = {f"bin7_{k}": strat(b7 == k) for k in sorted(set(b7.tolist()))}
    by_len = {
        "len_1_10": strat(lens <= 10),
        "len_11_20": strat((lens > 10) & (lens <= 20)),
        "len_gt_20": strat(lens > 20),
    }

    return {
        "ridge_alpha_init": a_i,
        "ridge_alpha_selected": a_s,
        "test_mae_init": float(err_i.mean()),
        "test_mae_selected": float(err_s.mean()),
        "mean_d_err": float(d_err.mean()),
        "frac_worsened": float((d_err > 0).mean()),
        "corr_d_err_vs_abs_y": _pearson(d_err.tolist(), abs_y.tolist()),
        "corr_d_err_vs_len": _pearson(d_err.tolist(), lens.astype(float).tolist()),
        "by_abs_y": by_abs,
        "by_bin7": by_bin7,
        "by_length": by_len,
        "worst_quartile_mean_abs_y": float(abs_y[np.argsort(d_err)[-max(1, len(d_err)//4):]].mean()),
        "best_quartile_mean_abs_y": float(abs_y[np.argsort(d_err)[:max(1, len(d_err)//4)]].mean()),
    }


def gpu_modality_sensitivity(
    backend, adapter, *, device: torch.device, n: int = 128, seed: int = 0
) -> Dict[str, Any]:
    """How much Z changes if we swap vision or text across pairs (copy_anchor relevance)."""
    g = torch.Generator().manual_seed(seed)
    n_all = len(adapter)
    idx = torch.randperm(n_all, generator=g)[:n].tolist()
    # Pair each with a random other
    other = torch.randperm(n_all, generator=g)[:n].tolist()

    def fuse_pair(i_v, i_t):
        # vision from i_v, text from i_t
        xv, _ = adapter.load_unaugmented(i_v)
        _, xt = adapter.load_unaugmented(i_t)
        b1 = adapter.collate_modality(0, [xv])
        b2 = adapter.collate_modality(1, [xt])
        if isinstance(b1, torch.Tensor):
            b1 = b1.to(device)
        if isinstance(b2, torch.Tensor):
            b2 = b2.to(device)
        with torch.inference_mode():
            h1 = backend.encode_modality(0, b1)
            h2 = backend.encode_modality(1, b2)
            return backend.fuse_encoded(h1, h2).float().cpu().squeeze(0)

    d_swap_vision = []
    d_swap_text = []
    for a, b in zip(idx, other):
        z_aa = fuse_pair(a, a)
        z_ba = fuse_pair(b, a)  # vision swapped
        z_ab = fuse_pair(a, b)  # text swapped
        d_swap_vision.append(float(1.0 - F.cosine_similarity(z_aa.unsqueeze(0), z_ba.unsqueeze(0))))
        d_swap_text.append(float(1.0 - F.cosine_similarity(z_aa.unsqueeze(0), z_ab.unsqueeze(0))))

    return {
        "n": n,
        "mean_1_minus_cos_swap_vision": float(np.mean(d_swap_vision)),
        "mean_1_minus_cos_swap_text": float(np.mean(d_swap_text)),
        "text_over_vision_sensitivity_ratio": float(
            np.mean(d_swap_text) / max(np.mean(d_swap_vision), 1e-8)
        ),
        "claim": (
            "Under copy_anchor dir=2, Syn only varies the non-text modality across "
            "candidates. If fusion becomes text-dominated, Syn signal shrinks; if "
            "vision-dominated, Syn can move Z a lot via vision neighbors."
        ),
    }


def gpu_grad_scales(
    backend,
    adapter,
    assets_path: Path,
    Z0: torch.Tensor,
    *,
    device: torch.device,
    temperature: float = 0.05,
    beta_keep: float = 0.1,
    K: int = 9,
    n_anchors: int = 32,
    seed: int = 0,
    direction: int = 2,
) -> Dict[str, Any]:
    """‖∇_fusion L_syn‖ vs ‖∇_fusion (β L_keep)‖ on one minibatch."""
    from synfonce.stage2.assets import load_stage2_assets
    from synfonce.stage2.candidates import fuse_candidates_for_direction
    from synfonce.stage2.contracts import CandidateMode, SamplerBackend
    from synfonce.stage2.loss import structured_synfonce_direction
    from synfonce.stage2.module import _eligible_group_for_anchor
    from synfonce.stage2.objective import preservation_loss
    from synfonce.stage2.sampling import sample_candidate_ids

    # Unfreeze fusion for grad
    for p in backend.encoder.fusion_transformer.parameters():
        p.requires_grad_(True)
    backend.train()

    asset = load_stage2_assets(assets_path, required_K=K)
    tables = asset["tables_mod1"] if direction == 1 else asset["tables_mod2"]
    valid = [i for i, m in enumerate(tables.valid_anchor_mask.tolist()) if m]
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(valid), generator=g)[:n_anchors]
    anchors = [valid[int(i)] for i in perm.tolist()]

    elig_per = [_eligible_group_for_anchor(adapter, a, len(adapter)) for a in anchors]
    sample_ids = [adapter.sample_id(a) for a in anchors]
    raw = sample_candidate_ids(
        tables,
        anchors,
        K,
        backend=SamplerBackend.ADAPTIVE_KERNEL,
        experiment_seed=seed,
        epoch=0,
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
        mode=CandidateMode.COPY_ANCHOR,
        experiment_seed=seed,
        epoch=0,
        sample_ids=sample_ids,
        chunk_size=32,
    )
    # Note: fuse_candidates detaches encodings; need fusion with grad.
    # Re-fuse a small batch with grad enabled for keep + approximate syn via Z of positives/negs.
    # Simpler path: compute keep with grad; for syn, fuse candidates without detach by
    # calling backend.fuse_encoded on re-encoded tokens WITH grad.
    # Practical approach matching training_step: encodings are detached; only fusion has grad.
    # fuse_candidates_for_direction already detaches encodings then fuses — fusion has grad.

    z1 = cand.z_view1
    z2 = cand.z_view2
    if not z1.requires_grad:
        # encodings detached before fuse — z may still track fusion params
        pass
    syn_out = structured_synfonce_direction(
        z_view1=z1,
        z_view2=z2,
        positive_index=cand.positive_index.to(z1.device),
        temperature=temperature,
        prefix="syn_L2",
    )
    L_syn = syn_out["loss"]

    # Keep on same anchors
    x1s, x2s, z0s = [], [], []
    for a in anchors:
        x1, x2 = adapter.load_unaugmented(a)
        x1s.append(x1)
        x2s.append(x2)
        z0s.append(Z0[a])
    # group by length
    from collections import defaultdict as dd

    groups = dd(list)
    for i, a in enumerate(anchors):
        groups[adapter.batch_compatibility_key(a)].append(i)
    z_theta_parts = []
    z0_parts = []
    for _, idxs in groups.items():
        b1 = adapter.collate_modality(0, [x1s[i] for i in idxs])
        b2 = adapter.collate_modality(1, [x2s[i] for i in idxs])
        if isinstance(b1, torch.Tensor):
            b1 = b1.to(device)
        if isinstance(b2, torch.Tensor):
            b2 = b2.to(device)
        with torch.no_grad():
            h1 = backend.encode_modality(0, b1)
            h2 = backend.encode_modality(1, b2)
        # re-enable grad through fusion only
        from synfonce.stage2.contracts import EncodedModality

        h1 = EncodedModality(
            tokens=h1.tokens.detach(),
            key_padding_mask=None
            if h1.key_padding_mask is None
            else h1.key_padding_mask.detach(),
        )
        h2 = EncodedModality(
            tokens=h2.tokens.detach(),
            key_padding_mask=None
            if h2.key_padding_mask is None
            else h2.key_padding_mask.detach(),
        )
        z_theta_parts.append(backend.fuse_encoded(h1, h2))
        z0_parts.append(torch.stack([z0s[i] for i in idxs], 0).to(device))
    z_theta = torch.cat(z_theta_parts, 0)
    z0 = torch.cat(z0_parts, 0)
    L_keep = preservation_loss(z_theta, z0)
    L_keep_w = beta_keep * L_keep

    fusion_params = [p for p in backend.encoder.fusion_transformer.parameters() if p.requires_grad]

    def grad_norm(loss):
        grads = torch.autograd.grad(loss, fusion_params, retain_graph=True, allow_unused=True)
        tot = 0.0
        n_none = 0
        for g_ in grads:
            if g_ is None:
                n_none += 1
                continue
            tot += float(g_.detach().float().pow(2).sum().sqrt().item())
        return tot, n_none

    g_syn, none_syn = grad_norm(L_syn)
    g_keep, none_keep = grad_norm(L_keep_w)

    # cleanup
    for p in backend.encoder.fusion_transformer.parameters():
        p.requires_grad_(False)
    backend.eval()

    return {
        "n_anchors": n_anchors,
        "L_syn": float(L_syn.detach()),
        "L_keep": float(L_keep.detach()),
        "beta_keep_L_keep": float(L_keep_w.detach()),
        "grad_norm_syn": g_syn,
        "grad_norm_beta_keep": g_keep,
        "grad_ratio_syn_over_keep": g_syn / max(g_keep, 1e-12),
        "unused_grad_params_syn": none_syn,
        "unused_grad_params_keep": none_keep,
    }


# ---------------------------------------------------------------------------
# Per-seed / campaign runners
# ---------------------------------------------------------------------------


def run_offline_seed(
    root: Path,
    seed: int,
    *,
    variant: str = "text_conditioned",
    direction: int = 2,
    labels: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    paths = _seed_paths(root, seed, variant)
    if not paths["train_meta"].is_file():
        return {"seed": seed, "error": "missing train_meta"}
    meta = json.loads(paths["train_meta"].read_text())
    obj = meta.get("objective") or {}
    series = _tb_series(paths["tb_dir"])
    tb = analyze_tb(
        series,
        lambda_syn=float(obj.get("lambda_syn", 1.0)),
        beta_keep=float(obj.get("beta_keep", 0.1)),
        temperature=float(obj.get("temperature", 0.05)),
    )
    if labels is None:
        labels = _load_labels_train()
    neigh = continuous_neighborhood_stats(
        paths["assets"],
        labels,
        direction=direction,
        K=int((meta.get("geometry") or {}).get("K", 9)),
        temperature=float(obj.get("temperature", 0.05)),
        seed=seed,
    )
    blob = {
        "seed": seed,
        "variant": variant,
        "root": str(root),
        "objective": obj,
        "geometry_cfg": meta.get("geometry"),
        "selection": {
            "selected_type": meta.get("selected_type"),
            "best_epoch": meta.get("best_epoch"),
            "initial_val_acc1": meta.get("initial_val_acc1"),
            "best_val_acc1": meta.get("best_val_acc1"),
            "stage1_checkpoint": meta.get("stage1_checkpoint"),
        },
        "probe_history": probe_history_block(meta),
        "tb_loss_geometry": tb,
        "geometry_preprocess": geometry_block(paths["preprocess"]),
        "continuous_neighborhood": neigh,
        "fusion_drift": fusion_drift(paths),
    }
    return blob


def run_gpu_seed(
    root: Path,
    seed: int,
    *,
    variant: str = "text_conditioned",
    direction: int = 2,
    device: torch.device,
    labels: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    from synfonce.stage2.adapters.multibench_affect import AffectPairedAdapter
    from synfonce.stage2.affect_specs import MOSI_SPEC
    from synfonce.stage2.assets import load_stage2_assets

    paths = _seed_paths(root, seed, variant)
    meta = json.loads(paths["train_meta"].read_text())
    stage1 = meta["stage1_checkpoint"]
    obj = meta.get("objective") or {}
    T = float(obj.get("temperature", 0.05))
    beta = float(obj.get("beta_keep", 0.1))
    if labels is None:
        labels = _load_labels_train()
    adapter = AffectPairedAdapter(dataset_alias="mosi", split="train", spec=MOSI_SPEC)
    asset = load_stage2_assets(paths["assets"], required_K=int((meta.get("geometry") or {}).get("K", 9)))
    Z0 = asset["Z0"].float()

    out: Dict[str, Any] = {"seed": seed, "variant": variant}

    print(f"  [gpu seed={seed}] fused syn geometry @ init", flush=True)
    b_init = _load_backend(stage1, paths["init_fusion"], device)
    out["fused_syn_init"] = gpu_fused_syn_geometry(
        b_init, adapter, paths["assets"], labels, device=device, temperature=T, seed=seed, direction=direction
    )
    out["modality_sensitivity_init"] = gpu_modality_sensitivity(b_init, adapter, device=device, seed=seed)
    print(f"  [gpu seed={seed}] grad scales @ init", flush=True)
    out["grad_scales_init"] = gpu_grad_scales(
        b_init, adapter, paths["assets"], Z0, device=device, temperature=T, beta_keep=beta, seed=seed, direction=direction
    )
    del b_init
    torch.cuda.empty_cache()

    print(f"  [gpu seed={seed}] fused syn geometry @ selected", flush=True)
    b_sel = _load_backend(stage1, paths["selected_fusion"], device)
    out["fused_syn_selected"] = gpu_fused_syn_geometry(
        b_sel, adapter, paths["assets"], labels, device=device, temperature=T, seed=seed, direction=direction
    )
    out["modality_sensitivity_selected"] = gpu_modality_sensitivity(b_sel, adapter, device=device, seed=seed)
    out["z0_fidelity_selected"] = gpu_z0_fidelity(b_sel, adapter, Z0, device, seed=seed)
    print(f"  [gpu seed={seed}] grad scales @ selected", flush=True)
    out["grad_scales_selected"] = gpu_grad_scales(
        b_sel, adapter, paths["assets"], Z0, device=device, temperature=T, beta_keep=beta, seed=seed, direction=direction
    )
    del b_sel
    torch.cuda.empty_cache()

    print(f"  [gpu seed={seed}] who worsens on test", flush=True)
    out["who_worsens"] = gpu_who_worsens(
        stage1, paths["init_fusion"], paths["selected_fusion"], device=device, seed=seed
    )
    return out


def cross_seed_synthesis(per_seed: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate and rank levers."""
    ok = [s for s in per_seed if "error" not in s]
    if not ok:
        return {}

    def collect(path: Sequence[str]):
        vals = []
        for s in ok:
            cur: Any = s
            for p in path:
                if not isinstance(cur, dict) or p not in cur:
                    cur = None
                    break
                cur = cur[p]
            if isinstance(cur, (int, float)) and cur is not None and not (isinstance(cur, float) and math.isnan(cur)):
                vals.append(float(cur))
        return vals

    syn_acc_first = collect(["tb_loss_geometry", "syn_L2_acc", "first"])
    syn_acc_mean = collect(["tb_loss_geometry", "syn_L2_acc", "mean"])
    gap_last = collect(["tb_loss_geometry", "syn_L2_score_gap", "last"])
    ppos_last = collect(["tb_loss_geometry", "softmax_pos_mass_proxy_K9", "last"])
    syn_frac = collect(["tb_loss_geometry", "weighted_terms", "syn_fraction_mean"])
    keep_last = collect(["tb_loss_geometry", "keep_drift", "keep_loss_last"])
    d_acc2 = collect(["probe_history", "selected_minus_init", "acc2"])
    d_acc7 = collect(["probe_history", "selected_minus_init", "acc7"])
    mass05 = collect(
        ["continuous_neighborhood", "sampled_K", "mean_neg_softmax_mass_on_abs_dy_le_0.5"]
    )
    absdy_ratio = collect(["continuous_neighborhood", "sampled_K", "abs_dy_vs_random_ratio"])
    drift = collect(["fusion_drift", "relative_l2"])
    text_enrich = collect(["geometry_preprocess", "text", "neighbor_enrichment_vs_random"])

    # GPU optional fields
    g_ratio_init = collect(["gpu", "grad_scales_init", "grad_ratio_syn_over_keep"])
    g_ratio_sel = collect(["gpu", "grad_scales_selected", "grad_ratio_syn_over_keep"])
    ppos_fused_init = collect(["gpu", "fused_syn_init", "mean_p_pos"])
    ppos_fused_sel = collect(["gpu", "fused_syn_selected", "mean_p_pos"])
    sens_ratio_init = collect(["gpu", "modality_sensitivity_init", "text_over_vision_sensitivity_ratio"])
    sens_ratio_sel = collect(["gpu", "modality_sensitivity_selected", "text_over_vision_sensitivity_ratio"])
    worsen_neutral = collect(["gpu", "who_worsens", "by_abs_y", "neutral_|y|<0.5", "mean_d_err"])
    worsen_strong = collect(["gpu", "who_worsens", "by_abs_y", "strong_|y|>=1.5", "mean_d_err"])
    z0_keep = collect(["gpu", "z0_fidelity_selected", "mean_keep_1_minus_cos"])

    levers = []

    # Lever 1: Syn saturation / hard temperature
    if syn_acc_first and np.mean(syn_acc_first) >= 90:
        levers.append(
            {
                "rank": 1,
                "id": "syn_saturation_hard_temperature",
                "evidence_strength": "strong",
                "finding": (
                    f"Syn retrieval acc is already {np.mean(syn_acc_first):.1f}%±"
                    f"{np.std(syn_acc_first, ddof=1) if len(syn_acc_first)>1 else 0:.1f} "
                    f"at epoch 0; score_gap grows to {np.mean(gap_last):.1f}; "
                    f"proxy p_pos(last)={np.mean(ppos_last):.3f}. Softmax is peaked; "
                    f"easy negatives get ~0 gradient; learning is dominated by the "
                    f"hardest conditioner-neighbors."
                ),
                "knob": "objective.temperature ↑ (0.1–0.2); and/or geometry.K ↑; "
                "and/or geometry.ess_target ↓ (harder, more peaked sampling) vs ↑ "
                "(softer, broader negatives). Also try syn warmup "
                "(lambda_syn_start=0, lambda_syn_warmup_epochs=10).",
                "why_prior_ablation_missed": (
                    "soft_contrast used T=0.1 and λ_syn=0.5 together; if saturation "
                    "is the issue, need T↑ alone OR much stronger warmup, measured "
                    "by whether early syn_L2_acc drops below ~90%."
                ),
                "metrics": {
                    "syn_L2_acc_first": _ms(syn_acc_first),
                    "syn_L2_acc_mean": _ms(syn_acc_mean),
                    "score_gap_last": _ms(gap_last),
                    "p_pos_proxy_last": _ms(ppos_last),
                    "fused_p_pos_init": _ms(ppos_fused_init),
                    "fused_p_pos_selected": _ms(ppos_fused_sel),
                },
            }
        )

    # Lever 2: keep too weak vs syn
    if syn_frac and np.mean(syn_frac) > 0.7:
        levers.append(
            {
                "rank": 2,
                "id": "keep_underweighted_vs_syn",
                "evidence_strength": "strong",
                "finding": (
                    f"Mean syn fraction of (λL_syn+βL_keep) = {np.mean(syn_frac):.2f}; "
                    f"keep_loss grows to {np.mean(keep_last):.3f} (cos-distance). "
                    f"β_keep=0.1 cannot anchor Z0 against λ_syn=1 Syn."
                ),
                "knob": "beta_keep ↑ to 1.0–2.0 (not just 0.5); or λ_syn ↓ to 0.1–0.25 "
                "with β_keep≥0.5; measure Z0 mean(1-cos) at selected < 0.05.",
                "why_prior_ablation_missed": (
                    "continuation used λ_base=0.25 + β_keep=0.5 but kept λ_syn=1; "
                    "Syn still dominates. Need β_keep ≳ λ_syn·L_syn/L_keep ≈ "
                    f"{(np.mean(syn_frac)/(1-np.mean(syn_frac)+1e-9))*0.1:.2f} scale-up "
                    "or cut λ_syn."
                ),
                "metrics": {
                    "syn_fraction_mean": _ms(syn_frac),
                    "keep_loss_last": _ms(keep_last),
                    "grad_ratio_syn_over_keep_init": _ms(g_ratio_init),
                    "grad_ratio_syn_over_keep_selected": _ms(g_ratio_sel),
                    "z0_keep_1_minus_cos_selected": _ms(z0_keep),
                },
            }
        )

    # Lever 3: near-sentiment repulsion
    if mass05 and np.mean(mass05) >= 0.20:
        levers.append(
            {
                "rank": 3,
                "id": "near_sentiment_repulsion",
                "evidence_strength": "medium",
                "finding": (
                    f"Conditioner-softmax puts {100*np.mean(mass05):.1f}% of negative "
                    f"mass on |Δy|≤0.5 neighbors (sampled K); |Δy|/random="
                    f"{np.mean(absdy_ratio):.2f}. Syn pushes apart near-sentiment "
                    f"pairs that binary/regression probes need to stay close."
                ),
                "knob": "Implement continuous soft negative weights "
                "w=f(|Δy|) (e.g. downweight |Δy|<1); or real_pair + "
                "opposite-sentiment refill; or sample from a sentiment-aware "
                "kernel. Code currently rejects negative_label_policy on "
                "continuous MOSI — needs discrete bins or a continuous policy.",
                "why_prior_ablation_missed": (
                    "Polarity enrichment ~1.08× looked weak; continuous |Δy| mass "
                    "is the right contamination metric for regression/Acc-2."
                ),
                "metrics": {
                    "neg_mass_abs_dy_le_0.5": _ms(mass05),
                    "abs_dy_vs_random": _ms(absdy_ratio),
                },
            }
        )

    # Lever 4: selection (known but keep ranked)
    if d_acc2 and np.mean(d_acc2) < -0.01:
        levers.append(
            {
                "rank": 4,
                "id": "acc7_selection_trades_binary",
                "evidence_strength": "strong_known",
                "finding": (
                    f"Selected ckpt: Δval Acc-2={100*np.mean(d_acc2):+.2f}pp, "
                    f"Δval Acc-7={100*np.mean(d_acc7):+.2f}pp. Known; Acc-2 "
                    f"reselection ≈ init."
                ),
                "knob": "Monitor val Acc-2 or MAE; reject ckpts with Acc-2 drop; "
                "or multi-objective early stop.",
                "metrics": {"delta_acc2": _ms(d_acc2), "delta_acc7": _ms(d_acc7)},
            }
        )

    # Lever 5: modality sensitivity / copy_anchor
    if sens_ratio_init and sens_ratio_sel:
        levers.append(
            {
                "rank": 5,
                "id": "copy_anchor_modality_routing",
                "evidence_strength": "medium" if sens_ratio_sel else "speculative",
                "finding": (
                    f"Text/vision swap sensitivity ratio init={np.mean(sens_ratio_init):.2f} "
                    f"→ selected={np.mean(sens_ratio_sel):.2f}. "
                    f"{'Fusion becomes MORE text-dominated' if np.mean(sens_ratio_sel)>np.mean(sens_ratio_init) else 'Fusion becomes MORE vision-sensitive'} "
                    f"under text-conditioned copy_anchor Syn."
                ),
                "knob": "Try real_pair candidates; or vision_conditioned / symmetric "
                "(already queued); or freeze more of fusion and only train a "
                "small adapter.",
                "metrics": {
                    "text_over_vision_init": _ms(sens_ratio_init),
                    "text_over_vision_selected": _ms(sens_ratio_sel),
                    "fusion_relative_l2": _ms(drift),
                    "text_neighbor_enrichment": _ms(text_enrich),
                },
            }
        )

    # Lever 6: who worsens
    if worsen_neutral or worsen_strong:
        levers.append(
            {
                "rank": 6,
                "id": "error_stratification",
                "evidence_strength": "medium" if worsen_neutral else "weak",
                "finding": (
                    f"Test MAE Δerr: neutral(|y|<0.5)={_ms(worsen_neutral).get('mean', float('nan')):.4f}, "
                    f"strong(|y|≥1.5)={_ms(worsen_strong).get('mean', float('nan')):.4f}."
                ),
                "knob": "If neutral worsens more: avoid repelling |Δy|~0 neighbors; "
                "if strong worsens: Syn may be collapsing extremes — raise keep / "
                "lower λ_syn.",
                "metrics": {
                    "d_err_neutral": _ms(worsen_neutral),
                    "d_err_strong": _ms(worsen_strong),
                },
            }
        )

    # reorder ranks by evidence
    strength_order = {"strong": 0, "strong_known": 1, "medium": 2, "weak": 3, "speculative": 4}
    levers.sort(key=lambda L: (strength_order.get(L["evidence_strength"], 9), L["rank"]))
    for i, L in enumerate(levers, 1):
        L["rank"] = i

    return {
        "n_seeds": len(ok),
        "aggregates": {
            "syn_L2_acc_first": _ms(syn_acc_first),
            "score_gap_last": _ms(gap_last),
            "p_pos_proxy_last": _ms(ppos_last),
            "syn_fraction_of_loss": _ms(syn_frac),
            "keep_loss_last": _ms(keep_last),
            "delta_val_acc2": _ms(d_acc2),
            "delta_val_acc7": _ms(d_acc7),
            "neg_mass_near_sentiment": _ms(mass05),
            "fusion_relative_l2": _ms(drift),
        },
        "ranked_levers": levers,
        "learned_from_prior_phase": [
            "Acc-7 selection mismatch is real but Acc-2 reselection≈init ⇒ need objective change.",
            "continuation (λ_base=0.25, β_keep=0.5) and soft_contrast (T=0.1, λ_syn=0.5) "
            "were too mild vs Syn saturation / keep underweight.",
            "Polarity enrichment ~1.08× understates continuous near-sentiment repulsion.",
        ],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--seeds", type=str, default="42,43,44,45,46")
    ap.add_argument("--variant", type=str, default="text_conditioned")
    ap.add_argument("--direction", type=int, default=2)
    ap.add_argument("--offline-only", action="store_true")
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--gpu-seeds", type=str, default="42,44")
    ap.add_argument("--device", type=str, default="cuda")
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    gpu_seeds = [int(s) for s in args.gpu_seeds.split(",") if s.strip()]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading MOSI train labels...", flush=True)
    labels = _load_labels_train()

    per_seed = []
    for seed in seeds:
        print(f"[offline] seed={seed}", flush=True)
        blob = run_offline_seed(
            args.root, seed, variant=args.variant, direction=args.direction, labels=labels
        )
        _write_json(args.out_dir / f"offline_seed{seed}.json", blob)
        per_seed.append(blob)

    if args.gpu and not args.offline_only:
        device = torch.device(args.device if torch.cuda.is_available() else "cpu")
        for seed in gpu_seeds:
            if seed not in seeds:
                continue
            print(f"[gpu] seed={seed}", flush=True)
            gblob = run_gpu_seed(
                args.root,
                seed,
                variant=args.variant,
                direction=args.direction,
                device=device,
                labels=labels,
            )
            _write_json(args.out_dir / f"gpu_seed{seed}.json", gblob)
            # merge into per_seed
            for i, s in enumerate(per_seed):
                if s.get("seed") == seed:
                    per_seed[i] = {**s, "gpu": gblob}
                    _write_json(args.out_dir / f"offline_seed{seed}.json", per_seed[i])
                    break

    summary = cross_seed_synthesis(per_seed)
    _write_json(args.out_dir / "summary.json", {"per_seed": per_seed, "synthesis": summary})
    print("\n======== RANKED LEVERS ========", flush=True)
    for L in summary.get("ranked_levers", []):
        print(f"\n#{L['rank']} [{L['evidence_strength']}] {L['id']}", flush=True)
        print(f"  FINDING: {L['finding']}", flush=True)
        print(f"  KNOB:    {L['knob']}", flush=True)
    print(f"\nWrote {args.out_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
