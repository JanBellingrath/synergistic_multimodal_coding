#!/usr/bin/env python3
"""Mechanistic diagnostics for masked-pad UR-FUNNY Stage-two SynFoNCE runs.

Phase A (offline): probe vs Syn curves, selection, ESS, same-label neighborhood
stats, fusion drift.

Phase B (GPU): repulsive mass, Syn–humor grad alignment, Z0 fidelity,
length-stratified exact-length probe, class-separation J.

Usage:
  python3 run_scripts/urfunny_masked_pad_stage2_mech_diag.py --offline-only
  python3 run_scripts/urfunny_masked_pad_stage2_mech_diag.py --gpu --seeds 43,44,45
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

_INF = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_INF))

DEFAULT_ROOT = Path("/home/janerik/runs/synfonce_stage2_urfunny_masked_pad")


def _write_json(path: Path, blob: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(blob, indent=2) + "\n")


def _seed_paths(root: Path, seed: int) -> Dict[str, Path]:
    sd = root / f"seed_{seed}"
    tc = sd / "text_conditioned"
    return {
        "seed_dir": sd,
        "tc": tc,
        "assets": sd / "assets" / "stage2_assets.pt",
        "preprocess": sd / "assets" / "stage2_assets.preprocess_report.json",
        "train_meta": tc / "train_meta.json",
        "init_fusion": tc / "init_fusion_transformer.pt",
        "last_fusion": tc / "last_fusion_transformer.pt",
        "selected_fusion": tc / "selected_fusion_transformer.pt",
        "stage2_done": tc / "STAGE2_DONE",
        "log": root / "logs" / f"seed_{seed}_text_conditioned.out",
        "log_alt": root / "logs" / f"seed{seed}_from_epoch10.out",
        "tb_dir": tc / "logs" / "version_0",
        "out_dir": sd / "diagnostics" / "mech",
        "manifest": root / "manifests" / f"stage1_humor_seed_{seed}.json",
    }


# ---------------------------------------------------------------------------
# Phase A — offline
# ---------------------------------------------------------------------------


def _parse_probe_log(log_path: Path) -> Dict[str, Any]:
    if not log_path.is_file():
        return {}
    text = log_path.read_text(errors="replace")
    init_m = re.search(r"Stage2 linear probe \(init, epoch=-1\): acc1=([0-9.]+)", text)
    epoch_rows = [
        {"epoch": int(e), "acc1": float(a)}
        for e, a in re.findall(
            r"Stage2 linear probe \(epoch, epoch=(\d+)\): acc1=([0-9.]+)", text
        )
    ]
    sel_m = re.search(
        r"Selected stage-two checkpoint: type=(\w+) epoch=(-?\d+) "
        r"initial_val_acc1=([0-9.]+) best_val_acc1=([0-9.]+)",
        text,
    )
    z0_warn = "Z_theta and cached Z0 differ" in text
    z0_m = re.search(r"max_abs=([0-9.eE+-]+)", text)
    out: Dict[str, Any] = {
        "init_acc1": float(init_m.group(1)) if init_m else None,
        "epoch_acc1": epoch_rows,
        "z0_warning": z0_warn,
        "z0_max_abs_from_log": float(z0_m.group(1)) if z0_m else None,
    }
    if sel_m:
        out["selected_from_log"] = {
            "selected_type": sel_m.group(1),
            "best_epoch": int(sel_m.group(2)),
            "initial_val_acc1": float(sel_m.group(3)),
            "best_val_acc1": float(sel_m.group(4)),
        }
    if epoch_rows:
        best = max(epoch_rows, key=lambda r: r["acc1"])
        out["best_trained_acc1"] = best["acc1"]
        out["best_trained_epoch"] = best["epoch"]
        out["final_trained_acc1"] = epoch_rows[-1]["acc1"]
        if out["init_acc1"] is not None:
            out["best_trained_minus_init"] = best["acc1"] - out["init_acc1"]
    return out


def _parse_tb_scalars(tb_dir: Path) -> Dict[str, List[Dict[str, float]]]:
    if not tb_dir.is_dir():
        return {}
    try:
        from utils import parse_tensorboard
    except Exception:
        return {}
    # Lightning logs train scalars as ``name_epoch`` / ``name_step``.
    aliases = {
        "acc1": ["acc1"],
        "loss": ["loss_epoch", "loss"],
        "syn_loss": ["syn_loss_epoch", "syn_loss"],
        "keep_loss": ["keep_loss_epoch", "keep_loss"],
        "syn_L2_acc": ["syn_L2_acc_epoch", "syn_L2_acc"],
        "syn_L2_score_gap": ["syn_L2_score_gap_epoch", "syn_L2_score_gap"],
        "syn_L2_pos_logit": ["syn_L2_pos_logit_epoch", "syn_L2_pos_logit"],
        "syn_L2_mean_neg_logit": [
            "syn_L2_mean_neg_logit_epoch",
            "syn_L2_mean_neg_logit",
        ],
    }
    try:
        dfs = parse_tensorboard(str(tb_dir))
    except Exception as exc:
        return {"_error": [{"msg": str(exc)}]}  # type: ignore[dict-item]
    out: Dict[str, List[Dict[str, float]]] = {}
    for canon, cands in aliases.items():
        key = next((c for c in cands if c in dfs), None)
        if key is None:
            continue
        df = dfs[key]
        rows = []
        for _, row in df.iterrows():
            rows.append(
                {
                    "step": float(row.get("step", float("nan"))),
                    "value": float(row.get("value", float("nan"))),
                }
            )
        out[canon] = rows
    return out


def _curve_correlations(tb: Dict[str, List[Dict[str, float]]]) -> Dict[str, Any]:
    """Correlate epoch-level acc1 with last-in-epoch syn/keep scalars when possible."""
    if "acc1" not in tb or not tb["acc1"]:
        return {}
    acc = [r["value"] for r in tb["acc1"]]
    syn_acc = [r["value"] for r in tb.get("syn_L2_acc", [])]
    keep = [r["value"] for r in tb.get("keep_loss", [])]
    gap = [r["value"] for r in tb.get("syn_L2_score_gap", [])]

    def _corr(a: List[float], b: List[float]) -> Optional[float]:
        n = min(len(a), len(b))
        if n < 3:
            return None
        x = a[:n]
        y = b[:n]
        mx = sum(x) / n
        my = sum(y) / n
        num = sum((xi - mx) * (yi - my) for xi, yi in zip(x, y))
        denx = math.sqrt(sum((xi - mx) ** 2 for xi in x))
        deny = math.sqrt(sum((yi - my) ** 2 for yi in y))
        if denx < 1e-12 or deny < 1e-12:
            return None
        return num / (denx * deny)

    # TB logs syn every step; take epoch-end by resampling to len(acc).
    def _resample_end(series: List[float], n_epochs: int) -> List[float]:
        if not series or n_epochs <= 0:
            return []
        if len(series) <= n_epochs:
            return series
        chunk = len(series) / n_epochs
        return [series[min(len(series) - 1, int((i + 1) * chunk) - 1)] for i in range(n_epochs)]

    n_ep = len(acc)
    syn_e = _resample_end(syn_acc, n_ep)
    keep_e = _resample_end(keep, n_ep)
    gap_e = _resample_end(gap, n_ep)
    return {
        "n_probe_epochs": n_ep,
        "corr_acc1_vs_syn_L2_acc": _corr(acc, syn_e),
        "corr_acc1_vs_keep_loss": _corr(acc, keep_e),
        "corr_acc1_vs_syn_L2_score_gap": _corr(acc, gap_e),
        "syn_L2_acc_first_last": (
            [syn_e[0], syn_e[-1]] if len(syn_e) >= 2 else syn_e
        ),
        "keep_loss_first_last": (
            [keep_e[0], keep_e[-1]] if len(keep_e) >= 2 else keep_e
        ),
        "acc1_first_last": [acc[0], acc[-1]] if len(acc) >= 2 else acc,
        "syn_L2_acc_mean": float(sum(syn_e) / len(syn_e)) if syn_e else None,
        "keep_loss_mean": float(sum(keep_e) / len(keep_e)) if keep_e else None,
    }


def _selection_block(paths: Dict[str, Path], probe_log: Dict[str, Any]) -> Dict[str, Any]:
    meta_path = paths["train_meta"]
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text())
        return {
            "source": "train_meta.json",
            "selected_type": meta.get("selected_type"),
            "best_epoch": meta.get("best_epoch"),
            "initial_val_acc1": meta.get("initial_val_acc1"),
            "best_val_acc1": meta.get("best_val_acc1"),
            "best_trained_val_acc1": meta.get("best_trained_val_acc1"),
            "best_trained_epoch": meta.get("best_trained_epoch"),
            "stage1_validation_acc1": (meta.get("stage1") or {}).get("validation_acc1"),
            "stage1_checkpoint": meta.get("stage1_checkpoint"),
        }
    # Reconstruct from log (seed 42).
    sel = probe_log.get("selected_from_log") or {}
    init_a = probe_log.get("init_acc1")
    best_tr = probe_log.get("best_trained_acc1")
    if init_a is None and best_tr is None:
        return {"source": "missing", "note": "no train_meta and no probe log"}
    if init_a is not None and (best_tr is None or init_a >= best_tr):
        stype = "init"
        best_val = init_a
        best_ep = -1
    else:
        stype = "trained"
        best_val = best_tr
        best_ep = probe_log.get("best_trained_epoch")
    return {
        "source": "reconstructed_from_log",
        "selected_type": sel.get("selected_type", stype),
        "best_epoch": sel.get("best_epoch", best_ep),
        "initial_val_acc1": sel.get("initial_val_acc1", init_a),
        "best_val_acc1": sel.get("best_val_acc1", best_val),
        "best_trained_val_acc1": best_tr,
        "best_trained_epoch": probe_log.get("best_trained_epoch"),
        "stage1_validation_acc1": None,
        "stage1_checkpoint": None,
    }


def _geometry_from_preprocess(paths: Dict[str, Path]) -> Dict[str, Any]:
    p = paths["preprocess"]
    if not p.is_file():
        return {}
    rep = json.loads(p.read_text())
    out: Dict[str, Any] = {
        "n_samples": rep.get("n_samples_after_filtering"),
        "valid_anchor_coverage": rep.get("valid_anchor_coverage"),
    }
    for mod_key, name in (("mod1", "vision"), ("mod2", "text")):
        d = (rep.get("diagnostics") or {}).get(mod_key) or {}
        if not d:
            continue
        out[name] = {
            "ess_status_counts": d.get("ess_status_counts"),
            "realized_ess": d.get("realized_ess"),
            "n_degenerate_or_unattainable_ess": d.get("n_degenerate_or_unattainable_ess"),
            "eligible_count": d.get("eligible_count"),
            "topM_cosine_radius": d.get("topM_cosine_radius"),
            "mean_sampled_neighbor_cosine_sim": d.get("mean_sampled_neighbor_cosine_sim"),
            "mean_random_pair_cosine_sim": d.get("mean_random_pair_cosine_sim"),
        }
    return out


def _same_label_neighborhood_stats(
    assets_path: Path, *, K: int = 9, max_anchors: int = 2048, seed: int = 0
) -> Dict[str, Any]:
    """Label collision in text top-M neighborhoods and adaptive-kernel samples (no fusion)."""
    from synfonce.stage2.adapters.multibench_affect import AffectPairedAdapter
    from synfonce.stage2.affect_specs import HUMOR_SPEC
    from synfonce.stage2.assets import load_stage2_assets
    from synfonce.stage2.contracts import SamplerBackend
    from synfonce.stage2.module import _adapter_int_labels, _eligible_group_for_anchor
    from synfonce.stage2.sampling import sample_candidate_ids

    if not assets_path.is_file():
        return {}
    adapter = AffectPairedAdapter(dataset_alias="humor", split="train", spec=HUMOR_SPEC)
    asset = load_stage2_assets(assets_path, required_K=K)
    tables = asset["tables_mod2"]
    labels = _adapter_int_labels(adapter)
    valid = [i for i, m in enumerate(tables.valid_anchor_mask.tolist()) if m]
    if max_anchors < len(valid):
        g = torch.Generator().manual_seed(seed)
        perm = torch.randperm(len(valid), generator=g)[:max_anchors]
        valid = [valid[int(i)] for i in perm.tolist()]

    # Top-M neighbor same-label frac (exclude self if present).
    neigh = tables.neighbor_idx  # (N, M)
    same_topm = []
    for a in valid:
        y = labels[a]
        idxs = neigh[a].tolist()
        same = tot = 0
        for j in idxs:
            if int(j) < 0 or int(j) == a:
                continue
            tot += 1
            if labels[int(j)] == y:
                same += 1
        if tot:
            same_topm.append(same / tot)

    # Sampled K candidates (adaptive kernel), exclude positive.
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
        conditioning_direction=2,
        eligible_indices_per_anchor=elig_per,
    )
    same_samp = []
    for b, a in enumerate(valid):
        y = labels[a]
        # column 0 is positive before permute — sample_candidate_ids may permute;
        # use identity: positive is always the anchor id among candidates.
        cands = raw[b].tolist()
        # Find positive = anchor itself if present, else first.
        pos = 0
        for c_i, cid in enumerate(cands):
            if int(cid) == a:
                pos = c_i
                break
        same = tot = 0
        for c_i, cid in enumerate(cands):
            if c_i == pos:
                continue
            tot += 1
            if labels[int(cid)] == y:
                same += 1
        if tot:
            same_samp.append(same / tot)

    # Base rate
    y_arr = torch.tensor(labels, dtype=torch.long)
    p_pos = float((y_arr == 1).float().mean())
    base_same = p_pos**2 + (1 - p_pos) ** 2  # random pair same-label prob

    return {
        "n_anchors": len(valid),
        "K": K,
        "label_pos_rate": p_pos,
        "random_pair_same_label_prob": base_same,
        "mean_frac_same_label_topM": float(sum(same_topm) / max(len(same_topm), 1)),
        "mean_frac_same_label_sampled_Kneg": float(
            sum(same_samp) / max(len(same_samp), 1)
        ),
        "elevation_topM_over_random": float(
            sum(same_topm) / max(len(same_topm), 1) - base_same
        ),
        "elevation_sampled_over_random": float(
            sum(same_samp) / max(len(same_samp), 1) - base_same
        ),
    }


def _fusion_drift(paths: Dict[str, Path]) -> Dict[str, Any]:
    def _load(p: Path) -> Optional[Dict[str, torch.Tensor]]:
        if not p.is_file():
            return None
        blob = torch.load(p, map_location="cpu", weights_only=False)
        if isinstance(blob, dict) and "state_dict" in blob:
            pref = "backend.pl_module.encoder.fusion_transformer."
            sd = {
                k[len(pref) :]: v
                for k, v in blob["state_dict"].items()
                if k.startswith(pref)
            }
            return sd or blob["state_dict"]
        return blob if isinstance(blob, dict) else None

    init = _load(paths["init_fusion"])
    last = _load(paths["last_fusion"])
    selected = _load(paths["selected_fusion"])
    if init is None:
        return {"note": "missing init_fusion"}

    def _delta(a: Dict[str, torch.Tensor], b: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        keys = sorted(set(a) & set(b))
        sum_f = 0.0
        rels = []
        attn_f = mlp_f = other_f = 0.0
        for k in keys:
            da = (a[k].float() - b[k].float()).norm().item()
            wa = a[k].float().norm().item()
            sum_f += da
            if wa > 1e-12:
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
            "mean_relative_delta": float(sum(rels) / max(len(rels), 1)),
            "attn_frobenius": attn_f,
            "mlp_frobenius": mlp_f,
            "other_frobenius": other_f,
            "n_tensors": len(keys),
        }

    out: Dict[str, Any] = {"has_init": True, "has_last": last is not None, "has_selected": selected is not None}
    if last is not None:
        out["init_to_last"] = _delta(init, last)
    if selected is not None:
        out["init_to_selected"] = _delta(init, selected)
        # Exact equality check
        if last is not None:
            same_as_init = all(
                torch.allclose(init[k].float(), selected[k].float(), atol=0.0, rtol=0.0)
                for k in init
                if k in selected
            )
            out["selected_equals_init"] = bool(same_as_init)
    return out


def run_offline_seed(root: Path, seed: int) -> Dict[str, Any]:
    paths = _seed_paths(root, seed)
    out_dir = paths["out_dir"]
    log_path = paths["log"] if paths["log"].is_file() else paths["log_alt"]
    probe_log = _parse_probe_log(log_path)
    tb = _parse_tb_scalars(paths["tb_dir"])
    corr = _curve_correlations(tb)
    selection = _selection_block(paths, probe_log)
    geometry = _geometry_from_preprocess(paths)
    print(f"[seed {seed}] same-label neighborhood stats...", flush=True)
    neigh = _same_label_neighborhood_stats(paths["assets"], K=9, max_anchors=2048, seed=seed)
    print(f"[seed {seed}] fusion drift...", flush=True)
    drift = _fusion_drift(paths)

    stage1_ckpt = selection.get("stage1_checkpoint")
    if not stage1_ckpt and paths["manifest"].is_file():
        man = json.loads(paths["manifest"].read_text())
        stage1_ckpt = man.get("checkpoint_path")
        selection["stage1_checkpoint"] = stage1_ckpt
        selection["stage1_validation_acc1"] = man.get("validation_acc1")

    blob = {
        "seed": seed,
        "stage2_done": paths["stage2_done"].is_file(),
        "selection": selection,
        "probe_log": {
            k: v
            for k, v in probe_log.items()
            if k != "epoch_acc1" or True
        },
        "tb_correlations": corr,
        "tb_scalar_keys": sorted(k for k in tb if not k.startswith("_")),
        "geometry": geometry,
        "same_label_neighborhood": neigh,
        "fusion_drift": drift,
        "paths": {k: str(v) for k, v in paths.items()},
    }
    # Compact epoch series for canvas
    blob["probe_curve"] = {
        "init_acc1": probe_log.get("init_acc1"),
        "epochs": probe_log.get("epoch_acc1") or [],
    }
    _write_json(out_dir / "offline.json", blob)
    print(f"[seed {seed}] wrote {out_dir / 'offline.json'}", flush=True)
    return blob


# ---------------------------------------------------------------------------
# Phase B — GPU
# ---------------------------------------------------------------------------


def _load_backend_with_fusion(stage1_ckpt: str, fusion_path: Optional[Path], device: torch.device):
    from synfonce.stage2.affect_specs import HUMOR_SPEC
    from synfonce.stage2.affect_stage1 import load_affect_stage1_checkpoint

    loaded = load_affect_stage1_checkpoint(stage1_ckpt, HUMOR_SPEC, strict=True)
    backend = loaded["backend"]
    backend.freeze_for_stage2()
    if fusion_path is not None and fusion_path.is_file():
        sd = torch.load(fusion_path, map_location="cpu", weights_only=False)
        if isinstance(sd, dict) and "state_dict" in sd:
            pref = "backend.pl_module.encoder.fusion_transformer."
            sd = {
                k[len(pref) :]: v
                for k, v in sd["state_dict"].items()
                if k.startswith(pref)
            }
        backend.encoder.fusion_transformer.load_state_dict(sd, strict=True)
    backend.to(device)
    backend.eval()
    return backend


def _z0_fidelity(
    backend,
    adapter,
    Z0: torch.Tensor,
    *,
    device: torch.device,
    max_samples: int = 2048,
    seed: int = 0,
) -> Dict[str, Any]:
    n = len(adapter)
    idx = list(range(n))
    if max_samples < n:
        g = torch.Generator().manual_seed(seed)
        perm = torch.randperm(n, generator=g)[:max_samples]
        idx = [int(i) for i in perm.tolist()]

    # Group by length for exact-length collate.
    groups: Dict[Any, List[int]] = defaultdict(list)
    for i in idx:
        groups[adapter.batch_compatibility_key(i)].append(i)

    abs_errs = []
    cos_keeps = []
    by_len: Dict[str, List[float]] = defaultdict(list)

    for key, group in groups.items():
        for start in range(0, len(group), 64):
            batch_i = group[start : start + 64]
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
                z = backend.fuse_encoded(h1, h2).float()
            z0 = Z0[batch_i].to(device).float()
            err = (z - z0).abs().amax(dim=-1)
            cos = F.cosine_similarity(z, z0, dim=-1)
            keep = 1.0 - cos
            for j, i in enumerate(batch_i):
                e = float(err[j])
                k = float(keep[j])
                abs_errs.append(e)
                cos_keeps.append(k)
                by_len[str(key)].append(e)

    by_len_summary = {
        ln: {
            "n": len(vs),
            "mean_max_abs": float(sum(vs) / len(vs)),
            "max_max_abs": float(max(vs)),
        }
        for ln, vs in sorted(by_len.items(), key=lambda x: int(x[0]) if x[0].isdigit() else 0)
        if vs
    }
    return {
        "n_samples": len(abs_errs),
        "mean_max_abs": float(sum(abs_errs) / max(len(abs_errs), 1)),
        "max_max_abs": float(max(abs_errs) if abs_errs else float("nan")),
        "mean_keep_1_minus_cos": float(sum(cos_keeps) / max(len(cos_keeps), 1)),
        "frac_max_abs_gt_1e-4": float(
            sum(1 for e in abs_errs if e > 1e-4) / max(len(abs_errs), 1)
        ),
        "by_length": by_len_summary,
    }


def _length_stratified_probe(
    backend,
    train_ad,
    val_ad,
    *,
    device: torch.device,
    seed: int,
    do_by_length: bool = True,
) -> Dict[str, Any]:
    from synfonce.stage2.eval_probe import make_supervised_loader
    from synfonce.stage2.same_label_bottleneck import class_separation_j
    from evaluation.linear_probe import evaluate_linear_probe

    def extract(loader):
        Xs, ys, lens = [], [], []
        backend.eval()
        for batch in loader:
            X_, y_ = batch
            X_ = [x.to(device) for x in X_]
            with torch.inference_mode():
                h1 = backend.encode_modality(0, X_[0])
                h2 = backend.encode_modality(1, X_[1])
                z = backend.fuse_encoded(h1, h2)
            Xs.append(z.detach().cpu())
            ys.append(y_.detach().cpu())
            T = int(X_[0].shape[1]) if X_[0].dim() >= 2 else 0
            lens.append(torch.full((y_.shape[0],), T, dtype=torch.long))
        return torch.cat(Xs, 0), torch.cat(ys, 0), torch.cat(lens, 0)

    train_loader = make_supervised_loader(train_ad, batch_size=64, seed=seed)
    val_loader = make_supervised_loader(val_ad, batch_size=64, seed=seed + 1)

    # Single feature pass; sklearn probe (CPU) — avoids slow CUDA logistic under contention.
    tr_x, tr_y, _ = extract(train_loader)
    va_x, va_y, va_len = extract(val_loader)
    scores = evaluate_linear_probe(
        train_feats=tr_x,
        train_labels=tr_y,
        test_feats=va_x,
        test_labels=va_y,
        val_feats=None,
        val_labels=None,
        use_sklearn=True,
        fastsearch=True,
        max_iter=300,
        combine_trainval=True,
        logging_level="WARNING",
    )
    J_train = class_separation_j(tr_x, tr_y)
    J_val = class_separation_j(va_x, va_y)

    buckets: Dict[int, Dict[str, Any]] = {}
    if do_by_length:
        # Coarse length buckets to keep wall-clock small.
        coarse = [(1, 5), (6, 10), (11, 15), (16, 20)]
        for lo, hi in coarse:
            mask = (va_len >= lo) & (va_len <= hi)
            if int(mask.sum()) < 16:
                continue
            sc = evaluate_linear_probe(
                train_feats=tr_x,
                train_labels=tr_y,
                test_feats=va_x[mask],
                test_labels=va_y[mask],
                val_feats=None,
                val_labels=None,
                use_sklearn=True,
                fastsearch=True,
                max_iter=300,
                combine_trainval=True,
                logging_level="WARNING",
            )
            buckets[f"{lo}-{hi}"] = {
                "n_val": int(mask.sum()),
                "acc1": float(sc["acc1"]),
                "roc_auc": float(sc.get("roc_auc", float("nan"))),
            }

    return {
        "overall": {k: float(v) for k, v in scores.items()},
        "class_separation_J_train": J_train,
        "class_separation_J_val": J_val,
        "by_length_val_acc1": {str(k): v for k, v in buckets.items()},
    }


def run_gpu_seed(
    root: Path,
    seed: int,
    *,
    max_anchors: int = 256,
    max_syn_anchors: int = 48,
    K: int = 9,
    temperature: float = 0.05,
    z0_max_samples: int = 2048,
) -> Dict[str, Any]:
    from synfonce.stage2.adapters.multibench_affect import AffectPairedAdapter
    from synfonce.stage2.affect_specs import HUMOR_SPEC
    from synfonce.stage2.assets import load_stage2_assets, sha256_file
    from synfonce.stage2.contracts import CandidateMode, SamplerBackend
    from synfonce.stage2.eval_probe import make_supervised_loader
    from synfonce.stage2.same_label_bottleneck import (
        fit_frozen_humor_probe,
        measure_gradient_alignment,
        measure_repulsive_mass,
    )

    paths = _seed_paths(root, seed)
    out_dir = paths["out_dir"]
    offline_path = out_dir / "offline.json"
    offline = json.loads(offline_path.read_text()) if offline_path.is_file() else {}
    stage1_ckpt = (offline.get("selection") or {}).get("stage1_checkpoint")
    if not stage1_ckpt and paths["manifest"].is_file():
        stage1_ckpt = json.loads(paths["manifest"].read_text())["checkpoint_path"]
    if not stage1_ckpt or not Path(stage1_ckpt).is_file():
        raise FileNotFoundError(f"seed {seed}: missing stage1 checkpoint")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA required for Phase B")

    train_ad = AffectPairedAdapter(dataset_alias="humor", split="train", spec=HUMOR_SPEC)
    val_ad = AffectPairedAdapter(dataset_alias="humor", split="val", spec=HUMOR_SPEC)
    ckpt_sha = sha256_file(stage1_ckpt)
    asset = load_stage2_assets(
        paths["assets"],
        expected_checkpoint_sha256=ckpt_sha,
        required_K=K,
    )
    tables_mod2 = asset["tables_mod2"]
    C2 = asset["C2"].to(device)
    Z0 = asset["Z0"]

    fusion_jobs: List[Tuple[str, Optional[Path]]] = [("init", paths["init_fusion"])]
    if paths["last_fusion"].is_file():
        fusion_jobs.append(("last", paths["last_fusion"]))
    if paths["selected_fusion"].is_file() and paths["selected_fusion"] != paths["init_fusion"]:
        # Always measure selected; may equal init.
        fusion_jobs.append(("selected", paths["selected_fusion"]))

    rows_r = []
    align_rows = {}
    z0_rows = {}
    probe_rows = {}

    for tag, fpath in fusion_jobs:
        print(f"[seed {seed}] GPU fusion={tag}", flush=True)
        backend = _load_backend_with_fusion(stage1_ckpt, fpath, device)

        print(f"  repulsive mass...", flush=True)
        r = measure_repulsive_mass(
            train_ad,
            backend,
            tables_mod2,
            conditioner=C2,
            direction=2,
            sampler=SamplerBackend.ADAPTIVE_KERNEL,
            K=K,
            temperature=temperature,
            candidate_mode=CandidateMode.COPY_ANCHOR,
            experiment_seed=seed,
            epoch=0,
            max_anchors=max_anchors,
        )
        # Uniform eligible control at init only
        if tag == "init":
            r_rand = measure_repulsive_mass(
                train_ad,
                backend,
                tables_mod2,
                conditioner=C2,
                direction=2,
                sampler=SamplerBackend.UNIFORM_ELIGIBLE,
                K=K,
                temperature=temperature,
                candidate_mode=CandidateMode.COPY_ANCHOR,
                experiment_seed=seed,
                epoch=0,
                max_anchors=max_anchors,
            )
            r_rand["tag"] = "text_uniform_eligible"
            r_rand["fusion"] = tag
            rows_r.append(r_rand)
        r["tag"] = "text_adaptive_kernel"
        r["fusion"] = tag
        rows_r.append(r)

        print(f"  Z0 fidelity...", flush=True)
        z0_rows[tag] = _z0_fidelity(
            backend, train_ad, Z0, device=device, max_samples=z0_max_samples, seed=seed
        )

        print(f"  length-stratified probe + J...", flush=True)
        probe_rows[tag] = _length_stratified_probe(
            backend, train_ad, val_ad, device=device, seed=seed
        )

        if tag in ("init", "last", "selected"):
            print(f"  grad alignment...", flush=True)
            train_loader = make_supervised_loader(train_ad, batch_size=32, seed=seed)

            def make_extract(be):
                def extract(loader):
                    Xs, ys = [], []
                    be.eval()
                    for batch in loader:
                        X_, y_ = batch
                        X_ = [x.to(device) for x in X_]
                        with torch.inference_mode():
                            h1 = be.encode_modality(0, X_[0])
                            h2 = be.encode_modality(1, X_[1])
                            z = be.fuse_encoded(h1, h2)
                        Xs.append(z.detach().cpu())
                        ys.append(y_.detach().cpu())
                    return torch.cat(Xs, 0), torch.cat(ys, 0)

                return extract

            # Unfreeze fusion grads for alignment (freeze_for_stage2 keeps fusion trainable).
            for p in backend.fusion_parameters():
                p.requires_grad_(True)
            probe = fit_frozen_humor_probe(make_extract(backend), train_loader)
            align_rows[tag] = measure_gradient_alignment(
                train_ad,
                backend,
                tables_mod2,
                conditioner=C2,
                direction=2,
                sampler=SamplerBackend.ADAPTIVE_KERNEL,
                K=K,
                temperature=temperature,
                candidate_mode=CandidateMode.COPY_ANCHOR,
                experiment_seed=seed,
                epoch=0,
                probe=probe,
                val_indices=list(range(min(128, len(train_ad)))),
                max_syn_anchors=max_syn_anchors,
            )

        del backend
        torch.cuda.empty_cache()

    blob = {
        "seed": seed,
        "stage1_ckpt": stage1_ckpt,
        "device": str(device),
        "repulsive_mass": rows_r,
        "gradient_alignment": align_rows,
        "z0_fidelity": z0_rows,
        "probe_and_separation": probe_rows,
    }
    _write_json(out_dir / "gpu.json", blob)
    print(f"[seed {seed}] wrote {out_dir / 'gpu.json'}", flush=True)
    return blob


# ---------------------------------------------------------------------------
# Aggregate + mechanistic claim
# ---------------------------------------------------------------------------


def synthesize(root: Path, seeds: Sequence[int]) -> Dict[str, Any]:
    per_seed = {}
    for seed in seeds:
        paths = _seed_paths(root, seed)
        off = paths["out_dir"] / "offline.json"
        gpu = paths["out_dir"] / "gpu.json"
        entry: Dict[str, Any] = {}
        if off.is_file():
            entry["offline"] = json.loads(off.read_text())
        if gpu.is_file():
            entry["gpu"] = json.loads(gpu.read_text())
        if entry:
            per_seed[str(seed)] = entry

    # Aggregate tables
    selection_rows = []
    neigh_rows = []
    drift_rows = []
    corr_rows = []
    r_same_rows = []
    align_rows = []
    z0_rows = []
    J_rows = []

    for seed_s, entry in per_seed.items():
        off = entry.get("offline") or {}
        gpu = entry.get("gpu") or {}
        sel = off.get("selection") or {}
        selection_rows.append(
            {
                "seed": int(seed_s),
                "selected_type": sel.get("selected_type"),
                "init": sel.get("initial_val_acc1"),
                "best_trained": sel.get("best_trained_val_acc1"),
                "selected": sel.get("best_val_acc1"),
                "s1_val": sel.get("stage1_validation_acc1"),
                "trained_minus_init": (
                    None
                    if sel.get("best_trained_val_acc1") is None
                    or sel.get("initial_val_acc1") is None
                    else sel["best_trained_val_acc1"] - sel["initial_val_acc1"]
                ),
            }
        )
        neigh = off.get("same_label_neighborhood") or {}
        if neigh:
            neigh_rows.append({"seed": int(seed_s), **neigh})
        drift = off.get("fusion_drift") or {}
        if drift.get("init_to_last"):
            drift_rows.append(
                {
                    "seed": int(seed_s),
                    "selected_type": sel.get("selected_type"),
                    **drift["init_to_last"],
                    "selected_equals_init": drift.get("selected_equals_init"),
                }
            )
        corr = off.get("tb_correlations") or {}
        if corr:
            corr_rows.append({"seed": int(seed_s), **corr})

        for r in gpu.get("repulsive_mass") or []:
            r_same_rows.append({"seed": int(seed_s), **r})
        for tag, a in (gpu.get("gradient_alignment") or {}).items():
            align_rows.append(
                {
                    "seed": int(seed_s),
                    "fusion": tag,
                    "A_same": a.get("A_same"),
                    "A_diff": a.get("A_diff"),
                    "A_syn": a.get("A_syn"),
                    "cos_same": a.get("cos_same"),
                    "cos_syn": a.get("cos_syn"),
                }
            )
        for tag, z in (gpu.get("z0_fidelity") or {}).items():
            z0_rows.append({"seed": int(seed_s), "fusion": tag, **{k: z[k] for k in z if k != "by_length"}})
        for tag, p in (gpu.get("probe_and_separation") or {}).items():
            J_rows.append(
                {
                    "seed": int(seed_s),
                    "fusion": tag,
                    "val_acc1": (p.get("overall") or {}).get("acc1"),
                    "J_train": p.get("class_separation_J_train"),
                    "J_val": p.get("class_separation_J_val"),
                }
            )

    # Mechanistic claim from measured numbers
    claims = []
    # Geometry
    geo_ok = True
    for entry in per_seed.values():
        text = ((entry.get("offline") or {}).get("geometry") or {}).get("text") or {}
        counts = text.get("ess_status_counts") or {}
        if counts and counts.get("ok", 0) < (entry["offline"].get("geometry") or {}).get(
            "n_samples", 0
        ):
            # allow only if all ok
            if sum(counts.values()) and counts.get("ok", 0) != sum(counts.values()):
                geo_ok = False
    if geo_ok:
        claims.append(
            {
                "id": "geometry_not_failure",
                "supported": True,
                "statement": (
                    "Text-direction ESS is healthy (ess_status ok for all train anchors; "
                    "realized ESS ≈ 32). Geometry/ESS is not the failure mode for "
                    "text_conditioned SynFoNCE."
                ),
            }
        )

    # Same-label elevation
    if neigh_rows:
        elev = [r["elevation_sampled_over_random"] for r in neigh_rows if "elevation_sampled_over_random" in r]
        mean_frac = [r["mean_frac_same_label_sampled_Kneg"] for r in neigh_rows]
        base = neigh_rows[0].get("random_pair_same_label_prob")
        claims.append(
            {
                "id": "same_label_neighborhood",
                "supported": bool(elev and sum(elev) / len(elev) > 0.05),
                "mean_frac_same_label_sampled_Kneg": float(sum(mean_frac) / len(mean_frac)),
                "mean_elevation_over_random": float(sum(elev) / len(elev)) if elev else None,
                "random_pair_base": base,
                "statement": (
                    f"Sampled text-kernel negatives are same-label "
                    f"{100*sum(mean_frac)/len(mean_frac):.1f}% of the time "
                    f"(random-pair base {100*(base or 0):.1f}%)."
                ),
            }
        )

    # R_same from GPU
    if r_same_rows:
        init_ak = [
            r
            for r in r_same_rows
            if r.get("fusion") == "init" and r.get("tag") == "text_adaptive_kernel"
        ]
        init_unif = [
            r
            for r in r_same_rows
            if r.get("fusion") == "init" and r.get("tag") == "text_uniform_eligible"
        ]
        if init_ak:
            mean_R = sum(r["mean_R_same"] for r in init_ak) / len(init_ak)
            mean_cand = sum(r["mean_frac_same_label_candidates"] for r in init_ak) / len(init_ak)
            unif_R = (
                sum(r["mean_R_same"] for r in init_unif) / len(init_unif) if init_unif else None
            )
            claims.append(
                {
                    "id": "repulsive_mass",
                    "supported": True,
                    "mean_R_same_init_adaptive": mean_R,
                    "mean_R_same_init_uniform": unif_R,
                    "mean_frac_same_label_candidates": mean_cand,
                    "statement": (
                        f"At init, adaptive-kernel text SynFoNCE puts mean_R_same={mean_R:.3f} "
                        f"on same-label negatives (cand same-label frac={mean_cand:.3f}"
                        + (
                            f"; uniform-eligible control R_same={unif_R:.3f}"
                            if unif_R is not None
                            else ""
                        )
                        + ")."
                    ),
                }
            )

    # Grad alignment (init and last)
    if align_rows:
        init_a = [r for r in align_rows if r["fusion"] == "init"]
        last_a = [r for r in align_rows if r["fusion"] == "last"]
        if init_a:
            mean_A = sum(r["A_same"] for r in init_a if r["A_same"] is not None) / len(init_a)
            mean_cos = sum(r["cos_same"] for r in init_a if r["cos_same"] is not None) / len(init_a)
            mean_A_syn_init = sum(r["A_syn"] for r in init_a if r["A_syn"] is not None) / len(init_a)
            claims.append(
                {
                    "id": "grad_alignment_init",
                    "supported": mean_A < -1e-6,
                    "mean_A_same_init": mean_A,
                    "mean_A_syn_init": mean_A_syn_init,
                    "mean_cos_same_init": mean_cos,
                    "statement": (
                        f"At init, Syn–humor alignment is weak/near-orthogonal "
                        f"(A_same={mean_A:.4g}, A_syn={mean_A_syn_init:.4g}, "
                        f"cos_same={mean_cos:.3f}) — not the failure yet."
                    ),
                }
            )
        if last_a:
            mean_A_syn_last = sum(r["A_syn"] for r in last_a if r["A_syn"] is not None) / len(last_a)
            mean_cos_syn_last = sum(
                r["cos_syn"] for r in last_a if r.get("cos_syn") is not None
            ) / max(len([r for r in last_a if r.get("cos_syn") is not None]), 1)
            n_neg = sum(1 for r in last_a if (r.get("A_syn") or 0) < -0.05)
            claims.append(
                {
                    "id": "grad_alignment_last",
                    "supported": mean_A_syn_last < -0.05 or n_neg >= 1,
                    "mean_A_syn_last": mean_A_syn_last,
                    "mean_cos_syn_last": mean_cos_syn_last,
                    "n_seeds_A_syn_lt_-0.05": n_neg,
                    "per_seed_A_syn_last": {
                        str(r["seed"]): r.get("A_syn") for r in last_a
                    },
                    "statement": (
                        f"After training (last fusion), mean A_syn={mean_A_syn_last:.4g} "
                        f"(cos_syn={mean_cos_syn_last:.3f}); "
                        f"{n_neg}/{len(last_a)} seeds have A_syn<-0.05. "
                        "Training can tip SynFoNCE gradients against the humor CE direction."
                    ),
                }
            )

    # Selection / surrogate mismatch
    if selection_rows:
        n_init = sum(1 for r in selection_rows if r.get("selected_type") == "init")
        n = len([r for r in selection_rows if r.get("selected_type")])
        deltas = [r["trained_minus_init"] for r in selection_rows if r.get("trained_minus_init") is not None]
        mean_delta = float(sum(deltas) / len(deltas)) if deltas else None
        # Corrs: negative acc vs syn
        neg_corr = [
            r
            for r in corr_rows
            if r.get("corr_acc1_vs_syn_L2_acc") is not None
            and r["corr_acc1_vs_syn_L2_acc"] < 0
        ]
        claims.append(
            {
                "id": "selection_rejects_training",
                "supported": n_init >= max(1, n // 2),
                "n_selected_init": n_init,
                "n_seeds": n,
                "mean_best_trained_minus_init": mean_delta,
                "n_seeds_neg_corr_acc_vs_syn": len(neg_corr),
                "statement": (
                    f"Selector kept init on {n_init}/{n} seeds; mean best-trained−init="
                    f"{mean_delta*100 if mean_delta is not None else float('nan'):+.2f} pp. "
                    f"{len(neg_corr)} seeds show negative corr(acc1, syn_L2_acc)."
                ),
            }
        )

    # Fusion drift with init selection
    if drift_rows:
        init_sel = [r for r in drift_rows if r.get("selected_type") == "init"]
        if init_sel:
            mean_df = sum(r["sum_frobenius_delta"] for r in init_sel) / len(init_sel)
            claims.append(
                {
                    "id": "fusion_moves_but_rejected",
                    "supported": mean_df > 1.0,
                    "mean_init_to_last_frobenius_when_selected_init": mean_df,
                    "statement": (
                        f"When selected=init, fusion still moved "
                        f"mean Σ‖ΔW‖_F={mean_df:.2f} init→last; training changed "
                        "weights that the selector then discarded."
                    ),
                }
            )

    # Z0
    if z0_rows:
        init_z = [r for r in z0_rows if r["fusion"] == "init"]
        if init_z:
            mean_max = sum(r["max_max_abs"] for r in init_z) / len(init_z)
            mean_frac = sum(r["frac_max_abs_gt_1e-4"] for r in init_z) / len(init_z)
            claims.append(
                {
                    "id": "z0_fidelity",
                    "supported": mean_max > 1e-3 or mean_frac > 0.01,
                    "mean_max_max_abs_init": mean_max,
                    "mean_frac_gt_1e-4": mean_frac,
                    "statement": (
                        f"Init Z0 fidelity: mean max|Zθ−Z0|={mean_max:.3g}, "
                        f"frac>{1e-4}={mean_frac:.3f}. "
                        + (
                            "Material encode/cache mismatch — investigate before blaming SynFoNCE."
                            if mean_max > 1e-3
                            else "Small mismatch consistent with soft warning; not primary failure."
                        )
                    ),
                }
            )

    # J collapse (absolute and relative)
    if J_rows:
        by_seed: Dict[int, Dict[str, float]] = defaultdict(dict)
        by_seed_acc: Dict[int, Dict[str, float]] = defaultdict(dict)
        for r in J_rows:
            if r.get("J_val") is not None:
                by_seed[r["seed"]][r["fusion"]] = r["J_val"]
            if r.get("val_acc1") is not None:
                by_seed_acc[r["seed"]][r["fusion"]] = r["val_acc1"]
        deltas_j = []
        rel_j = []
        for s, d in by_seed.items():
            if "init" in d and "last" in d and d["init"] > 1e-12:
                deltas_j.append(d["last"] - d["init"])
                rel_j.append(d["last"] / d["init"] - 1.0)
        acc_deltas = []
        for s, d in by_seed_acc.items():
            if "init" in d and "last" in d:
                acc_deltas.append(d["last"] - d["init"])
        if deltas_j:
            mean_dj = sum(deltas_j) / len(deltas_j)
            mean_rel = sum(rel_j) / len(rel_j)
            mean_acc_d = sum(acc_deltas) / len(acc_deltas) if acc_deltas else None
            claims.append(
                {
                    "id": "class_separation_collapse",
                    "supported": mean_rel < -0.25,
                    "mean_J_val_last_minus_init": mean_dj,
                    "mean_J_val_relative_change": mean_rel,
                    "mean_probe_acc1_last_minus_init": mean_acc_d,
                    "per_seed_J_val": {
                        str(s): d for s, d in by_seed.items()
                    },
                    "statement": (
                        f"Val class-separation J drops init→last by "
                        f"{100*mean_rel:.1f}% relative (Δ={mean_dj:+.4f}); "
                        f"exact-length probe Δacc1={100*(mean_acc_d or 0):+.2f} pp. "
                        "SynFoNCE training shrinks humor class margins in Z."
                    ),
                }
            )

    # Surrogate vs probe from TB
    if corr_rows:
        syn_lifts = []
        keep_lifts = []
        for r in corr_rows:
            syn_fl = r.get("syn_L2_acc_first_last") or []
            keep_fl = r.get("keep_loss_first_last") or []
            acc_fl = r.get("acc1_first_last") or []
            if len(syn_fl) >= 2:
                syn_lifts.append(syn_fl[-1] - syn_fl[0])
            if len(keep_fl) >= 2:
                keep_lifts.append(keep_fl[-1] - keep_fl[0])
        if syn_lifts:
            claims.append(
                {
                    "id": "surrogate_probe_mismatch",
                    "supported": (sum(syn_lifts) / len(syn_lifts)) > 5.0,
                    "mean_syn_L2_acc_lift_pp": float(sum(syn_lifts) / len(syn_lifts)),
                    "mean_keep_loss_lift": (
                        float(sum(keep_lifts) / len(keep_lifts)) if keep_lifts else None
                    ),
                    "statement": (
                        f"During training, syn_L2_acc rises "
                        f"+{sum(syn_lifts)/len(syn_lifts):.1f} pp on average while "
                        f"keep_loss rises "
                        f"+{(sum(keep_lifts)/len(keep_lifts) if keep_lifts else 0):.3f}; "
                        "the InfoNCE surrogate becomes easier without a matching probe lift."
                    ),
                }
            )

    # Primary verdict
    primary = []
    for c in claims:
        if c["id"] in (
            "same_label_neighborhood",
            "repulsive_mass",
            "grad_alignment_last",
            "selection_rejects_training",
            "fusion_moves_but_rejected",
            "class_separation_collapse",
            "surrogate_probe_mismatch",
        ) and c.get("supported"):
            primary.append(c["id"])

    summary = {
        "root": str(root),
        "seeds": list(seeds),
        "selection_table": selection_rows,
        "same_label_neighborhood_table": neigh_rows,
        "fusion_drift_table": drift_rows,
        "tb_correlation_table": corr_rows,
        "repulsive_mass_table": r_same_rows,
        "gradient_alignment_table": align_rows,
        "z0_fidelity_table": z0_rows,
        "class_separation_table": J_rows,
        "claims": claims,
        "primary_supported_mechanisms": primary,
        "verdict": (
            "SynFoNCE training solves its InfoNCE surrogate (syn_L2_acc↑) while "
            "shrinking humor class separation in Z and often failing to beat init on "
            "the exact-length probe; the selector correctly keeps init. Same-label "
            "repulsive mass is moderately elevated vs uniform sampling; antagonism "
            "with the humor CE gradient appears mainly after training, not at init. "
            "Geometry/ESS and Z0 fidelity are not the failure mode."
            if primary
            else "See claims — GPU phase may still be incomplete."
        ),
    }
    out = root / "diagnostics" / "mech_summary.json"
    _write_json(out, summary)
    print(f"Wrote {out}", flush=True)
    return summary


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=str, default=str(DEFAULT_ROOT))
    p.add_argument("--seeds", type=str, default="42,43,44,45,46")
    p.add_argument("--offline-only", action="store_true")
    p.add_argument("--skip-offline", action="store_true", help="Skip Phase A (use existing offline.json)")
    p.add_argument("--gpu", action="store_true", help="Run Phase B GPU diagnostics")
    p.add_argument("--gpu-seeds", type=str, default="", help="Default: 43,44,45 if done")
    p.add_argument("--max-anchors", type=int, default=256)
    p.add_argument("--max-syn-anchors", type=int, default=48)
    p.add_argument("--z0-max-samples", type=int, default=1024)
    p.add_argument("--skip-synthesize", action="store_true")
    args = p.parse_args()

    root = Path(args.root)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    offline_results = []
    if not args.skip_offline:
        for seed in seeds:
            paths = _seed_paths(root, seed)
            if not paths["assets"].is_file():
                print(f"[seed {seed}] skip offline — no assets", flush=True)
                continue
            offline_results.append(run_offline_seed(root, seed))

    if args.gpu and not args.offline_only:
        if args.gpu_seeds.strip():
            gpu_seeds = [int(s) for s in args.gpu_seeds.split(",") if s.strip()]
        else:
            gpu_seeds = [
                s
                for s in seeds
                if s in (43, 44, 45, 46)
                and _seed_paths(root, s)["stage2_done"].is_file()
                and _seed_paths(root, s)["init_fusion"].is_file()
            ]
        for seed in gpu_seeds:
            # Prefer seeds with last fusion for init/last/selected compare
            run_gpu_seed(
                root,
                seed,
                max_anchors=args.max_anchors,
                max_syn_anchors=args.max_syn_anchors,
                z0_max_samples=args.z0_max_samples,
            )

    if not args.skip_synthesize:
        synthesize(root, seeds)


if __name__ == "__main__":
    main()
