#!/usr/bin/env python3
"""Why does unmasked padding change MUSTARD probe scores so much?

Hypotheses tested (seed-42 stage-one ckpt, init fusion):

H1 Length–label correlation: sarcasm rates differ by sequence length, so
   pad-contaminated features that leak length improve/hurt the probe.
H2 Length-heterogeneous accuracy: short sequences are helped/hurt more by
   padding than long ones (aggregation / co-batching effect).
H3 Batch-invariance violation: Z(i) changes when co-batched with longer
   samples; magnitude grows as content length / batch_T shrinks.
H4 Pad fraction as a spurious feature: amount of pad (or length) is
   linearly predictive of the label / of the probe margin.
H5 Masking pads closes the gap: same padded batches with a correct
   key_padding_mask recover exact-length-like scores.
H6 Fixed global pad vs max-in-batch: pad-to-50 for everyone vs pad-to-
   batch-max, both unmasked.

Also reports how stage-one SSL collate pads (same MultiBench path).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

_INF = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_INF))


def _probe(tr, tr_y, te, te_y, *, fastsearch: bool = True) -> Dict[str, float]:
    from evaluation.linear_probe import evaluate_linear_probe

    scores = evaluate_linear_probe(
        train_feats=tr,
        train_labels=tr_y,
        test_feats=te,
        test_labels=te_y,
        val_feats=None,
        val_labels=None,
        use_sklearn=False,
        fastsearch=fastsearch,
        max_iter=100,
        combine_trainval=True,
        logging_level="WARNING",
    )
    return {k: float(v) for k, v in scores.items()}


def _length_buckets(L: int) -> str:
    if L <= 5:
        return "1-5"
    if L <= 10:
        return "6-10"
    if L <= 20:
        return "11-20"
    if L <= 30:
        return "21-30"
    return "31+"


class AffectIndexDataset(Dataset):
    """Thin wrapper: yields (vision, text, label, length, index)."""

    def __init__(self, adapter) -> None:
        self.adapter = adapter

    def __len__(self) -> int:
        return len(self.adapter)

    def __getitem__(self, i: int):
        v, t = self.adapter.load_unaugmented(i)
        y = int(self.adapter._labels[i])
        L = int(self.adapter.sequence_length(i))
        return v, t, y, L, int(i)


def collate_padded(batch, *, max_seq_length: Optional[int] = None):
    vs = [torch.as_tensor(b[0], dtype=torch.float32) for b in batch]
    ts = [torch.as_tensor(b[1], dtype=torch.float32) for b in batch]
    ys = torch.tensor([b[2] for b in batch], dtype=torch.long)
    Ls = torch.tensor([b[3] for b in batch], dtype=torch.long)
    idxs = torch.tensor([b[4] for b in batch], dtype=torch.long)
    v = pad_sequence(vs, batch_first=True)
    t = pad_sequence(ts, batch_first=True)
    if max_seq_length is not None and v.shape[1] < max_seq_length:
        v = F.pad(v, (0, 0, 0, max_seq_length - v.shape[1]))
        t = F.pad(t, (0, 0, 0, max_seq_length - t.shape[1]))
    return v, t, ys, Ls, idxs


def collate_exact(batch):
    # All same length in an exact-length group.
    L0 = batch[0][3]
    assert all(b[3] == L0 for b in batch)
    v = torch.stack([torch.as_tensor(b[0], dtype=torch.float32) for b in batch])
    t = torch.stack([torch.as_tensor(b[1], dtype=torch.float32) for b in batch])
    ys = torch.tensor([b[2] for b in batch], dtype=torch.long)
    Ls = torch.tensor([b[3] for b in batch], dtype=torch.long)
    idxs = torch.tensor([b[4] for b in batch], dtype=torch.long)
    return v, t, ys, Ls, idxs


def _pad_mask_from_lengths(B: int, T: int, Ls: torch.Tensor, device) -> torch.Tensor:
    """True = pad (ignore)."""
    ar = torch.arange(T, device=device).unsqueeze(0).expand(B, T)
    return ar >= Ls.to(device).unsqueeze(1)


@torch.inference_mode()
def encode_fuse(
    module,
    v: torch.Tensor,
    t: torch.Tensor,
    *,
    Ls: Optional[torch.Tensor] = None,
    mask_pads: bool = False,
) -> torch.Tensor:
    """Fused Z. If mask_pads, install key_padding_mask from lengths."""
    device = next(module.parameters()).device
    v = v.to(device)
    t = t.to(device)
    if mask_pads:
        if Ls is None:
            raise ValueError("mask_pads requires lengths")
        B, T = v.shape[0], v.shape[1]
        m = _pad_mask_from_lengths(B, T, Ls, device)
        # InfFusion.forward builds all-False masks when encoder returns no mask.
        # Use encode_modality + fuse_encoded_unmasked to inject real masks.
        tok_v, _ = module.encoder.encode_modality(0, v, key_padding_mask=m)
        tok_t, _ = module.encoder.encode_modality(1, t, key_padding_mask=m)
        return module.encoder.fuse_encoded_unmasked(
            [tok_v, tok_t], key_padding_mask=[m, m]
        )
    # Stage-one path: encoder(X) invents all-False masks → pads attend.
    z, _ = module.encoder([v, t])
    return z


def extract_all(
    module,
    loader: DataLoader,
    *,
    mask_pads: bool,
    feat_device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    Zs, ys, Ls, idxs = [], [], [], []
    for batch in loader:
        v, t, y, L, ix = batch
        z = encode_fuse(module, v, t, Ls=L, mask_pads=mask_pads)
        Zs.append(z.detach().to(feat_device))
        ys.append(y.to(feat_device))
        Ls.append(L.to(feat_device))
        idxs.append(ix.to(feat_device))
    return (
        torch.cat(Zs, 0),
        torch.cat(ys, 0),
        torch.cat(Ls, 0),
        torch.cat(idxs, 0),
    )


def reorder_by_index(
    Z: torch.Tensor, y: torch.Tensor, L: torch.Tensor, idx: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    order = torch.argsort(idx)
    return Z[order], y[order], L[order]


def acc_by_bucket(
    Z_train, y_train, Z_eval, y_eval, L_eval, *, fastsearch: bool
) -> Dict[str, Any]:
    from evaluation.linear_probe import train_linear_probe

    # Fit once on train (same holdout protocol as evaluate_linear_probe).
    # Reuse evaluate_linear_probe for overall, then per-bucket accuracy with
    # the same classifier by refitting via evaluate_linear_probe on subsets
    # for reporting (simpler: predict with a single fit).
    from evaluation.linear_probe import evaluate_linear_probe
    from sklearn.model_selection import StratifiedShuffleSplit

    # Manual fit matching evaluate_linear_probe's holdout + cost search.
    device = Z_train.device
    train_idx, val_idx = next(
        StratifiedShuffleSplit(train_size=0.6, random_state=48).split(
            np.ones((len(Z_train), 1)), y_train.cpu().numpy()
        )
    )
    clf = train_linear_probe(
        Z_train[train_idx],
        y_train[train_idx],
        Z_train[val_idx],
        y_train[val_idx],
        use_mean_accuracy=True,
        max_iter=100,
        combine_trainval=True,
        use_sklearn=False,
        multilabel=False,
        fastsearch=fastsearch,
    )
    with torch.inference_mode():
        if hasattr(clf, "predict_proba"):
            probs = clf.predict_proba(Z_eval)
            if not torch.is_tensor(probs):
                probs = torch.as_tensor(probs, device=device)
            else:
                probs = probs.to(device)
            pred = probs.argmax(dim=-1)
        else:
            pred = torch.as_tensor(clf.predict(Z_eval.cpu().numpy()), device=device)
    y_eval = y_eval.to(device)
    L_eval = L_eval.to(device)
    overall = float((pred == y_eval).float().mean().item())
    buckets: Dict[str, Any] = {}
    for name in ["1-5", "6-10", "11-20", "21-30", "31+"]:
        mask = torch.tensor(
            [_length_buckets(int(L_eval[i])) == name for i in range(len(L_eval))],
            device=device,
        )
        n = int(mask.sum().item())
        if n == 0:
            continue
        acc = float((pred[mask] == y_eval[mask]).float().mean().item())
        pos_rate = float(y_eval[mask].float().mean().item())
        buckets[name] = {"n": n, "acc": acc, "pos_rate": pos_rate}
    return {"overall_acc": overall, "buckets": buckets}


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    if a.std() < 1e-12 or b.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--stage1-ckpt",
        type=str,
        default=(
            "/home/janerik/runs/infmasking_multibench_affective_baseline/"
            "InfMasking/sarcasm/seed_42/logs/version_1/checkpoints/"
            "epoch=08-acc1=0.6533.ckpt"
        ),
    )
    p.add_argument(
        "--out",
        type=str,
        default=(
            "/home/janerik/runs/synfonce_stage2_mustard/seed_42/diagnostics/"
            "padding_mechanism_diag.json"
        ),
    )
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--fastsearch", action="store_true", default=True)
    p.add_argument("--no-fastsearch", action="store_true", default=False)
    args = p.parse_args()
    fastsearch = not args.no_fastsearch

    from synfonce.stage2.affect_specs import SARCASM_SPEC
    from synfonce.stage2.affect_stage1 import load_affect_stage1_checkpoint
    from synfonce.stage2.adapters.multibench_affect import AffectPairedAdapter

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device} fastsearch={fastsearch}", flush=True)

    loaded = load_affect_stage1_checkpoint(args.stage1_ckpt, SARCASM_SPEC, strict=True)
    module = loaded["module"]
    module.to(device)
    module.eval()

    train_ad = AffectPairedAdapter(dataset_alias="sarcasm", split="train", spec=SARCASM_SPEC)
    val_ad = AffectPairedAdapter(dataset_alias="sarcasm", split="val", spec=SARCASM_SPEC)
    print(f"n_train={len(train_ad)} n_val={len(val_ad)}", flush=True)

    # ---------- H1: length–label correlation ----------
    def length_label_stats(adapter, split: str) -> Dict[str, Any]:
        Ls = np.array([adapter.sequence_length(i) for i in range(len(adapter))])
        ys = np.array([int(adapter._labels[i]) for i in range(len(adapter))])
        buckets = {}
        for name in ["1-5", "6-10", "11-20", "21-30", "31+"]:
            m = np.array([_length_buckets(int(L)) == name for L in Ls])
            if m.sum() == 0:
                continue
            buckets[name] = {
                "n": int(m.sum()),
                "pos_rate": float(ys[m].mean()),
                "mean_L": float(Ls[m].mean()),
            }
        return {
            "split": split,
            "pearson_L_y": pearson(Ls.astype(np.float64), ys.astype(np.float64)),
            "mean_L_pos": float(Ls[ys == 1].mean()) if (ys == 1).any() else None,
            "mean_L_neg": float(Ls[ys == 0].mean()) if (ys == 0).any() else None,
            "buckets": buckets,
        }

    h1 = {
        "train": length_label_stats(train_ad, "train"),
        "val": length_label_stats(val_ad, "val"),
    }
    print("H1 length-label pearson train/val:", h1["train"]["pearson_L_y"], h1["val"]["pearson_L_y"], flush=True)

    # ---------- Loaders ----------
    train_ds = AffectIndexDataset(train_ad)
    val_ds = AffectIndexDataset(val_ad)

    g = torch.Generator().manual_seed(42)
    padded_train = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        generator=g,
        collate_fn=lambda b: collate_padded(b),
        num_workers=0,
    )
    padded_val = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=lambda b: collate_padded(b),
        num_workers=0,
    )
    fixed50_train = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(42),
        collate_fn=lambda b: collate_padded(b, max_seq_length=50),
        num_workers=0,
    )
    fixed50_val = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=lambda b: collate_padded(b, max_seq_length=50),
        num_workers=0,
    )

    # Exact-length: group by L, batch within groups.
    def make_exact_loader(adapter, ds, *, shuffle: bool, seed: int) -> DataLoader:
        groups: Dict[int, List[int]] = defaultdict(list)
        for i in range(len(adapter)):
            groups[adapter.sequence_length(i)].append(i)
        # Flatten into a list of indices with group-contiguous order; use
        # a batch_sampler that yields exact-length batches.
        from synfonce.stage2.eval_probe import ExactLengthBatchSampler

        # Adapt: ExactLengthBatchSampler expects AffectPairedAdapter API.
        sampler = ExactLengthBatchSampler(
            adapter, args.batch_size, shuffle=shuffle, seed=seed
        )

        class _Wrap(Dataset):
            def __len__(self):
                return len(ds)

            def __getitem__(self, i):
                return ds[i]

        return DataLoader(
            _Wrap(),
            batch_sampler=sampler,
            collate_fn=collate_exact,
            num_workers=0,
        )

    exact_train = make_exact_loader(train_ad, train_ds, shuffle=False, seed=42)
    exact_val = make_exact_loader(val_ad, val_ds, shuffle=False, seed=43)

    feat_cpu = torch.device("cpu")

    protocols = {}

    def run_protocol(name: str, tr_loader, va_loader, *, mask_pads: bool) -> Dict[str, Any]:
        print(f"\n=== protocol {name} mask_pads={mask_pads} ===", flush=True)
        Ztr, ytr, Ltr, itr = extract_all(
            module, tr_loader, mask_pads=mask_pads, feat_device=feat_cpu
        )
        Zva, yva, Lva, iva = extract_all(
            module, va_loader, mask_pads=mask_pads, feat_device=feat_cpu
        )
        # Align by index for fair sample-level comparisons later.
        Ztr, ytr, Ltr = reorder_by_index(Ztr, ytr, Ltr, itr)
        Zva, yva, Lva = reorder_by_index(Zva, yva, Lva, iva)
        overall = _probe(Ztr, ytr, Zva, yva, fastsearch=fastsearch)
        by_len = acc_by_bucket(Ztr, ytr, Zva, yva, Lva, fastsearch=fastsearch)
        print(f"  val_acc1={overall['acc1']:.4f} by_len overall={by_len['overall_acc']:.4f}", flush=True)
        for bk, st in by_len["buckets"].items():
            print(f"    {bk}: n={st['n']} acc={st['acc']:.3f} pos={st['pos_rate']:.3f}", flush=True)
        return {
            "val_probe": overall,
            "acc_by_length": by_len,
            "Z_val": Zva,  # kept in memory for H3/H4; stripped before JSON
            "y_val": yva,
            "L_val": Lva,
            "Z_train": Ztr,
            "y_train": ytr,
            "L_train": Ltr,
        }

    protocols["exact_length_no_pad"] = run_protocol(
        "exact_length_no_pad", exact_train, exact_val, mask_pads=False
    )
    protocols["padded_batchmax_unmasked"] = run_protocol(
        "padded_batchmax_unmasked", padded_train, padded_val, mask_pads=False
    )
    protocols["padded_batchmax_masked"] = run_protocol(
        "padded_batchmax_masked", padded_train, padded_val, mask_pads=True
    )
    protocols["padded_fixed50_unmasked"] = run_protocol(
        "padded_fixed50_unmasked", fixed50_train, fixed50_val, mask_pads=False
    )
    protocols["padded_fixed50_masked"] = run_protocol(
        "padded_fixed50_masked", fixed50_train, fixed50_val, mask_pads=True
    )

    # ---------- H3: batch-invariance violation by length ----------
    print("\n=== H3 batch-invariance (solo vs co-batched with longest) ===", flush=True)
    # Take up to 64 val samples spanning lengths. For each, encode alone and
    # encode in a batch padded to a long partner (or fixed T=50 with others).
    val_indices = list(range(len(val_ad)))
    # Stratify pick ~12 per bucket.
    by_b: Dict[str, List[int]] = defaultdict(list)
    for i in val_indices:
        by_b[_length_buckets(val_ad.sequence_length(i))].append(i)
    pick: List[int] = []
    for name in ["1-5", "6-10", "11-20", "21-30", "31+"]:
        pick.extend(by_b[name][:12])

    # Longest val sample as pad-forcing partner.
    longest = max(val_indices, key=lambda i: val_ad.sequence_length(i))
    L_long = val_ad.sequence_length(longest)
    v_long, t_long = val_ad.load_unaugmented(longest)
    v_long_t = torch.as_tensor(v_long, dtype=torch.float32)
    t_long_t = torch.as_tensor(t_long, dtype=torch.float32)

    inv_rows = []
    for i in pick:
        v, t = val_ad.load_unaugmented(i)
        L = val_ad.sequence_length(i)
        v_i = torch.as_tensor(v, dtype=torch.float32)
        t_i = torch.as_tensor(t, dtype=torch.float32)
        # Solo exact
        z_solo = encode_fuse(
            module, v_i.unsqueeze(0), t_i.unsqueeze(0), Ls=torch.tensor([L]), mask_pads=False
        )[0].cpu()
        # Co-batch with longest: pad_sequence both
        v_pad = pad_sequence([v_i, v_long_t], batch_first=True)
        t_pad = pad_sequence([t_i, t_long_t], batch_first=True)
        z_co = encode_fuse(
            module,
            v_pad,
            t_pad,
            Ls=torch.tensor([L, L_long]),
            mask_pads=False,
        )[0].cpu()
        z_co_masked = encode_fuse(
            module,
            v_pad,
            t_pad,
            Ls=torch.tensor([L, L_long]),
            mask_pads=True,
        )[0].cpu()
        # Also solo padded to L_long with zeros (no partner content)
        if L < L_long:
            v_sp = F.pad(v_i, (0, 0, 0, L_long - L)).unsqueeze(0)
            t_sp = F.pad(t_i, (0, 0, 0, L_long - L)).unsqueeze(0)
        else:
            v_sp, t_sp = v_i.unsqueeze(0), t_i.unsqueeze(0)
        z_selfpad = encode_fuse(
            module, v_sp, t_sp, Ls=torch.tensor([L]), mask_pads=False
        )[0].cpu()
        z_selfpad_masked = encode_fuse(
            module, v_sp, t_sp, Ls=torch.tensor([L]), mask_pads=True
        )[0].cpu()

        def _dist(a, b):
            return {
                "l2": float(torch.norm(a - b).item()),
                "cos": float(F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item()),
            }

        inv_rows.append(
            {
                "index": i,
                "L": L,
                "bucket": _length_buckets(L),
                "pad_frac_vs_longest": 1.0 - L / float(L_long),
                "solo_vs_cobatch_unmasked": _dist(z_solo, z_co),
                "solo_vs_cobatch_masked": _dist(z_solo, z_co_masked),
                "solo_vs_selfpad_unmasked": _dist(z_solo, z_selfpad),
                "solo_vs_selfpad_masked": _dist(z_solo, z_selfpad_masked),
            }
        )

    # Aggregate by bucket
    h3_agg: Dict[str, Any] = {}
    for name in ["1-5", "6-10", "11-20", "21-30", "31+"]:
        rows = [r for r in inv_rows if r["bucket"] == name]
        if not rows:
            continue

        def mean_key(path):
            vals = [r[path]["l2"] for r in rows]
            coss = [r[path]["cos"] for r in rows]
            return {
                "mean_l2": float(np.mean(vals)),
                "mean_cos": float(np.mean(coss)),
                "n": len(rows),
            }

        h3_agg[name] = {
            "cobatch_unmasked": mean_key("solo_vs_cobatch_unmasked"),
            "cobatch_masked": mean_key("solo_vs_cobatch_masked"),
            "selfpad_unmasked": mean_key("solo_vs_selfpad_unmasked"),
            "selfpad_masked": mean_key("solo_vs_selfpad_masked"),
        }
        print(
            f"  {name}: cobatch_unmasked L2={h3_agg[name]['cobatch_unmasked']['mean_l2']:.4f} "
            f"cos={h3_agg[name]['cobatch_unmasked']['mean_cos']:.4f} | "
            f"selfpad_unmasked L2={h3_agg[name]['selfpad_unmasked']['mean_l2']:.4f}",
            flush=True,
        )

    # ---------- H4: pad/length as spurious feature ----------
    print("\n=== H4 length / pad-fraction as label predictors ===", flush=True)
    # On val: use length alone to predict label via threshold / logistic.
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, roc_auc_score

    def scalar_probe(train_x, train_y, val_x, val_y, name: str) -> Dict[str, float]:
        clf = LogisticRegression(max_iter=200)
        clf.fit(train_x.reshape(-1, 1), train_y)
        pred = clf.predict(val_x.reshape(-1, 1))
        proba = clf.predict_proba(val_x.reshape(-1, 1))[:, 1]
        out = {
            "acc": float(accuracy_score(val_y, pred)),
            "roc_auc": float(roc_auc_score(val_y, proba)),
            "coef": float(clf.coef_.ravel()[0]),
        }
        print(f"  {name}: acc={out['acc']:.3f} auc={out['roc_auc']:.3f} coef={out['coef']:.4f}", flush=True)
        return out

    Ltr = protocols["exact_length_no_pad"]["L_train"].numpy()
    ytr = protocols["exact_length_no_pad"]["y_train"].numpy()
    Lva = protocols["exact_length_no_pad"]["L_val"].numpy()
    yva = protocols["exact_length_no_pad"]["y_val"].numpy()
    # For padded batchmax, pad frac varies by batch — approximate with
    # pad_frac = 1 - L/50 as a sample-level surrogate of "how much pad room".
    h4 = {
        "length_alone": scalar_probe(Ltr, ytr, Lva, yva, "length"),
        "padfrac_to_50_alone": scalar_probe(
            1.0 - Ltr / 50.0, ytr, 1.0 - Lva / 50.0, yva, "padfrac_to_50"
        ),
    }
    # Does pad-induced feature shift align with label?
    Z_exact = protocols["exact_length_no_pad"]["Z_val"]
    Z_pad = protocols["padded_batchmax_unmasked"]["Z_val"]
    # indices already aligned 0..n-1
    delta = (Z_pad - Z_exact).numpy()
    # Project delta onto label via linear probe on train deltas.
    Z_exact_tr = protocols["exact_length_no_pad"]["Z_train"]
    Z_pad_tr = protocols["padded_batchmax_unmasked"]["Z_train"]
    dtr = (Z_pad_tr - Z_exact_tr).numpy()
    # Predict label from delta-Z alone
    clf = LogisticRegression(max_iter=500)
    clf.fit(dtr, ytr)
    pred = clf.predict(delta)
    proba = clf.predict_proba(delta)[:, 1]
    h4["deltaZ_pad_minus_exact_predicts_label"] = {
        "acc": float(accuracy_score(yva, pred)),
        "roc_auc": float(roc_auc_score(yva, proba)),
    }
    print(
        "  deltaZ(pad-exact) predicts label: "
        f"acc={h4['deltaZ_pad_minus_exact_predicts_label']['acc']:.3f} "
        f"auc={h4['deltaZ_pad_minus_exact_predicts_label']['roc_auc']:.3f}",
        flush=True,
    )
    # Mean ||delta Z|| by bucket
    h4["mean_deltaZ_l2_by_bucket"] = {}
    for name in ["1-5", "6-10", "11-20", "21-30", "31+"]:
        m = np.array([_length_buckets(int(L)) == name for L in Lva])
        if m.sum() == 0:
            continue
        h4["mean_deltaZ_l2_by_bucket"][name] = float(
            np.linalg.norm(delta[m], axis=1).mean()
        )

    # ---------- Protocol score table ----------
    score_table = {
        name: {
            "val_acc1": float(blob["val_probe"]["acc1"]),
            "acc_by_length": blob["acc_by_length"],
        }
        for name, blob in protocols.items()
    }

    # Strip heavy tensors
    for blob in protocols.values():
        for k in list(blob.keys()):
            if k.startswith("Z_") or k.startswith("y_") or k.startswith("L_"):
                del blob[k]

    # How stage-one SSL uses padding
    stage1_ssl_note = {
        "train_collate": "MultiBenchSSL.collate_fn_affect → pad_sequence to max-in-batch",
        "pad_value_in_transformer": None,
        "attention_to_pads_during_ssl": True,
        "implication": (
            "InfMasking stage-one SSL itself trains with unmasked pads, so fusion "
            "may learn to treat trailing zeros as a length / batch-context cue. "
            "Exact-length stage-two eval removes that cue."
        ),
    }

    # Decision summary
    gap_unmasked = (
        score_table["padded_batchmax_unmasked"]["val_acc1"]
        - score_table["exact_length_no_pad"]["val_acc1"]
    )
    gap_masked = (
        score_table["padded_batchmax_masked"]["val_acc1"]
        - score_table["exact_length_no_pad"]["val_acc1"]
    )
    decisions = {
        "H1_length_label_correlation": {
            "train_pearson": h1["train"]["pearson_L_y"],
            "val_pearson": h1["val"]["pearson_L_y"],
            "strong": abs(h1["train"]["pearson_L_y"]) >= 0.15
            or abs(h1["val"]["pearson_L_y"]) >= 0.15,
        },
        "H2_length_heterogeneous_acc_gap": {
            "note": "Compare padded_batchmax_unmasked vs exact per bucket",
            "padded_minus_exact_by_bucket": {},
        },
        "H3_batch_invariance_worse_for_short": {
            "short_cobatch_l2": h3_agg.get("1-5", {})
            .get("cobatch_unmasked", {})
            .get("mean_l2"),
            "long_cobatch_l2": h3_agg.get("31+", {})
            .get("cobatch_unmasked", {})
            .get("mean_l2"),
        },
        "H5_masking_closes_gap": {
            "gap_unmasked_minus_exact": gap_unmasked,
            "gap_masked_minus_exact": gap_masked,
            "masking_recovers_exact": abs(gap_masked) < 0.015,
        },
        "H6_fixed50_vs_batchmax": {
            "fixed50_unmasked": score_table["padded_fixed50_unmasked"]["val_acc1"],
            "batchmax_unmasked": score_table["padded_batchmax_unmasked"]["val_acc1"],
        },
    }
    for bk in ["1-5", "6-10", "11-20", "21-30", "31+"]:
        p_acc = (
            score_table["padded_batchmax_unmasked"]["acc_by_length"]["buckets"]
            .get(bk, {})
            .get("acc")
        )
        e_acc = (
            score_table["exact_length_no_pad"]["acc_by_length"]["buckets"]
            .get(bk, {})
            .get("acc")
        )
        if p_acc is not None and e_acc is not None:
            decisions["H2_length_heterogeneous_acc_gap"][
                "padded_minus_exact_by_bucket"
            ][bk] = float(p_acc - e_acc)

    out = {
        "benchmark": "MUSTARD",
        "seed": 42,
        "stage1_ckpt": args.stage1_ckpt,
        "fastsearch": fastsearch,
        "batch_size": args.batch_size,
        "H1_length_label": h1,
        "H3_invariance_by_bucket": h3_agg,
        "H3_invariance_rows_sample": inv_rows[:20],
        "H4_spurious_pad_features": h4,
        "protocol_scores": score_table,
        "decisions": decisions,
        "stage1_ssl_padding": stage1_ssl_note,
        "interpretation_template": (
            "If H5 (masking closes gap) is true, the effect is literally "
            "unmasked pad attention, not a different sample set. "
            "If H3 L2 is larger for short buckets, co-batching/aggregation "
            "is the mechanism. If H1 is strong and H4 deltaZ predicts labels, "
            "pads leak a useful length cue the probe exploits."
        ),
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print("\n=== DECISIONS ===", flush=True)
    print(json.dumps(decisions, indent=2), flush=True)
    print(f"Wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
