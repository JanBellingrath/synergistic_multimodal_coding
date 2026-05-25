"""Diagnostics on a SynfoNCE preprocessing artifact.

Loads a ``.pt`` produced by ``synfonce/preprocess.py`` (containing ``U1``,
``U2``, ``knn_mod1``, ``knn_mod2``, ``idx_pairs``, ``metadata``) and reports:

1. **KNN purity per attribute (shape / color / texture).**
   For each anchor i and each k in ``--ks`` (default 1, 5, 16, 64), the
   fraction of the top-k neighbors whose modality-d image *shares the
   attribute* with the anchor's modality-d image. The chance baseline
   for a single attribute over 10 classes is 1/10 = 0.10. A useful
   conditioner should produce > 0.5 KNN purity on at least one
   semantic attribute and > chance on the others.
2. **KNN cosine similarity statistics** (mean / std / min) per modality.
3. **Embedding spectrum diagnostics**: top-1/3/10 PCA-energy share and
   participation ratio of singular values. Low PR (~ small fraction of
   d) means the embedding is degenerate; high PR means it spreads
   across many directions.

These directly answer the question "is the conditioner's similarity
metric semantically aligned with Trifeatures attributes?". For the
ImageNet-pretrained AlexNet conditioner on Trifeatures, color purity
tends to be high (pixel statistics) but shape and texture purity sit at
or near chance. For a Trifeatures-trained conditioner, all three should
be much higher than chance.

The output is printed and (optionally) saved to JSON. Standalone usage::

    python -m synfonce.analyze_assets <asset.pt> --output <stats.json>
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch

from dataset.trifeatures import BimodalTrifeatures


# ---------------------------------------------------------------------------
# Per-asset attribute lookup.
# ---------------------------------------------------------------------------

def _build_attribute_table(meta: Dict, root_override: str | None = None) -> np.ndarray:
    """Return an int64 array of shape ``(num_images, 3)`` for [shape, color, texture].

    Indexed by the underlying ``Trifeatures`` image index (i.e. the entries
    of ``idx_pairs``). Built by re-instantiating ``BimodalTrifeatures`` with
    EXACTLY the kwargs recorded in the asset metadata, then walking
    ``name_images`` through ``target_transform`` for each one.
    """
    if root_override is None:
        here = os.path.dirname(os.path.realpath(__file__))
        catalog_path = os.path.join(here, "..", "dataset", "catalog.json")
        with open(catalog_path) as f:
            catalog = json.load(f)
        root = catalog["trifeatures"]["path"]
    else:
        root = root_override
    ds = BimodalTrifeatures(
        root=root,
        split=meta.get("split", "train"),
        task="share",
        share_attr=meta["share_attr"],
        unique_attr=meta["unique_attr"],
        synergy_attr=tuple(meta["synergy_attr"]),
        biased=bool(meta["biased"]),
        max_size=int(meta["max_size"]),
        num_per_combination=int(meta["num_per_combination"]),
        transform=None,
        seed=int(meta.get("seed", 42) or 42),
    )
    # ``BimodalTrifeatures`` calls ``super().__init__(... targets_format=int)``
    # with the default ``targets='shape+color+texture'``, so
    # ``target_transform(fname)`` returns ``(shape_idx, color_idx, texture_idx)``.
    n_images = len(ds.name_images)
    attrs = np.zeros((n_images, 3), dtype=np.int64)
    for i, fname in enumerate(ds.name_images):
        s, c, t = ds.target_transform(fname)
        attrs[i] = (int(s), int(c), int(t))
    return attrs, ds


# ---------------------------------------------------------------------------
# KNN purity.
# ---------------------------------------------------------------------------

def _knn_purity(
    knn: torch.Tensor,                 # (N, K) bimodal-pair indices
    pair_image_ids: torch.Tensor,      # (N,) underlying Trifeatures image ids for this modality
    image_attrs: torch.Tensor,         # (num_images, 3) [shape, color, texture]
    ks: Sequence[int],
) -> Dict[str, Dict[int, float]]:
    """Return ``purity[attribute_name][k] = fraction of top-k neighbours that share attribute``.

    ``knn`` rows are bimodal-pair indices; we map them to underlying image ids
    via ``pair_image_ids`` so the attribute lookup is correct (mod1 and mod2
    of the same pair are different images in this dataset).
    """
    N, K = knn.shape
    nbr_pairs = knn.long()                        # (N, K)
    nbr_image_ids = pair_image_ids[nbr_pairs]     # (N, K)
    anchor_image_ids = pair_image_ids             # (N,)
    nbr_attrs = image_attrs[nbr_image_ids]        # (N, K, 3)
    anchor_attrs = image_attrs[anchor_image_ids].unsqueeze(1)  # (N, 1, 3)
    matches = (nbr_attrs == anchor_attrs).float()  # (N, K, 3)
    out: Dict[str, Dict[int, float]] = {a: {} for a in ("shape", "color", "texture")}
    for k in ks:
        k = min(int(k), K)
        m = matches[:, :k, :].mean(dim=(0, 1))  # (3,)
        out["shape"][k] = float(m[0].item())
        out["color"][k] = float(m[1].item())
        out["texture"][k] = float(m[2].item())
    return out


# ---------------------------------------------------------------------------
# Embedding spectrum diagnostics.
# ---------------------------------------------------------------------------

def _spectrum_stats(U: torch.Tensor) -> Dict:
    """SVD-based participation ratio and top-k cumulative energy.

    Computed in fp32 on CPU to keep this analysis cheap and side-effect free.
    For (10000, 9216) matrices SVD via ``torch.linalg.svd(full_matrices=False)``
    is ~1.5 GB peak and ~10 s on CPU; we down-sample at most 4096 rows to
    cap that.
    """
    Uf = U.float()
    # Center but not scale (we want the geometry of the actual directions,
    # not z-scored axes). The conditioner already L2-normalises rows.
    Uf = Uf - Uf.mean(dim=0, keepdim=True)
    if Uf.shape[0] > 4096:
        idx = torch.randperm(Uf.shape[0])[:4096]
        Uf = Uf[idx]
    # ``torch.linalg.svdvals`` is much cheaper than full svd here.
    s = torch.linalg.svdvals(Uf)
    s2 = (s ** 2)
    total = float(s2.sum().item())
    if total <= 0:
        return {"participation_ratio": 0.0, "top1_energy": 0.0,
                "top3_energy": 0.0, "top10_energy": 0.0}
    pr = float(((s2.sum() ** 2) / (s2 ** 2).sum()).item())
    cum = (s2 / total).cumsum(dim=0)
    return {
        "participation_ratio": pr,
        "top1_energy": float(cum[0].item()),
        "top3_energy": float(cum[min(2, cum.numel() - 1)].item()),
        "top10_energy": float(cum[min(9, cum.numel() - 1)].item()),
        "num_singular_values": int(s.numel()),
    }


# ---------------------------------------------------------------------------
# Per-modality cosine stats inside the KNN.
# ---------------------------------------------------------------------------

def _cosine_stats(dist: torch.Tensor) -> Dict[str, float]:
    """``dist`` is a (N, k) tensor of cosine similarities (NOT distances)."""
    d = dist.float()
    return {
        "mean": float(d.mean().item()),
        "std": float(d.std().item()),
        "min": float(d.min().item()),
        "max": float(d.max().item()),
        "p10": float(d.quantile(0.10).item()),
        "p50": float(d.quantile(0.50).item()),
        "p90": float(d.quantile(0.90).item()),
    }


# ---------------------------------------------------------------------------
# Top-level entry point.
# ---------------------------------------------------------------------------

def analyze(asset_path: str, ks: Sequence[int],
            root_override: str | None = None) -> Dict:
    """Run the full diagnostic suite on a single asset and return the dict."""
    obj = torch.load(asset_path, map_location="cpu")
    meta = obj["metadata"]
    print(f"[analyze_assets] asset={asset_path}")
    print(f"[analyze_assets] metadata={json.dumps(meta, indent=2, default=str)[:1000]}")

    image_attrs_np, _ds = _build_attribute_table(meta, root_override=root_override)
    image_attrs = torch.as_tensor(image_attrs_np)

    idx_pairs = obj["idx_pairs"].long()  # (N, 2): [mod1_image_id, mod2_image_id]
    purity_mod1 = _knn_purity(obj["knn_mod1"], idx_pairs[:, 0], image_attrs, ks)
    purity_mod2 = _knn_purity(obj["knn_mod2"], idx_pairs[:, 1], image_attrs, ks)

    cos_mod1 = _cosine_stats(obj["dist_mod1"])
    cos_mod2 = _cosine_stats(obj["dist_mod2"])
    spec_U1 = _spectrum_stats(obj["U1"])
    spec_U2 = _spectrum_stats(obj["U2"])

    chance = 1.0 / 10.0  # 10 classes per attribute
    summary = {
        "asset_path": asset_path,
        "metadata": meta,
        "ks": list(int(k) for k in ks),
        "chance_per_attribute": chance,
        "knn_purity_mod1": purity_mod1,
        "knn_purity_mod2": purity_mod2,
        "knn_cosine_mod1": cos_mod1,
        "knn_cosine_mod2": cos_mod2,
        "embedding_spectrum_U1": spec_U1,
        "embedding_spectrum_U2": spec_U2,
    }
    return summary


def _format_purity_block(name: str, purity: Dict[str, Dict[int, float]],
                         chance: float) -> str:
    rows: List[str] = [f"  {name:<10s}  k     shape    color   texture"]
    ks = sorted({k for d in purity.values() for k in d})
    for k in ks:
        s = purity["shape"].get(k, float("nan"))
        c = purity["color"].get(k, float("nan"))
        t = purity["texture"].get(k, float("nan"))
        rows.append(f"  {'':10s}  {k:<5d} {s:6.3f}   {c:6.3f}   {t:6.3f}")
    rows.append(f"  {'chance':<10s}  --    {chance:6.3f}   {chance:6.3f}   {chance:6.3f}")
    return "\n".join(rows)


def _format_cosine_block(name: str, c: Dict[str, float]) -> str:
    return (f"  {name:<10s}  mean={c['mean']:.3f}  std={c['std']:.3f}  "
            f"p10/p50/p90={c['p10']:.3f}/{c['p50']:.3f}/{c['p90']:.3f}  "
            f"min/max={c['min']:.3f}/{c['max']:.3f}")


def _format_spec_block(name: str, s: Dict) -> str:
    return (f"  {name:<10s}  PR={s['participation_ratio']:.1f}  "
            f"top1/3/10 energy={s['top1_energy']:.3f}/"
            f"{s['top3_energy']:.3f}/{s['top10_energy']:.3f}  "
            f"(over {s['num_singular_values']} svals)")


def print_summary(summary: Dict) -> None:
    chance = float(summary["chance_per_attribute"])
    print()
    print("=" * 60)
    print(f"[analyze_assets] SUMMARY for {summary['asset_path']}")
    print("=" * 60)
    print("KNN purity (fraction of top-k neighbours that share attribute):")
    print(_format_purity_block("mod1", summary["knn_purity_mod1"], chance))
    print(_format_purity_block("mod2", summary["knn_purity_mod2"], chance))
    print()
    print("KNN cosine similarities:")
    print(_format_cosine_block("mod1", summary["knn_cosine_mod1"]))
    print(_format_cosine_block("mod2", summary["knn_cosine_mod2"]))
    print()
    print("Embedding spectrum (after centering):")
    print(_format_spec_block("U1", summary["embedding_spectrum_U1"]))
    print(_format_spec_block("U2", summary["embedding_spectrum_U2"]))
    print("=" * 60)


def main(argv=None):
    p = argparse.ArgumentParser(description="Analyze a SynfoNCE preprocessing artifact.")
    p.add_argument("asset", help="Path to the .pt artifact built by synfonce.preprocess.")
    p.add_argument("--ks", nargs="+", type=int, default=[1, 5, 16, 64])
    p.add_argument("--output", default=None,
                   help="Optional path for the JSON summary; defaults to "
                        "'<asset_basename>_analysis.json' next to the asset.")
    p.add_argument("--root", default=None,
                   help="Override Trifeatures root; defaults to dataset/catalog.json.")
    args = p.parse_args(argv)

    summary = analyze(args.asset, ks=args.ks, root_override=args.root)
    print_summary(summary)

    out_path = args.output or (os.path.splitext(args.asset)[0] + "_analysis.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"[analyze_assets] wrote -> {out_path}")


if __name__ == "__main__":
    main()
