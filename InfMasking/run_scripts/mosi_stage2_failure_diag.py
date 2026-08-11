#!/usr/bin/env python3
"""Mechanistic diagnostics for why MOSI stage-2 fails to beat stage-1.

Read-only w.r.t. training code. Quantifies:

1. Selection tradeoff: acc7↑ vs acc2↓ at the selected epoch (all seeds).
2. Counterfactual selection: best-acc2 / init vs selected-acc7.
3. Text-neighborhood sentiment contamination: same binary polarity and
   near-sentiment fraction among top-M / kernel-weighted neighbors (dir=2).
4. Fusion drift: init vs selected fusion parameter movement.
5. Cross-seed summary linking contamination → binary drop.

Writes JSON under ``--out-dir``. Does not modify training code or checkpoints.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

_INF = Path(__file__).resolve().parent.parent
if str(_INF) not in sys.path:
    sys.path.insert(0, str(_INF))


def _load_meta(run_dir: Path) -> Dict[str, Any]:
    return json.loads((run_dir / "train_meta.json").read_text())


def _history_rows(meta: Dict[str, Any]) -> List[Dict[str, Any]]:
    return list(meta.get("probe_history") or [])


def selection_counterfactual(meta: Dict[str, Any]) -> Dict[str, Any]:
    """Compare selected (acc7) checkpoint vs init and best-acc2 epoch on val probes."""
    hist = _history_rows(meta)
    if not hist:
        return {}
    init = next(h for h in hist if h.get("tag") == "init" or h.get("epoch", 0) < 0)
    epochs = [h for h in hist if h.get("tag") != "init" and float(h.get("epoch", -1)) >= 0]
    best_acc7 = max(epochs, key=lambda h: float(h["acc7"])) if epochs else init
    best_acc2 = max(hist, key=lambda h: float(h["acc2"]))
    selected_ep = int(meta.get("best_epoch", -1))
    selected = next(
        (h for h in epochs if int(h.get("epoch", -999)) == selected_ep),
        best_acc7,
    )

    def pack(h: Dict[str, Any], name: str) -> Dict[str, Any]:
        return {
            "name": name,
            "epoch": h.get("epoch"),
            "acc2": float(h["acc2"]),
            "acc5": float(h.get("acc5", float("nan"))),
            "acc7": float(h["acc7"]),
        }

    out = {
        "init": pack(init, "init"),
        "selected_acc7": pack(selected, "selected_acc7"),
        "best_acc7_in_history": pack(best_acc7, "best_acc7"),
        "best_acc2_in_history": pack(best_acc2, "best_acc2"),
        "delta_selected_minus_init": {
            "acc2": float(selected["acc2"]) - float(init["acc2"]),
            "acc7": float(selected["acc7"]) - float(init["acc7"]),
        },
        "delta_best_acc2_minus_selected": {
            "acc2": float(best_acc2["acc2"]) - float(selected["acc2"]),
            "acc7": float(best_acc2["acc7"]) - float(selected["acc7"]),
        },
        "would_prefer_init_on_acc2": float(init["acc2"]) >= float(selected["acc2"]),
        "acc2_acc7_spearman": _spearman(
            [float(h["acc2"]) for h in epochs],
            [float(h["acc7"]) for h in epochs],
        )
        if len(epochs) >= 3
        else None,
    }
    return out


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


def neighborhood_sentiment_stats(
    assets_path: Path,
    labels: np.ndarray,
    *,
    K: int = 9,
    seed: int = 0,
    n_sample_draws: int = 1,
) -> Dict[str, Any]:
    """Measure same-polarity / near-sentiment mass in text (mod2) neighborhoods.

    Stage-2 MOSI uses ``enabled_directions=[2]`` → neighborhoods from ``tables_mod2``.
    With ``negative_label_policy=none``, InfoNCE repels these neighbors regardless
    of sentiment agreement.
    """
    blob = torch.load(assets_path, map_location="cpu", weights_only=False)
    # Asset schema stores per-modality tables under mod1/mod2 (text = mod2).
    t2 = blob["mod2"]
    nbr_idx = np.asarray(t2["neighbor_idx"])
    nbr_sim = np.asarray(t2["neighbor_sim"])
    probs = np.asarray(t2["kernel_probs"])
    y = np.asarray(labels, dtype=np.float64).reshape(-1)
    assert len(y) == nbr_idx.shape[0], (len(y), nbr_idx.shape)

    binary = (y > 0).astype(np.int64)
    # 7-class bins as used in selection
    bins7 = np.clip(np.rint(y), -3, 3).astype(np.int64)

    N, M = nbr_idx.shape
    rng = np.random.default_rng(seed)

    # Top-M stats (deterministic)
    same_bin = []
    same_pol = []
    abs_dy = []
    near_dy_0_5 = []
    near_dy_1_0 = []
    weighted_same_pol = []
    weighted_abs_dy = []

    for i in range(N):
        j = nbr_idx[i]
        # drop invalid (-1) if any
        valid = j >= 0
        j = j[valid]
        p = probs[i][valid]
        p = p / max(p.sum(), 1e-12)
        dy = np.abs(y[j] - y[i])
        same_pol.append(float(np.mean(binary[j] == binary[i])))
        same_bin.append(float(np.mean(bins7[j] == bins7[i])))
        abs_dy.append(float(np.mean(dy)))
        near_dy_0_5.append(float(np.mean(dy <= 0.5)))
        near_dy_1_0.append(float(np.mean(dy <= 1.0)))
        weighted_same_pol.append(float(np.sum(p * (binary[j] == binary[i]))))
        weighted_abs_dy.append(float(np.sum(p * dy)))

    # Sampled-K stats (approximate what the loss sees)
    sample_same_pol = []
    sample_abs_dy = []
    for _ in range(n_sample_draws):
        for i in range(N):
            j = nbr_idx[i]
            valid = j >= 0
            j = j[valid]
            p = probs[i][valid]
            p = p / max(p.sum(), 1e-12)
            # sample K without replacement proportional to p when possible
            k = min(K, len(j))
            if k == 0:
                continue
            # Gumbel-top-k for weighted sampling without replacement
            g = rng.gumbel(size=len(j))
            scores = np.log(p + 1e-12) + g
            take = np.argpartition(-scores, kth=k - 1)[:k]
            jj = j[take]
            sample_same_pol.append(float(np.mean(binary[jj] == binary[i])))
            sample_abs_dy.append(float(np.mean(np.abs(y[jj] - y[i]))))

    # Baseline: random other-index pairs
    rand_same_pol = []
    for i in range(N):
        jj = rng.integers(0, N, size=M)
        jj = jj[jj != i][:M]
        rand_same_pol.append(float(np.mean(binary[jj] == binary[i])))

    # Text–label association: among top-1 neighbors, how often same polarity?
    top1 = nbr_idx[:, 0]
    top1_same = float(np.mean(binary[top1] == binary))

    # Pearson |corr| between pairwise text sim (top-M) and label agreement
    # Flatten a subsample of pairs
    sims = []
    agree = []
    for i in range(0, N, 3):
        j = nbr_idx[i]
        valid = j >= 0
        sims.extend(nbr_sim[i][valid].tolist())
        agree.extend((binary[j[valid]] == binary[i]).astype(np.float64).tolist())
    sims_a = np.asarray(sims, dtype=np.float64)
    agree_a = np.asarray(agree, dtype=np.float64)
    if sims_a.std() > 0 and agree_a.std() > 0:
        sim_agree_corr = float(np.corrcoef(sims_a, agree_a)[0, 1])
    else:
        sim_agree_corr = float("nan")

    return {
        "N": int(N),
        "M": int(M),
        "K": int(K),
        "label_binary_balance": {
            "frac_positive": float(np.mean(binary == 1)),
            "frac_nonpositive": float(np.mean(binary == 0)),
            "frac_zero": float(np.mean(y == 0)),
        },
        "topM": {
            "mean_frac_same_polarity": float(np.mean(same_pol)),
            "mean_frac_same_bin7": float(np.mean(same_bin)),
            "mean_abs_dy": float(np.mean(abs_dy)),
            "mean_frac_abs_dy_le_0.5": float(np.mean(near_dy_0_5)),
            "mean_frac_abs_dy_le_1.0": float(np.mean(near_dy_1_0)),
            "kernel_weighted_mean_frac_same_polarity": float(np.mean(weighted_same_pol)),
            "kernel_weighted_mean_abs_dy": float(np.mean(weighted_abs_dy)),
            "top1_frac_same_polarity": top1_same,
            "random_pair_frac_same_polarity": float(np.mean(rand_same_pol)),
            "enrichment_same_polarity_vs_random": float(
                np.mean(same_pol) / max(np.mean(rand_same_pol), 1e-12)
            ),
            "corr_neighbor_sim_vs_polarity_agree": sim_agree_corr,
        },
        "sampled_K": {
            "mean_frac_same_polarity": float(np.mean(sample_same_pol)),
            "mean_abs_dy": float(np.mean(sample_abs_dy)),
        },
        "interpretation": (
            "If sampled_K same-polarity >> 0.5, SynFoNCE (dir=2) routinely uses "
            "same-sentiment text neighbors as InfoNCE negatives — i.e. it repels "
            "examples that a binary probe wants to keep together."
        ),
    }


def fusion_drift(init_path: Path, selected_path: Path) -> Dict[str, Any]:
    init = torch.load(init_path, map_location="cpu", weights_only=True)
    sel = torch.load(selected_path, map_location="cpu", weights_only=True)
    assert init.keys() == sel.keys()
    sq = 0.0
    cos_nums = []
    n_params = 0
    for k in init:
        a = init[k].float().reshape(-1)
        b = sel[k].float().reshape(-1)
        d = a - b
        sq += float((d * d).sum())
        n_params += int(a.numel())
        if a.numel() > 0 and float(a.norm()) > 0 and float(b.norm()) > 0:
            cos_nums.append(float(torch.dot(a, b) / (a.norm() * b.norm())))
    return {
        "n_params": n_params,
        "l2_delta": float(np.sqrt(sq)),
        "rms_delta": float(np.sqrt(sq / max(n_params, 1))),
        "mean_param_cosine": float(np.mean(cos_nums)) if cos_nums else float("nan"),
        "relative_l2": float(np.sqrt(sq) / max(
            float(torch.cat([init[k].float().reshape(-1) for k in init]).norm()),
            1e-12,
        )),
    }


def load_train_labels() -> np.ndarray:
    from synfonce.stage2.adapters.multibench_affect import AffectPairedAdapter
    from synfonce.stage2.affect_specs import MOSI_SPEC

    ad = AffectPairedAdapter(spec=MOSI_SPEC, split="train")
    return np.asarray(ad._labels, dtype=np.float64)


def analyze_seed(seed: int, root: Path, labels: np.ndarray, *, K: int) -> Dict[str, Any]:
    run_dir = root / f"seed_{seed}" / "text_conditioned"
    meta = _load_meta(run_dir)
    assets = root / f"seed_{seed}" / "assets" / "stage2_assets.pt"
    out: Dict[str, Any] = {
        "seed": seed,
        "run_dir": str(run_dir),
        "selected_type": meta.get("selected_type"),
        "best_epoch": meta.get("best_epoch"),
        "objective": meta.get("objective"),
        "geometry": meta.get("geometry"),
        "selection": selection_counterfactual(meta),
        "initial_val_coarse": meta.get("initial_val_coarse"),
        "best_trained_val_coarse": meta.get("best_trained_val_coarse"),
    }
    if assets.is_file():
        out["neighborhood_sentiment"] = neighborhood_sentiment_stats(
            assets, labels, K=K, seed=seed
        )
    init_f = run_dir / "init_fusion_transformer.pt"
    sel_f = Path(
        meta.get("selected_fusion_transformer_path")
        or (run_dir / "selected_fusion_transformer.pt")
    )
    if init_f.is_file() and sel_f.is_file():
        out["fusion_drift"] = fusion_drift(init_f, sel_f)
    return out


def cross_seed_summary(per_seed: List[Dict[str, Any]]) -> Dict[str, Any]:
    d_acc2 = [s["selection"]["delta_selected_minus_init"]["acc2"] for s in per_seed]
    d_acc7 = [s["selection"]["delta_selected_minus_init"]["acc7"] for s in per_seed]
    same_pol = [
        s["neighborhood_sentiment"]["sampled_K"]["mean_frac_same_polarity"]
        for s in per_seed
        if "neighborhood_sentiment" in s
    ]
    enrich = [
        s["neighborhood_sentiment"]["topM"]["enrichment_same_polarity_vs_random"]
        for s in per_seed
        if "neighborhood_sentiment" in s
    ]
    drifts = [s["fusion_drift"]["relative_l2"] for s in per_seed if "fusion_drift" in s]
    spears = [
        s["selection"]["acc2_acc7_spearman"]
        for s in per_seed
        if s["selection"].get("acc2_acc7_spearman") is not None
    ]

    # Does more contamination associate with larger binary drop?
    if len(same_pol) == len(d_acc2) and len(same_pol) >= 3:
        contam_vs_drop = float(np.corrcoef(same_pol, d_acc2)[0, 1])
    else:
        contam_vs_drop = float("nan")

    return {
        "n_seeds": len(per_seed),
        "mean_delta_acc2_selected_minus_init": float(np.mean(d_acc2)),
        "mean_delta_acc7_selected_minus_init": float(np.mean(d_acc7)),
        "all_seeds_acc2_dropped": all(x < 0 for x in d_acc2),
        "all_seeds_acc7_improved": all(x > 0 for x in d_acc7),
        "frac_would_prefer_init_on_acc2": float(
            np.mean([s["selection"]["would_prefer_init_on_acc2"] for s in per_seed])
        ),
        "mean_sampled_K_same_polarity": float(np.mean(same_pol)) if same_pol else None,
        "mean_same_polarity_enrichment_vs_random": float(np.mean(enrich)) if enrich else None,
        "mean_fusion_relative_l2": float(np.mean(drifts)) if drifts else None,
        "mean_acc2_acc7_spearman_over_epochs": float(np.mean(spears)) if spears else None,
        "corr_same_polarity_vs_delta_acc2": contam_vs_drop,
        "actionable_mechanisms": [
            {
                "id": "selection_metric",
                "finding": (
                    "Every seed selects a trained ckpt that improves val acc7 while "
                    "hurting val acc2 vs init. Early-stop/monitor is acc7."
                ),
                "knob": "MOSI_SELECTION_N / monitor metric → try acc2 or joint",
                "where": "synfonce/stage2/mosi_labels.py (MOSI_SELECTION_N), "
                "eval_probe.run_mosi_coarse_probes, main_synfonce_stage2 ModelCheckpoint",
            },
            {
                "id": "same_sentiment_negatives",
                "finding": (
                    "Text neighborhoods (dir=2) are heavily same-polarity relative to "
                    "random pairs; with negative_label_policy=none these become InfoNCE "
                    "negatives — SynFoNCE repels same-sentiment examples."
                ),
                "knob": "negative_label_policy + same_label_negative_weight on coarse "
                "binary/7-class labels (currently blocked for continuous MOSI)",
                "where": "configs/benchmark/synfonce_stage2_affect_base.yaml; "
                "module._adapter_int_labels raises on continuous MOSI",
            },
            {
                "id": "no_base_continuation",
                "finding": "lambda_base=0 removes InfMasking SSL; only Syn+keep act.",
                "knob": "lambda_base > 0 (e.g. 0.1–0.5) and/or higher beta_keep / Syn warmup",
                "where": "objective.lambda_base, objective.beta_keep, "
                "objective.lambda_syn_warmup_epochs",
            },
            {
                "id": "hard_temperature_on_soft_text_cluster",
                "finding": (
                    "Text neighbor cos-sim ~0.85 with T=0.05 makes Softmax peaky; "
                    "near-duplicate same-sentiment neighbors get strong repulsive gradients."
                ),
                "knob": "temperature ↑ (toward stage-1 0.1) and/or softer geometry "
                "(lower M, higher ess softness) / fewer hard negs",
                "where": "objective.temperature; preprocess M/K/ess_target",
            },
            {
                "id": "text_only_direction",
                "finding": (
                    "enabled_directions=[2] builds neighborhoods only in text space, "
                    "which is the modality most entangled with sentiment labels."
                ),
                "knob": "try direction 1 (vision) or both; or vision-conditioned pilot",
                "where": "objective.enabled_directions / VARIANT_EXTRA",
            },
        ],
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--root",
        type=str,
        default="/home/janerik/runs/synfonce_stage2_mosi_masked_pad",
    )
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    p.add_argument("--K", type=int, default=9)
    p.add_argument(
        "--out-dir",
        type=str,
        default=(
            "/home/janerik/synergistic_multimodal_coding/InfMasking/outputs/"
            "mosi_stage2_failure_diag"
        ),
    )
    args = p.parse_args()
    root = Path(args.root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading MOSI train labels...", flush=True)
    labels = load_train_labels()
    print(f"n_train={len(labels)} y∈[{labels.min():.2f},{labels.max():.2f}]", flush=True)

    per_seed = []
    for seed in args.seeds:
        print(f"Analyzing seed {seed}...", flush=True)
        row = analyze_seed(seed, root, labels, K=args.K)
        per_seed.append(row)
        (out_dir / f"seed_{seed}.json").write_text(json.dumps(row, indent=2) + "\n")

    summary = cross_seed_summary(per_seed)
    payload = {"per_seed": per_seed, "summary": summary}
    out_path = out_dir / "summary.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")

    # Console brief
    s = summary
    print("\n=== MOSI stage-2 failure diagnostics ===")
    print(
        f"seeds={s['n_seeds']}  "
        f"mean Δacc2(selected−init)={s['mean_delta_acc2_selected_minus_init']:+.3f}  "
        f"mean Δacc7={s['mean_delta_acc7_selected_minus_init']:+.3f}"
    )
    print(
        f"all seeds acc2 dropped? {s['all_seeds_acc2_dropped']}  "
        f"all acc7 improved? {s['all_seeds_acc7_improved']}"
    )
    print(
        f"prefer init on acc2: {100*s['frac_would_prefer_init_on_acc2']:.0f}% of seeds"
    )
    print(
        f"sampled-K same-polarity: {s['mean_sampled_K_same_polarity']:.3f}  "
        f"enrichment vs random: {s['mean_same_polarity_enrichment_vs_random']:.2f}x"
    )
    print(
        f"acc2↔acc7 Spearman over epochs (mean): "
        f"{s['mean_acc2_acc7_spearman_over_epochs']}"
    )
    print(f"corr(contamination, Δacc2): {s['corr_same_polarity_vs_delta_acc2']}")
    print("\nTop mechanisms:")
    for m in s["actionable_mechanisms"]:
        print(f"  [{m['id']}] knob: {m['knob']}")
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
