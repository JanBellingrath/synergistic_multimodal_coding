"""Train an AlexNet on Trifeatures attribute classification.

This produces a *Trifeatures-tuned* drop-in replacement for the ImageNet
pretrained AlexNet used by :class:`synfonce.conditioner.FrozenAlexNetConditioner`.
The motivation is that the SynfoNCE conditional KNN uses the conditioner's
feature space as its "what is similar" signal: with ImageNet AlexNet on
synthetic Trifeatures images, that similarity is dominated by low-level
statistics that have nothing to do with the discrete attribute axes
(shape / color / texture). After training the same architecture on
Trifeatures with three CE heads, the conditioner's ``avgpool`` features
cluster samples by their actual attributes, giving the SynfoNCE term a
semantically meaningful conditional candidate set.

Workflow:

    1. Train once and save the AlexNet backbone state_dict::

        python -m synfonce.train_conditioner \
            --output /tmpdir/$USER/cache/synfonce/conditioner/trifeat_alexnet.pt \
            --epochs 50 --batch-size 128 --lr 1e-3 --seed 42

       The trainer uses the *full* Trifeatures train split (1000
       attribute combinations x ``num_per_combination`` views ~ 3000
       images), not the bimodal/biased subset, so the conditioner is
       agnostic to the synergy permutation.

    2. Re-run preprocess once with the new weights::

        python -m synfonce.preprocess \
            --output /tmpdir/$USER/cache/synfonce/trifeatures_biased_seed42_k64_avgpool_trifeatcond.pt \
            --conditioner-weights-path /tmpdir/$USER/cache/synfonce/conditioner/trifeat_alexnet.pt \
            --biased --k 64 --seed 42 ...

       The artifact carries the conditioner identity inside the
       fingerprint so different conditioners produce distinct cache
       files and can never alias each other.

    3. Train SynfoNCE as usual, pointing at the new asset.

The script is intentionally vanilla PyTorch (no Lightning) since this is
a small, isolated supervised job: ~2400 train images, ~600 test images,
batch_size=128 -> ~20 steps/epoch, ~30 minutes for 50 epochs on a V100.
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms

try:
    from torchvision.models import alexnet
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "torchvision is required for the Trifeatures AlexNet conditioner trainer."
    ) from exc

from dataset.trifeatures import Trifeatures


# ---------------------------------------------------------------------------
# Model: AlexNet backbone + 3 supervised heads (shape / color / texture).
# ---------------------------------------------------------------------------

class TrifeaturesAlexNet(nn.Module):
    """torchvision AlexNet (random init) with three 10-way attribute heads.

    The heads attach AFTER ``classifier[5]`` (i.e. at the final 4096-dim ReLU
    output), so gradients flow through ``features``, ``avgpool``,
    ``classifier[1]`` and ``classifier[4]`` -- exactly the layers the
    :class:`FrozenAlexNetConditioner` exposes via ``feature_layer in
    {"avgpool", "classifier3", "classifier5"}``. The standard final
    ``Linear(4096, 1000)`` of torchvision's classifier is left in the
    state-dict (random init) so the saved file is shape-compatible with
    ``torchvision.models.alexnet`` and can be loaded by the conditioner with
    ``strict=False`` ignoring that head.
    """

    NUM_CLASSES_PER_HEAD = 10

    def __init__(self, dropout: float = 0.5) -> None:
        super().__init__()
        # weights=None  =>  random initialisation, no ImageNet leakage.
        self.backbone = alexnet(weights=None, dropout=dropout)
        # Heads from the 4096-dim classifier[5] output.
        self.shape_head = nn.Linear(4096, self.NUM_CLASSES_PER_HEAD)
        self.color_head = nn.Linear(4096, self.NUM_CLASSES_PER_HEAD)
        self.texture_head = nn.Linear(4096, self.NUM_CLASSES_PER_HEAD)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        feats = self.backbone.features(x)
        feats = self.backbone.avgpool(feats)
        feats = torch.flatten(feats, 1)
        # Run all classifier layers EXCEPT the final Linear(4096, 1000).
        for layer in list(self.backbone.classifier.children())[:6]:
            feats = layer(feats)
        return self.shape_head(feats), self.color_head(feats), self.texture_head(feats)


# ---------------------------------------------------------------------------
# Data.
# ---------------------------------------------------------------------------

def _build_loaders(
    root: str,
    batch_size: int,
    num_workers: int,
    seed: int,
    num_per_combination: int,
    image_size: int = 224,
) -> Tuple[DataLoader, DataLoader]:
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])
    train_transform = transforms.Compose([
        # Mild positional augmentation only: the synthetic shapes are already
        # rotated/jittered at render time, and we want the conditioner to
        # remain sensitive to color/texture/shape -- so NO color jitter,
        # grayscale or horizontal flip here.
        transforms.RandomResizedCrop(image_size, scale=(0.7, 1.0)),
        transforms.ToTensor(),
        normalize,
    ])
    eval_transform = transforms.Compose([
        transforms.Resize(image_size),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        normalize,
    ])

    train_ds = Trifeatures(
        root=root,
        split="train",
        targets="shape+color+texture",
        targets_format=int,
        num_per_combination=num_per_combination,
        transform=train_transform,
        seed=seed,
    )
    test_ds = Trifeatures(
        root=root,
        split="test",
        targets="shape+color+texture",
        targets_format=int,
        num_per_combination=num_per_combination,
        transform=eval_transform,
        seed=seed,
    )
    pin = torch.cuda.is_available()
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=pin, drop_last=False,
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin, drop_last=False,
    )
    return train_loader, test_loader


# ---------------------------------------------------------------------------
# Train / eval loops.
# ---------------------------------------------------------------------------

def _resolve_root() -> str:
    here = os.path.dirname(os.path.realpath(__file__))
    catalog = os.path.join(here, "..", "dataset", "catalog.json")
    with open(catalog) as f:
        cat = json.load(f)
    return cat["trifeatures"]["path"]


def _stack_targets(target_tuple, device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``Trifeatures`` collates a tuple-of-ints into a tuple of three Long tensors."""
    y_shape, y_color, y_texture = target_tuple
    return (y_shape.to(device, non_blocking=True),
            y_color.to(device, non_blocking=True),
            y_texture.to(device, non_blocking=True))


def _topk_correct(logits: torch.Tensor, target: torch.Tensor, k: int) -> int:
    """Return the number of rows whose target is in the top-k predictions of ``logits``."""
    k = min(k, logits.shape[1])
    _, topk = logits.topk(k, dim=1)
    correct = topk.eq(target.unsqueeze(1)).any(dim=1)
    return int(correct.sum().item())


def _entropy_sum(logits: torch.Tensor) -> float:
    """Sum of softmax predictive entropies (in nats) across the batch.

    Caller divides by N to get the mean H on the dataset. Useful as a
    confidence diagnostic: H -> 0 means the classifier is highly peaked,
    H -> log(num_classes) means uniform / chance-level confidence.
    """
    log_p = F.log_softmax(logits, dim=1)
    p = log_p.exp()
    h = -(p * log_p).sum(dim=1)  # (B,)
    return float(h.sum().item())


def _epoch_step(model, loader, optimizer, device, train: bool):
    """One epoch of train or eval, returning a rich metrics dict.

    Per-attribute keys: top-1 acc, top-5 acc, mean predictive entropy
    (``H_<attr>``, in nats; chance ~ ln(10) ~ 2.302).
    Joint metrics: ``acc_joint`` is the fraction of samples whose top-1
    prediction is simultaneously correct on shape, color, AND texture.
    Confusion matrices are accumulated only on the eval pass and returned
    under the ``conf_<attr>`` keys when ``train=False``.
    """
    if train:
        model.train()
    else:
        model.eval()
    n = 0
    sums = {
        "loss": 0.0,
        "top1_shape": 0, "top5_shape": 0, "H_shape": 0.0,
        "top1_color": 0, "top5_color": 0, "H_color": 0.0,
        "top1_texture": 0, "top5_texture": 0, "H_texture": 0.0,
        "joint": 0,
    }
    num_classes = model.NUM_CLASSES_PER_HEAD if hasattr(model, "NUM_CLASSES_PER_HEAD") else 10
    if not train:
        conf = {
            "shape": torch.zeros(num_classes, num_classes, dtype=torch.long),
            "color": torch.zeros(num_classes, num_classes, dtype=torch.long),
            "texture": torch.zeros(num_classes, num_classes, dtype=torch.long),
        }
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            y_s, y_c, y_t = _stack_targets(targets, device)
            logits_s, logits_c, logits_t = model(images)
            loss_s = F.cross_entropy(logits_s, y_s)
            loss_c = F.cross_entropy(logits_c, y_c)
            loss_t = F.cross_entropy(logits_t, y_t)
            loss = (loss_s + loss_c + loss_t) / 3.0
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            bs = images.size(0)
            sums["loss"] += float(loss.item()) * bs
            sums["top1_shape"] += _topk_correct(logits_s, y_s, 1)
            sums["top5_shape"] += _topk_correct(logits_s, y_s, 5)
            sums["top1_color"] += _topk_correct(logits_c, y_c, 1)
            sums["top5_color"] += _topk_correct(logits_c, y_c, 5)
            sums["top1_texture"] += _topk_correct(logits_t, y_t, 1)
            sums["top5_texture"] += _topk_correct(logits_t, y_t, 5)
            sums["H_shape"] += _entropy_sum(logits_s)
            sums["H_color"] += _entropy_sum(logits_c)
            sums["H_texture"] += _entropy_sum(logits_t)
            pred_s = logits_s.argmax(dim=1)
            pred_c = logits_c.argmax(dim=1)
            pred_t = logits_t.argmax(dim=1)
            sums["joint"] += int(((pred_s == y_s) & (pred_c == y_c) & (pred_t == y_t)).sum().item())
            if not train:
                # Bin (true, pred) pairs into the confusion matrix.
                for tgt, pr, key in ((y_s, pred_s, "shape"),
                                     (y_c, pred_c, "color"),
                                     (y_t, pred_t, "texture")):
                    idx = tgt.cpu().long() * num_classes + pr.cpu().long()
                    conf[key].view(-1).scatter_add_(
                        0, idx, torch.ones_like(idx, dtype=torch.long))
            n += bs
    inv_n = 1.0 / max(1, n)
    out = {
        "loss": sums["loss"] * inv_n,
        "acc_shape": sums["top1_shape"] * inv_n,
        "acc_color": sums["top1_color"] * inv_n,
        "acc_texture": sums["top1_texture"] * inv_n,
        "top5_shape": sums["top5_shape"] * inv_n,
        "top5_color": sums["top5_color"] * inv_n,
        "top5_texture": sums["top5_texture"] * inv_n,
        "H_shape": sums["H_shape"] * inv_n,
        "H_color": sums["H_color"] * inv_n,
        "H_texture": sums["H_texture"] * inv_n,
        "acc_joint": sums["joint"] * inv_n,
        "n_samples": int(n),
    }
    if not train:
        out["conf_shape"] = conf["shape"].tolist()
        out["conf_color"] = conf["color"].tolist()
        out["conf_texture"] = conf["texture"].tolist()
    return out


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    root = args.root or _resolve_root()
    print(f"[train_conditioner] root={root}  device={device}")

    train_loader, test_loader = _build_loaders(
        root=root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
        num_per_combination=args.num_per_combination,
        image_size=args.image_size,
    )
    print(f"[train_conditioner] train={len(train_loader.dataset)}  "
          f"test={len(test_loader.dataset)}")

    model = TrifeaturesAlexNet(dropout=args.dropout).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr,
                                 weight_decay=args.weight_decay)

    def _drop_conf(d):
        """Strip large confusion-matrix entries before logging the per-epoch line."""
        return {k: v for k, v in d.items() if not k.startswith("conf_")}

    best_test_mean_acc = -1.0
    best_metrics = None
    history = []
    for epoch in range(args.epochs):
        train_m = _epoch_step(model, train_loader, optimizer, device, train=True)
        test_m = _epoch_step(model, test_loader, optimizer, device, train=False)
        mean_test = (test_m["acc_shape"] + test_m["acc_color"] + test_m["acc_texture"]) / 3.0
        history.append({
            "epoch": epoch,
            "train": _drop_conf(train_m),
            "test": _drop_conf(test_m),
            "test_mean_acc": mean_test,
        })
        print(
            f"[ep {epoch:03d}] "
            f"train: loss={train_m['loss']:.4f} "
            f"top1(s/c/t)={train_m['acc_shape']:.3f}/{train_m['acc_color']:.3f}/{train_m['acc_texture']:.3f} "
            f"joint={train_m['acc_joint']:.3f} | "
            f"test: loss={test_m['loss']:.4f} "
            f"top1(s/c/t)={test_m['acc_shape']:.3f}/{test_m['acc_color']:.3f}/{test_m['acc_texture']:.3f} "
            f"top5(s/c/t)={test_m['top5_shape']:.3f}/{test_m['top5_color']:.3f}/{test_m['top5_texture']:.3f} "
            f"H(s/c/t)={test_m['H_shape']:.3f}/{test_m['H_color']:.3f}/{test_m['H_texture']:.3f} "
            f"joint={test_m['acc_joint']:.3f} (mean={mean_test:.3f})"
        )
        if mean_test > best_test_mean_acc:
            best_test_mean_acc = mean_test
            best_metrics = {
                "epoch": epoch,
                "test_mean_acc": mean_test,
                **{k: v for k, v in test_m.items() if not k.startswith("conf_")},
            }
            os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
            metadata = {
                "trained_on": "trifeatures",
                "split": "train",
                "num_per_combination": int(args.num_per_combination),
                "seed": int(args.seed),
                "epochs_total": int(args.epochs),
                "epoch_saved": int(epoch),
                "lr": float(args.lr),
                "weight_decay": float(args.weight_decay),
                "batch_size": int(args.batch_size),
                "dropout": float(args.dropout),
                "image_size": int(args.image_size),
                "test_acc_shape": float(test_m["acc_shape"]),
                "test_acc_color": float(test_m["acc_color"]),
                "test_acc_texture": float(test_m["acc_texture"]),
                "test_top5_shape": float(test_m["top5_shape"]),
                "test_top5_color": float(test_m["top5_color"]),
                "test_top5_texture": float(test_m["top5_texture"]),
                "test_H_shape": float(test_m["H_shape"]),
                "test_H_color": float(test_m["H_color"]),
                "test_H_texture": float(test_m["H_texture"]),
                "test_acc_joint": float(test_m["acc_joint"]),
                "test_mean_acc": float(mean_test),
                "test_n_samples": int(test_m["n_samples"]),
            }
            torch.save(
                {
                    "backbone_state_dict": model.backbone.state_dict(),
                    "shape_head_state_dict": model.shape_head.state_dict(),
                    "color_head_state_dict": model.color_head.state_dict(),
                    "texture_head_state_dict": model.texture_head.state_dict(),
                    "metadata": metadata,
                    "test_confusion_matrices": {
                        "shape": test_m["conf_shape"],
                        "color": test_m["conf_color"],
                        "texture": test_m["conf_texture"],
                    },
                },
                args.output,
            )
            # Sibling _summary.json for cheap downstream consumption / log archival
            # (same content as ``metadata`` in the .pt, plus the confusion matrices).
            summary_path = os.path.splitext(args.output)[0] + "_summary.json"
            with open(summary_path, "w") as f:
                json.dump(
                    {
                        "metadata": metadata,
                        "test_confusion_matrices": {
                            "shape": test_m["conf_shape"],
                            "color": test_m["conf_color"],
                            "texture": test_m["conf_texture"],
                        },
                    },
                    f, indent=2,
                )
            print(f"[train_conditioner] saved best (mean test acc={mean_test:.3f}) -> {args.output}")
            print(f"[train_conditioner] wrote summary -> {summary_path}")

    print(f"[train_conditioner] DONE  best={best_metrics}")
    if args.history is not None:
        with open(args.history, "w") as f:
            json.dump({"history": history, "best": best_metrics}, f, indent=2)
        print(f"[train_conditioner] wrote history -> {args.history}")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Train an AlexNet on Trifeatures attribute classification.")
    p.add_argument("--output", required=True,
                   help="Destination .pt for the best (highest test mean acc) checkpoint.")
    p.add_argument("--root", default=None, help="Trifeatures root dir (defaults to catalog.json).")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-per-combination", type=int, default=3)
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--device", default=None)
    p.add_argument("--history", default=None,
                   help="Optional path to write per-epoch metrics as JSON.")
    args = p.parse_args(argv)

    print("[train_conditioner] args =", json.dumps(vars(args), indent=2, default=str))
    train(args)


if __name__ == "__main__":
    main()
