#!/usr/bin/env python3
"""Run UR-FUNNY same-label bottleneck Tests 1–2 (offline diagnostics).

Writes JSON under ``--out-dir`` (default under seed_42/diagnostics/).
Test 3 ablations: ``launch_urfunny_same_label_oracle.sh``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

_HERE = Path(__file__).resolve().parent
_INF = _HERE.parent
if str(_INF) not in sys.path:
    sys.path.insert(0, str(_INF))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--stage1-ckpt",
        type=str,
        default=(
            "/home/janerik/runs/infmasking_multibench_affective_baseline/"
            "InfMasking/humor/seed_42/logs/version_1/checkpoints/"
            "epoch=34-acc1=0.6392.ckpt"
        ),
    )
    p.add_argument(
        "--assets",
        type=str,
        default="/home/janerik/runs/synfonce_stage2_urfunny/seed_42/assets/stage2_assets.pt",
    )
    p.add_argument(
        "--out-dir",
        type=str,
        default=(
            "/home/janerik/runs/synfonce_stage2_urfunny/seed_42/diagnostics/"
            "same_label_bottleneck"
        ),
    )
    p.add_argument("--K", type=int, default=9)
    p.add_argument("--temperature", type=float, default=0.05)
    p.add_argument("--max-anchors", type=int, default=256)
    p.add_argument("--max-syn-anchors", type=int, default=48)
    p.add_argument("--epochs-train", type=int, default=3)
    p.add_argument("--skip-train", action="store_true")
    p.add_argument("--device", type=str, default="cuda")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    from torch.utils.data import DataLoader
    import pytorch_lightning as pl

    from synfonce.stage2.affect_specs import HUMOR_SPEC
    from synfonce.stage2.affect_stage1 import load_affect_stage1_checkpoint
    from synfonce.stage2.adapters.multibench_affect import AffectPairedAdapter
    from synfonce.stage2.assets import load_stage2_assets, sha256_file
    from synfonce.stage2.contracts import CandidateMode, SamplerBackend, Stage2ObjectiveConfig
    from synfonce.stage2.eval_probe import make_supervised_loader
    from synfonce.stage2.module import (
        AnchorIndexDataset,
        Stage2SynFoNCEModule,
        collate_anchor_indices,
    )
    from synfonce.stage2.same_label_bottleneck import (
        fit_frozen_humor_probe,
        measure_gradient_alignment,
        measure_repulsive_mass,
        probe_metrics,
    )

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    train_ad = AffectPairedAdapter(dataset_alias="humor", split="train", spec=HUMOR_SPEC)
    val_ad = AffectPairedAdapter(dataset_alias="humor", split="val", spec=HUMOR_SPEC)

    loaded = load_affect_stage1_checkpoint(args.stage1_ckpt, HUMOR_SPEC, strict=True)
    backend = loaded["backend"]
    backend.freeze_for_stage2()
    backend.to(device)
    backend.eval()

    ckpt_sha = sha256_file(args.stage1_ckpt)
    asset = load_stage2_assets(
        args.assets,
        expected_dataset_fingerprint=train_ad.dataset_fingerprint(),
        expected_sample_signatures=[
            train_ad.sample_signature(i) for i in range(len(train_ad))
        ],
        expected_modality_names=list(train_ad.modality_names),
        expected_checkpoint_sha256=ckpt_sha,
        required_K=args.K,
    )
    tables_mod1 = asset["tables_mod1"]
    tables_mod2 = asset["tables_mod2"]
    C1 = asset["C1"].to(device)
    C2 = asset["C2"].to(device)

    train_loader = make_supervised_loader(train_ad, batch_size=32, seed=args.seed)
    val_loader = make_supervised_loader(val_ad, batch_size=32, seed=args.seed + 1)

    def make_extract(be):
        def extract(loader):
            Xs, ys = [], []
            was = be.training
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
            if was:
                be.train()
            return torch.cat(Xs, 0), torch.cat(ys, 0)

        return extract

    extract = make_extract(backend)
    print("Fitting frozen humor probe on init features...")
    probe = fit_frozen_humor_probe(extract, train_loader)
    init_probe = probe_metrics(extract, train_loader, val_loader, fastsearch=True)
    print("init probe", init_probe)

    test1_rows = []
    configs = [
        (2, SamplerBackend.ADAPTIVE_KERNEL, "text_conditional"),
        (2, SamplerBackend.UNIFORM_ELIGIBLE, "text_random_marginal"),
        (1, SamplerBackend.ADAPTIVE_KERNEL, "vision_conditional"),
        (1, SamplerBackend.UNIFORM_ELIGIBLE, "vision_random_marginal"),
    ]
    for direction, sampler, tag in configs:
        tables = tables_mod1 if direction == 1 else tables_mod2
        C = C1 if direction == 1 else C2
        print(f"Test1 init {tag}...")
        row = measure_repulsive_mass(
            train_ad,
            backend,
            tables,
            conditioner=C,
            direction=direction,
            sampler=sampler,
            K=args.K,
            temperature=args.temperature,
            candidate_mode=CandidateMode.COPY_ANCHOR,
            experiment_seed=args.seed,
            epoch=0,
            max_anchors=args.max_anchors,
        )
        row["tag"] = tag
        row["fusion"] = "init"
        test1_rows.append(row)
        print(
            f"  R_same={row['mean_R_same']:.3f} "
            f"G_same={row['mean_G_same']:.3f} G_diff={row['mean_G_diff']:.3f} "
            f"cand_same={row['mean_frac_same_label_candidates']:.3f}"
        )

    print("Test1 init text_conditional real_pair...")
    row = measure_repulsive_mass(
        train_ad,
        backend,
        tables_mod2,
        conditioner=C2,
        direction=2,
        sampler=SamplerBackend.ADAPTIVE_KERNEL,
        K=args.K,
        temperature=args.temperature,
        candidate_mode=CandidateMode.REAL_PAIR,
        experiment_seed=args.seed,
        epoch=0,
        max_anchors=args.max_anchors,
    )
    row["tag"] = "text_conditional_real_pair"
    row["fusion"] = "init"
    test1_rows.append(row)
    print(f"  R_same={row['mean_R_same']:.3f}")

    (out_dir / "test1_repulsive_mass.json").write_text(
        json.dumps({"rows": test1_rows, "init_probe": init_probe}, indent=2) + "\n"
    )

    print("Test2 gradient alignment at init (humor CE on train subset)...")
    align_init = measure_gradient_alignment(
        train_ad,
        backend,
        tables_mod2,
        conditioner=C2,
        direction=2,
        sampler=SamplerBackend.ADAPTIVE_KERNEL,
        K=args.K,
        temperature=args.temperature,
        candidate_mode=CandidateMode.COPY_ANCHOR,
        experiment_seed=args.seed,
        epoch=0,
        probe=probe,
        val_indices=list(range(min(128, len(train_ad)))),
        max_syn_anchors=args.max_syn_anchors,
    )
    test2 = {
        "init": align_init,
        "note": (
            "Task gradient uses humor CE on a train subset (stage-two assets "
            "store train neighborhoods only). SynFoNCE grads use copy_anchor "
            "text-conditional sampling."
        ),
    }
    (out_dir / "test2_gradient_alignment.json").write_text(
        json.dumps(test2, indent=2) + "\n"
    )
    print(
        f"  A_same={align_init['A_same']:.4g} A_diff={align_init['A_diff']:.4g} "
        f"A_syn={align_init['A_syn']:.4g} cos_same={align_init['cos_same']:.3f}"
    )

    if not args.skip_train and args.epochs_train > 0:
        print(f"Short retrain {args.epochs_train} epochs...")
        loaded2 = load_affect_stage1_checkpoint(args.stage1_ckpt, HUMOR_SPEC, strict=True)
        backend2 = loaded2["backend"]
        backend2.freeze_for_stage2()
        obj = Stage2ObjectiveConfig(
            lambda_base=0.0,
            lambda_syn=1.0,
            beta_keep=0.1,
            temperature=args.temperature,
            enabled_directions=(2,),
            candidate_mode=CandidateMode.COPY_ANCHOR,
        )
        module = Stage2SynFoNCEModule(
            backend2,
            train_ad,
            args.assets,
            objective_cfg=obj,
            geometry_K=args.K,
            sampler=SamplerBackend.ADAPTIVE_KERNEL,
            experiment_seed=args.seed,
            optim_kwargs={"lr": 1e-4, "weight_decay": 0.0},
            assert_optimizer_params=True,
            expected_checkpoint_sha256=ckpt_sha,
        )
        ds = AnchorIndexDataset(valid_indices=module.valid_anchor_indices)
        loader = DataLoader(
            ds,
            batch_size=32,
            shuffle=True,
            collate_fn=collate_anchor_indices,
            num_workers=0,
        )
        trainer = pl.Trainer(
            accelerator="gpu" if device.type == "cuda" else "cpu",
            devices=1,
            max_epochs=args.epochs_train,
            enable_checkpointing=False,
            default_root_dir=str(out_dir / "short_train"),
            logger=False,
            enable_progress_bar=True,
            num_sanity_val_steps=0,
        )
        trainer.fit(module, loader)
        torch.save(
            backend2.encoder.fusion_transformer.state_dict(),
            out_dir / "short_train_last_fusion.pt",
        )
        backend2.eval()
        row = measure_repulsive_mass(
            train_ad,
            backend2,
            tables_mod2,
            conditioner=C2,
            direction=2,
            sampler=SamplerBackend.ADAPTIVE_KERNEL,
            K=args.K,
            temperature=args.temperature,
            candidate_mode=CandidateMode.COPY_ANCHOR,
            experiment_seed=args.seed,
            epoch=args.epochs_train - 1,
            max_anchors=args.max_anchors,
        )
        row["tag"] = "text_conditional"
        row["fusion"] = f"epoch{args.epochs_train - 1}"
        test1_rows.append(row)

        extract2 = make_extract(backend2)
        probe2 = fit_frozen_humor_probe(extract2, train_loader)
        align_final = measure_gradient_alignment(
            train_ad,
            backend2,
            tables_mod2,
            conditioner=C2,
            direction=2,
            sampler=SamplerBackend.ADAPTIVE_KERNEL,
            K=args.K,
            temperature=args.temperature,
            candidate_mode=CandidateMode.COPY_ANCHOR,
            experiment_seed=args.seed,
            epoch=args.epochs_train - 1,
            probe=probe2,
            val_indices=list(range(min(128, len(train_ad)))),
            max_syn_anchors=args.max_syn_anchors,
        )
        post_probe = probe_metrics(extract2, train_loader, val_loader, fastsearch=True)
        test2["epoch_final"] = align_final
        test2["post_probe"] = post_probe
        (out_dir / "test1_repulsive_mass.json").write_text(
            json.dumps(
                {
                    "rows": test1_rows,
                    "init_probe": init_probe,
                    "post_probe": post_probe,
                },
                indent=2,
            )
            + "\n"
        )
        (out_dir / "test2_gradient_alignment.json").write_text(
            json.dumps(test2, indent=2) + "\n"
        )
        print("final R_same", row["mean_R_same"])
        print(
            "final align",
            {k: align_final[k] for k in ("A_same", "A_diff", "A_syn", "cos_same")},
        )
        print("post probe", post_probe)

    text_cond = next(
        r for r in test1_rows if r["tag"] == "text_conditional" and r["fusion"] == "init"
    )
    text_rand = next(r for r in test1_rows if r["tag"] == "text_random_marginal")
    verdict = {
        "test1_elevated_same_label_mass": bool(
            text_cond["mean_R_same"] >= text_rand["mean_R_same"] + 0.1
        ),
        "test1_text_conditional_R_same": text_cond["mean_R_same"],
        "test1_text_random_R_same": text_rand["mean_R_same"],
        "test2_A_same_sign": (
            "helps"
            if align_init["A_same"] > 1e-6
            else ("hurts" if align_init["A_same"] < -1e-6 else "orthogonal")
        ),
        "test2_A_same": align_init["A_same"],
        "test2_A_diff": align_init["A_diff"],
        "test2_cos_same": align_init["cos_same"],
        "note": "Full bottleneck verdict requires Test 3 oracle ablations.",
    }
    (out_dir / "partial_verdict_tests_1_2.json").write_text(
        json.dumps(verdict, indent=2) + "\n"
    )
    print("partial verdict", verdict)
    print("Wrote", out_dir)


if __name__ == "__main__":
    main()
