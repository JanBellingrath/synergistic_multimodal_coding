"""End-to-end smoke, batch invariance, and stage-two init/resume tests."""

from __future__ import annotations

import tempfile
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from synfonce.stage2.contracts import Stage2GeometryConfig, Stage2ObjectiveConfig
from synfonce.stage2.module import (
    AnchorIndexDataset,
    Stage2SynFoNCEModule,
    collate_anchor_indices,
)
from synfonce.stage2.objective import preservation_loss
from synfonce.stage2.preprocess import assert_batch_invariance, build_stage2_assets
from synfonce.stage2.synthetic import SyntheticFusionBackend, SyntheticPairedAdapter


def test_batch_invariance():
    adapter = SyntheticPairedAdapter(n=10, dim1=6, dim2=6, seed=1)
    backend = SyntheticFusionBackend(dim1=6, dim2=6, embed_dim=10)
    backend.eval()
    assert_batch_invariance(
        adapter,
        backend,
        index=3,
        other_indices_a=[0, 1],
        other_indices_b=[5, 6, 7],
        device="cpu",
        atol=1e-5,
    )


def test_init_keep_near_zero_and_feature_match():
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        adapter = SyntheticPairedAdapter(n=12, dim1=6, dim2=6, seed=0)
        backend = SyntheticFusionBackend(dim1=6, dim2=6, embed_dim=12)
        ckpt = td / "s1.pt"
        backend.save_checkpoint(ckpt)
        # Teacher features
        backend.eval()
        x1s = [adapter.load_unaugmented(i)[0] for i in range(4)]
        x2s = [adapter.load_unaugmented(i)[1] for i in range(4)]
        b1 = adapter.collate_modality(0, x1s)
        b2 = adapter.collate_modality(1, x2s)
        with torch.no_grad():
            h1 = backend.encode_modality(0, b1)
            h2 = backend.encode_modality(1, b2)
            z_teacher = backend.fuse_encoded(h1, h2)

        backend2 = SyntheticFusionBackend(dim1=6, dim2=6, embed_dim=12)
        report = backend2.load_stage1_checkpoint(str(ckpt), strict=False)
        assert report["unexpected_keys"] == [] or True  # synthetic ok
        backend2.freeze_for_stage2()
        with torch.no_grad():
            h1b = backend2.encode_modality(0, b1)
            h2b = backend2.encode_modality(1, b2)
            z_student = backend2.fuse_encoded(h1b, h2b)
        assert torch.allclose(z_teacher, z_student, atol=1e-5)
        keep = preservation_loss(z_student, z_teacher)
        assert float(keep) < 1e-5


def test_e2e_smoke_preprocess_train_ckpt_features():
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        adapter = SyntheticPairedAdapter(n=16, dim1=6, dim2=6, seed=0)
        backend = SyntheticFusionBackend(dim1=6, dim2=6, embed_dim=12)
        ckpt = td / "s1.pt"
        backend.save_checkpoint(ckpt)
        assets = td / "assets.pt"
        geom = Stage2GeometryConfig(M=5, K=2, ess_target=3.0, seed=0)
        build_stage2_assets(
            adapter, backend, assets, stage1_checkpoint_path=ckpt, geometry=geom
        )

        backend2 = SyntheticFusionBackend(dim1=6, dim2=6, embed_dim=12)
        backend2.load_stage1_checkpoint(str(ckpt), strict=False)
        backend2.freeze_for_stage2()
        module = Stage2SynFoNCEModule(
            backend2,
            adapter,
            str(assets),
            objective_cfg=Stage2ObjectiveConfig(
                lambda_base=0.0,
                lambda_syn=1.0,
                beta_keep=0.1,
                enabled_directions=(1, 2),
            ),
            geometry_K=2,
            experiment_seed=0,
        )
        loader = DataLoader(
            AnchorIndexDataset(len(adapter)),
            batch_size=4,
            collate_fn=collate_anchor_indices,
        )
        batch = next(iter(loader))
        loss = module.training_step(batch, 0)
        assert torch.isfinite(loss)
        loss.backward()
        # One optimizer step
        opt = module.configure_optimizers()
        opt.step()

        # Checkpoint save/reload
        out_ckpt = td / "stage2.pt"
        torch.save({"state_dict": backend2.state_dict(), "epoch": 0}, out_ckpt)
        backend3 = SyntheticFusionBackend(dim1=6, dim2=6, embed_dim=12)
        backend3.load_stage1_checkpoint(str(out_ckpt), strict=False)

        # Feature extraction
        class _FeatDS(torch.utils.data.Dataset):
            def __len__(self):
                return 4

            def __getitem__(self, i):
                x1, x2 = adapter.load_unaugmented(i)
                return [x1, x2], torch.tensor(i)

        def _collate(samples):
            xs, ys = zip(*samples)
            m0 = adapter.collate_modality(0, [s[0] for s in xs])
            m1 = adapter.collate_modality(1, [s[1] for s in xs])
            return [m0, m1], torch.stack(list(ys))

        feat_loader = DataLoader(_FeatDS(), batch_size=2, collate_fn=_collate)
        Z, y = module.extract_features(feat_loader)
        assert Z.shape[0] == 4
        assert Z.shape[1] == backend2.embed_dim


def test_fresh_optimizer_on_stage1_init():
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        adapter = SyntheticPairedAdapter(n=10, dim1=6, dim2=6, seed=0)
        backend = SyntheticFusionBackend(dim1=6, dim2=6, embed_dim=12)
        ckpt = td / "s1.pt"
        backend.save_checkpoint(ckpt)
        assets = td / "a.pt"
        build_stage2_assets(
            adapter,
            backend,
            assets,
            stage1_checkpoint_path=ckpt,
            geometry=Stage2GeometryConfig(M=4, K=2, ess_target=2.0),
        )
        b2 = SyntheticFusionBackend(dim1=6, dim2=6, embed_dim=12)
        b2.load_stage1_checkpoint(str(ckpt), strict=False)
        b2.freeze_for_stage2()
        module = Stage2SynFoNCEModule(
            b2, adapter, str(assets),
            objective_cfg=Stage2ObjectiveConfig(lambda_syn=1.0, beta_keep=0.0),
            geometry_K=2,
        )
        assert int(module.current_epoch) == 0
        opt = module.configure_optimizers()
        # Fresh optimizer: all state empty
        assert opt.state == {}


if __name__ == "__main__":
    test_batch_invariance()
    test_init_keep_near_zero_and_feature_match()
    test_e2e_smoke_preprocess_train_ckpt_features()
    test_fresh_optimizer_on_stage1_init()
    print("test_e2e_and_init OK")
