# Stage-two SynFoNCE (reusable core)

This package implements the **stage-two** SynFoNCE engine beside the legacy
one-stage path under `synfonce/`. It does **not** replace MultiBench
`SynFoNCEModel` or Trifeatures SynFoNCE.

## Pipeline

1. **Stage one** (existing): train InfMasking / CoMM end-to-end.
2. **Offline preprocess**: freeze stage-one unimodal towers, compute
   \(C_d = \mathrm{norm}(P_d(H_d^0))\), build adaptive-kernel top-\(M\)
   neighborhoods on the **training split only**, write a versioned asset.
3. **Stage two**: load stage-one weights, freeze encoders / adapters /
   projection head, train **only** the fusion module \(g_\theta\) with

\[
\mathcal{L}_{\mathrm{stage2}}
=
\lambda_{\mathrm{base}}\mathcal{L}_{\mathrm{base}}
+
\lambda_{\mathrm{syn}}(e)\mathcal{L}_{\mathrm{SynFoNCE}}
+
\beta_{\mathrm{keep}}\mathcal{L}_{\mathrm{keep}}.
\]

Default SynFoNCE contrast space is the **pre-projection** fused representation
\(Z\) (what the linear probe consumes). Projected space is an explicit ablation
only (`contrast_space=projected_ablation`).

## Candidate modes

- `copy_anchor` (main): every candidate in an anchor row receives the same
  conditioned representation \(H_{d,i}^0\); only the other modality varies /
  is augmented.
- `real_pair` (control): natural neighboring pairs; permits conditioner
  identity leakage (diagnosed explicitly).
- `prototype`: interface only; raises unless the adapter/backend declares
  shape-compatible tokenwise averaging.

## Gradients

Frozen towers may run under `no_grad`. Fusion runs **with** gradients for
**all** candidates (positives and negatives). Do not reuse the legacy
`no_grad` neighbor encoding path.

## Batch invariance

Because affective `Transformer.pad_value` is unused in `forward`, encodings
can depend on batch padding. Adapters must declare
`batch_invariance_policy` (`fixed_global_pad_length` or
`exact_length_homogeneous_batches`, or `fixed_shape_no_padding` for vector
fixtures). The policy is fingerprinted in the asset. Acceptance test:
same unaugmented sample alone vs in two valid batches → same \(H_d\), \(C_d\),
\(Z^0\).

## Checkpoints

- `stage1_init_checkpoint`: initialize a **new** stage-two run (strict load,
  freeze, **fresh** optimizer, epoch 0). Never pass as Lightning
  `trainer.fit(..., ckpt_path=...)`.
- `resume_stage2_checkpoint`: resume an interrupted stage-two run.

Outputs must use a separate directory and must not overwrite stage-one
checkpoints or preprocess assets. Stage-two checkpoints store the **full**
model state for `extract_features` / linear probing.

## Information-theoretic language (caveats)

Equal weighting of the two conditioning directions is **PID-principled** in
the heuristic sense that synergy \(S\) receives twice the coefficient of either
unique component. The implemented unsupervised loss optimizes a two-view
conditional contrastive objective \(I(Z';Z''\mid C_d)\), **not**
\(I(T;X_{\bar d}\mid X_d)\). Kernel \(k\)-NN sampling only approximates
\(p(X_{\bar d}\mid C_d=C_{d,i})\).

Allowed descriptors: conditional; PID-principled; non-redundancy-biased;
biased toward unique + synergistic information.

**Do not claim** exact PID isolation or an exact conditional-MI lower bound
under finite approximate \(k\)-NN sampling.

## API for future benchmark adapters

Implement `PairedDatasetAdapter` (stable IDs, unaugmented load, per-modality
augment/collate, optional eligibility / batch-compatibility keys, fingerprint,
batch-invariance policy) and wrap the stage-one model with
`FrozenFusionBackend` / `InfMaskingFusionBackend`.

Do not hard-code UR-FUNNY / MOSI / MUSTARD / Vision&Touch policies in this
package — those belong in a later adapter phase.

## Entry points

- Preprocess + synthetic train smoke: `python main_synfonce_stage2.py`
- Configs: `configs/train_synfonce_stage2.yaml`, `configs/model/synfonce_stage2.yaml`
- Tests: `python -m synfonce.stage2.tests.test_loss` (etc.) from `InfMasking/`

## Legacy path

Unchanged: `synfonce/loss.py`, `preprocess.py`, `dataset.py`, `pl_modules.py`,
`pl_modules/synfonce_module.py`, `dataset/multibench.py`,
`configs/model/synfonce.yaml`, and all of `trifeatures_fast/`.
