# Stage-two SynFoNCE (core)

Reusable stage-two engine for **Synergy-Focused Noise Contrastive Estimation**.

This package implements the *algorithmic* stage-two path:

1. Offline neighbourhood geometry on frozen stage-one unimodal codes `C_d`.
2. Freeze encoders / adapters / projection; train fusion only.
3. Candidate construction with gradients through **all** candidates.
4. Structured `(B, C, D)` SynFoNCE loss + optional base term + keep term.
5. Diagnostics, assets, Lightning module, synthetic fixtures.

Legacy one-stage SynFoNCE under `synfonce/` is **not** modified.

## Conceptual objective

Stage two does **not** claim to optimize the mutual information
`I(Z'; Z'' | C_d)` directly.

Instead, for each direction `d`, the neighbourhood geometry defines a
**conditioning descriptor** `κ_d` (adaptive-kernel top-`M` neighbours with
ESS bandwidth control on `C_d`). The training loss is a
**conditional-InfoNCE-style surrogate** that pulls together multimodal
embeddings of neighbourhood mates while pushing apart non-mates, using
`κ_d` to choose positives / negatives.

A residual dependence `I(H_d; X_{\bar d} | κ_d)` may remain; the surrogate
does not eliminate it. Treat `κ_d` as the operational conditioning object,
not as an exact conditional-MI estimator.

## Defaults

| Symbol | Default | Role |
|--------|---------|------|
| `M` | 64 | Top-M neighbourhood size |
| `K` | 9 | Positives per anchor (`K ≤ M`) |
| ESS target | 32 | Adaptive-kernel bandwidth target (clipped to `[r_i, m_i]`) |
| Contrast space | pre-projection `Z` | SynFoNCE logits |

Anchors are valid only when they have **at least `K` eligible neighbours**.

## Eligibility vs batch compatibility

These are intentionally distinct:

- **Retrieval eligibility** (`retrieval_eligibility_key`): samples that may
  appear as neighbours of each other in geometry / sampling.
- **Batch compatibility** (`batch_compatibility_key`): samples that may be
  collated into the same forward pass under the declared
  `BatchInvariancePolicy`.

Exact-length policies group by compatibility key for encoding and scatter
results back to original dataset order so `C_d`, `Z_0`, and neighbourhood
indices stay aligned.

## Checkpoint concepts

- `stage1_init_checkpoint` — initialize a *new* stage-two run
  (strict load, freeze, fresh optimizer). Never pass this as Lightning
  `ckpt_path`.
- `resume_stage2_checkpoint` — resume an interrupted stage-two run.
- Assets store `checkpoint_sha256` and `backend_state_sha256`; the module
  requires `expected_checkpoint_sha256` and verifies both.

## Keep term

If `β_keep > 0`, cached stage-one `Z_0` (or an equivalent frozen teacher) is
**required**. Computing a “teacher” under `no_grad` with the current fusion
parameters is forbidden — it makes `L_keep` identically zero.

## Layout

| Path | Role |
|------|------|
| `contracts.py` | Protocols, configs, errors |
| `geometry.py` | Blockwise k-NN + ESS bandwidth |
| `sampling.py` | Anchor / candidate sampling |
| `assets.py` | Save / load stage-two assets |
| `candidates.py` | `copy_anchor` / `real_pair` (+ prototype stub) |
| `loss.py` | Structured SynFoNCE loss (`−∞` masking) |
| `objective.py` | Base + SynFoNCE + keep |
| `preprocess.py` | Offline asset build |
| `diagnostics.py` | Geometry / training diagnostics |
| `module.py` | Lightning module |
| `backends.py` | InfFusion backend |
| `synthetic.py` | Fixtures |
| `tests/` | Unit / integration tests |

## Entry points

```bash
# Synthetic smoke (preprocess + short train)
python main_synfonce_stage2.py mode=preprocess
python main_synfonce_stage2.py mode=train trainer.max_epochs=2
```

Config: `configs/train_synfonce_stage2.yaml`, `configs/model/synfonce_stage2.yaml`.

## Affect benchmarks (UR-FUNNY / MOSI / MUSTARD)

Shared bimodal vision–text path (does not change stage-one MultiBench):

| Piece | Path |
|-------|------|
| Specs | `affect_specs.py` (`humor` / `mosi` / `sarcasm`) |
| Adapter | `adapters/multibench_affect.py` (`AffectPairedAdapter`) |
| Stage-one reconstruct | `affect_stage1.py` |
| Checkpoint discovery | `checkpoint_discovery.py` |
| Configs | `configs/benchmark/synfonce_stage2_{urfunny,mosi,mustard}.yaml` |
| Slurm scripts | `run_scripts/synfonce_stage2_affect_*.sh` |

Canonical assets path (always pass explicitly in scripts):

```text
${ROOT}/seed_${SEED}/assets/stage2_assets.pt
```

```bash
# Example: MOSI text-conditioned pilot
ROOT=/tmpdir/${USER}/runs/synfonce_stage2_mosi
ASSETS=${ROOT}/seed_42/assets/stage2_assets.pt
BASELINE=/tmpdir/${USER}/runs/infmasking_multibench_affective_baseline

python main_synfonce_stage2.py --config-name=benchmark/synfonce_stage2_mosi \
  mode=preprocess seed=42 stage1_baseline_root="${BASELINE}" \
  output_root="${ROOT}" stage2_assets_path="${ASSETS}"

python main_synfonce_stage2.py --config-name=benchmark/synfonce_stage2_mosi \
  mode=train seed=42 stage1_baseline_root="${BASELINE}" \
  output_root="${ROOT}" stage2_assets_path="${ASSETS}" \
  variant=text_conditioned objective.enabled_directions=[2]

python main_synfonce_stage2.py --config-name=benchmark/synfonce_stage2_mosi \
  mode=test seed=42 stage1_baseline_root="${BASELINE}" \
  output_root="${ROOT}" stage2_assets_path="${ASSETS}" \
  variant=text_conditioned objective.enabled_directions=[2]
```

Direction 2 = condition on text (preferred pilot); direction 1 = vision;
`[1,2]` = symmetric canonical result. UR-FUNNY scripts remain as thin wrappers.

## Non-goals

- No changes to legacy SynFoNCE, MultiBench stage-one, or `trifeatures_fast/`.
- No audio in the first stage-two UR-FUNNY experiment (use vision–text only).
- Prototype candidate mode remains interface-only unless shapes match.
