# Synergistic Multimodal Coding

Research codebase for studying **synergy-aware multimodal representation learning** on the Trifeatures benchmark, extending [InfMasking](https://github.com/Duplums/InfMasking) with **SynfoNCE** and improved conditional-negative samplers.

## Layout

| Directory | Description |
|-----------|-------------|
| [`InfMasking/`](InfMasking/) | Upstream InfMasking + modular `synfonce/` extension (Lightning/Hydra). Includes the `relational_invalid` negative sampler. |
| [`trifeatures_fast/`](trifeatures_fast/) | Single-GPU reimplementation for fast iteration on CALMIP Olympe. Adds `relational_invalid` and **`synthetic_relational`** samplers (pinned marginals, balanced negatives). |
| [`docs/`](docs/) | HPC operating notes (CALMIP Olympe). |

## Key features

- **SynfoNCE**: conditional synergy-biased contrastive regularizer on top of CoMM / InfMasking.
- **Negative samplers** (`trifeatures_fast`):
  - `knn` — conditioner-space KNN baseline.
  - `relational_invalid` — negatives break the synergy relation with the anchor.
  - `synthetic_relational` — off-manifold pairs with marginals byte-pinned to the anchor; only the synergy-constitutive feature varies.
- **SynfoNCE-pure mode**: `disable_base_loss=True` trains on SynfoNCE alone (no CoMM/InfMasking forward).

## Quick start (trifeatures_fast)

```bash
cd trifeatures_fast
pip install -e .

python scripts/run_train.py \
  --negative-sampler synthetic_relational \
  --disable-base-loss \
  --no-infmasking \
  --lambda-syn 1.0 \
  --epochs 80
```

Overnight sweep (Slurm on Olympe):

```bash
sbatch slurm/overnight_synthetic.sbatch
```

See each subproject's README for full details.
