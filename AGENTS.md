# Agent instructions

## CALMIP Olympe HPC

Whenever work involves **CALMIP**, the **Olympe** cluster, **`olympe.calmip.univ-toulouse.fr`**, Slurm jobs there (`sbatch`, `salloc`, partitions/QOS on Olympe), or filesystem paths **`/tmpdir`**, **`/store`**, or **`/users/$GROUPE/$USER`** in that environment:

1. **Read** [`docs/CALMIP_OLYMPE_HPC_OPERATING_SPECIFICATION.md`](docs/CALMIP_OLYMPE_HPC_OPERATING_SPECIFICATION.md) **before** proposing commands, Slurm scripts, storage layout, conda/module setup, or GPU usage.
2. **Follow** that document. If official CALMIP documentation or live commands on the cluster disagree with it, prefer the live system or current docs and note the conflict.

Quick reminders (details and templates are in the linked spec):

- Run substantive compute via **Slurm**, not login nodes.
- Jobs must use explicit **`--mem`** (and production jobs **`--time`**); do not set **`CUDA_VISIBLE_DEVICES`** manually.
- After **`salloc`**, **SSH to `$SLURM_NODELIST`** before running compute.
- Compute jobs use **`/tmpdir`**; **`/store`** is for archiving from a **login/front-end node after** jobs finish.
