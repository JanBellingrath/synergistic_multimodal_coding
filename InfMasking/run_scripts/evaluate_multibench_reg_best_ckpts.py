#!/usr/bin/env python3
"""Evaluate MultiBench regression best-validation checkpoints on the test split."""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence


SEEDS = (42, 43, 44, 45, 46)
DATASET = "visionandtouch"
VT_EE_OVERRIDES = [
    "model.model.encoder.embed_dim=128",
    "linear_probing.use_sklearn=true",
    "linear_probing._target_=evaluation.linear_probe_reg.LinearProbingRegCallback",
    "~linear_probing.fastsearch",
    "optim.lr=1e-4",
    "model.model.loss_kwargs.temperature=0.1",
    "model.model.loss_kwargs.mask_lambda=1",
    "+model.model.encoder.mask_ratio=0.5",
    "+model.model.encoder.num_mask=4",
    "+model.model.loss_kwargs.weights=[1,1,1,1,5]",
]


class EvalRun:
    def __init__(
        self,
        model: str,
        seed: int,
        ckpt_path: Path,
        val_mse: float,
        lambda_syn: Optional[str] = None,
    ) -> None:
        self.model = model
        self.seed = seed
        self.ckpt_path = ckpt_path
        self.val_mse = val_mse
        self.lambda_syn = lambda_syn

    @property
    def run_id(self) -> str:
        if self.model == "synfonce":
            return f"{self.model}_{DATASET}_lambda_{self.lambda_syn}_seed_{self.seed}"
        return f"{self.model}_{DATASET}_seed_{self.seed}"


def parse_ckpt_mse(path: Path) -> Optional[float]:
    match = re.search(r"mse=([0-9.]+)\.ckpt$", path.name)
    if match is None:
        return None
    return float(match.group(1))


def best_checkpoint(run_dir: Path) -> Optional[Path]:
    ckpts = list(run_dir.glob("logs/version_*/checkpoints/*.ckpt"))
    if not ckpts:
        return None
    return min(ckpts, key=lambda path: parse_ckpt_mse(path) or float("inf"))


def best_checkpoint_version0(run_dir: Path) -> Optional[Path]:
    """Prefer version_0 checkpoints when a run was restarted (version_1)."""
    v0 = list(run_dir.glob("logs/version_0/checkpoints/*.ckpt"))
    if v0:
        return min(v0, key=lambda path: parse_ckpt_mse(path) or float("inf"))
    return best_checkpoint(run_dir)


def discover_lambdas(synfonce_root: Path) -> List[str]:
    dataset_dir = synfonce_root / "SynFoNCE" / DATASET
    lambdas = set()
    for path in dataset_dir.glob("lambda_*_seed_*"):
        match = re.match(r"lambda_(.+)_seed_\d+$", path.name)
        if match:
            lambdas.add(match.group(1))
    return sorted(lambdas, key=lambda value: float(value))


def collect_runs(args: argparse.Namespace) -> List[EvalRun]:
    runs: List[EvalRun] = []
    if "infmasking" in args.models:
        for seed in args.seeds:
            run_dir = args.baseline_root / "InfMasking" / DATASET / f"seed_{seed}"
            ckpt = best_checkpoint(run_dir)
            if ckpt is None:
                print(f"[skip] missing InfMasking checkpoint: {run_dir}", flush=True)
                continue
            runs.append(EvalRun("infmasking", seed, ckpt, parse_ckpt_mse(ckpt) or float("nan")))

    if "synfonce" in args.models:
        for lambda_syn in args.lambdas or discover_lambdas(args.synfonce_root):
            for seed in args.seeds:
                run_dir = args.synfonce_root / "SynFoNCE" / DATASET / f"lambda_{lambda_syn}_seed_{seed}"
                ckpt = best_checkpoint_version0(run_dir)
                if ckpt is None:
                    print(f"[skip] missing SynFoNCE checkpoint: {run_dir}", flush=True)
                    continue
                val_mse = parse_ckpt_mse(ckpt) or float("nan")
                if args.max_val_mse is not None and val_mse > args.max_val_mse:
                    print(f"[skip] SynFoNCE val_mse={val_mse:.6f} > {args.max_val_mse}: {run_dir}", flush=True)
                    continue
                runs.append(EvalRun("synfonce", seed, ckpt, val_mse, lambda_syn))
    return runs


def command_for_run(args: argparse.Namespace, run: EvalRun) -> List[str]:
    command = [
        str(args.python),
        "main_multibench_reg.py",
        f"seed={run.seed}",
        "trainer.strategy=auto",
        f"trainer.default_root_dir={args.output_root}",
        f"trainer.accelerator={args.accelerator}",
        "trainer.devices=1",
        f"data.data_module.dataset={DATASET}",
        "data.data_module.num_workers=4",
        f"model={run.model}",
        "mode=test",
        "+trainer.limit_test_batches=1",
        f"+ckpt_path='{run.ckpt_path}'",
        f"+exp_name={run.run_id}",
    ]
    command.extend(VT_EE_OVERRIDES)
    if run.model == "synfonce":
        command.extend(
            [
                f"+data.data_module.synfonce_k_step={args.synfonce_k_step}",
                f"model.model.lambda_syn={run.lambda_syn}",
                "model.model.synfonce_temperature=0.1",
                "+synfonce_reference.negative_sampler=random_pairs",
                f"+synfonce_reference.k_step={args.synfonce_k_step}",
            ]
        )
    return command


def parse_scores(output: str) -> Dict[str, float]:
    info = re.search(r"Test MSE/R2/Pearson-r:\s*([0-9.eE+-]+)/([0-9.eE+-]+)/([0-9.eE+-]+)", output)
    if info:
        return {"mse": float(info.group(1)), "r2": float(info.group(2)), "pearson_r": float(info.group(3))}

    pattern = re.compile(rf"Linear probe - regression \({DATASET}\): (?P<scores>.+)")
    matches = pattern.findall(output)
    if matches:
        return {k: float(v) for k, v in re.findall(r"([A-Za-z0-9_]+)=(-?[0-9.]+)", matches[-1])}
    return {}


def write_tsv(path: Path, rows: Sequence[Dict[str, object]]) -> None:
    columns = ["model", "dataset", "seed", "lambda_syn", "val_mse", "test_mse", "test_r2", "test_pearson_r", "ckpt_path", "log_path"]
    with path.open("w") as handle:
        handle.write("\t".join(columns) + "\n")
        for row in rows:
            handle.write("\t".join(str(row.get(column, "")) for column in columns) + "\n")


def run_eval(args: argparse.Namespace, runs: Iterable[EvalRun]) -> List[Dict[str, object]]:
    args.result_dir.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, object]] = []
    for run in runs:
        command = command_for_run(args, run)
        log_path = args.result_dir / f"{run.run_id}.log"
        print(f"[eval] {run.run_id}", flush=True)
        print("       " + " ".join(command), flush=True)
        if args.dry_run:
            continue

        proc = subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            cwd=args.repo_root,
            check=False,
            env={
                **dict(**__import__("os").environ),
                "REPO_ROOT": str(args.repo_root.resolve()),
                "PYTHONPATH": str(args.repo_root.resolve()),
                "HDF5_USE_FILE_LOCKING": "FALSE",
            },
        )
        log_path.write_text(proc.stdout)
        scores = parse_scores(proc.stdout)
        row: Dict[str, object] = {
            "model": run.model,
            "dataset": DATASET,
            "seed": run.seed,
            "lambda_syn": run.lambda_syn or "",
            "val_mse": run.val_mse,
            "test_mse": scores.get("mse", ""),
            "test_r2": scores.get("r2", ""),
            "test_pearson_r": scores.get("pearson_r", ""),
            "ckpt_path": run.ckpt_path,
            "log_path": log_path,
            "returncode": proc.returncode,
        }
        rows.append(row)
        with (args.result_dir / "results.jsonl").open("a") as handle:
            handle.write(json.dumps(row, default=str) + "\n")
        if proc.returncode != 0 and not scores:
            raise RuntimeError(f"Evaluation failed for {run.run_id}; see {log_path}")

    if rows:
        write_tsv(args.result_dir / "results.tsv", rows)
    return rows


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--models", nargs="+", choices=["infmasking", "synfonce"], default=["infmasking", "synfonce"])
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--lambdas", nargs="*", default=None)
    parser.add_argument("--baseline-root", type=Path, default=Path("/tmpdir/bellingr/runs/infmasking_multibench_vt_ee_baseline"))
    parser.add_argument("--synfonce-root", type=Path, default=Path("/tmpdir/bellingr/runs/synfonce_multibench_vt_ee"))
    parser.add_argument("--output-root", type=Path, default=Path("/tmpdir/bellingr/runs/multibench_reg_best_ckpt_test_eval"))
    parser.add_argument("--result-dir", type=Path, default=Path("/tmpdir/bellingr/results/multibench_reg_best_ckpt_test_eval"))
    parser.add_argument("--synfonce-k-step", type=int, default=9)
    parser.add_argument("--accelerator", choices=["gpu", "cpu"], default="gpu")
    parser.add_argument("--max-val-mse", type=float, default=None, help="Skip SynFoNCE runs with val MSE above this (incomplete runs).")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    runs = collect_runs(args)
    print(f"[discover] {len(runs)} checkpoint(s) selected", flush=True)
    for run in runs:
        print(f"[ckpt] {run.run_id} val_mse={run.val_mse:.6f} path={run.ckpt_path}", flush=True)
    run_eval(args, runs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
