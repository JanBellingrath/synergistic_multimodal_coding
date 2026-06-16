#!/usr/bin/env python3
"""Evaluate MultiBench best-validation checkpoints on the test split.

This is the paper-style comparison pass: training selects the checkpoint by
validation linear-probe acc1, then this script runs ``mode=test`` so the
linear probe is scored on the held-out test dataloader.
"""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence


SEEDS = (42, 43, 44, 45, 46)


DATASET_OVERRIDES: Dict[str, List[str]] = {
    "mosi": [
        "optim.lr=1e-3",
        "model.model.loss_kwargs.temperature=0.1",
        "model.model.loss_kwargs.mask_lambda=0.25",
        "+model.model.encoder.mask_ratio=0.8",
        "+model.model.encoder.num_mask=5",
    ],
    "humor": [
        "optim.lr=1e-3",
        "model.model.loss_kwargs.temperature=0.05",
        "model.model.loss_kwargs.mask_lambda=2",
        "+model.model.encoder.mask_ratio=0.5",
        "+model.model.encoder.num_mask=4",
        "+model.model.loss_kwargs.weights=[1,1,1,1,5]",
    ],
    "sarcasm": [
        "optim.weight_decay=5e-2",
        "optim.lr=1e-3",
        "model.model.loss_kwargs.temperature=0.05",
        "model.model.loss_kwargs.mask_lambda=1",
        "+model.model.encoder.mask_ratio=0.5",
        "+model.model.encoder.num_mask=5",
    ],
}


SYN_TEMPERATURE = {
    "mosi": "0.1",
    "humor": "0.05",
    "sarcasm": "0.05",
}


class EvalRun:
    def __init__(
        self,
        model: str,
        dataset: str,
        seed: int,
        ckpt_path: Path,
        val_acc1: float,
        lambda_syn: Optional[str] = None,
    ) -> None:
        self.model = model
        self.dataset = dataset
        self.seed = seed
        self.ckpt_path = ckpt_path
        self.val_acc1 = val_acc1
        self.lambda_syn = lambda_syn

    @property
    def run_id(self) -> str:
        if self.model == "synfonce":
            return f"{self.model}_{self.dataset}_lambda_{self.lambda_syn}_seed_{self.seed}"
        return f"{self.model}_{self.dataset}_seed_{self.seed}"


def parse_ckpt_acc(path: Path) -> Optional[float]:
    match = re.search(r"acc1=([0-9.]+)\.ckpt$", path.name)
    if match is None:
        return None
    return float(match.group(1))


def best_checkpoint(run_dir: Path) -> Optional[Path]:
    ckpts = list(run_dir.glob("logs/version_*/checkpoints/*.ckpt"))
    if not ckpts:
        return None
    return max(ckpts, key=lambda path: parse_ckpt_acc(path) or float("-inf"))


def discover_lambdas(synfonce_root: Path, dataset: str) -> List[str]:
    dataset_dir = synfonce_root / "SynFoNCE" / dataset
    lambdas = set()
    for path in dataset_dir.glob("lambda_*_seed_*"):
        match = re.match(r"lambda_(.+)_seed_\d+$", path.name)
        if match:
            lambdas.add(match.group(1))
    return sorted(lambdas, key=lambda value: float(value))


def collect_runs(args: argparse.Namespace) -> List[EvalRun]:
    runs: List[EvalRun] = []

    for dataset in args.datasets:
        if dataset not in DATASET_OVERRIDES:
            raise ValueError(f"Unsupported dataset: {dataset}")

        if "infmasking" in args.models:
            for seed in args.seeds:
                run_dir = (
                    args.baseline_root
                    / "InfMasking"
                    / dataset
                    / f"seed_{seed}"
                )
                ckpt = best_checkpoint(run_dir)
                if ckpt is None:
                    print(f"[skip] missing InfMasking checkpoint: {run_dir}", flush=True)
                    continue
                runs.append(
                    EvalRun(
                        model="infmasking",
                        dataset=dataset,
                        seed=seed,
                        ckpt_path=ckpt,
                        val_acc1=parse_ckpt_acc(ckpt) or float("nan"),
                    )
                )

        if "synfonce" in args.models:
            lambdas = args.lambdas or discover_lambdas(args.synfonce_root, dataset)
            for lambda_syn in lambdas:
                for seed in args.seeds:
                    run_dir = (
                        args.synfonce_root
                        / "SynFoNCE"
                        / dataset
                        / f"lambda_{lambda_syn}_seed_{seed}"
                    )
                    ckpt = best_checkpoint(run_dir)
                    if ckpt is None:
                        print(f"[skip] missing SynFoNCE checkpoint: {run_dir}", flush=True)
                        continue
                    runs.append(
                        EvalRun(
                            model="synfonce",
                            dataset=dataset,
                            seed=seed,
                            lambda_syn=lambda_syn,
                            ckpt_path=ckpt,
                            val_acc1=parse_ckpt_acc(ckpt) or float("nan"),
                        )
                    )

    return runs


def command_for_run(args: argparse.Namespace, run: EvalRun) -> List[str]:
    command = [
        str(args.python),
        "main_multibench.py",
        f"seed={run.seed}",
        "trainer.strategy=auto",
        f"trainer.default_root_dir={args.output_root}",
        "trainer.accelerator=gpu",
        "trainer.devices=1",
        f"data.data_module.dataset={run.dataset}",
        f"model={run.model}",
        "mode=test",
        f"+ckpt_path='{run.ckpt_path}'",
        f"+exp_name={run.run_id}",
    ]
    command.extend(DATASET_OVERRIDES[run.dataset])

    if run.model == "synfonce":
        command.extend(
            [
                f"+data.data_module.synfonce_k_step={args.synfonce_k_step}",
                f"model.model.lambda_syn={run.lambda_syn}",
                f"model.model.synfonce_temperature={SYN_TEMPERATURE[run.dataset]}",
                "+synfonce_reference.negative_sampler=random_pairs",
                f"+synfonce_reference.k_step={args.synfonce_k_step}",
            ]
        )

    return command


def parse_scores(output: str, dataset: str) -> Dict[str, float]:
    pattern = re.compile(rf"Linear probe \({re.escape(dataset)}\): (?P<scores>.+)")
    matches = pattern.findall(output)
    if not matches:
        return {}
    scores: Dict[str, float] = {}
    for key, value in re.findall(r"([A-Za-z0-9_]+)=([0-9.]+)", matches[-1]):
        scores[key] = float(value)
    return scores


def write_tsv(path: Path, rows: Sequence[Dict[str, object]]) -> None:
    columns = [
        "model",
        "dataset",
        "seed",
        "lambda_syn",
        "val_acc1",
        "test_acc1",
        "test_acc5",
        "test_roc_auc",
        "ckpt_path",
        "log_path",
    ]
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
        )
        log_path.write_text(proc.stdout)
        scores = parse_scores(proc.stdout, run.dataset)

        row: Dict[str, object] = {
            "model": run.model,
            "dataset": run.dataset,
            "seed": run.seed,
            "lambda_syn": run.lambda_syn or "",
            "val_acc1": run.val_acc1,
            "test_acc1": scores.get("acc1", ""),
            "test_acc5": scores.get("acc5", ""),
            "test_roc_auc": scores.get("roc_auc", ""),
            "ckpt_path": run.ckpt_path,
            "log_path": log_path,
            "returncode": proc.returncode,
        }
        rows.append(row)

        with (args.result_dir / "results.jsonl").open("a") as handle:
            handle.write(json.dumps(row, default=str) + "\n")

        if proc.returncode != 0:
            raise RuntimeError(f"Evaluation failed for {run.run_id}; see {log_path}")

    if rows:
        write_tsv(args.result_dir / "results.tsv", rows)
    return rows


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--datasets", nargs="+", default=["mosi"])
    parser.add_argument("--models", nargs="+", choices=["infmasking", "synfonce"], default=["infmasking", "synfonce"])
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--lambdas", nargs="*", default=None, help="SynFoNCE lambdas to evaluate; default discovers all present.")
    parser.add_argument("--baseline-root", type=Path, default=Path("/tmpdir/bellingr/runs/infmasking_multibench_affective_baseline"))
    parser.add_argument("--synfonce-root", type=Path, default=Path("/tmpdir/bellingr/runs/synfonce_multibench_affective"))
    parser.add_argument("--output-root", type=Path, default=Path("/tmpdir/bellingr/runs/multibench_best_ckpt_test_eval"))
    parser.add_argument("--result-dir", type=Path, default=Path("/tmpdir/bellingr/results/multibench_best_ckpt_test_eval"))
    parser.add_argument("--synfonce-k-step", type=int, default=9)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    args.result_dir.mkdir(parents=True, exist_ok=True)
    runs = collect_runs(args)
    print(f"[discover] {len(runs)} checkpoint(s) selected", flush=True)
    for run in runs:
        print(f"[ckpt] {run.run_id} val_acc1={run.val_acc1:.4f} path={run.ckpt_path}", flush=True)
    run_eval(args, runs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
