#!/usr/bin/env python3
"""Collect per-seed test_result.jsonl rows and print a five-seed summary."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from synfonce.stage2.reporting import Stage2ResultRow, summarize_paired_deltas, write_results_csv


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--root",
        type=Path,
        default=Path(f"/tmpdir/{Path.home().name}/runs/synfonce_stage2_urfunny"),
    )
    p.add_argument("--variant", default="text_conditioned")
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    args = p.parse_args()

    rows = []
    for seed in args.seeds:
        path = args.root / f"seed_{seed}" / args.variant / "test_result.jsonl"
        if not path.is_file():
            print(f"[skip] missing {path}")
            continue
        for line in path.read_text().splitlines():
            d = json.loads(line)
            # paired_test_delta is computed in __post_init__
            d.pop("paired_test_delta", None)
            rows.append(Stage2ResultRow(**d))

    out = args.root / f"summary_{args.variant}.csv"
    write_results_csv(rows, out)
    summary = summarize_paired_deltas(rows)
    print(json.dumps(summary, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
