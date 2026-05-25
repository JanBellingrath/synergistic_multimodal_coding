#!/usr/bin/env python3
"""Summarize Trifeatures synergy linear-probe results.

Reads eval logs at:
    /tmpdir/$USER/results/infmasking_trifeatures/eval_logs/*.log

Each log is expected to be the stdout of `mode=test` for a single
(model, seed) and to contain at least one line of the form:

    Linear probe (synergy): acc1=0.714  acc5=...  ...

If acc1 is in [0, 1], it is converted to percent. If acc1 is already in
[0, 100], it is left unchanged.

Outputs (to /tmpdir/$USER/results/infmasking_trifeatures/):
    trifeatures_synergy_summary.csv
        model,seed,ckpt_path,synergy_acc
    trifeatures_synergy_aggregate.csv
        model,n,mean_synergy_acc,std_synergy_acc
    trifeatures_synergy_report.md
        Human-readable report including comparison to target values.
"""

from __future__ import annotations

import csv
import os
import re
import statistics
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

USER = os.environ.get("USER", "unknown")
RESULTS_DIR = Path(f"/tmpdir/{USER}/results/infmasking_trifeatures")
EVAL_LOG_DIR = RESULTS_DIR / "eval_logs"
RUN_ROOT = Path(f"/tmpdir/{USER}/runs/infmasking_trifeatures")

LOG_NAME_RE = re.compile(r"^(?P<model>comm|infmasking)_seed_(?P<seed>\d+)\.log$")
SYN_LINE_RE = re.compile(
    r"Linear probe \(synergy\):\s*(?P<kvs>.+?)\s*$"
)
ACC1_RE = re.compile(r"\bacc1\s*=\s*(?P<v>[-+]?\d*\.?\d+)")
CKPT_RE = re.compile(r"^CKPT=(.+?)\s*$", re.MULTILINE)

TARGETS = {
    "comm":       (71.4, 3.47),
    "infmasking": (77.0, 4.22),
}


def parse_synergy_acc(log_text: str) -> Optional[float]:
    """Return the last reported synergy acc1 in the log, normalized to percent."""
    last: Optional[float] = None
    for m in SYN_LINE_RE.finditer(log_text):
        kvs = m.group("kvs")
        am = ACC1_RE.search(kvs)
        if am is None:
            continue
        last = float(am.group("v"))
    if last is None:
        return None
    if 0.0 <= last <= 1.0:
        return last * 100.0
    return last


def parse_ckpt_path(log_text: str) -> Optional[str]:
    m = CKPT_RE.search(log_text)
    if m is None:
        return None
    return m.group(1).strip()


def main() -> int:
    if not EVAL_LOG_DIR.exists():
        print(f"ERROR: eval log dir not found: {EVAL_LOG_DIR}", file=sys.stderr)
        return 1

    rows: List[Tuple[str, int, str, float]] = []
    missing: List[str] = []

    for log_path in sorted(EVAL_LOG_DIR.glob("*.log")):
        m = LOG_NAME_RE.match(log_path.name)
        if not m:
            print(f"skip: unrecognized log name {log_path.name}", file=sys.stderr)
            continue
        model = m.group("model")
        seed = int(m.group("seed"))
        text = log_path.read_text(errors="replace")
        acc = parse_synergy_acc(text)
        ckpt = parse_ckpt_path(text) or ""
        if acc is None:
            missing.append(log_path.name)
            print(
                f"WARN: no synergy acc1 in {log_path.name}", file=sys.stderr
            )
            continue
        rows.append((model, seed, ckpt, acc))

    rows.sort(key=lambda r: (r[0], r[1]))

    summary_csv = RESULTS_DIR / "trifeatures_synergy_summary.csv"
    aggregate_csv = RESULTS_DIR / "trifeatures_synergy_aggregate.csv"
    report_md = RESULTS_DIR / "trifeatures_synergy_report.md"

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    with summary_csv.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "seed", "ckpt_path", "synergy_acc"])
        for model, seed, ckpt, acc in rows:
            w.writerow([model, seed, ckpt, f"{acc:.4f}"])
    print(f"wrote {summary_csv}")

    by_model: Dict[str, List[float]] = {}
    for model, _seed, _ckpt, acc in rows:
        by_model.setdefault(model, []).append(acc)

    aggregates: Dict[str, Tuple[int, float, float]] = {}
    with aggregate_csv.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "n", "mean_synergy_acc", "std_synergy_acc"])
        for model in sorted(by_model.keys()):
            vals = by_model[model]
            n = len(vals)
            mean = sum(vals) / n if n else float("nan")
            std = statistics.stdev(vals) if n >= 2 else 0.0
            aggregates[model] = (n, mean, std)
            w.writerow([model, n, f"{mean:.4f}", f"{std:.4f}"])
    print(f"wrote {aggregate_csv}")

    lines: List[str] = []
    lines.append("# Trifeatures synergy linear-probe summary")
    lines.append("")
    lines.append(f"User: `{USER}`")
    lines.append(f"Results dir: `{RESULTS_DIR}`")
    lines.append("")
    lines.append("## Per-seed values")
    lines.append("")
    lines.append("| model | seed | synergy_acc (%) | ckpt |")
    lines.append("|---|---:|---:|---|")
    for model, seed, ckpt, acc in rows:
        ckpt_disp = ckpt.replace(str(RUN_ROOT), "$RUN_ROOT")
        lines.append(f"| {model} | {seed} | {acc:.2f} | `{ckpt_disp}` |")
    lines.append("")

    lines.append("## Aggregate")
    lines.append("")
    lines.append("| model | n | mean (%) | std (%) | target mean | target std |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for model in sorted(aggregates.keys()):
        n, mean, std = aggregates[model]
        if model in TARGETS:
            tm, ts = TARGETS[model]
            tm_s, ts_s = f"{tm:.2f}", f"{ts:.2f}"
        else:
            tm_s, ts_s = "n/a", "n/a"
        lines.append(
            f"| {model} | {n} | {mean:.2f} | {std:.2f} | {tm_s} | {ts_s} |"
        )
    lines.append("")

    lines.append("## Comparison to target")
    lines.append("")
    for model in sorted(aggregates.keys()):
        n, mean, std = aggregates[model]
        if model not in TARGETS:
            continue
        tm, ts = TARGETS[model]
        delta = mean - tm
        lines.append(
            f"- {model}: {mean:.2f} ± {std:.2f}  (target {tm:.2f} ± {ts:.2f}; "
            f"Δ_mean = {delta:+.2f})"
        )
    if missing:
        lines.append("")
        lines.append("## Missing logs (no synergy acc1 line)")
        for name in missing:
            lines.append(f"- {name}")
    lines.append("")

    report_md.write_text("\n".join(lines))
    print(f"wrote {report_md}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
