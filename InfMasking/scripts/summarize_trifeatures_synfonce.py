#!/usr/bin/env python3
"""Summarize SynfoNCE Trifeatures eval results and compare against the baseline.

Reads SynfoNCE eval logs at:
    /tmpdir/$USER/results/infmasking_trifeatures/eval_logs_synfonce/*.log

Also reads (if present) the matching *baseline* eval logs at:
    /tmpdir/$USER/results/infmasking_trifeatures/eval_logs/*.log

For each (model, seed) we extract the *last* line of each of the four
linear-probe rows:

    Linear probe (share):    acc1=...  ...
    Linear probe (unique1):  acc1=...  ...
    Linear probe (unique2):  acc1=...  ...
    Linear probe (synergy):  acc1=...  ...

so we can report not only synergy but also redundancy (share) and uniqueness,
which is exactly what Section 11 of the SynfoNCE spec asks for.

Outputs (under `RESULTS_DIR/`):
    trifeatures_synfonce_summary.csv
    trifeatures_synfonce_aggregate.csv
    trifeatures_synfonce_vs_baseline.csv
    trifeatures_synfonce_report.md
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
SYN_LOG_DIR = RESULTS_DIR / "eval_logs_synfonce"
BASE_LOG_DIR = RESULTS_DIR / "eval_logs"
RUN_ROOT = Path(f"/tmpdir/{USER}/runs/infmasking_trifeatures")

LOG_NAME_RE = re.compile(r"^(?P<model>comm|infmasking)_seed_(?P<seed>\d+)\.log$")
ACC1_RE = re.compile(r"\bacc1\s*=\s*(?P<v>[-+]?\d*\.?\d+)")
CKPT_RE = re.compile(r"^CKPT=(.+?)\s*$", re.MULTILINE)
LAMBDA_RE = re.compile(r"^LAMBDA_SYN=(?P<v>[-+]?\d*\.?\d+)", re.MULTILINE)
K_RE = re.compile(r"^K=(?P<v>\d+)", re.MULTILINE)

PROBE_LINES = {
    "share":   re.compile(r"Linear probe \(share\):\s*(?P<kvs>.+?)\s*$"),
    "unique1": re.compile(r"Linear probe \(unique1\):\s*(?P<kvs>.+?)\s*$"),
    "unique2": re.compile(r"Linear probe \(unique2\):\s*(?P<kvs>.+?)\s*$"),
    "synergy": re.compile(r"Linear probe \(synergy\):\s*(?P<kvs>.+?)\s*$"),
}

# Baselines reported in the README for comparison.
TARGETS_INFMASKING_README = {
    "comm":       {"share": 99.9, "unique": 86.8, "synergy": 71.4},
    "infmasking": {"share": 99.9, "unique": 90.6, "synergy": 77.0},
}


def _last_acc1(text: str, pattern: re.Pattern) -> Optional[float]:
    last: Optional[float] = None
    for m in pattern.finditer(text):
        am = ACC1_RE.search(m.group("kvs"))
        if am is None:
            continue
        last = float(am.group("v"))
    if last is None:
        return None
    return last * 100.0 if 0.0 <= last <= 1.0 else last


def parse_log(text: str) -> Dict[str, Optional[float]]:
    return {name: _last_acc1(text, pat) for name, pat in PROBE_LINES.items()}


def parse_str(text: str, pattern: re.Pattern) -> Optional[str]:
    m = pattern.search(text)
    return m.group(1).strip() if m else None


def collect(log_dir: Path) -> List[Dict]:
    rows: List[Dict] = []
    if not log_dir.exists():
        return rows
    for log_path in sorted(log_dir.glob("*.log")):
        m = LOG_NAME_RE.match(log_path.name)
        if not m:
            continue
        text = log_path.read_text(errors="replace")
        probes = parse_log(text)
        rows.append({
            "model": m.group("model"),
            "seed": int(m.group("seed")),
            "ckpt": parse_str(text, CKPT_RE) or "",
            "lambda_syn": parse_str(text, LAMBDA_RE),
            "k": parse_str(text, K_RE),
            **probes,
        })
    rows.sort(key=lambda r: (r["model"], r["seed"]))
    return rows


def aggregate(rows: List[Dict]) -> Dict[str, Dict[str, Tuple[int, float, float]]]:
    """Return {model: {metric: (n, mean, std)}}."""
    out: Dict[str, Dict[str, List[float]]] = {}
    for r in rows:
        bucket = out.setdefault(r["model"], {})
        for metric in PROBE_LINES.keys():
            v = r.get(metric)
            if v is None:
                continue
            bucket.setdefault(metric, []).append(v)
    agg: Dict[str, Dict[str, Tuple[int, float, float]]] = {}
    for model, mm in out.items():
        agg[model] = {}
        for metric, vals in mm.items():
            n = len(vals)
            mean = sum(vals) / n if n else float("nan")
            std = statistics.stdev(vals) if n >= 2 else 0.0
            agg[model][metric] = (n, mean, std)
    return agg


def main() -> int:
    if not SYN_LOG_DIR.exists():
        print(f"ERROR: SynfoNCE eval log dir not found: {SYN_LOG_DIR}",
              file=sys.stderr)
        return 1

    syn_rows = collect(SYN_LOG_DIR)
    base_rows = collect(BASE_LOG_DIR)
    syn_agg = aggregate(syn_rows)
    base_agg = aggregate(base_rows)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # --- Per-seed CSV -------------------------------------------------------
    summary_csv = RESULTS_DIR / "trifeatures_synfonce_summary.csv"
    with summary_csv.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "model", "seed", "lambda_syn", "k", "ckpt",
            "acc_share", "acc_unique1", "acc_unique2", "acc_synergy",
        ])
        for r in syn_rows:
            w.writerow([
                r["model"], r["seed"], r["lambda_syn"], r["k"], r["ckpt"],
                "" if r["share"] is None else f"{r['share']:.4f}",
                "" if r["unique1"] is None else f"{r['unique1']:.4f}",
                "" if r["unique2"] is None else f"{r['unique2']:.4f}",
                "" if r["synergy"] is None else f"{r['synergy']:.4f}",
            ])
    print(f"wrote {summary_csv}")

    # --- Aggregate CSV ------------------------------------------------------
    aggregate_csv = RESULTS_DIR / "trifeatures_synfonce_aggregate.csv"
    with aggregate_csv.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "model", "n",
            "mean_share", "std_share",
            "mean_unique1", "std_unique1",
            "mean_unique2", "std_unique2",
            "mean_synergy", "std_synergy",
        ])
        for model in sorted(syn_agg.keys()):
            row = [model]
            n_max = 0
            row_metrics = []
            for metric in ["share", "unique1", "unique2", "synergy"]:
                if metric in syn_agg[model]:
                    n, mean, std = syn_agg[model][metric]
                    n_max = max(n_max, n)
                    row_metrics.append(f"{mean:.4f}")
                    row_metrics.append(f"{std:.4f}")
                else:
                    row_metrics.append("")
                    row_metrics.append("")
            row.append(n_max)
            row.extend(row_metrics)
            w.writerow(row)
    print(f"wrote {aggregate_csv}")

    # --- Comparison CSV (SynfoNCE - baseline) ------------------------------
    compare_csv = RESULTS_DIR / "trifeatures_synfonce_vs_baseline.csv"
    with compare_csv.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "model", "metric",
            "synfonce_n", "synfonce_mean", "synfonce_std",
            "baseline_n", "baseline_mean", "baseline_std",
            "delta_mean (syn - base)",
        ])
        for model in sorted(set(syn_agg.keys()) | set(base_agg.keys())):
            for metric in ["share", "unique1", "unique2", "synergy"]:
                syn = syn_agg.get(model, {}).get(metric)
                bas = base_agg.get(model, {}).get(metric)
                if syn is None and bas is None:
                    continue
                if syn is not None and bas is not None:
                    delta = syn[1] - bas[1]
                    delta_s = f"{delta:+.4f}"
                else:
                    delta_s = ""
                w.writerow([
                    model, metric,
                    syn[0] if syn else "", f"{syn[1]:.4f}" if syn else "", f"{syn[2]:.4f}" if syn else "",
                    bas[0] if bas else "", f"{bas[1]:.4f}" if bas else "", f"{bas[2]:.4f}" if bas else "",
                    delta_s,
                ])
    print(f"wrote {compare_csv}")

    # --- Markdown report ----------------------------------------------------
    lines: List[str] = []
    lines.append("# Trifeatures: SynfoNCE vs baseline (synergy regime)")
    lines.append("")
    lines.append(f"User: `{USER}`")
    lines.append(f"Results dir: `{RESULTS_DIR}`")
    lines.append("")
    lines.append("## Per-seed SynfoNCE values")
    lines.append("")
    lines.append("| model | seed | share | unique1 | unique2 | synergy | "
                 "lambda_syn | k | ckpt |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for r in syn_rows:
        ckpt_disp = (r["ckpt"] or "").replace(str(RUN_ROOT), "$RUN_ROOT")
        def fmt(v):
            return "?" if v is None else f"{v:.2f}"
        lines.append(
            f"| {r['model']} | {r['seed']} | {fmt(r['share'])} | "
            f"{fmt(r['unique1'])} | {fmt(r['unique2'])} | "
            f"{fmt(r['synergy'])} | {r['lambda_syn'] or '?'} | "
            f"{r['k'] or '?'} | `{ckpt_disp}` |"
        )
    lines.append("")

    lines.append("## Aggregate (SynfoNCE vs baseline)")
    lines.append("")
    lines.append("| model | metric | synfonce mean ± std (n) | baseline mean ± std (n) | Δ (syn-base) | README target |")
    lines.append("|---|---|---:|---:|---:|---:|")
    for model in sorted(set(syn_agg.keys()) | set(base_agg.keys())):
        for metric in ["share", "unique1", "unique2", "synergy"]:
            syn = syn_agg.get(model, {}).get(metric)
            bas = base_agg.get(model, {}).get(metric)
            if syn is None and bas is None:
                continue
            def cell(val):
                if val is None:
                    return "—"
                n, mean, std = val
                return f"{mean:.2f} ± {std:.2f} (n={n})"
            delta = ""
            if syn and bas:
                delta = f"{syn[1] - bas[1]:+.2f}"
            target = ""
            if model in TARGETS_INFMASKING_README and metric in {"share", "synergy"}:
                target = f"{TARGETS_INFMASKING_README[model][metric]:.2f}"
            elif model in TARGETS_INFMASKING_README and metric in {"unique1", "unique2"}:
                target = f"{TARGETS_INFMASKING_README[model]['unique']:.2f} (mean)"
            lines.append(
                f"| {model} | {metric} | {cell(syn)} | {cell(bas)} | "
                f"{delta} | {target} |"
            )
    lines.append("")
    lines.append("## Decision rule (Section 11 of the SynfoNCE spec)")
    lines.append("")
    lines.append("- **Primary**: synergy must increase: `Δ_synergy > 0`.")
    lines.append("- **Secondary**: redundancy (share) and the two uniqueness metrics ")
    lines.append("  should not collapse (drop by more than ~2-3pp from baseline).")
    lines.append("- Per spec Sections 4.1 / 12, mild uniqueness increases are *expected*")
    lines.append("  because SynfoNCE targets `U_1 + U_2 + 2S`, not pure synergy.")
    lines.append("")
    report = RESULTS_DIR / "trifeatures_synfonce_report.md"
    report.write_text("\n".join(lines))
    print(f"wrote {report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
