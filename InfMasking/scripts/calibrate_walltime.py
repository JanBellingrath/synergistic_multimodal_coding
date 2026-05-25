#!/usr/bin/env python3
"""Estimate production walltime from calibration .out logs.

Reads the four calibration job stdout/stderr pairs:

    /tmpdir/$USER/logs/infmasking_trifeatures/tri_calib_<jobid>_<task>.out
    /tmpdir/$USER/logs/infmasking_trifeatures/tri_calib_<jobid>_<task>.err

Detects "Elapsed (wall clock) time (h:mm:ss or m:ss):" emitted by
`/usr/bin/time -v` for each calibration task.

Each calibration job runs (model, epochs) with model in {comm, infmasking}
and epochs in {1, 5}.

Computes:
    T_epoch_steady = (T_5ep - T_1ep) / 4
    T_full         = T_1ep + 99 * T_epoch_steady
    T_request      = 1.25 * T_full

and prints the maximum across both models, rounded up to a Slurm HH:MM:SS,
plus a per-model breakdown.
"""

from __future__ import annotations

import math
import os
import re
import sys
from pathlib import Path
from typing import Dict, Optional

USER = os.environ.get("USER", "unknown")
LOG_DIR = Path(f"/tmpdir/{USER}/logs/infmasking_trifeatures")

WALLCLOCK_RE = re.compile(
    r"Elapsed \(wall clock\) time \(h:mm:ss or m:ss\):\s*(?P<v>[0-9:.]+)"
)
MODEL_RE = re.compile(r"^MODEL=(\w+)\s*$", re.MULTILINE)
EPOCHS_RE = re.compile(r"^EPOCHS=(\d+)\s*$", re.MULTILINE)


def parse_wallclock(s: str) -> Optional[float]:
    parts = s.split(":")
    try:
        if len(parts) == 3:
            h, m, sec = parts
            return int(h) * 3600 + int(m) * 60 + float(sec)
        if len(parts) == 2:
            m, sec = parts
            return int(m) * 60 + float(sec)
        return float(parts[0])
    except Exception:
        return None


def find_logs() -> Dict[tuple, float]:
    """Map (model, epochs) -> wallclock seconds."""
    out: Dict[tuple, float] = {}
    if not LOG_DIR.exists():
        return out
    for path in sorted(LOG_DIR.glob("tri_calib_*.out")) + sorted(
        LOG_DIR.glob("tri_calib_*.err")
    ):
        text = path.read_text(errors="replace")
        m = MODEL_RE.search(text)
        e = EPOCHS_RE.search(text)
        if not (m and e):
            continue
        model = m.group(1)
        epochs = int(e.group(1))
        wc_match = WALLCLOCK_RE.search(text)
        if wc_match is None:
            sibling = path.with_suffix(".err" if path.suffix == ".out" else ".out")
            if sibling.exists():
                wc_match = WALLCLOCK_RE.search(sibling.read_text(errors="replace"))
        if wc_match is None:
            continue
        secs = parse_wallclock(wc_match.group("v"))
        if secs is None:
            continue
        key = (model, epochs)
        if key not in out or secs > out[key]:
            out[key] = secs
    return out


def fmt_hms(seconds: float) -> str:
    seconds = int(math.ceil(seconds))
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    return f"{h:02d}:{m:02d}:{s:02d}"


def main() -> int:
    measurements = find_logs()
    if not measurements:
        print(f"ERROR: no calibration logs found in {LOG_DIR}", file=sys.stderr)
        return 1
    print(f"Found {len(measurements)} measurements:")
    for k, v in sorted(measurements.items()):
        print(f"  {k}: {v:.1f}s")
    print()

    models = sorted({k[0] for k in measurements})
    summaries = {}
    max_request = 0.0
    for model in models:
        t1 = measurements.get((model, 1))
        t5 = measurements.get((model, 5))
        if t1 is None or t5 is None:
            print(f"WARN: missing calibration for model={model}", file=sys.stderr)
            continue
        steady = (t5 - t1) / 4.0
        t_full = t1 + 99.0 * steady
        t_req = 1.25 * t_full
        summaries[model] = (t1, t5, steady, t_full, t_req)
        max_request = max(max_request, t_req)
        print(
            f"[{model}] t1={t1:.1f}s t5={t5:.1f}s steady={steady:.1f}s "
            f"t_full={t_full:.1f}s ({fmt_hms(t_full)})  "
            f"t_request={t_req:.1f}s ({fmt_hms(t_req)})"
        )

    if max_request == 0.0:
        return 1

    final_pad = math.ceil(max_request / 60.0) * 60.0
    print()
    print(f"Recommended Slurm --time (1.25x of slowest model, padded to minute):")
    print(f"  {fmt_hms(final_pad)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
