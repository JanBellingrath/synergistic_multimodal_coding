#!/usr/bin/env python3
"""Compatibility wrapper → synfonce_stage2_affect_summarize.py --benchmark urfunny."""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

if __name__ == "__main__":
    if "--benchmark" not in sys.argv:
        sys.argv[1:1] = ["--benchmark", "urfunny"]
    target = Path(__file__).resolve().parent / "synfonce_stage2_affect_summarize.py"
    runpy.run_path(str(target), run_name="__main__")
