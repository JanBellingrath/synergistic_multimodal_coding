#!/usr/bin/env python3
"""Launch main_multibench_reg.py from a fixed repository root."""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from run_scripts.pin_repo_path import pin_repo_path

pin_repo_path()

from main_multibench_reg import main

if __name__ == "__main__":
    main()
