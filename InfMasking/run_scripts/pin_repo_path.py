"""Pin imports to the live InfMasking checkout."""

from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def pin_repo_path(repo_root: Path | str | None = None) -> str:
    """Force subsequent imports to resolve from ``repo_root``."""
    repo = Path(repo_root or REPO_ROOT).resolve()
    repo_s = str(repo)

    os.chdir(repo_s)

    keep = [
        p
        for p in sys.path
        if p
        and (
            p.endswith(("python38.zip", "python3.8.zip"))
            or "/lib/python3." in p
            or "site-packages" in p
            or "lib-dynload" in p
        )
    ]
    sys.path = [repo_s, *keep]
    return repo_s
