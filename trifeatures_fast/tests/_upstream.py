"""Helpers for the equivalence tests: locate and import the upstream `InfMasking` repo.

The new repo deliberately has zero PYTHONPATH dependency on `InfMasking/` at
runtime, but the equivalence tests need to import the upstream loss / dataset
classes side-by-side with ours.  This module isolates the search logic.
"""

from __future__ import annotations

import os
import sys
from typing import Optional


CANDIDATE_PATHS = [
    os.environ.get("INFMASKING_REPO", ""),
    f"/tmpdir/{os.environ.get('USER', 'user')}/repos/InfMasking",
    os.path.expanduser("~/InfMasking"),
]


def find_upstream_repo() -> Optional[str]:
    """Return the path to the upstream InfMasking checkout, or None if absent."""
    for p in CANDIDATE_PATHS:
        if p and os.path.isdir(p) and os.path.isfile(
                os.path.join(p, "losses", "infmasking_loss.py")):
            return p
    return None


def add_upstream_to_path() -> str:
    """Insert the upstream repo at the front of sys.path. Raise if not found."""
    p = find_upstream_repo()
    if p is None:
        raise FileNotFoundError(
            "InfMasking checkout not found.  Set INFMASKING_REPO environment "
            f"variable or place the repo at one of: {CANDIDATE_PATHS}"
        )
    if p not in sys.path:
        sys.path.insert(0, p)
    return p


def upstream_trifeatures_root() -> str:
    """Return the trifeatures data directory used by upstream catalog.json."""
    import json
    p = find_upstream_repo()
    if p is None:
        raise FileNotFoundError("Upstream repo not found")
    catalog = os.path.join(p, "dataset", "catalog.json")
    with open(catalog) as f:
        cat = json.load(f)
    return cat["trifeatures"]["path"]
