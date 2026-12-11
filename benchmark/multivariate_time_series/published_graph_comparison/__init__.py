"""Explicit staging for the T007 published-graph comparison.

``preflight`` -> ``cost-sample`` -> ``fit`` / ``resume`` -> ``validate`` ->
``report`` -> ``recompute``.  The default purpose is ``development`` with a
reduced fixture budget; a formal run uses the frozen 400/600-epoch matrix and the
complete 54-trajectory cohort.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

__all__ = [
    "protocol",
    "data",
    "graph",
    "model",
    "engine",
    "selection",
    "report",
    "cost",
    "resources",
    "artifacts",
    "stages",
]
