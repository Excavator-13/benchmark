"""Task-local T010 shared-graph comparison implementation.

The frozen formal scope is ``r0/count + GRU`` under
``P2-shared-graph-L6-H3-v1``.  T010 owns its protocol matrix, destination
layout, data guard, T007 historical adapter, T009 graph controls and weighted
index cache.  Historical inputs and all other benchmark tasks stay read-only.
"""

from __future__ import annotations

__all__ = [
    "protocol",
    "artifacts",
    "data",
    "graph",
    "historical",
    "preflight",
    "cli",
]
