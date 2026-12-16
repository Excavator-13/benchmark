"""T012 EvolveGCN-H published-graph ablation (``P2-EvolveGCNH-ablation-L6-H3-v2``).

This subpackage adds the protocol-isolated T012 entry under the existing
``python -m benchmark.evolvegcn_h_comparison`` CLI.  It reuses the T008 fitting
engine and T007 published-graph tooling through narrow, default-compatible
extensions; T008 commands and historical artefacts retain their contracts.
"""

from __future__ import annotations

from .protocol import SCIENTIFIC_VERSION

__all__ = ["SCIENTIFIC_VERSION"]
