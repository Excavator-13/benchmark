"""P02-T013 测试夹具与合成需求 Parquet 生成辅助。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from benchmark.nograph_baseline import protocol as p01
from benchmark.temporal_backtest import protocol


def make_synthetic_r0_signal(
    num_nodes: int = 12,
    *,
    seed: int = 17,
    poison_from_month_index: Optional[int] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """构造满足 N>=6 且覆盖 inactive/low/medium/high 与 constant 节点的 36 月需求表。"""
    if num_nodes < 6:
        raise ValueError("num_nodes must be >= 6 for EvolveGCN-H")
    rng = np.random.default_rng(seed)
    keys = np.column_stack(
        [np.zeros(num_nodes, dtype=np.int64), np.arange(num_nodes, dtype=np.int64)]
    )
    signal = np.zeros((num_nodes, p01.N_MONTHS), dtype=np.float64)

    for idx in range(num_nodes):
        if idx == 0:
            # inactive + constant (全 0)
            continue
        if idx == 1:
            # constant positive (非 0 常数节点，std=0)
            signal[idx, :] = 4.0
            continue
        if idx == 2:
            # low activity (在 18 月内 <= 6 个非零)
            signal[idx, [1, 5, 11, 20, 23, 25]] = [3.0, 4.0, 2.0, 5.0, 3.0, 6.0]
            continue
        if idx == 3:
            # medium activity (18 月内 9 个非零)
            for m in range(0, p01.N_MONTHS, 2):
                signal[idx, m] = float(2.0 + (m % 5))
            continue
        # high activity: 带温和周期性与可学习自回归结构
        base = 8.0 + idx * 1.5
        t = np.arange(p01.N_MONTHS, dtype=np.float64)
        wave = 2.5 * np.sin(0.55 * t + 0.3 * idx) + 0.15 * t
        noise = rng.normal(0.0, 0.4, size=p01.N_MONTHS)
        signal[idx, :] = np.maximum(0.5, base + wave + noise)

    if poison_from_month_index is not None:
        signal[:, int(poison_from_month_index):36] = -999.0

    return keys, signal


def write_synthetic_r0_parquet(
    path: Path,
    *,
    num_nodes: int = 12,
    seed: int = 17,
    poison_from_month_index: Optional[int] = None,
) -> Path:
    keys, signal = make_synthetic_r0_signal(
        num_nodes=num_nodes, seed=seed, poison_from_month_index=poison_from_month_index
    )
    data: Dict[str, Any] = {
        "r0_id": keys[:, 0],
        "skill_id": keys[:, 1],
    }
    for col_idx, month in enumerate(p01.MONTHS):
        data[month] = signal[:, col_idx]
    frame = pd.DataFrame(data)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(target, index=False)
    return target


def write_fixture_config(
    path: Path,
    *,
    output_root: Path,
    demand_path: Path,
    device: str = "cpu",
    epochs_recurrent: int = 6,
    epochs_evolvegcn: int = 6,
    sample_epochs: int = 5,
    node_chunk: int = 4,
    limits: Optional[Mapping[str, Any]] = None,
) -> Path:
    default_limits = {
        "time_seconds": 3600.0,
        "sample_seconds": 900.0,
        "spend_seconds": 28800.0,
        "ram_bytes": 1024,
        "vram_bytes": 1024,
        "disk_bytes": 1024,
    }
    if limits:
        default_limits.update(limits)
    payload: Dict[str, Any] = {
        "schema_version": protocol.CONFIG_SCHEMA_VERSION,
        "scientific_version": protocol.SCIENTIFIC_VERSION,
        "purpose": "fixture",
        "device": device,
        "output_root": str(output_root),
        "demand_path": str(demand_path),
        "epochs_recurrent": int(epochs_recurrent),
        "epochs_evolvegcn": int(epochs_evolvegcn),
        "sample_epochs": int(sample_epochs),
        "node_chunk": int(node_chunk),
        "published_inputs": False,
        "p01_reference_check": False,
        "limits": default_limits,
    }
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return target
