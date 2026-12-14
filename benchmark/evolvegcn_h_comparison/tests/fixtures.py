"""T008 EvolveGCN-H 测试通用合成多上下文 Fixture 与临时计划构造器。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from benchmark.evolvegcn_h_comparison import data as ev_data
from benchmark.evolvegcn_h_comparison import graph as ev_graph
from benchmark.evolvegcn_h_comparison import protocol
from benchmark.nograph_baseline import protocol as p01

REPO_ROOT = Path(__file__).resolve().parents[3]


def build_synthetic_signal(
    num_contexts: int = 2,
    skills_per_ctx: int = 8,
    *,
    months: int = 36,
) -> Tuple[List[Tuple[int, int]], np.ndarray]:
    """生成稳定正计数分布的多上下文网格与平滑 36 月时间序列。

    每个上下文固定前 ``skills_per_ctx - 2`` 个活跃节点和最后 2 个全零/低活跃孤立节点，
    兼顾活跃度分层（zero/low/medium/high）及自然收敛的训练/验证学习曲线。
    """
    keys: List[Tuple[int, int]] = []
    rows: List[np.ndarray] = []
    t = np.arange(months, dtype=np.float64)
    for ctx in range(num_contexts):
        for skill in range(skills_per_ctx):
            keys.append((ctx, skill))
            if skill == skills_per_ctx - 1:
                # 全零孤立节点（覆盖 zero 活跃度组 & constant_train27）
                series = np.zeros(months, dtype=np.float64)
            elif skill == skills_per_ctx - 2:
                # 低活跃节点（仅约 15% 月份非零）
                series = np.where((t % 6) == 0, 2.0 + float(ctx), 0.0)
            elif skill % 2 == 0:
                # 中活跃平滑周期信号
                phase = 0.2 * skill + 0.3 * ctx
                series = np.where((t % 2) == 0, 8.0 + 3.0 * np.sin(0.35 * t + phase) + ctx, 6.0 + ctx)
            else:
                # 高活跃正平滑趋势+季节信号
                phase = 0.15 * skill + 0.25 * ctx
                series = 18.0 + 4.0 * np.sin(0.3 * t + phase) + 0.12 * t + 2.0 * ctx
            rows.append(np.maximum(0.0, np.round(series, 4)))
    return keys, np.stack(rows, axis=0)


def build_symmetric_context_edges(
    keys: Sequence[Tuple[int, int]],
    *,
    active_skills_per_ctx: int = 6,
) -> List[Tuple[int, int]]:
    """在每个上下文内部构建对称、无自环、无跨上下文边且可进行 dds-v2 置乱的边表（技能下标范围）。"""
    # 针对每个上下文生成前 active_skills_per_ctx 个节点组成的正则循环无自环图（双向度 >= 4）
    pairs: List[Tuple[int, int]] = []
    ctx_map: Dict[int, List[Tuple[int, int]]] = {}
    for idx, (ctx, skill) in enumerate(keys):
        ctx_map.setdefault(ctx, []).append((idx, skill))
    for ctx in sorted(ctx_map):
        members = ctx_map[ctx][:active_skills_per_ctx]
        n = len(members)
        for i in range(n):
            u = members[i][0]
            for offset in (1, 2):
                v = members[(i + offset) % n][0]
                if u != v:
                    pairs.append((u, v))
                    pairs.append((v, u))
    unique_sorted = sorted(set(pairs))
    return unique_sorted


def write_synthetic_parquet_pair(
    root: Path,
    *,
    dataset: str = "region",
    contexts: Sequence[int] = (0, 1),
    skills_per_ctx: int = 8,
    active_skills_per_ctx: int = 6,
    reorder_keys: bool = False,
) -> Dict[str, Any]:
    """将合成多上下文需求表与对应图 Parquet 写入 ``root`` 目录。"""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    ctx_col = p01.context_columns(dataset, allow_r1=True)[0]
    sorted_contexts = sorted(int(c) for c in contexts)
    raw_keys, raw_signal = build_synthetic_signal(
        num_contexts=len(sorted_contexts), skills_per_ctx=skills_per_ctx
    )
    # 按升序上下文生成一致的语义节点键与信号，乱序仅打乱写入 Parquet 的行序
    mapped_keys: List[Tuple[int, int]] = []
    for raw_ctx, skill in raw_keys:
        mapped_keys.append((sorted_contexts[raw_ctx], int(skill)))

    canonical_keys = sorted(mapped_keys)
    # 先按升序构建标准边表（全局下标 -> 转成 (ctx, row_id, col_id)）
    ctx_to_rows: Dict[int, List[int]] = {}
    for ctx_val, skill_val in canonical_keys:
        ctx_to_rows.setdefault(ctx_val, []).append(skill_val)

    graph_rows: List[Dict[str, int]] = []
    for ctx_val in sorted(ctx_to_rows):
        skills = ctx_to_rows[ctx_val][:active_skills_per_ctx]
        n = len(skills)
        edge_set = set()
        for i in range(n):
            u_s = skills[i]
            for off in (1, 2):
                v_s = skills[(i + off) % n]
                if u_s != v_s:
                    edge_set.add((u_s, v_s))
                    edge_set.add((v_s, u_s))
        for u_s, v_s in sorted(edge_set):
            graph_rows.append({ctx_col: ctx_val, "row_id": u_s, "col_id": v_s})

    # 若要求测试乱序输入，则打乱 Parquet 行顺序
    order = list(range(len(mapped_keys)))
    if reorder_keys:
        rng = np.random.default_rng(12345)
        rng.shuffle(order)

    demand_records: List[Dict[str, Any]] = []
    for pos in order:
        ctx_val, skill_val = mapped_keys[pos]
        rec: Dict[str, Any] = {ctx_col: int(ctx_val), "skill_id": int(skill_val)}
        for m_idx, m_name in enumerate(p01.MONTHS):
            rec[m_name] = float(raw_signal[pos, m_idx])
        demand_records.append(rec)

    demand_df = pd.DataFrame(demand_records)
    demand_path = root / f"{dataset}_demand.parquet"
    demand_df.to_parquet(demand_path, index=False)

    if reorder_keys:
        graph_rows = list(reversed(graph_rows))
    graph_df = pd.DataFrame(graph_rows, columns=[ctx_col, "row_id", "col_id"])
    graph_path = root / f"{dataset}_graph.parquet"
    graph_df.to_parquet(graph_path, index=False)

    return {
        "dataset": dataset,
        "demand_path": demand_path,
        "graph_path": graph_path,
        "contexts": list(contexts),
        "nodes": len(mapped_keys),
        "unique_edges": len(graph_rows),
        "covered_nodes": len(contexts) * active_skills_per_ctx,
    }


def write_plan_json(
    path: Path,
    *,
    dataset: str = "region",
    graph_mode: str = "real",
    learning_rates: Sequence[float] = (0.001, 0.01),
    tiers: Optional[Sequence[Mapping[str, Any]]] = None,
    include_protocol_documents: bool = False,
) -> Path:
    default_tiers = [
        {
            "id": "500",
            "epochs": 500,
            "diagnostic_epochs": [10, 50, 100, 200, 300, 400, 500],
            "tail_start_epoch": 400,
            "tail_end_epoch": 500,
        }
    ]
    payload: Dict[str, Any] = {
        "schema_version": 1,
        "scientific_version": protocol.SCIENTIFIC_VERSION,
        "dataset": dataset,
        "mode": "count",
        "model": "EvolveGCNH",
        "graph_mode": graph_mode,
        "learning_rates": [float(v) for v in learning_rates],
        "tiers": list(tiers if tiers is not None else default_tiers),
    }
    if include_protocol_documents:
        payload["protocol_documents"] = [protocol.P02_T008_EVOLVEGCNH_PROTOCOL_REL]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path
