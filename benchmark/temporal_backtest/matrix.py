"""P02-T013 Fold A/B × 3 模型 × 44 条完整拟合矩阵枚举与配对解析。

固定矩阵结构（共 6 块、44 条独立拟合、18 对 a/b 独立重复）：
- 每折每模型 1 个 block（共 6 块：`A:GRU`, `A:LSTM`, `A:EvolveGCNH`, `B:GRU`, `B:LSTM`, `B:EvolveGCNH`）。
- 每块内：
  - `screening`（`seed 0`, `repeat_role="a"`）：GRU/LSTM 各 2 条（1e-3, 3e-3），EvolveGCNH 3 条（1e-3, 3e-3, 1e-2）；共 14 条。
    每块首候选（`1e-3`）标记 `is_sampled=True`（共 6 条）。
    块内 `select` 选出的胜者直接链接复用为该块 `seed 0/a`，不重训。
  - `confirmation`（`seed 1, 2`, `repeat_role="a"`）：每块 2 条，共 12 条。
  - `repeat`（`seed 0, 1, 2`, `repeat_role="b"`）：每块 3 条，共 18 条，独立从头训练。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from . import protocol


def _lr_tag(lr: float) -> str:
    """将固定候选学习率映射为稳定的可读标识符。"""
    mapping = {
        1e-3: "1e-3",
        3e-3: "3e-3",
        1e-2: "1e-2",
    }
    for candidate, tag in mapping.items():
        if abs(float(lr) - candidate) <= 1e-12:
            return tag
    return f"{float(lr):g}"


@dataclass(frozen=True)
class BlockSpec:
    fold: str
    model: str

    @property
    def block_id(self) -> str:
        return f"{self.fold}:{self.model}"

    @property
    def slug(self) -> str:
        return f"{self.fold}-{self.model}"


@dataclass(frozen=True)
class TrajectorySpec:
    trajectory_id: str
    fold: str
    model: str
    stage_role: str  # "screening" | "confirmation" | "repeat"
    model_seed: int
    repeat_role: str  # "a" | "b"
    learning_rate: Optional[float]  # screening 固定值；confirmation/repeat 在 select 后绑定
    epochs: int
    tail_start_epoch: int
    tail_end_epoch: int
    diagnostic_epochs: Tuple[int, ...]
    is_sampled: bool
    candidate_index: Optional[int] = None

    @property
    def block_id(self) -> str:
        return f"{self.fold}:{self.model}"

    @property
    def block_slug(self) -> str:
        return f"{self.fold}-{self.model}"

    def payload(self) -> Dict[str, Any]:
        return {
            "trajectory_id": self.trajectory_id,
            "block_id": self.block_id,
            "fold": self.fold,
            "model": self.model,
            "stage_role": self.stage_role,
            "model_seed": int(self.model_seed),
            "repeat_role": self.repeat_role,
            "learning_rate": float(self.learning_rate) if self.learning_rate is not None else None,
            "epochs": int(self.epochs),
            "tail_start_epoch": int(self.tail_start_epoch),
            "tail_end_epoch": int(self.tail_end_epoch),
            "diagnostic_epochs": [int(v) for v in self.diagnostic_epochs],
            "is_sampled": bool(self.is_sampled),
            "candidate_index": self.candidate_index,
        }


def all_blocks() -> Tuple[BlockSpec, ...]:
    """返回固定的 6 个 `(fold, model)` 块（按 Fold A/B、GRU/LSTM/EvolveGCNH 序）。"""
    return tuple(
        BlockSpec(fold=fold, model=model)
        for fold in protocol.FOLDS
        for model in protocol.MODELS
    )


def block_by_id(block_id: str) -> BlockSpec:
    for block in all_blocks():
        if block.block_id == str(block_id) or block.slug == str(block_id):
            return block
    raise protocol.T013Error(
        f"unknown block {block_id!r}; expected one of {[b.block_id for b in all_blocks()]}"
    )


def resolve_matrix(config: protocol.BacktestConfig) -> Tuple[TrajectorySpec, ...]:
    """解析 Fold A/B 共 6 块 44 条完整拟合矩阵。"""
    specs: List[TrajectorySpec] = []
    for block in all_blocks():
        model_spec = protocol.MODEL_SPECS[block.model]
        lrs: Tuple[float, ...] = tuple(float(v) for v in model_spec["learning_rates"])
        epochs = config.epochs_for_model(block.model)
        tail_start, tail_end = config.tail_bounds_for_model(block.model)
        diag_epochs = config.diagnostic_epochs_for_model(block.model)

        # 1. seed 0 screening 候选（胜者将在 select 阶段链接复用为 seed 0/a）
        for idx, lr in enumerate(lrs):
            tid = f"{block.fold}-{block.model}-s0-lr{_lr_tag(lr)}-screen"
            specs.append(
                TrajectorySpec(
                    trajectory_id=tid,
                    fold=block.fold,
                    model=block.model,
                    stage_role="screening",
                    model_seed=0,
                    repeat_role="a",
                    learning_rate=float(lr),
                    epochs=epochs,
                    tail_start_epoch=tail_start,
                    tail_end_epoch=tail_end,
                    diagnostic_epochs=diag_epochs,
                    is_sampled=(idx == 0),
                    candidate_index=idx,
                )
            )

        # 2. seed 1, 2 confirmation (a)
        for seed in (1, 2):
            tid = f"{block.fold}-{block.model}-s{seed}-a"
            specs.append(
                TrajectorySpec(
                    trajectory_id=tid,
                    fold=block.fold,
                    model=block.model,
                    stage_role="confirmation",
                    model_seed=seed,
                    repeat_role="a",
                    learning_rate=None,
                    epochs=epochs,
                    tail_start_epoch=tail_start,
                    tail_end_epoch=tail_end,
                    diagnostic_epochs=diag_epochs,
                    is_sampled=False,
                )
            )

        # 3. seed 0, 1, 2 independent repeat (b)
        for seed in protocol.MODEL_SEEDS:
            tid = f"{block.fold}-{block.model}-s{seed}-b"
            specs.append(
                TrajectorySpec(
                    trajectory_id=tid,
                    fold=block.fold,
                    model=block.model,
                    stage_role="repeat",
                    model_seed=seed,
                    repeat_role="b",
                    learning_rate=None,
                    epochs=epochs,
                    tail_start_epoch=tail_start,
                    tail_end_epoch=tail_end,
                    diagnostic_epochs=diag_epochs,
                    is_sampled=False,
                )
            )

    if len(specs) != protocol.TOTAL_TRAJECTORIES:
        raise protocol.T013Error(
            f"matrix must resolve {protocol.TOTAL_TRAJECTORIES} trajectories, got {len(specs)}"
        )
    return tuple(specs)


def spec_by_id(specs: Sequence[TrajectorySpec], trajectory_id: str) -> TrajectorySpec:
    for spec in specs:
        if spec.trajectory_id == str(trajectory_id):
            return spec
    raise protocol.T013Error(f"unknown T013 trajectory_id {trajectory_id!r}")


def sampled_specs(specs: Sequence[TrajectorySpec]) -> Tuple[TrajectorySpec, ...]:
    sampled = tuple(spec for spec in specs if spec.is_sampled)
    if len(sampled) != protocol.SAMPLED_COUNT:
        raise protocol.T013Error(
            f"expected {protocol.SAMPLED_COUNT} sampled trajectories (one per block), got {len(sampled)}"
        )
    return sampled


def block_specs(specs: Sequence[TrajectorySpec], fold: str, model: str) -> Tuple[TrajectorySpec, ...]:
    protocol.validate_fold(fold)
    protocol.validate_model(model)
    return tuple(spec for spec in specs if spec.fold == fold and spec.model == model)


def block_screening_specs(specs: Sequence[TrajectorySpec], fold: str, model: str) -> Tuple[TrajectorySpec, ...]:
    return tuple(
        spec
        for spec in block_specs(specs, fold, model)
        if spec.stage_role == "screening"
    )


def effective_a_trajectory_id(
    block: BlockSpec,
    seed: int,
    selection_doc: Mapping[str, Any],
) -> str:
    """解析某块某 seed 进入对比与配对的 `a` 轨迹 ID（seed 0 复用筛选胜者）。"""
    if int(seed) == 0:
        winner = selection_doc.get("winner_trajectory_id")
        if not winner:
            raise protocol.T013Error(f"{block.block_id}: selection is missing winner_trajectory_id")
        return str(winner)
    if int(seed) in (1, 2):
        return f"{block.fold}-{block.model}-s{int(seed)}-a"
    raise protocol.T013Error(f"unsupported model seed {seed!r}")


def resolved_a_and_b_pairs(
    selections: Mapping[str, Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    """根据 6 块选模结果解析全部 18 对 (a, b) 配对关系。"""
    pairs: List[Dict[str, Any]] = []
    for block in all_blocks():
        sel = selections.get(block.block_id)
        if sel is None:
            raise protocol.T013Error(f"missing selection for block {block.block_id}")
        selected_lr = float(sel["selected_learning_rate"])
        for seed in protocol.MODEL_SEEDS:
            a_id = effective_a_trajectory_id(block, seed, sel)
            b_id = f"{block.fold}-{block.model}-s{seed}-b"
            pairs.append(
                {
                    "pair_id": f"{block.fold}-{block.model}-s{seed}",
                    "block_id": block.block_id,
                    "fold": block.fold,
                    "model": block.model,
                    "model_seed": int(seed),
                    "selected_learning_rate": selected_lr,
                    "trajectory_a": a_id,
                    "trajectory_b": b_id,
                    "seed0_winner_reused_as_a": bool(seed == 0),
                }
            )
    if len(pairs) != protocol.LOCKED_PAIR_COUNT:
        raise protocol.T013Error(f"expected {protocol.LOCKED_PAIR_COUNT} pairs, got {len(pairs)}")
    return pairs


def plan_payload(config: protocol.BacktestConfig) -> Dict[str, Any]:
    """生成带内容摘要的完整执行计划描述（包含 6 块 44 条独立拟合）。"""
    specs = resolve_matrix(config)
    blocks_summary: List[Dict[str, Any]] = []
    for block in all_blocks():
        b_specs = block_specs(specs, block.fold, block.model)
        blocks_summary.append(
            {
                "block_id": block.block_id,
                "fold": block.fold,
                "model": block.model,
                "parameter_count": int(protocol.MODEL_SPECS[block.model]["param_count"]),
                "epochs": config.epochs_for_model(block.model),
                "candidate_learning_rates": [
                    float(v) for v in protocol.MODEL_SPECS[block.model]["learning_rates"]
                ],
                "trajectory_count": len(b_specs),
                "screening_ids": [s.trajectory_id for s in b_specs if s.stage_role == "screening"],
                "confirmation_a_ids": [s.trajectory_id for s in b_specs if s.stage_role == "confirmation"],
                "repeat_b_ids": [s.trajectory_id for s in b_specs if s.stage_role == "repeat"],
                "sampled_trajectory_id": next(s.trajectory_id for s in b_specs if s.is_sampled),
                "seed0_winner_reused_as_a": True,
            }
        )

    payload: Dict[str, Any] = {
        "schema_version": protocol.SCHEMA_VERSION,
        "scientific_version": protocol.SCIENTIFIC_VERSION,
        "protocol_identity": protocol.protocol_identity_payload(),
        "protocol_identity_sha256": protocol.protocol_identity_sha256(),
        "dataset": protocol.DATASET,
        "mode": protocol.MODE,
        "evidence_role": protocol.EVIDENCE_ROLE,
        "eval_split_name": protocol.EVAL_SPLIT_NAME,
        "purpose": config.purpose,
        "device": config.device,
        "block_count": len(blocks_summary),
        "trajectory_count": len(specs),
        "screening_count": sum(1 for s in specs if s.stage_role == "screening"),
        "confirmation_a_count": sum(1 for s in specs if s.stage_role == "confirmation"),
        "repeat_b_count": sum(1 for s in specs if s.stage_role == "repeat"),
        "sampled_count": sum(1 for s in specs if s.is_sampled),
        "blocks": blocks_summary,
        "trajectories": [s.payload() for s in specs],
    }
    payload["plan_sha256"] = protocol.content_sha256(payload)
    return payload
