"""P02-T013 r0 神经模型两折时间回测独立编排包（P2-t013-r0-backtest-L6-H3-v1）。

本包实现 Fold A（18 月）与 Fold B（21 月）上 GRU、LSTM 与 EvolveGCN-H 仅自环
的协议隔离全量 44 条独立拟合、跨两折统一锁定（lock）、解锁后全 seed 开发评估
与纯 NumPy 脱机复算（recompute）。
"""

from .protocol import SCIENTIFIC_VERSION, T013Blocked, T013Error, T013Paused

__all__ = [
    "SCIENTIFIC_VERSION",
    "T013Error",
    "T013Paused",
    "T013Blocked",
]
