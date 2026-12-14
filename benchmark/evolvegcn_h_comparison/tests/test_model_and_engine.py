"""EvolveGCN-H 模型结构（315 参数）、跨快照 W 演化边界、RMS 隔离与全序列引擎测试。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from benchmark.evolvegcn_h_comparison import checkpoints, data as ev_data, engine as ev_engine, graph as ev_graph, model as ev_model, protocol

from benchmark.evolvegcn_h_comparison.tests.fixtures import build_symmetric_context_edges, build_synthetic_signal


class ModelAndEngineTests(unittest.TestCase):
    def test_parameter_count_315_and_small_node_rejection(self) -> None:
        with self.assertRaises(protocol.ProtocolError):
            ev_model.EvolveGCNHForecaster(num_nodes=5)

        cfg = protocol.FitConfig(epochs=500, learning_rate=1e-2, device="cpu")
        model = ev_model.build_model(12, cfg)
        report = ev_model.parameter_count_report(model)
        self.assertEqual(report["observed"], 315)
        self.assertTrue(report["matches_protocol_architecture"])

    def test_evolution_weight_resets_across_traversals_and_evolves_within_traversal(self) -> None:
        cfg = protocol.FitConfig(epochs=500, learning_rate=1e-2, device="cpu")
        model = ev_model.build_model(12, cfg)
        model.eval()
        edge_index = torch.tensor([[0, 1, 2], [1, 2, 0]], dtype=torch.long)
        x0 = torch.ones((12, 6), dtype=torch.float32) * 0.5
        x1 = torch.ones((12, 6), dtype=torch.float32) * 1.5

        with torch.no_grad():
            out_a0, w_a0, _ = model.forward_step(x0, edge_index, None)
            out_a1, w_a1, _ = model.forward_step(x1, edge_index, w_a0)
            # 确认同一遍历中演化权重发生改变，且传入演化后 W 与重置 W=None 对同输入输出不同
            self.assertFalse(torch.allclose(w_a0, w_a1))
            out_step_reset, _, _ = model.forward_step(x1, edge_index, None)
            self.assertFalse(torch.allclose(out_a1, out_step_reset))

            # forward_sequence 每次遍历从 W=None 起步，两次调用结果完全相等
            seq = torch.stack([x0, x1], dim=0)
            seq_pred1, _ = model.forward_sequence(seq, edge_index)
            seq_pred2, _ = model.forward_sequence(seq, edge_index)
            self.assertTrue(torch.allclose(seq_pred1, seq_pred2))
            self.assertTrue(torch.allclose(seq_pred1[0], out_a0))
            self.assertTrue(torch.allclose(seq_pred1[1], out_a1))

    def test_rms_isolation_from_validation_and_single_step_per_epoch(self) -> None:
        keys, sig1 = build_synthetic_signal(num_contexts=2, skills_per_ctx=8)
        sig2 = sig1.copy()
        # 仅修改验证观察目标期月份 (index 27..29)，不改变训练观察期 0..26 与测试期
        sig2[:, 27:30] = sig2[:, 27:30] * 3.0 + 5.0

        d1 = ev_data.from_arrays("region", keys, sig1)
        d2 = ev_data.from_arrays("region", keys, sig2)
        self.assertAlmostEqual(d1.training_rms()["scale"], d2.training_rms()["scale"], places=12)

        edges = build_symmetric_context_edges(keys, active_skills_per_ctx=6)
        g1 = ev_graph.resolve_execution_graph(ev_graph.source_graph_from_edges(d1, edges), graph_mode="real")
        g2 = ev_graph.resolve_execution_graph(ev_graph.source_graph_from_edges(d2, edges), graph_mode="real")

        cfg = protocol.FitConfig(
            seed=0,
            learning_rate=1e-2,
            epochs=2,
            diagnostic_epochs=(2,),
            device="cpu",
            allowed_learning_rates=(1e-2,),
        )
        # 绕过正式 500..1200 限制直接验证引擎单步动力学
        class _DevTier:
            id = "dev2"
            epochs = 2
            diagnostic_epochs = (2,)
            tail_start_epoch = 1
            tail_end_epoch = 2
            allowed_learning_rates = (1e-2,)

        res1 = ev_engine.run_trajectory(d1.fit_arrays(), g1, cfg, tier=_DevTier())
        res2 = ev_engine.run_trajectory(d2.fit_arrays(), g2, cfg, tier=_DevTier())

        # 每轮仅 1 次更新与 1 次梯度裁剪
        self.assertEqual(res1.updates, 2)
        self.assertEqual(len(res1.update_records), 2)
        self.assertEqual(len(res1.history), 2)
        # 因为训练月 0..26 未变，在线训练损失、更新轨迹和最终模型参数应当完全一致
        for name in res1.final_model_state:
            self.assertTrue(
                torch.allclose(res1.final_model_state[name], res2.final_model_state[name], atol=1e-7)
            )
        self.assertAlmostEqual(
            res1.history[0]["online_train_loss_mixed_parameters"],
            res2.history[0]["online_train_loss_mixed_parameters"],
            places=7,
        )

    def test_best_selection_tie_breaks_to_earliest_epoch(self) -> None:
        keys, sig = build_synthetic_signal(num_contexts=1, skills_per_ctx=6)
        # 全零序列在所有学习率下验证 MSE 均恒为 0.0（每轮精确平局）
        zero_sig = np.zeros_like(sig)
        d_zero = ev_data.from_arrays("r0", keys, zero_sig)
        g_zero = ev_graph.resolve_execution_graph(ev_graph.source_graph_from_edges(d_zero, []), graph_mode="no_edge")

        class _DevTier:
            id = "dev5"
            epochs = 5
            diagnostic_epochs = (5,)
            tail_start_epoch = 4
            tail_end_epoch = 5
            allowed_learning_rates = (1e-3,)

        cfg = protocol.FitConfig(
            graph_mode="no_edge",
            seed=0,
            learning_rate=1e-3,
            epochs=5,
            diagnostic_epochs=(5,),
            allowed_learning_rates=(1e-3,),
        )
        with mock.patch.object(
            ev_engine.Trajectory,
            "_evaluate_validation",
            side_effect=[
                {"MSE": 10.0, "MAE": 2.0, "elements": 18},
                {"MSE": 5.0, "MAE": 1.0, "elements": 18},
                {"MSE": 5.0, "MAE": 1.0, "elements": 18},
                {"MSE": 5.0, "MAE": 1.0, "elements": 18},
                {"MSE": 5.0, "MAE": 1.0, "elements": 18},
            ],
        ):
            res = ev_engine.run_trajectory(d_zero.fit_arrays(), g_zero, cfg, tier=_DevTier())
        # epoch 2 首达最低 MSE 5.0，epoch 3..5 精确平局必须保留较早 epoch 2
        self.assertEqual(res.best["epoch"], 2)

    def test_atomic_checkpoint_save_and_load_with_real_fsync(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            cfg = protocol.FitConfig(epochs=500, learning_rate=1e-2, device="cpu")
            model = ev_model.build_model(12, cfg)
            opt = ev_model.build_optimizer(model, cfg.learning_rate)
            payload = checkpoints.last_payload(
                cfg,
                completed_epoch=1,
                updates=1,
                model_state=model.state_dict(),
                optimizer_state=opt.state_dict(),
                scale=1.0,
                history=[],
                scores={},
                update_records=[],
                best=None,
                best_model_state=None,
                best_optimizer_state=None,
                random_states=ev_model.capture_random_states("cpu"),
                data={"dataset": "r0"},
                graph_identity={"graph_mode": "real"},
                condition={"condition_id": "test"},
            )
            ckpt_path = tmp / "recovery" / "last.pt"
            checkpoints.save_atomic(ckpt_path, payload)
            loaded = checkpoints.load_last(ckpt_path)
            self.assertEqual(loaded["completed_epoch"], 1)
