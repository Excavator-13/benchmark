"""测试任务 2.1, 2.2, 2.3：三模型规格、冷启动、TopK 稳定排序、平局选模与断点恢复。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from benchmark.temporal_backtest import engine, matrix, protocol, runner
from benchmark.temporal_backtest import data as t013_data
from benchmark.temporal_backtest.tests import fixtures


class ModelsEngineSelectionTests(unittest.TestCase):
    def test_model_parameter_counts_lstm_h_only_and_evolvegcn_cold_start(self) -> None:
        n = 12
        gru = engine.build_model("GRU", num_nodes=n, seed=0, device="cpu")
        lstm = engine.build_model("LSTM", num_nodes=n, seed=0, device="cpu")
        evo = engine.build_model("EvolveGCNH", num_nodes=n, seed=0, device="cpu")

        self.assertEqual(engine.trainable_parameter_count(gru), 3459)
        self.assertEqual(engine.trainable_parameter_count(lstm), 4579)
        self.assertEqual(engine.trainable_parameter_count(evo), 315)
        self.assertFalse(evo.add_self_loops)
        self.assertFalse(evo.cached)

        x = torch.randn(n, 6, 1, dtype=torch.float32)
        with torch.no_grad():
            out_seq, (h_n, _c_n) = lstm.rnn(x)
            expected = lstm.head(h_n.squeeze(0))
            actual = lstm(x)
        self.assertTrue(torch.allclose(actual, expected, atol=1e-6))
        self.assertTrue(torch.allclose(lstm.hidden_sequence(x), out_seq, atol=1e-6))

        loops = engine.explicit_unit_self_loops_np(n)
        self.assertEqual(loops.shape, (2, n))
        self.assertTrue(np.array_equal(loops[0], np.arange(n)))
        self.assertTrue(np.array_equal(loops[1], np.arange(n)))

        ones = torch.ones((n, 6), dtype=torch.float32)
        evo._t013_topk_scratch = []
        with torch.no_grad():
            _ = evo.recurrent._summarize(ones)
        self.assertEqual(len(evo._t013_topk_scratch), 1)
        self.assertEqual(evo._t013_topk_scratch[0]["selected_indices"], [0, 1, 2, 3, 4, 5])

        train_seq = torch.rand(10, n, 6, dtype=torch.float32)
        val_seq = torch.rand(1, n, 6, dtype=torch.float32)
        edge_t = torch.from_numpy(loops).to(torch.long)
        evo.eval()
        with torch.no_grad():
            val_clean, _ = evo.forward_sequence(val_seq, edge_t)
            _ = evo.forward_sequence(train_seq, edge_t)
            val_after_train, _ = evo.forward_sequence(val_seq, edge_t)
            val_step, _, _ = evo.forward_step(val_seq[0], edge_t, previous_weight=None)
        self.assertTrue(torch.equal(val_clean, val_after_train))
        self.assertTrue(torch.equal(val_clean[0], val_step))

    def test_updates_per_fold_init_pairing_and_diagnostics(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            demand_path = fixtures.write_synthetic_r0_parquet(tmp_path / "r0.parquet", num_nodes=10)
            cfg_path = fixtures.write_fixture_config(
                tmp_path / "config.json",
                output_root=tmp_path / "out",
                demand_path=demand_path,
                epochs_recurrent=6,
                epochs_evolvegcn=6,
                sample_epochs=5,
            )
            cfg = protocol.BacktestConfig.load(cfg_path)
            specs = matrix.resolve_matrix(cfg)

            bundle_a = t013_data.load_fold_fit_bundle("A", demand_path=demand_path, stage="fit")
            bundle_b = t013_data.load_fold_fit_bundle("B", demand_path=demand_path, stage="fit")

            gru_a_1 = engine.run_trajectory(
                bundle_a, cfg, matrix.spec_by_id(specs, "A-GRU-s0-lr1e-3-screen"), learning_rate=1e-3
            )
            gru_a_2 = engine.run_trajectory(
                bundle_a, cfg, matrix.spec_by_id(specs, "A-GRU-s0-lr3e-3-screen"), learning_rate=3e-3
            )
            self.assertEqual(gru_a_1.updates, 60)
            self.assertEqual(gru_a_1.init_digest, gru_a_2.init_digest)
            self.assertIn("saturation", gru_a_1.fit_diagnostics)
            self.assertEqual(gru_a_1.scores["init"]["epoch"], 0)
            self.assertFalse(gru_a_1.scores["init"]["selectable"])

            lstm_b = engine.run_trajectory(
                bundle_b, cfg, matrix.spec_by_id(specs, "B-LSTM-s0-lr1e-3-screen"), learning_rate=1e-3
            )
            self.assertEqual(lstm_b.updates, 78)
            self.assertIn("hidden_saturation_fraction", lstm_b.history[0])

            evo_b = engine.run_trajectory(
                bundle_b, cfg, matrix.spec_by_id(specs, "B-EvolveGCNH-s0-lr1e-2-screen"), learning_rate=1e-2
            )
            self.assertEqual(evo_b.updates, 6)
            self.assertIn("topk_saturation", evo_b.history[-1])
            self.assertEqual(evo_b.history[-1]["topk_saturation"]["train"]["calls"], 13)
            self.assertEqual(evo_b.history[-1]["topk_saturation"]["validation"]["calls"], 1)
            self.assertIn("initial_weight_grad_norm_pre_clip", evo_b.history[-1])

    def test_earliest_tied_epoch_and_smallest_tied_learning_rate_selection(self) -> None:
        history = [
            {"epoch": 1, "validation_MSE": 100.0},
            {"epoch": 2, "validation_MSE": 50.0},
            {"epoch": 3, "validation_MSE": 50.0},
            {"epoch": 4, "validation_MSE": 60.0},
        ]
        best_ep, best_mse = engine.earliest_best_epoch_from_history(history)
        self.assertEqual(best_ep, 2)
        self.assertEqual(best_mse, 50.0)

        block = matrix.BlockSpec(fold="A", model="EvolveGCNH")
        candidates = [
            {
                "trajectory_id": "A-EvolveGCNH-s0-lr1e-2-screen",
                "fold": "A",
                "model": "EvolveGCNH",
                "model_seed": 0,
                "stage_role": "screening",
                "status": "completed",
                "learning_rate": 1e-2,
                "best_epoch": 10,
                "best_validation_mse": 42.0,
                "best_validation_mae": 5.0,
                "init_digest": "same-digest",
            },
            {
                "trajectory_id": "A-EvolveGCNH-s0-lr3e-3-screen",
                "fold": "A",
                "model": "EvolveGCNH",
                "model_seed": 0,
                "stage_role": "screening",
                "status": "completed",
                "learning_rate": 3e-3,
                "best_epoch": 12,
                "best_validation_mse": 42.0,
                "best_validation_mae": 5.1,
                "init_digest": "same-digest",
            },
            {
                "trajectory_id": "A-EvolveGCNH-s0-lr1e-3-screen",
                "fold": "A",
                "model": "EvolveGCNH",
                "model_seed": 0,
                "stage_role": "screening",
                "status": "completed",
                "learning_rate": 1e-3,
                "best_epoch": 15,
                "best_validation_mse": 45.0,
                "best_validation_mae": 5.2,
                "init_digest": "same-digest",
            },
        ]
        sel = engine.select_block_learning_rate(block, candidates)
        self.assertAlmostEqual(sel["selected_learning_rate"], 3e-3)
        self.assertEqual(sel["winner_trajectory_id"], "A-EvolveGCNH-s0-lr3e-3-screen")
        self.assertFalse(sel["main_split_hyperparams_imported"])
        self.assertEqual(sorted(sel["tied_learning_rates"]), [0.003, 0.01])

    def _verify_resume_equivalence(self, tid: str) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            demand_path = fixtures.write_synthetic_r0_parquet(tmp_path / "r0.parquet", num_nodes=10)
            cfg_cont = protocol.BacktestConfig.load(
                fixtures.write_fixture_config(
                    tmp_path / "cfg_cont.json",
                    output_root=tmp_path / "continuous_out",
                    demand_path=demand_path,
                    epochs_recurrent=6,
                    epochs_evolvegcn=6,
                    sample_epochs=5,
                )
            )
            cfg_res = protocol.BacktestConfig.load(
                fixtures.write_fixture_config(
                    tmp_path / "cfg_res.json",
                    output_root=tmp_path / "resumed_out",
                    demand_path=demand_path,
                    epochs_recurrent=6,
                    epochs_evolvegcn=6,
                    sample_epochs=5,
                )
            )

            spec = matrix.spec_by_id(matrix.resolve_matrix(cfg_cont), tid)
            bundle = t013_data.load_fold_fit_bundle("A", demand_path=demand_path, stage="fit")

            continuous = engine.run_trajectory(
                bundle, cfg_cont, spec, learning_rate=float(spec.learning_rate)
            )

            relocated_dir = tmp_path / "moved_checkpoint_dir"
            partial_runner = engine.TrajectoryRunner(
                bundle,
                cfg_res,
                spec,
                learning_rate=float(spec.learning_rate),
                on_epoch_complete=lambda tr: runner._save_epoch_snapshot(relocated_dir, tr),
            )
            partial_res = partial_runner.run(max_epoch=3)
            self.assertEqual(partial_res.completed_epoch, 3)

            restore_state = runner._load_recovery_payload(relocated_dir)
            resumed = engine.run_trajectory(
                bundle,
                cfg_res,
                spec,
                learning_rate=float(spec.learning_rate),
                restore=restore_state,
            )
            self.assertEqual(resumed.completed_epoch, 6)
            self.assertEqual(resumed.best["epoch"], continuous.best["epoch"])
            self.assertTrue(
                np.allclose(
                    resumed.best_validation_prediction,
                    continuous.best_validation_prediction,
                    atol=1e-7,
                )
            )
            for k in continuous.best_model_state:
                self.assertTrue(
                    torch.allclose(
                        resumed.best_model_state[k], continuous.best_model_state[k], atol=1e-7
                    )
                )

            bundle_b = t013_data.load_fold_fit_bundle("B", demand_path=demand_path, stage="fit")
            spec_b = matrix.spec_by_id(matrix.resolve_matrix(cfg_res), tid.replace("A-", "B-"))
            with self.assertRaises(protocol.T013Error):
                engine.run_trajectory(
                    bundle_b,
                    cfg_res,
                    spec_b,
                    learning_rate=float(spec_b.learning_rate),
                    restore=restore_state,
                )

    def test_resume_equivalence_gru(self) -> None:
        self._verify_resume_equivalence("A-GRU-s0-lr1e-3-screen")

    def test_resume_equivalence_lstm(self) -> None:
        self._verify_resume_equivalence("A-LSTM-s0-lr1e-3-screen")

    def test_resume_equivalence_evolvegcn(self) -> None:
        self._verify_resume_equivalence("A-EvolveGCNH-s0-lr1e-2-screen")
