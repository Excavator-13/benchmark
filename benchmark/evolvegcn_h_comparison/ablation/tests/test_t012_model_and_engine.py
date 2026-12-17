"""T012 model/engine tests (tasks 2.1-2.3): self-loops, activation, evolution, history."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from benchmark.evolvegcn_h_comparison import model as t008_model
from benchmark.evolvegcn_h_comparison import protocol as t008_protocol
from benchmark.evolvegcn_h_comparison.ablation import data as ab_data
from benchmark.evolvegcn_h_comparison.ablation import engine as ab_engine
from benchmark.evolvegcn_h_comparison.ablation import graphs as ab_graphs
from benchmark.evolvegcn_h_comparison.ablation import protocol as ab_protocol
from benchmark.evolvegcn_h_comparison.ablation.tests import fixtures as fx


class _DevTier:
    def __init__(self, epochs: int = 3, start: int = 2):
        self.id = f"dev-{epochs}"
        self.epochs = epochs
        self.diagnostic_epochs = (epochs,)
        self.tail_start_epoch = max(1, start)
        self.tail_end_epoch = epochs
        self.allowed_learning_rates = (0.01,)


def _fit_config(epochs: int = 3, seed: int = 0, graph_mode: str = "no_edge", shuffle_seed=None):
    return t008_protocol.FitConfig(
        model="EvolveGCNH",
        graph_mode=graph_mode,
        shuffle_seed=shuffle_seed,
        seed=seed,
        learning_rate=0.01,
        epochs=epochs,
        grad_clip=1.0,
        threads=1,
        device="cpu",
        diagnostic_epochs=(epochs,),
        allowed_learning_rates=(0.01,),
    )


class ModelAndEngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls._tmp.name)
        cls.fixture = fx.build_ablation_fixture(
            cls.tmp / "fx", grain="r0", contexts=(0,), skills_per_ctx=8, signal_kind="smooth"
        )
        cls.bundle = ab_data.load_fit_bundle("r0", demand_path=cls.fixture["demand"])
        cls.graph = ab_graphs.build_graph_bundle(
            "r0",
            cls.bundle.arrays,
            graph_path=cls.fixture["graph"],
            coverage_path=cls.fixture["coverage"],
            published=False,
        )
        cls.n = int(cls.bundle.arrays.node_count)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def test_self_loop_convolution_equivalence_weight_evolution_and_isolated_nodes(self) -> None:
        cfg = _fit_config(epochs=3, seed=0)
        model = t008_model.build_model(self.n, cfg, add_self_loops=False)
        self.assertFalse(model.add_self_loops)
        self.assertFalse(model.recurrent.cached)
        self.assertFalse(model.recurrent.add_self_loops)
        self.assertEqual(t008_model.parameter_count_report(model)["observed"], 315)
        self.assertEqual(
            sum(p.numel() for p in model.parameters() if p.requires_grad), 315
        )
        model.eval()
        x = (
            torch.arange(self.n * 6, dtype=torch.float32).reshape(self.n, 6) / 50.0
            + 0.3
        )
        loops = torch.tensor(
            [list(range(self.n)), list(range(self.n))], dtype=torch.long
        )
        edge_b = self.graph.graphs["B"].edge_index_array()
        edge_b = torch.tensor(edge_b, dtype=torch.long)
        with torch.no_grad():
            raw_a, w_a = model.recurrent(x, loops, None, None)
            raw_b, w_b = model.recurrent(x, edge_b, None, None)
        # A: symmetric-normalized identity adjacency -> plain x @ evolved W.
        self.assertTrue(torch.allclose(raw_a, x @ w_a, atol=1e-6, rtol=1e-5))
        # Same step/input/parameters: weight evolution is independent of the edges.
        self.assertTrue(torch.equal(w_a, w_b))
        # Nondegenerate B differs at a node that receives a known neighbor contribution.
        self.assertGreater(float((raw_b - raw_a).abs().max().item()), 0.0)
        # Isolated nodes keep the self-only convolution value in B too.
        real_edges = np.asarray(self.graph.graphs["B"].exec_edges)
        nonself = real_edges[real_edges[:, 0] != real_edges[:, 1]]
        degree = np.bincount(nonself.ravel(), minlength=self.n)
        isolated = np.where(degree == 0)[0]
        self.assertGreater(isolated.size, 0)
        for node in isolated.tolist():
            self.assertTrue(torch.allclose(raw_b[node], raw_a[node], atol=1e-6, rtol=1e-5))

    def test_explicit_loops_are_equivalent_to_auto_self_loops(self) -> None:
        cfg = _fit_config(epochs=3, seed=0)
        model_explicit = t008_model.build_model(self.n, cfg, add_self_loops=False)
        model_auto = t008_model.build_model(self.n, cfg, add_self_loops=True)
        model_auto.load_state_dict(model_explicit.state_dict())
        model_explicit.eval()
        model_auto.eval()
        x = torch.linspace(0.1, 2.0, steps=2 * self.n * 6).reshape(2, self.n, 6)
        loops = torch.tensor(
            [list(range(self.n)), list(range(self.n))], dtype=torch.long
        )
        empty = torch.zeros((2, 0), dtype=torch.long)
        with torch.no_grad():
            p_explicit, _ = model_explicit.forward_sequence(x, loops)
            p_auto, _ = model_auto.forward_sequence(x, empty)
        self.assertTrue(torch.allclose(p_explicit, p_auto, atol=1e-6, rtol=1e-5))

    def test_topk_global_tie_breaks_by_canonical_node_order(self) -> None:
        cfg = _fit_config(epochs=3, seed=0)
        model = t008_model.build_model(self.n, cfg, add_self_loops=False)
        ones = torch.ones((self.n, 6), dtype=torch.float32)
        with torch.no_grad():
            summary = model.recurrent._summarize(ones)
            select = model.recurrent.pooling_layer.select
            score = select.act(
                (ones * select.weight).sum(dim=-1) / select.weight.norm(p=2, dim=-1)
            )
            expected = ones[:6] * score[:6, None]
        self.assertEqual(tuple(summary.shape), (6, 6))
        self.assertTrue(torch.allclose(summary, expected, atol=1e-6, rtol=1e-5))

    def test_full_trajectory_history_links_topk_init_pairing_and_fixed_scores(self) -> None:
        tier = _DevTier(epochs=3, start=2)
        cfg = _fit_config(epochs=3, seed=0, graph_mode="no_edge")
        traj = ab_engine.T012Trajectory(
            self.bundle.arrays, self.graph.graphs["A"], cfg, tier=tier
        )
        result = traj.run()
        self.assertEqual(result.status, "completed")
        self.assertEqual(result.completed_epoch, 3)
        self.assertEqual(result.updates, 3)
        self.assertEqual(len(result.history), 3)
        self.assertEqual([r["epoch"] for r in result.history], [1, 2, 3])
        self.assertEqual([r["updates"] for r in result.history], [1, 2, 3])
        for record in result.history:
            for field in (
                "validation_MSE",
                "validation_MAE",
                "online_train_loss_mixed_parameters",
                "pre_clip_norm_max",
                "clipped_updates",
                "initial_weight_grad_norm_pre_clip",
            ):
                self.assertTrue(math.isfinite(float(record[field])))
            self.assertTrue(record["topk_saturation"]["train"]["all_selected_six"])
            self.assertTrue(record["topk_saturation"]["validation"]["all_selected_six"])
            self.assertIn("validation_prediction_link", record)
            self.assertEqual(len(record["validation_prediction_link"]["sha256"]), 64)
        self.assertEqual(result.update_records[0]["initial_weight_grad_norm_pre_clip"] > 0, True)
        self.assertGreater(result.update_records[0]["pre_clip_norm"], 0.0)
        self.assertEqual(result.parameter_count, 315)
        # The selected best validation prediction hash matches the saved array contract.
        best_epoch = result.best["epoch"]
        best_record = result.history[best_epoch - 1]
        self.assertEqual(
            ab_engine.array_sha256(result.validation_prediction),
            best_record["validation_prediction_link"]["sha256"],
        )
        # Fixed-parameter re-evaluation of init and selected epoch was captured.
        self.assertIn("init", result.scores)
        self.assertIn("best", result.scores)
        self.assertTrue(result.scores["init"]["fixed_checkpoint_evaluation"])
        self.assertTrue(result.scores["best"]["fixed_checkpoint_evaluation"])
        # Recompute fixed-parameter train/validation predictions from the selected weights.
        model = t008_model.build_model(self.n, cfg, add_self_loops=False)
        model.load_state_dict(result.best_model_state)
        edge = self.graph.graphs["A"].edge_index_array()
        val_pred, _ = t008_model.predict_sequence(
            model, self.bundle.arrays.validation_inputs, edge, result.scale, "cpu"
        )
        self.assertTrue(np.allclose(val_pred, result.validation_prediction, atol=1e-12))
        train_pred, _ = t008_model.predict_sequence(
            model, self.bundle.arrays.train_inputs, edge, result.scale, "cpu"
        )
        train_mse = float(np.mean((train_pred - self.bundle.arrays.train_targets) ** 2))
        self.assertAlmostEqual(
            train_mse, float(result.scores["best"]["train"]["MSE"]), places=8
        )
        # Initialization digest is identical for same-seed independent default init.
        model_b = t008_model.build_model(
            self.n, _fit_config(epochs=3, seed=0, graph_mode="real"), add_self_loops=False
        )
        self.assertEqual(ab_engine.parameter_digest(model_b), traj.init_digest)
        model_c = t008_model.build_model(
            self.n, _fit_config(epochs=3, seed=1, graph_mode="no_edge"), add_self_loops=False
        )
        self.assertNotEqual(ab_engine.parameter_digest(model_c), traj.init_digest)

    def test_best_selection_tie_cases_and_non_finite_pause(self) -> None:
        original = ab_engine.T012Trajectory._evaluate_validation

        def run_with(curve):
            tier = _DevTier(epochs=3, start=2)
            cfg = _fit_config(epochs=3, seed=0, graph_mode="no_edge")

            def fake(self):
                metrics = original(self)
                index = self.completed_epoch
                metrics = dict(metrics)
                metrics["MSE"] = float(curve[index])
                metrics["MAE"] = float(curve[index]) ** 0.5
                return metrics

            traj = ab_engine.T012Trajectory(
                self.bundle.arrays, self.graph.graphs["A"], cfg, tier=tier
            )
            with mock.patch.object(ab_engine.T012Trajectory, "_evaluate_validation", fake):
                result = traj.run()
            return result

        self.assertEqual(run_with([10.0, 20.0, 30.0]).best["epoch"], 1)  # initial best
        self.assertEqual(run_with([10.0, 5.0, 5.0]).best["epoch"], 2)  # exact tie earliest
        self.assertEqual(run_with([10.0, 10.0, 5.0]).best["epoch"], 3)  # later best

        def fake_nan(self):
            metrics = original(self)
            metrics = dict(metrics)
            metrics["MSE"] = float("nan")
            return metrics

        tier = _DevTier(epochs=3, start=2)
        traj = ab_engine.T012Trajectory(
            self.bundle.arrays,
            self.graph.graphs["A"],
            _fit_config(epochs=3, seed=0, graph_mode="no_edge"),
            tier=tier,
        )
        with mock.patch.object(
            ab_engine.T012Trajectory, "_evaluate_validation", fake_nan
        ):
            with self.assertRaises(t008_protocol.ProtocolError):
                traj.run()
        self.assertEqual(traj.completed_epoch, 0)

    def test_validation_and_test_cold_start_and_four_window_state_carry(self) -> None:
        cfg = _fit_config(epochs=3, seed=0, graph_mode="no_edge")
        model = t008_model.build_model(self.n, cfg, add_self_loops=False)
        model.eval()
        edge = self.graph.graphs["A"].edge_index_array()
        scale = float(self.bundle.training_rms["scale"])
        val_pred, _ = t008_model.predict_sequence(
            model, self.bundle.arrays.validation_inputs, edge, scale, "cpu"
        )
        x = torch.from_numpy(
            (self.bundle.arrays.validation_inputs[0] / scale).astype(np.float32)
        )
        with torch.no_grad():
            manual_val, _ = model.recurrent(x, torch.tensor(edge), None, None)
            manual_val = model.linear(torch.relu(manual_val))
        self.assertTrue(
            np.allclose(val_pred[0], manual_val.detach().numpy() * scale, atol=1e-8)
        )
        # Four test windows: explicitly carry W through the sequence.
        test_inputs = np.repeat(self.bundle.arrays.validation_inputs[:1], 4, axis=0)
        test_inputs[1:] += 0.1
        pred_seq, _ = t008_model.predict_sequence(model, test_inputs, edge, scale, "cpu")
        edge_t = torch.tensor(edge)
        with torch.no_grad():
            weight = None
            outputs = []
            for index in range(4):
                step = torch.from_numpy(
                    (test_inputs[index] / scale).astype(np.float32)
                )
                out, weight, _ = model.forward_step(step, edge_t, weight)
                outputs.append(out)
            manual_seq = torch.stack(outputs).detach().numpy() * scale
        self.assertTrue(np.allclose(pred_seq, manual_seq, atol=1e-8))
        # A per-window cold start is different (state carry is real).
        cold = []
        for index in range(4):
            step = torch.from_numpy((test_inputs[index] / scale).astype(np.float32))
            with torch.no_grad():
                out, _, _ = model.forward_step(step, edge_t, None)
            cold.append(out.detach().numpy() * scale)
        self.assertFalse(np.allclose(pred_seq, np.stack(cold), atol=1e-9))


if __name__ == "__main__":
    unittest.main()
