"""Fixed fusion, full-window optimization, checkpoints and same-condition resume."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

import t007_fixtures as fx
from benchmark.multivariate_time_series.published_graph_comparison import data as t007_data
from benchmark.multivariate_time_series.published_graph_comparison import engine
from benchmark.multivariate_time_series.published_graph_comparison import graph as t007_graph
from benchmark.multivariate_time_series.published_graph_comparison import model as t007_model
from benchmark.multivariate_time_series.published_graph_comparison import protocol


def _fit_arrays(nodes: int = 6):
    signal = fx.synthetic_signal(nodes, seed=11)
    return t007_data.fit_arrays_from_signal("r0", fx.keys_for("r0", nodes), signal)


def _graph_and_index(nodes: int = 6, edges=((5, 0), (4, 1), (1, 0), (2, 3))):
    fit = _fit_arrays(nodes)
    graph = t007_graph.graph_from_arrays("r0", fit.arrays.node_keys, fx.edge_rows("r0", edges))
    index = t007_model.neighbor_index(graph.edges, nodes)
    return fit, graph, index


class FusionArchitectureTests(unittest.TestCase):
    def test_three_methods_share_the_3459_parameter_count(self) -> None:
        model = t007_model.build_model(seed=0)
        report = t007_model.parameter_report(model)
        self.assertEqual(report["observed"], protocol.PARAMETER_COUNT)
        self.assertTrue(report["matches_protocol_architecture"])
        self.assertEqual(report["trainable"], 3459)

    def test_alpha_zero_matches_the_self_path_exactly(self) -> None:
        fit, _, index = _graph_and_index()
        model = t007_model.build_model(seed=0, hidden_size=4)
        inputs = fit.arrays.validation_inputs[0]
        scale = 1.0
        self_prediction = t007_model.predict_window(
            model, inputs, scale=scale, alpha=0.0, index=None, chunk=3, contexts=fit.arrays.node_keys[:, 0]
        )
        graph_prediction = t007_model.predict_window(
            model, inputs, scale=scale, alpha=0.0, index=index, chunk=3, contexts=fit.arrays.node_keys[:, 0]
        )
        self.assertTrue(np.array_equal(self_prediction, graph_prediction))

    def test_isolated_node_receives_a_zero_message(self) -> None:
        _, _, index = _graph_and_index()
        hidden = torch.arange(18, dtype=torch.float32).reshape(6, 3)
        fused = t007_model.fuse_hidden(hidden, 1.0, index, torch.device("cpu"))
        isolated = np.flatnonzero(index.counts == 0)
        self.assertTrue(isolated.size)
        for node in isolated.tolist():
            self.assertTrue(torch.equal(fused[node], hidden[node]))

    def test_zero_alpha_skips_aggregation_even_with_neighbors(self) -> None:
        _, _, index = _graph_and_index()
        hidden = torch.ones(6, 3)
        self.assertIs(t007_model.fuse_hidden(hidden, 0.0, index, torch.device("cpu")), hidden)


class FullWindowTrainingTests(unittest.TestCase):
    def test_chunk_boundaries_do_not_change_predictions(self) -> None:
        fit, _, index = _graph_and_index()
        model = t007_model.build_model(seed=0, hidden_size=4)
        inputs = fit.arrays.validation_inputs[0]
        reference = t007_model.predict_window(
            model, inputs, scale=1.0, alpha=1.0, index=index, chunk=6, contexts=fit.arrays.node_keys[:, 0]
        )
        for chunk in (1, 2, 4):
            actual = t007_model.predict_window(
                model, inputs, scale=1.0, alpha=1.0, index=index, chunk=chunk, contexts=fit.arrays.node_keys[:, 0]
            )
            difference = float(np.max(np.abs(reference - actual)))
            scale = max(1.0, float(np.max(np.abs(reference))))
            self.assertLessEqual(difference / scale, 1e-6, f"chunk {chunk}")

    def test_cross_chunk_neighbour_gradients_match_the_full_context(self) -> None:
        fit, _, index = _graph_and_index()
        inputs = fit.arrays.train_inputs[0]
        targets = fit.arrays.train_targets[0]
        contexts = fit.arrays.node_keys[:, 0]

        def gradients(chunk: int):
            model = t007_model.build_model(seed=3, hidden_size=4)
            model.train()
            loss = t007_model.window_squared_error(
                model,
                inputs,
                targets,
                scale=1.0,
                alpha=1.0,
                index=index,
                chunk=chunk,
                contexts=contexts,
                denominator=int(inputs.shape[0] * protocol.HORIZON),
            )
            loss.backward()
            return float(loss.detach()), {
                name: parameter.grad.detach().clone()
                for name, parameter in model.named_parameters()
            }

        reference_loss, reference = gradients(6)
        for chunk in (1, 2):
            loss, actual = gradients(chunk)
            self.assertAlmostEqual(loss, reference_loss, places=6)
            for name in reference:
                difference = float(torch.max(torch.abs(actual[name] - reference[name])))
                self.assertLessEqual(difference, 1e-6, f"{name} chunk {chunk}")

    def test_graph_gradients_exercise_the_neighbour_path(self) -> None:
        fit, _, index = _graph_and_index()
        model_self = t007_model.build_model(seed=4, hidden_size=4)
        model_graph = t007_model.build_model(seed=4, hidden_size=4)
        arguments = dict(
            inputs=fit.arrays.train_inputs[0],
            targets=fit.arrays.train_targets[0],
            scale=1.0,
            chunk=6,
            contexts=fit.arrays.node_keys[:, 0],
            denominator=int(fit.arrays.train_inputs.shape[1] * protocol.HORIZON),
        )
        t007_model.window_squared_error(model_self, alpha=0.0, index=None, **arguments).backward()
        t007_model.window_squared_error(model_graph, alpha=1.0, index=index, **arguments).backward()
        different = False
        for (name, left), (_, right) in zip(
            model_self.named_parameters(), model_graph.named_parameters()
        ):
            if not torch.allclose(left.grad, right.grad, atol=1e-7, rtol=1e-6):
                different = True
        self.assertTrue(different)

    def test_window_loss_uses_the_complete_grid_denominator(self) -> None:
        fit, _, index = _graph_and_index()
        model = t007_model.build_model(seed=5, hidden_size=4)
        inputs = fit.arrays.train_inputs[0]
        targets = fit.arrays.train_targets[0]
        loss = t007_model.window_squared_error(
            model,
            inputs,
            targets,
            scale=1.0,
            alpha=0.5,
            index=index,
            chunk=2,
            contexts=fit.arrays.node_keys[:, 0],
            denominator=int(inputs.shape[0] * protocol.HORIZON),
        )
        prediction = t007_model.forward_window(
            model,
            inputs,
            scale=1.0,
            alpha=0.5,
            index=index,
            chunk=2,
            contexts=fit.arrays.node_keys[:, 0],
        )
        manual = float(
            (
                torch.sum(
                    (prediction - torch.from_numpy(targets.astype(np.float32))) ** 2
                )
                / float(inputs.shape[0] * protocol.HORIZON)
            ).detach()
        )
        self.assertAlmostEqual(float(loss.detach()), manual, places=6)

    def test_exactly_one_optimizer_step_per_training_window(self) -> None:
        fit = _fit_arrays()
        condition = protocol.Condition("r0", protocol.METHOD_SELF, 0.0, 0, "a")
        settings = engine.FitSettings(hidden_size=4, node_chunk=6, epoch_override=1, purpose="development")
        trajectory = engine.Trajectory(fit, condition, settings=settings)
        steps = {"count": 0}
        original = trajectory.optimizer.step

        def counted(*args, **kwargs):
            steps["count"] += 1
            return original(*args, **kwargs)

        trajectory.optimizer.step = counted
        result = trajectory.run()
        self.assertEqual(steps["count"], len(protocol.TRAIN_STARTS))
        self.assertEqual(result.updates, len(protocol.TRAIN_STARTS))
        self.assertEqual(len(result.update_records), len(protocol.TRAIN_STARTS))


class CheckpointAndResumeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="t007-resume-")
        self.root = Path(self.temporary.name)
        self.fit = _fit_arrays()
        self.condition = protocol.Condition("r0", protocol.METHOD_SELF, 0.0, 1, "a")
        self.settings = engine.FitSettings(
            hidden_size=4, node_chunk=6, epoch_override=4, purpose="development"
        )

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def _run(self, checkpoint: Path, *, restore=None, limit=None):
        timings = []

        def hook(payload, elapsed):
            engine.atomic_torch_save(payload, checkpoint)
            timings.append(float(elapsed))

        result = engine.run_trajectory(
            self.fit,
            self.condition,
            settings=self.settings,
            restore=restore,
            limit_epochs=limit,
            on_checkpoint=hook,
        )
        return result, timings

    def test_checkpoint_is_written_atomically(self) -> None:
        checkpoint = self.root / "last.pt"
        self._run(checkpoint, limit=2)
        self.assertTrue(checkpoint.is_file())
        payload = engine.load_checkpoint(checkpoint)
        self.assertEqual(payload["epoch"], 2)
        self.assertEqual(payload["updates"], 2 * protocol.UPDATES_PER_EPOCH)
        self.assertEqual(list(self.root.glob(".*.tmp")), [])

    def test_resume_from_epoch_two_matches_a_continuous_run(self) -> None:
        continuous = self.root / "continuous.pt"
        full, _ = self._run(continuous)
        split = self.root / "split.pt"
        first, _ = self._run(split, limit=2)
        payload = engine.load_checkpoint(split)
        second, _ = self._run(split, restore=payload)
        self.assertEqual(first.completed_epoch, 2)
        self.assertEqual(second.completed_epoch, 4)
        self.assertEqual(second.updates, full.updates)
        self.assertEqual(second.best["epoch"], full.best["epoch"])
        self.assertAlmostEqual(
            second.best["validation"]["MSE"], full.best["validation"]["MSE"], places=10
        )
        self.assertTrue(
            np.array_equal(second.validation_prediction, full.validation_prediction)
        )

    def test_resume_rejects_a_different_condition_or_chunk(self) -> None:
        checkpoint = self.root / "last.pt"
        self._run(checkpoint, limit=1)
        payload = engine.load_checkpoint(checkpoint)
        other_condition = protocol.Condition("r0", protocol.METHOD_SELF, 0.0, 2, "a")
        with self.assertRaises(protocol.ProtocolError):
            engine.run_trajectory(
                self.fit,
                other_condition,
                settings=self.settings,
                restore=payload,
            )
        other_settings = engine.FitSettings(
            hidden_size=4, node_chunk=2, epoch_override=4, purpose="development"
        )
        with self.assertRaises(protocol.ProtocolError):
            engine.run_trajectory(
                self.fit,
                self.condition,
                settings=other_settings,
                restore=payload,
            )

    def test_corrupt_checkpoint_is_rejected(self) -> None:
        path = self.root / "corrupt.pt"
        path.write_bytes(b"not a torch checkpoint")
        with self.assertRaises(protocol.ProtocolError):
            engine.load_checkpoint(path)

    def test_resume_rejects_a_checkpoint_beyond_the_budget(self) -> None:
        checkpoint = self.root / "last.pt"
        self._run(checkpoint, limit=1)
        payload = engine.load_checkpoint(checkpoint)
        payload["epoch"] = self.settings.epoch_override + 1
        payload["updates"] = payload["epoch"] * protocol.UPDATES_PER_EPOCH
        with self.assertRaises(protocol.ProtocolError):
            engine.run_trajectory(
                self.fit,
                self.condition,
                settings=self.settings,
                restore=payload,
            )


if __name__ == "__main__":
    unittest.main()
