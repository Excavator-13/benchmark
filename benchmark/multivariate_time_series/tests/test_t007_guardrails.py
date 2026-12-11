"""Refusal paths: control failures, CUDA preflight, T006 evidence, budget and gates."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

import t007_fixtures as fx
from benchmark.multivariate_time_series.published_graph_comparison import artifacts
from benchmark.multivariate_time_series.published_graph_comparison import cost
from benchmark.multivariate_time_series.published_graph_comparison import data as t007_data
from benchmark.multivariate_time_series.published_graph_comparison import engine
from benchmark.multivariate_time_series.published_graph_comparison import graph as t007_graph
from benchmark.multivariate_time_series.published_graph_comparison import protocol
from benchmark.multivariate_time_series.published_graph_comparison import resources
from benchmark.multivariate_time_series.published_graph_comparison import stages
from benchmark.multivariate_time_series.temporal import resources as t006_resources


def _context(root: Path, fixture: dict, **overrides) -> stages.RunContext:
    defaults = dict(
        run_dir=root / "run",
        dataset="r0",
        purpose="development",
        hidden_size=4,
        node_chunk=100,
        demand_path=fixture["demand"],
        graph_path=fixture["graph"],
        coverage_path=fixture["coverage"],
        run_id="guards",
    )
    defaults.update(overrides)
    return stages.RunContext(**defaults)


class PreflightRefusalTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="t007-guards-")
        self.root = Path(self.temporary.name)
        t007_data.TEST_ACCESS.reset()

    def tearDown(self) -> None:
        t007_data.TEST_ACCESS.reset()
        self.temporary.cleanup()

    def test_unshufflable_graph_pauses_the_granularity_with_evidence(self) -> None:
        fixture = fx.build_fixture(
            self.root / "data", nodes=4, edges=((1, 0), (2, 0))
        )
        context = _context(self.root, fixture)
        stages.new_run_identity(context)
        with self.assertRaises(protocol.ProtocolError):
            stages.run_preflight(context)
        pause = artifacts.read_json(self.root / "run" / "pause.json")
        self.assertEqual(pause["kind"], "t007-pause")
        self.assertEqual(pause["reason"], "dds_control_failure")
        self.assertTrue(pause["retain_last_complete_epoch"])
        self.assertIn("diagnostics", pause["detail"])

    def test_cuda_unavailable_is_refused(self) -> None:
        if torch.cuda.is_available():
            self.skipTest("this machine has a CUDA device")
        fixture = fx.build_fixture(self.root / "data", nodes=8)
        context = _context(self.root, fixture, device="cuda")
        with self.assertRaises(protocol.ProtocolError):
            stages.run_preflight(context)
        receipt = artifacts.read_json(context.paths.file("preflight"))
        self.assertEqual(receipt["status"], "fail")
        self.assertEqual(receipt["failure"]["operation"], "cuda_availability")

    def test_failed_rss_sampler_blocks_preflight_and_cost_sampling(self) -> None:
        context = _context(self.root, fx.build_fixture(self.root / "data", nodes=8))
        with patch.object(
            t006_resources, "sample_process_tree_rss", side_effect=PermissionError("RSS denied"),
        ):
            with self.assertRaises(resources.ResourceStop):
                stages.run_preflight(context)
        self.assertEqual(
            artifacts.read_json(context.paths.file("preflight"))["failure"],
            {
                "stage": "preflight", "operation": "sample_process_tree_rss",
                "error": "process-tree RSS sampling failed: RSS denied",
                "error_type": "PermissionError",
            },
        )
        self.assertEqual(stages.run_preflight(context)["status"], "pass")
        with (
            patch.object(t006_resources, "sample_process_tree_rss", side_effect=PermissionError),
            patch.object(stages, "_run_sample") as sample,
        ):
            with self.assertRaises(resources.ResourceStop):
                stages.run_cost_sample(context)
            sample.assert_not_called()
        pause = artifacts.read_json(context.run_dir / "pause.json")
        self.assertEqual(pause["detail"]["stage"], "cost_sample")
        self.assertEqual(pause["detail"]["operation"], "sample_process_tree_rss")
        self.assertFalse(context.paths.decision(context.dataset).exists())

    def test_ongoing_monitor_retains_missing_rss_diagnosis(self) -> None:
        monitor = resources.ResourceMonitor(rss_fn=lambda: None)
        with self.assertRaises(resources.ResourceStop):
            monitor.check()
        self.assertEqual(monitor.violation["operation"], "sample_process_tree_rss")
        self.assertIn("could not be measured", monitor.violation["error"])

    def test_graph_probe_failure_persists_receipt_and_blocks_cost_sampling(self) -> None:
        context = _context(self.root, fx.build_fixture(self.root / "data", nodes=8))
        self.assertEqual(stages.run_preflight(context)["status"], "pass")
        with patch.object(stages, "_probe_checks", side_effect=RuntimeError("kernel failed")):
            with self.assertRaisesRegex(protocol.ProtocolError, "kernel failed"):
                stages.run_preflight(context)
        receipt = artifacts.read_json(context.paths.file("preflight"))
        pause = artifacts.read_json(context.run_dir / "pause.json")
        self.assertEqual(receipt["status"], "fail")
        self.assertEqual(receipt["failure"]["stage"], "preflight")
        self.assertEqual(receipt["failure"]["operation"], "gru_graph_probe")
        self.assertEqual(receipt["failure"]["error"], "kernel failed")
        self.assertEqual(pause["detail"], receipt["failure"])
        with patch.object(stages, "_run_sample") as sample:
            with self.assertRaisesRegex(protocol.ProtocolError, "preflight did not pass"):
                stages.run_cost_sample(context)
            sample.assert_not_called()

    def test_changed_coverage_and_duplicate_controls_save_structural_pauses(self) -> None:
        fixture = fx.build_fixture(self.root / "data", nodes=8)
        context = _context(self.root, fixture)
        coverage_path = Path(fixture["coverage"])
        with np.load(coverage_path, allow_pickle=False) as bundle:
            arrays = dict(bundle)
        key = next(key for key, values in arrays.items() if values.dtype == np.bool_)
        original = coverage_path.read_bytes()
        artifacts.atomic_write_npz(coverage_path, {**arrays, key: ~arrays[key]})
        with self.assertRaises(protocol.ProtocolError):
            stages.run_preflight(context)
        pause = context.run_dir / "pause.json"
        self.assertEqual(artifacts.read_json(pause)["reason"], "published_graph_failure")
        coverage_path.write_bytes(original)
        control = t007_graph.build_shuffled_control(context.graph(), 0)
        with patch.object(t007_graph, "build_shuffled_control", return_value=control):
            with self.assertRaises(protocol.ProtocolError):
                stages.run_preflight(context)
        saved = artifacts.read_json(pause)
        self.assertEqual(saved["reason"], "dds_control_failure")
        self.assertEqual(len(saved["detail"]["controls"]), 3)

    def test_worker_contention_refuses_preflight(self) -> None:
        context = _context(self.root, fx.build_fixture(self.root / "data", nodes=8))
        lock = t006_resources.WorkerLock(
            t006_resources.worker_lock_path(context.batch_dir / "ledger.json"), {}
        )
        lock.acquire()
        try:
            with self.assertRaises(resources.ResourceStop):
                stages.run_preflight(context)
            self.assertFalse(context.paths.file("preflight").exists())
        finally:
            lock.release()

    def test_child_rss_overflow_refuses_preflight(self) -> None:
        context = _context(self.root, fx.build_fixture(self.root / "data", nodes=8))
        child = SimpleNamespace(memory_info=lambda: SimpleNamespace(rss=9 * 1024**3))
        parent = SimpleNamespace(
            memory_info=lambda: SimpleNamespace(rss=1024),
            children=lambda recursive: [child],
        )
        with patch("psutil.Process", return_value=parent):
            self.assertEqual(resources.current_rss_bytes(), 9 * 1024**3 + 1024)
            with self.assertRaises(resources.ResourceStop):
                stages.run_preflight(context)
        self.assertEqual(
            artifacts.read_json(context.run_dir / "pause.json")["reason"],
            "stage_resource_or_budget",
        )

    def test_interrupted_sample_reconciles_checkpoint_once(self) -> None:
        fixture = fx.build_fixture(self.root / "data", nodes=8)
        context = _context(self.root, fixture, epoch_override=20)
        stages.run_preflight(context)
        condition = stages._sample_conditions("r0")[0]
        checkpoint = context.checkpoint_path(condition)
        publish = cost.Ledger.save
        interrupted = False

        def interrupt(ledger):
            nonlocal interrupted
            if not interrupted and checkpoint.exists():
                interrupted = True
                raise KeyboardInterrupt
            publish(ledger)

        with patch.object(cost.Ledger, "save", interrupt):
            with self.assertRaises(KeyboardInterrupt):
                stages.run_cost_sample(context)
        first = engine.load_checkpoint(checkpoint)
        self.assertEqual(first["epoch"], 1)
        pause = artifacts.read_json(context.run_dir / "pause.json")
        self.assertEqual(pause["detail"]["last_complete_epoch"], 1)
        self.assertTrue(stages.run_cost_sample(context)["admitted"])
        self.assertEqual(engine.load_checkpoint(checkpoint)["identity_id"], first["identity_id"])
        charges = context.ledger().data["segments"]
        self.assertEqual(
            sorted(row["epoch"] for row in charges.values()
                   if row["condition"] == condition.slug() and row["kind"] == "sample-epoch"),
            list(range(1, 11)),
        )
        self.assertTrue(stages.run_cost_sample(context)["admitted"])
        self.assertEqual(
            sum(row["kind"] == "sample-epoch" for row in context.ledger().data["segments"].values()),
            30,
        )

    def test_sample_and_resume_enforce_remaining_time(self) -> None:
        fixture = fx.build_fixture(self.root / "data", nodes=8)
        context = _context(self.root, fixture, epoch_override=20)
        stages.run_preflight(context)
        with patch.dict(protocol.COST_LIMITS, {"sample_seconds": 0.0}):
            with self.assertRaises(resources.StageTimeout):
                stages.run_cost_sample(context)
        self.assertTrue(any(
            item["kind"] == "sample-failure" for item in context.ledger().data["segments"].values()
        ))
        self.assertTrue(stages.run_cost_sample(context)["admitted"])
        slug = stages._sample_conditions("r0")[0].slug()
        ledger = context.ledger()
        ledger.charge("previous-attempt", seconds=3600, kind="failure", dataset="r0", condition=slug)
        ledger.save()
        with self.assertRaises(protocol.ProtocolError):
            stages.run_resume(context, slug=slug)
        saved = artifacts.read_json(context.run_dir / "pause.json")
        self.assertEqual(saved["reason"], "budget_margin")
        self.assertEqual(engine.load_checkpoint(context.paths.fit_checkpoint(slug))["epoch"], 10)
        projection = context.ledger().data["projections"]["r0"]
        self.assertGreater(projection["used_seconds"], 3600)
        self.assertGreater(projection["remaining_by_condition"][slug], 0)

    def test_t006_checkpoint_cannot_be_a_t007_parent(self) -> None:
        path = self.root / "t006-last.pt"
        torch.save({"kind": "last", "epoch": 10}, path)
        with self.assertRaises(protocol.ProtocolError):
            engine.load_checkpoint(path)

    def test_report_refuses_without_an_admission(self) -> None:
        fixture = fx.build_fixture(self.root / "data", nodes=8)
        context = _context(self.root, fixture)
        with self.assertRaises(protocol.ProtocolError):
            stages.run_report(context)

    def test_report_refuses_a_failed_admission(self) -> None:
        fixture = fx.build_fixture(self.root / "data", nodes=8)
        context = _context(self.root, fixture)
        context.paths.root.mkdir(parents=True, exist_ok=True)
        artifacts.atomic_write_json(
            context.paths.file("admission"),
            {"kind": "t007-validation-admission", "status": "fail"},
        )
        with self.assertRaises(protocol.ProtocolError):
            stages.run_report(context)

    def test_margin_check_refuses_a_spent_granularity(self) -> None:
        fixture = fx.build_fixture(self.root / "data", nodes=8)
        context = _context(self.root, fixture)
        context.run_dir.mkdir(parents=True, exist_ok=True)
        ledger = cost.Ledger(path=context.run_dir / "ledger.json")
        ledger.charge(
            "spent",
            seconds=float(protocol.COST_LIMITS["group_seconds"]["r0"]),
            kind="fit",
            dataset="r0",
        )
        ledger.save()
        with self.assertRaises(protocol.ProtocolError):
            stages._require_margin(context, 1.0)


class ResumeGraphIdentityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="t007-graph-resume-")
        self.root = Path(self.temporary.name)
        fixture = fx.build_fixture(self.root / "data", nodes=8)
        self.fit = t007_data.load_fit_arrays("r0", demand_path=fixture["demand"])
        self.first = t007_graph.load_published_graph(
            "r0",
            self.fit.arrays.node_keys,
            graph_path=fixture["graph"],
            coverage_path=fixture["coverage"],
            published=False,
        )
        other = fx.build_fixture(
            self.root / "other",
            nodes=8,
            edges=((1, 0), (2, 0), (3, 1), (4, 5), (5, 6), (6, 7), (2, 7)),
        )
        self.second = t007_graph.load_published_graph(
            "r0",
            self.fit.arrays.node_keys,
            graph_path=other["graph"],
            coverage_path=other["coverage"],
            published=False,
        )
        self.condition = protocol.Condition(
            "r0", protocol.METHOD_PUBLISHED, 1.0, 0, "a"
        )
        self.settings = engine.FitSettings(
            hidden_size=4, node_chunk=100, epoch_override=2, purpose="development"
        )

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_a_different_graph_identity_is_rejected_on_resume(self) -> None:
        from benchmark.multivariate_time_series.published_graph_comparison import model

        checkpoint = self.root / "last.pt"
        first_index = model.neighbor_index(self.first.edges, self.fit.arrays.node_count)
        engine.run_trajectory(
            self.fit,
            self.condition,
            settings=self.settings,
            graph=self.first,
            graph_index=first_index,
            on_checkpoint=lambda payload, _elapsed: engine.atomic_torch_save(
                payload, checkpoint
            ),
        )
        payload = engine.load_checkpoint(checkpoint)
        # Build a real graph index so the requested condition is otherwise valid.
        index = model.neighbor_index(self.second.edges, self.fit.arrays.node_count)
        with self.assertRaises(protocol.ProtocolError):
            engine.run_trajectory(
                self.fit,
                self.condition,
                settings=self.settings,
                graph=self.second,
                graph_index=index,
                restore=payload,
            )


class ValidationIsolationTests(unittest.TestCase):
    def test_selection_and_admission_never_see_test_observations(self) -> None:
        from benchmark.multivariate_time_series.published_graph_comparison import selection

        records = []
        for condition in protocol.condition_matrix("r0"):
            if condition.repeat != "a":
                continue
            prediction = np.zeros((1, 2, 3))
            records.append(
                {
                    "dataset": "r0",
                    "method": condition.method,
                    "alpha": condition.alpha,
                    "model_seed": condition.model_seed,
                    "graph_seed": condition.graph_seed,
                    "repeat": "a",
                    "condition_id": condition.condition_id(),
                    "best": {"validation_MSE": 1.0 if condition.method == protocol.METHOD_SELF else 2.0},
                    "validation": {
                        "MSE": 1.0,
                        "MAE": 1.0,
                        "prediction_sha256": selection._array_sha256(prediction),
                    },
                }
            )
        chosen = selection.select_alpha(records)
        self.assertEqual(chosen["selected_alpha"], 0.5)
        # No test array exists in the inputs; re-running on the same records is stable.
        self.assertEqual(selection.select_alpha(records), chosen)


if __name__ == "__main__":
    unittest.main()
