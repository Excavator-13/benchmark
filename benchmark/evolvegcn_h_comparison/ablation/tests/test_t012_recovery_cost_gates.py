"""T012 recovery/cost/gate tests (tasks 3.1-3.4 and 4.1-4.2)."""

from __future__ import annotations

import dataclasses
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from benchmark.evolvegcn_h_comparison import diagnostics as t008_diagnostics
from benchmark.evolvegcn_h_comparison import protocol as t008_protocol
from benchmark.evolvegcn_h_comparison.ablation import checks as ab_checks
from benchmark.evolvegcn_h_comparison.ablation import cost as ab_cost
from benchmark.evolvegcn_h_comparison.ablation import data as ab_data
from benchmark.evolvegcn_h_comparison.ablation import engine as ab_engine
from benchmark.evolvegcn_h_comparison.ablation import evidence as ab_evidence
from benchmark.evolvegcn_h_comparison.ablation import gates as ab_gates
from benchmark.evolvegcn_h_comparison.ablation import graphs as ab_graphs
from benchmark.evolvegcn_h_comparison.ablation import ledger as ab_ledger
from benchmark.evolvegcn_h_comparison.ablation import probe as ab_probe
from benchmark.evolvegcn_h_comparison.ablation import protocol as ab_protocol
from benchmark.evolvegcn_h_comparison.ablation import runner as ab_runner
from benchmark.evolvegcn_h_comparison.ablation import state as ab_state
from benchmark.evolvegcn_h_comparison.ablation.tests import fixtures as fx


def _make_delivery(
    root: Path,
    *,
    epochs: int = 6,
    sample_epochs: int = 5,
    finish_pairs: bool = False,
    limits=None,
    signal_kind: str = "smooth",
):
    fixture = fx.build_ablation_fixture(
        root / "fixture", grain="r0", contexts=(0,), skills_per_ctx=8, signal_kind=signal_kind
    )
    payload = fx.make_config_payload(
        fixture,
        output_root=root / "delivery",
        epochs=epochs,
        sample_epochs=sample_epochs,
        limits=limits,
    )
    cfg = ab_protocol.AblationConfig.from_payload(payload)
    ab_runner.run_preflight(cfg)
    if not cfg.missing_limits():
        ab_runner.run_cost_sample(cfg)
        if finish_pairs:
            for tid in (
                "a-s0-A",
                "a-s0-B",
                "a-s0-C0",
                "b-s0-A",
                "b-s0-B",
                "b-s0-C0",
            ):
                ab_runner.run_fit(cfg, tid)
    return cfg, fixture


class RecoveryCostGateBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls._tmp.name)
        cls.cfg, cls.fixture = _make_delivery(
            cls.tmp, epochs=6, sample_epochs=5, finish_pairs=True
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def _copy_delivery(self, name: str):
        target = Path(self._tmp.name) / name
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(self.cfg.output_dir, target / "delivery")
        payload = fx.make_config_payload(
            self.fixture, output_root=target / "delivery", epochs=6, sample_epochs=5
        )
        return ab_protocol.AblationConfig.from_payload(payload), target


class ProbeAndPreflightTests(RecoveryCostGateBase):
    def test_compute_probe_records_identity_neighbor_update_and_precision(self) -> None:
        probe = ab_probe.run_compute_probe("cpu")
        self.assertEqual(probe["status"], "pass")
        checks = probe["checks"]
        self.assertTrue(checks["stable_topk"])
        self.assertTrue(checks["identity_convolution"])
        self.assertTrue(checks["known_neighbor_changes_output"])
        self.assertTrue(checks["deterministic_repeat"])
        self.assertTrue(checks["finite_predictions"])
        self.assertTrue(checks["finite_gradients"])
        self.assertTrue(checks["finite_parameters"])
        self.assertTrue(checks["initial_weight_gradient_reaches"])
        self.assertTrue(checks["one_backward_update_changes_parameters"])
        self.assertFalse(probe["precision"]["matmul_allow_tf32"])
        self.assertFalse(probe["precision"]["cudnn_allow_tf32"])
        self.assertFalse(probe["precision"]["amp_enabled"])

    def test_static_only_preflight_and_missing_limits_pause(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            fixture = fx.build_ablation_fixture(root / "fixture", grain="r0", contexts=(0,))
            payload = fx.make_config_payload(
                fixture,
                output_root=root / "delivery",
                epochs=6,
                sample_epochs=5,
                limits={},
            )
            payload.pop("limits", None)
            cfg = ab_protocol.AblationConfig.from_payload(payload)
            preflight = ab_runner.run_preflight(cfg)
            self.assertEqual(preflight["state"], "static_only")
            self.assertEqual(preflight["test_labels_used"], False)
            with self.assertRaises(ab_protocol.T012Paused) as ctx:
                ab_runner.run_cost_sample(cfg)
            self.assertEqual(ctx.exception.reason, "missing_applicable_limits")
            self.assertTrue((root / "delivery" / "pauses" / "latest.json").is_file())

    def test_dependency_and_resource_failures_pause(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            fixture = fx.build_ablation_fixture(root / "fixture", grain="r0", contexts=(0,))
            base = fx.make_config_payload(
                fixture, output_root=root / "delivery", epochs=6, sample_epochs=5
            )
            cfg = ab_protocol.AblationConfig.from_payload(base)
            with mock.patch.object(
                ab_runner,
                "_dependency_report",
                return_value={"status": "fail", "missing": ["torch"], "checks": {}},
            ):
                with self.assertRaises(ab_protocol.T012Paused) as ctx:
                    ab_runner.run_preflight(cfg)
            self.assertEqual(ctx.exception.reason, "dependencies_missing")
            with mock.patch.object(
                ab_runner,
                "_resource_report",
                return_value={"status": "fail", "reason": "memory below limit"},
            ):
                with self.assertRaises(ab_protocol.T012Paused) as ctx2:
                    ab_runner.run_preflight(cfg)
            self.assertEqual(ctx2.exception.reason, "resource_limit_exceeded")

    def test_output_conflict_and_frozen_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            fixture = fx.build_ablation_fixture(root / "fixture", grain="r0", contexts=(0,))
            payload = fx.make_config_payload(
                fixture, output_root=root / "delivery", epochs=6, sample_epochs=5
            )
            cfg = ab_protocol.AblationConfig.from_payload(payload)
            ab_runner.run_preflight(cfg)
            changed = dict(payload, epochs=7)
            changed_cfg = ab_protocol.AblationConfig.from_payload(changed)
            with self.assertRaises(ab_protocol.T012Error):
                ab_runner.run_preflight(changed_cfg)
            with self.assertRaises(ab_protocol.T012Error):
                ab_protocol.AblationConfig.from_payload(dict(payload, learning_rate=0.01))


class CostTests(RecoveryCostGateBase):
    def test_projection_formula_known_timings(self) -> None:
        history = []
        seconds = {1: 1.0, 2: 1.0, 3: 1.0, 4: 1.0, 5: 1.0, 6: 2.0, 7: 2.0, 8: 2.0, 9: 2.0, 10: 4.0}
        for epoch in range(1, 11):
            history.append({"epoch": epoch, "wall_seconds": seconds[epoch], "device": "cpu"})
        result = ab_cost.sample_projection(
            history,
            epochs=500,
            sample_epochs=10,
            steady_epochs=(6, 7, 8, 9, 10),
            device="cpu",
        )
        self.assertTrue(result["complete"])
        self.assertAlmostEqual(result["T10_seconds"], 17.0)
        self.assertAlmostEqual(result["steady_median_seconds"], 2.0)
        self.assertAlmostEqual(result["projection_seconds"], 17.0 + 2 * 490 * 2.0)

    def test_admission_spend_limit_and_report_reserve(self) -> None:
        delivery = self.cfg.output_dir
        specs = ab_protocol.trajectory_specs(
            self.cfg.grain, purpose=self.cfg.purpose, epochs=self.cfg.epochs
        )
        ledger = ab_ledger.SessionLedger.load_or_create(self.cfg)
        admission = ab_cost.evaluate_admission(delivery, self.cfg, specs, ledger)
        self.assertEqual(admission["status"], "pass")
        checks = admission["checks"]
        self.assertAlmostEqual(
            checks["report_reserve_seconds"],
            (ab_protocol.REPORT_RESERVE_FACTOR - 1.0)
            * checks["remaining_fitting_projection_seconds"],
        )
        low = dataclasses.replace(
            self.cfg,
            limits=dataclasses.replace(self.cfg.limits, spend_seconds=1e-6),
        )
        denied = ab_cost.evaluate_admission(delivery, low, specs, ledger)
        self.assertEqual(denied["status"], "fail")
        self.assertTrue(any("spend limit" in reason for reason in denied["reasons"]))
        low_time = dataclasses.replace(
            self.cfg,
            limits=dataclasses.replace(self.cfg.limits, time_seconds=1e-9),
        )
        timed = ab_cost.evaluate_admission(delivery, low_time, specs, ledger)
        self.assertEqual(timed["status"], "fail")

    def test_limit_history_is_appended_without_resetting_ledger(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            fixture = fx.build_ablation_fixture(root / "fixture", grain="r0", contexts=(0,))
            payload = fx.make_config_payload(
                fixture,
                output_root=root / "delivery",
                epochs=6,
                sample_epochs=5,
                limits={
                    "time_seconds": 100,
                    "ram_bytes": 1 << 30,
                    "disk_bytes": 1 << 30,
                    "spend_seconds": 1000,
                },
            )
            cfg = ab_protocol.AblationConfig.from_payload(payload)
            ab_runner.run_preflight(cfg)
            first = ab_ledger.load_limit_history(cfg)["history"]
            ledger_before = ab_ledger.SessionLedger.load_or_create(cfg).ledger_id
            changed = dataclasses.replace(
                cfg,
                limits=dataclasses.replace(cfg.limits, spend_seconds=2000),
            )
            ab_ledger.record_limit_history(changed, reason="budget adjustment")
            history = ab_ledger.load_limit_history(cfg)["history"]
            self.assertEqual(len(history), 2)
            self.assertEqual(history[-1]["previous_limits"]["spend_seconds"], 1000)
            self.assertEqual(history[-1]["limits"]["spend_seconds"], 2000)
            self.assertEqual(
                ab_ledger.SessionLedger.load_or_create(cfg).ledger_id, ledger_before
            )

    def test_device_switch_updates_projection_and_keeps_previous(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            cfg, _ = _make_delivery(root, epochs=6, sample_epochs=5)
            delivery = cfg.output_dir
            specs = ab_protocol.trajectory_specs("r0", purpose="fixture", epochs=6)
            # Simulate epoch timings recorded after moving the sampled trajectory to CUDA.
            data = ab_evidence.load_attempt(delivery, "a-s0-A", 1)
            timing = data["timing"]
            for record in timing["full_rounds"].values():
                record["device"] = "cuda"
                record["seconds"] = 0.5
            (Path(data["run_dir"]) / ab_protocol.RUN_FILES["timing"]).write_text(
                json.dumps(timing), encoding="utf-8"
            )
            cuda_cfg = dataclasses.replace(cfg, device="cuda")
            doc = ab_cost.update_device_projection(delivery, cuda_cfg, specs)
            row = next(r for r in doc["entries"] if r["trajectory_id"] == "a-s0-A")
            self.assertIn("cpu", row["by_device"])
            self.assertIn("cuda", row["by_device"])
            self.assertTrue(row["by_device"]["cuda"]["complete"])
            self.assertAlmostEqual(
                row["by_device"]["cuda"]["steady_median_seconds"], 0.5
            )
            # A change to the device without a new-device projection stays incomplete.
            specs_without = dataclasses.replace(cfg, device="cuda")
            admission = ab_cost.evaluate_admission(
                delivery, specs_without, specs, ab_ledger.SessionLedger.load_or_create(cfg)
            )
            # a-s0-B/C0 have no cuda entries, so the projection is incomplete.
            self.assertEqual(admission["status"], "incomplete")

    def test_fit_and_resume_recheck_budget_and_full_sample_timing(self) -> None:
        import time

        with tempfile.TemporaryDirectory() as tmpdir:
            save = ab_state.save_checkpoint

            def slow_publication(path, payload):
                time.sleep(0.004)
                return save(path, payload)

            with mock.patch.object(ab_state, "save_checkpoint", side_effect=slow_publication):
                cfg, _ = _make_delivery(Path(tmpdir), epochs=20)
            specs = ab_protocol.trajectory_specs(cfg.grain, purpose=cfg.purpose, epochs=cfg.epochs)
            ledger = ab_ledger.SessionLedger.load_or_create(cfg)
            admission = ab_cost.evaluate_admission(cfg.output_dir, cfg, specs, ledger)
            reduced = dataclasses.replace(cfg, limits=dataclasses.replace(
                cfg.limits, spend_seconds=ledger.total_charged_seconds()
                + admission["checks"]["remaining_fitting_projection_seconds"] / 2,
            ))
            data = ab_evidence.load_attempt(cfg.output_dir, "a-s0-A", 1)
            projection = ab_cost.measured_projection(data, cfg)
            engine_time = sum(epoch["wall_seconds"] for epoch in data["history"])
            self.assertGreater(projection["T10_seconds"], engine_time + 0.004 * cfg.sample_epochs)
            for action in (ab_runner.run_fit, ab_runner.run_resume):
                with self.assertRaisesRegex(ab_protocol.T012Paused, "cost_gate_rejected"):
                    action(reduced, "a-s0-A")
            self.assertEqual(ab_evidence.attempt_status(cfg.output_dir, "a-s0-A", 1)["completed_epoch"], 5)

    def test_device_changes_require_current_projection_before_updates(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg, _ = _make_delivery(Path(tmpdir), epochs=12)
            cuda = dataclasses.replace(cfg, device="cuda", limits=dataclasses.replace(cfg.limits, vram_bytes=1))
            specs = ab_protocol.trajectory_specs(cfg.grain, purpose=cfg.purpose, epochs=cfg.epochs)
            path = cfg.output_dir / ab_protocol.DELIVERY_FILES["cost_sample"]
            original = ab_evidence.read_json(path)
            with mock.patch.object(ab_runner, "_execute_attempt", return_value={}) as execute:
                with self.assertRaisesRegex(ab_protocol.T012Paused, "cost_gate_rejected"):
                    ab_runner.run_fit(cuda, "a-s0-A")
                execute.assert_not_called()
                for spec in specs:
                    if not spec.is_sampled:
                        continue
                    root = ab_evidence.attempt_dir(cfg.output_dir, spec.trajectory_id, 1)
                    timing_path = root / ab_protocol.RUN_FILES["timing"]
                    timing = ab_evidence.read_json(timing_path)
                    for row in timing["full_rounds"].values():
                        row["device"] = "cuda"
                    ab_runner._write_json(timing_path, timing)
                measured = ab_cost.update_device_projection(cfg.output_dir, cuda, specs)
                ab_runner.run_fit(cuda, "a-s0-A")
                execute.assert_called_once()
                execute.reset_mock()
                for row in measured["entries"]:
                    del row["by_device"]["cpu"]
                ab_runner._write_json(path, measured)
                with self.assertRaisesRegex(ab_protocol.T012Paused, "cost_gate_rejected"):
                    ab_runner.run_resume(cfg, "a-s0-A")
                execute.assert_not_called()
                for row, old in zip(measured["entries"], original["entries"]):
                    row["by_device"]["cpu"] = old["by_device"]["cpu"]
                ab_runner._write_json(path, measured)
                ab_runner.run_resume(cfg, "a-s0-A")
                execute.assert_called_once()

    def test_cost_sample_remeasures_only_allowed_rounds_and_charges_them(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg, _ = _make_delivery(Path(tmpdir), epochs=12)
            before = ab_ledger.SessionLedger.load_or_create(cfg)
            with mock.patch.object(ab_cost, "timing_device", return_value="simulated-device"):
                with self.assertRaisesRegex(ab_protocol.T012Paused, "cost_gate_rejected"):
                    ab_runner.run_resume(cfg, "a-s0-A")
                result = ab_runner.run_cost_sample(cfg)
                self.assertEqual(result["admission"]["status"], "pass")
                for entry in result["cost_sample"]["entries"]:
                    self.assertIn("cpu", entry["by_device"])
                    self.assertEqual(entry["by_device"]["simulated-device"]["measured_epochs"],
                                     list(range(6, 11)))
                    attempts = ab_evidence.list_attempts(cfg.output_dir, entry["trajectory_id"])
                    self.assertEqual(attempts, [1])
                self.assertEqual(ab_runner.run_resume(cfg, "a-s0-A")["state"], "completed")
            after = ab_ledger.SessionLedger.load_or_create(cfg)
            self.assertEqual(after.entries[:len(before.entries)], before.entries)
            self.assertEqual(len(after.entries), len(before.entries) + 4)
            self.assertGreater(after.total_charged_seconds(), before.total_charged_seconds())

    def test_cost_sample_after_source_pairs_finish_allows_late_device_resume(self) -> None:
        for source, destination in (("cpu", "cuda:simulated:8.0"), ("cuda:simulated:8.0", "cpu")):
            with self.subTest(source=source), tempfile.TemporaryDirectory() as tmpdir:
                with mock.patch.object(ab_cost, "timing_device", return_value=source):
                    cfg, _ = _make_delivery(Path(tmpdir), epochs=12, sample_epochs=5, finish_pairs=True)
                    spec = ab_protocol.spec_by_id("r0", "fixture", 12, "a-s1-B")
                    ab_runner._execute_attempt(cfg, spec, 1, target_epochs=6, stage="fit")
                ledger = ab_ledger.SessionLedger.load_or_create(cfg)
                source_runs = [
                    ab_evidence.attempt_dir(cfg.output_dir, tid, 1)
                    for tid in ("a-s0-A", "a-s0-B", "a-s0-C0", "b-s0-A", "b-s0-B", "b-s0-C0", "a-s1-B")
                ]
                checkpoints = [root / ab_protocol.RUN_FILES["last_recovery"] for root in source_runs]
                hashes = [ab_protocol.sha256_file(path) for path in checkpoints]
                with mock.patch.object(ab_cost, "timing_device", return_value=destination):
                    with self.assertRaisesRegex(ab_protocol.T012Paused, "cost_gate_rejected"):
                        ab_runner.run_resume(cfg, spec.trajectory_id)
                    sample = ab_runner.run_cost_sample(cfg)
                    self.assertEqual(sample["admission"]["status"], "pass")
                    evidence_paths = ab_checks._delivery_evidence_paths(cfg.output_dir, {"selected": {}})
                    for row in sample["cost_sample"]["entries"]:
                        self.assertTrue(row["by_device"][source]["complete"])
                        projection = row["by_device"][destination]
                        self.assertTrue(projection["measurement_only"])
                        self.assertEqual(projection["measured_epochs"], list(range(1, 6)))
                        timing = evidence_paths[projection["timing_path"]]
                        self.assertTrue(timing.is_file())
                        billing = timing.with_name(ab_protocol.RUN_FILES["billing"])
                        self.assertEqual(evidence_paths[billing.relative_to(cfg.output_dir).as_posix()], billing)
                    self.assertEqual([ab_protocol.sha256_file(path) for path in checkpoints], hashes)
                    self.assertEqual(ab_runner._pair_gate(cfg)["status"], "pass")
                    after_sample = ab_ledger.SessionLedger.load_or_create(cfg)
                    self.assertEqual(after_sample.entries[:len(ledger.entries)], ledger.entries)
                    charges = after_sample.entries[len(ledger.entries):]
                    self.assertEqual({row["trajectory_id"] for row in charges}, {"a-s0-A", "a-s0-B", "a-s0-C0"})
                    self.assertEqual(len(charges), 3)
                    self.assertTrue(all(row["stage"] == "cost-remeasure" and row["seconds"] > 0 for row in charges))
                    ab_runner.run_cost_sample(cfg)
                    self.assertEqual(ab_ledger.SessionLedger.load_or_create(cfg).entries, after_sample.entries)
                    result = ab_runner.run_resume(cfg, spec.trajectory_id)
                self.assertEqual((result["attempt"], result["completed_epoch"]), (1, 12))
                self.assertEqual(ab_evidence.list_attempts(cfg.output_dir, spec.trajectory_id), [1])
                self.assertEqual([ab_protocol.sha256_file(path) for path in checkpoints[:-1]], hashes[:-1])

    def test_cost_sample_preserves_original_with_too_few_rounds(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg, _ = _make_delivery(Path(tmpdir), epochs=12, sample_epochs=5)
            spec = ab_protocol.spec_by_id("r0", "fixture", 12, "a-s0-A")
            root = ab_evidence.attempt_dir(cfg.output_dir, spec.trajectory_id, 1)
            ab_runner._execute_attempt(cfg, spec, 1, target_epochs=10, stage="fit")
            checkpoint = root / ab_protocol.RUN_FILES["last_recovery"]
            original = ab_state.load_checkpoint(checkpoint)
            original_digest = ab_protocol.sha256_file(checkpoint)
            with mock.patch.object(ab_cost, "timing_device", return_value="cuda:simulated:8.0"):
                result = ab_runner.run_cost_sample(cfg)
                projected = result["cost_sample"]["entries"][0]["by_device"]["cuda:simulated:8.0"]
                self.assertTrue(projected["measurement_only"])
                self.assertEqual(ab_protocol.sha256_file(checkpoint), original_digest)
                resumed = ab_runner.run_resume(cfg, spec.trajectory_id)
            self.assertEqual((resumed["attempt"], resumed["completed_epoch"]), (1, 12))
            self.assertEqual(ab_state.load_checkpoint(checkpoint)["history"][:10], original["history"])

    def test_failed_and_reworked_attempts_are_charged(self) -> None:
        ledger = ab_ledger.SessionLedger(
            self.tmp / "charge-ledger.json", "r0", ledger_id="charge-test"
        )
        ledger.record(
            execution_id="e1",
            trajectory_id="a-s0-A",
            attempt=1,
            kind="measured",
            status="failed",
            seconds=3.0,
            device="cpu",
            stage="fit",
        )
        ledger.record(
            execution_id="e2",
            trajectory_id="a-s0-A",
            attempt=2,
            kind="measured",
            status="completed",
            seconds=2.0,
            device="cpu",
            stage="fit",
        )
        self.assertAlmostEqual(ledger.total_charged_seconds(), 5.0)
        attempts = ledger.attempts_for("a-s0-A")
        self.assertAlmostEqual(attempts[1]["seconds"], 3.0)
        self.assertAlmostEqual(attempts[2]["seconds"], 2.0)
        self.assertIn("failed", attempts[1]["statuses"])


class RecoveryTests(RecoveryCostGateBase):
    def test_sampled_attempt_is_continued_in_same_attempt(self) -> None:
        # Complete a-s0-A from the sampled (epoch 5) checkpoint in the shared delivery.
        status = ab_evidence.attempt_status(self.cfg.output_dir, "a-s0-A", 1)
        if status.get("state") != "completed":
            ab_runner.run_fit(self.cfg, "a-s0-A")
        status = ab_evidence.attempt_status(self.cfg.output_dir, "a-s0-A", 1)
        self.assertEqual(status["state"], "completed")
        self.assertEqual(status["completed_epoch"], 6)
        self.assertEqual(ab_evidence.list_attempts(self.cfg.output_dir, "a-s0-A"), [1])
        self.assertTrue(ab_evidence.attempt_is_complete(self.cfg.output_dir, "a-s0-A", 1, epochs=6))

    def test_resume_after_interrupt_equals_continuous_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            fixture = fx.build_ablation_fixture(root / "fixture", grain="r0", contexts=(0,))
            payload = fx.make_config_payload(
                fixture, output_root=root / "interrupted", epochs=6, sample_epochs=5
            )
            cfg_int = ab_protocol.AblationConfig.from_payload(payload)
            ab_runner.run_preflight(cfg_int)
            ab_runner.run_cost_sample(cfg_int)
            # sampled a-s0-A stopped at epoch 5; resume to 6
            ab_runner.run_fit(cfg_int, "a-s0-A")
            self.assertEqual(ab_evidence.attempt_status(cfg_int.output_dir, "a-s0-A", 1)["state"], "completed")

            continuous_payload = fx.make_config_payload(
                fixture, output_root=root / "continuous", epochs=6, sample_epochs=5
            )
            cfg_cont = ab_protocol.AblationConfig.from_payload(continuous_payload)
            ab_runner.run_preflight(cfg_cont)
            spec = ab_protocol.spec_by_id("r0", "fixture", 6, "a-s0-A")
            # Run the continuous trajectory from epoch 1 to 6 without a sample stop.
            ab_runner._execute_attempt(cfg_cont, spec, 1, target_epochs=6, stage="fit")
            a = ab_evidence.load_attempt(cfg_int.output_dir, "a-s0-A", 1)
            b = ab_evidence.load_attempt(cfg_cont.output_dir, "a-s0-A", 1)
            strip = lambda rows: [
                {k: v for k, v in record.items() if k != "wall_seconds"} for record in rows
            ]
            self.assertEqual(strip(a["history"]), strip(b["history"]))
            self.assertEqual(a["metrics"]["best"]["epoch"], b["metrics"]["best"]["epoch"])
            self.assertEqual(a["identity"]["init_digest"], b["identity"]["init_digest"])

    def test_checkpoint_roundtrip_corruption_and_identity_rejection(self) -> None:
        root = ab_evidence.attempt_dir(self.cfg.output_dir, "a-s0-A", 1)
        payload = ab_state.load_checkpoint(root / ab_protocol.RUN_FILES["last_recovery"])
        for key in (
            "completed_epoch",
            "updates",
            "next_epoch",
            "model_state",
            "optimizer_state",
            "random_states",
            "history",
            "best",
            "ledger",
            "scientific_identity",
            "latest_validation_prediction",
        ):
            self.assertIn(key, payload)
        self.assertEqual(payload["next_epoch"], payload["completed_epoch"] + 1)
        identity = payload["scientific_identity"]
        spec = ab_protocol.spec_by_id("r0", "fixture", 6, "a-s0-A")
        ab_state.verify_checkpoint_identity(
            payload, identity=identity, trajectory_id="a-s0-A", attempt=1
        )
        changed = json.loads(json.dumps(identity))
        changed["precision"]["amp"] = True
        with self.assertRaises(ab_state.CheckpointError) as ctx:
            ab_state.verify_checkpoint_identity(
                payload, identity=changed, trajectory_id="a-s0-A", attempt=1
            )
        self.assertIn("precision.amp", str(ctx.exception))
        changed2 = json.loads(json.dumps(identity))
        changed2["init_digest"] = "0" * 64
        self.assertTrue(
            any("init_digest" in line for line in ab_state.identity_diff(identity, changed2))
        )

        # Appended bytes invalidate the single-file checkpoint seal.
        with tempfile.TemporaryDirectory() as tmpdir:
            target = Path(tmpdir) / "last.pt"
            shutil.copyfile(root / ab_protocol.RUN_FILES["last_recovery"], target)
            with open(target, "ab") as handle:
                handle.write(b"corrupt")
            with self.assertRaises(ab_state.CheckpointError):
                ab_state.load_checkpoint(target)
            # truncated file with no sidecar is a corrupt payload
            target2 = Path(tmpdir) / "truncated.pt"
            target2.write_bytes(b"not a checkpoint")
            with self.assertRaises(ab_state.CheckpointError):
                ab_state.load_checkpoint(target2)

    def test_failed_attempts_kept_and_earliest_complete_attempt_reused(self) -> None:
        delivery = self.cfg.output_dir
        spec = ab_protocol.spec_by_id("r0", "fixture", 6, "a-s0-A")
        # Copying a completed attempt to a second attempt does not win over the earliest.
        src = ab_evidence.attempt_dir(delivery, "a-s0-A", 1)
        dst = ab_evidence.attempt_dir(delivery, "a-s0-A", 2)
        shutil.copytree(src, dst)
        self.assertEqual(
            ab_evidence.find_completed_attempt(delivery, "a-s0-A", epochs=6), 1
        )
        chosen, _ = ab_runner._find_attempt_for_run(self.cfg, spec)
        self.assertEqual(chosen, 1)
        shutil.rmtree(dst)
        # A failed attempt with no last checkpoint leads to the next attempt number.
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            copied = root / "delivery"
            shutil.copytree(delivery, copied)
            target = ab_evidence.attempt_dir(copied, "b-s0-A", 1)
            shutil.rmtree(target)
            target.mkdir(parents=True)
            (target / ab_protocol.RUN_FILES["status"]).write_text(
                json.dumps(
                    {
                        "scientific_version": ab_protocol.SCIENTIFIC_VERSION,
                        "trajectory_id": "b-s0-A",
                        "attempt": 1,
                        "state": "failed",
                        "completed_epoch": 0,
                    }
                ),
                encoding="utf-8",
            )
            payload = fx.make_config_payload(
                self.fixture, output_root=copied, epochs=6, sample_epochs=5
            )
            cfg2 = ab_protocol.AblationConfig.from_payload(payload)
            chosen, _ = ab_runner._find_attempt_for_run(cfg2, ab_protocol.spec_by_id("r0", "fixture", 6, "b-s0-A"))
            self.assertEqual(chosen, 2)

    def test_migration_environment_diff_records_replay_and_original_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            fixture = fx.build_ablation_fixture(root / "fixture", grain="r0", contexts=(0,))
            payload = fx.make_config_payload(
                fixture, output_root=root / "delivery", epochs=6, sample_epochs=5
            )
            cfg = ab_protocol.AblationConfig.from_payload(payload)
            ab_runner.run_preflight(cfg)
            ab_runner.run_cost_sample(cfg)
            ckpt = ab_evidence.attempt_dir(cfg.output_dir, "a-s0-A", 1) / ab_protocol.RUN_FILES["last_recovery"]
            second = ab_evidence.attempt_dir(cfg.output_dir, "a-s0-B", 1) / ab_protocol.RUN_FILES["last_recovery"]
            before = second.read_bytes()
            capture = ab_state.capture_environment
            replay = ab_state.replay_validation

            def destination(*args, **kwargs):
                return {**capture(*args, **kwargs), "hostname": "simulated-other-host",
                        "kernel": "simulated-other-kernel", "gpu_model": "simulated-other-gpu"}

            with mock.patch.object(ab_state, "capture_environment", side_effect=destination):
                result = ab_runner.run_resume(cfg, "a-s0-A")
                with mock.patch.object(ab_state, "replay_validation",
                                       side_effect=lambda **kw: {**replay(**kw), "passed": False}):
                    with self.assertRaisesRegex(ab_protocol.T012Paused, "migration_replay_exceeded"):
                        ab_runner.run_resume(cfg, "a-s0-B")
                self.assertEqual(second.read_bytes(), before)
                self.assertEqual(ab_runner.run_resume(cfg, "a-s0-B")["state"], "completed")
            self.assertEqual(result["state"], "completed")
            migrations = ab_state.load_migration_records(cfg.output_dir)
            self.assertTrue(migrations)
            self.assertEqual([row["trajectory_id"] for row in migrations], ["a-s0-A", "a-s0-B", "a-s0-B"])
            self.assertEqual(migrations[1]["outcome"], "blocked")
            latest = migrations[0]
            self.assertEqual(latest["outcome"], "passed")
            self.assertIn("hostname", latest["environment_diff"])
            self.assertIn("kernel", latest["environment_diff"])
            self.assertEqual(latest["probe"]["status"], "pass")
            self.assertIn("replay", latest)
            self.assertTrue(latest["replay"]["passed"])
            self.assertIn("max_abs_prediction_diff", latest["replay"])
            self.assertTrue(ckpt.is_file())
            # Existing original artifacts remain on disk after the passed migration.
            self.assertTrue(
                (ab_evidence.attempt_dir(cfg.output_dir, "a-s0-A", 1) / "identity.json").is_file()
            )

    def test_resume_requires_stage_admission_and_existing_attempt(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg, _ = _make_delivery(Path(tmpdir))
            for tid, reason in (("a-s1-B", "validation_pair_gate_not_passed"),
                                ("b-s0-A", "paired_a_not_complete"),
                                ("a-s0-A", "no_resumable_attempt")):
                with self.subTest(tid=tid), self.assertRaisesRegex(ab_protocol.T012Paused, reason):
                    ab_runner.run_resume(cfg, tid, attempt=2 if tid == "a-s0-A" else 1)
            self.assertFalse(ab_evidence.list_attempts(cfg.output_dir, "a-s1-B"))
            self.assertEqual(ab_runner.run_resume(cfg, "a-s0-A")["state"], "completed")

    def test_resume_requires_inherited_ledger_and_accepts_relocation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            cfg, _ = _make_delivery(root)
            original = ab_ledger.SessionLedger.load_or_create(cfg)
            displaced = cfg.ledger_path.rename(root / "original-ledger.json")
            with self.assertRaisesRegex(ab_protocol.T012Paused, "inherited_ledger_invalid"):
                ab_runner.run_resume(cfg, "a-s0-A")
            ab_ledger.SessionLedger(cfg.ledger_path, cfg.grain, entries=original.entries).write()
            with self.assertRaisesRegex(ab_protocol.T012Paused, "inherited_ledger_invalid"):
                ab_runner.run_resume(cfg, "a-s0-A")
            ab_ledger.SessionLedger(cfg.ledger_path, cfg.grain, ledger_id=original.ledger_id,
                                    entries=original.entries[1:]).write()
            with self.assertRaisesRegex(ab_protocol.T012Paused, "inherited_ledger_invalid"):
                ab_runner.run_resume(cfg, "a-s0-A")
            displaced.replace(cfg.ledger_path)
            output = cfg.output_dir.rename(root / "relocated")
            relocated = dataclasses.replace(cfg, output_root=str(output))
            ab_runner.run_resume(relocated, "a-s0-A")
            ledger = ab_ledger.SessionLedger.load_or_create(relocated)
            self.assertEqual(ledger.ledger_id, original.ledger_id)
            self.assertEqual(ledger.entries[:len(original.entries)], original.entries)

    def test_publication_failures_leave_coherent_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg, _ = _make_delivery(Path(tmpdir), epochs=8)
            root = ab_evidence.attempt_dir(cfg.output_dir, "a-s0-A", 1)
            last = root / ab_protocol.RUN_FILES["last_recovery"]
            best = root / ab_protocol.RUN_FILES["best_weights"]
            with mock.patch.object(ab_state, "_seal_checkpoint_file", side_effect=OSError("checksum publication interrupted")):
                with self.assertRaisesRegex(ab_protocol.T012Paused, "trajectory_failed"):
                    ab_runner.run_resume(cfg, "a-s0-A")
            self.assertEqual(ab_state.load_checkpoint(last)["completed_epoch"], 5)

            save = ab_state.save_checkpoint

            def fail_best(path, payload):
                if path == best:
                    raise OSError("best publication interrupted")
                return save(path, payload)

            with mock.patch.object(ab_state, "save_checkpoint", side_effect=fail_best):
                with self.assertRaisesRegex(ab_protocol.T012Paused, "trajectory_failed"):
                    ab_runner.run_resume(cfg, "a-s0-A")
            committed = ab_state.load_checkpoint(last)
            self.assertEqual(committed["completed_epoch"], 8)
            result = ab_runner.run_resume(cfg, "a-s0-A")
            self.assertEqual(result["updates"], 8)
            self.assertEqual(ab_state.load_checkpoint(best)["epoch"], committed["best"]["epoch"])

    def test_resource_drop_pauses_resume_and_active_fit_at_last_checkpoint(self) -> None:
        import psutil
        import torch

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg, _ = _make_delivery(Path(tmpdir), epochs=9)
            root = ab_evidence.attempt_dir(cfg.output_dir, "a-s0-A", 1)
            last = root / ab_protocol.RUN_FILES["last_recovery"]
            with mock.patch.object(psutil, "virtual_memory", return_value=mock.Mock(available=0)):
                with self.assertRaisesRegex(ab_protocol.T012Paused, "resource_admission_failed"):
                    ab_runner.run_resume(cfg, "a-s0-A")
            self.assertEqual(ab_state.load_checkpoint(last)["completed_epoch"], 5)

            disk_usage = shutil.disk_usage

            def disk(path):
                free = 0 if ab_state.load_checkpoint(last)["completed_epoch"] >= 6 else disk_usage(path).free
                return disk_usage(path)._replace(free=free)

            with mock.patch.object(shutil, "disk_usage", side_effect=disk):
                result = ab_runner.run_fit(cfg, "a-s0-A")
            self.assertEqual(result["state"], "paused")
            self.assertIn("disk_free", result["pause"]["detail"]["failed"])
            self.assertEqual(ab_state.load_checkpoint(last)["completed_epoch"], 6)
            self.assertEqual(ab_runner.run_resume(cfg, "a-s0-A")["state"], "completed")

            cuda = dataclasses.replace(cfg, device="cuda", limits=dataclasses.replace(cfg.limits, vram_bytes=1))
            with mock.patch.object(torch.cuda, "is_available", return_value=True), \
                    mock.patch.object(torch.cuda, "mem_get_info", return_value=(0, 1)):
                self.assertIn("vram_free", ab_runner._resource_report(cuda)["failed"])

    def test_replay_thresholds_cpu_and_cuda_and_identity_semantic_change_blocks(self) -> None:
        root = ab_evidence.attempt_dir(self.cfg.output_dir, "a-s0-A", 1)
        payload = ab_state.load_checkpoint(root / ab_protocol.RUN_FILES["last_recovery"])
        bundle = ab_data.load_fit_bundle("r0", demand_path=self.fixture["demand"])
        graph = ab_graphs.build_graph_bundle(
            "r0",
            bundle.arrays,
            graph_path=self.fixture["graph"],
            coverage_path=self.fixture["coverage"],
            published=False,
        ).graphs["A"]
        spec = ab_protocol.spec_by_id("r0", "fixture", 6, "a-s0-A")
        fit_config = ab_engine.build_fit_config(self.cfg, spec)
        saved = np.asarray(payload["latest_validation_prediction"], dtype=np.float64)
        saved_mae = float(payload["latest_validation_metrics"]["MAE"])
        good = ab_state.replay_validation(
            model_state=payload["model_state"],
            arrays=bundle.arrays,
            graph=graph,
            fit_config=fit_config,
            scale=float(payload["scale"]),
            saved_prediction=saved,
            saved_mae=saved_mae,
            saved_device="cpu",
            current_device="cpu",
        )
        self.assertTrue(good["passed"])
        self.assertEqual(good["max_abs_prediction_diff"], 0.0)
        # Add a delta a little above the CPU tolerance but below the CUDA tolerance.
        perturbed = saved + 1e-4
        cpu = ab_state.replay_validation(
            model_state=payload["model_state"],
            arrays=bundle.arrays,
            graph=graph,
            fit_config=fit_config,
            scale=float(payload["scale"]),
            saved_prediction=perturbed,
            saved_mae=saved_mae + 1e-4,
            saved_device="cpu",
            current_device="cpu",
        )
        self.assertFalse(cpu["passed"])
        self.assertEqual(cpu["tolerance"], ab_protocol.REPLAY_TOLERANCE_CPU)
        cuda = ab_state.replay_validation(
            model_state=payload["model_state"],
            arrays=bundle.arrays,
            graph=graph,
            fit_config=fit_config,
            scale=float(payload["scale"]),
            saved_prediction=perturbed,
            saved_mae=saved_mae + 1e-4,
            saved_device="cuda",
            current_device="cpu",
        )
        self.assertTrue(cuda["passed"])
        self.assertEqual(cuda["tolerance"], ab_protocol.REPLAY_TOLERANCE_CUDA)
        self.assertEqual(cuda["device_tolerance"], "cuda")
        # A semantic implementation or precision change blocks identity matching.
        identity = payload["scientific_identity"]
        for field in ("precision", "implementation_semantics", "learning_rate", "graph", "data"):
            mutated = json.loads(json.dumps(identity))
            if isinstance(mutated[field], dict):
                mutated[field]["changed"] = True
            else:
                mutated[field] = "changed"
            self.assertTrue(ab_state.identity_diff(identity, mutated), field)


class PairGateAndLearningGateTests(RecoveryCostGateBase):
    def test_validation_pair_gate_pass_cross_backend_missing_pair_and_copied_trajectory(self) -> None:
        delivery = self.cfg.output_dir
        specs = ab_protocol.trajectory_specs("r0", purpose="fixture", epochs=6)
        gate = ab_gates.validation_pair_gate(delivery, specs, self.cfg)
        self.assertEqual(gate["status"], "pass")
        self.assertEqual(len(gate["pairs"]), 3)
        self.assertTrue(all(p["same_backend"] for p in gate["pairs"]))

        # missing one pair -> incomplete block
        with tempfile.TemporaryDirectory() as tmpdir:
            copy_root = Path(tmpdir) / "delivery"
            shutil.copytree(delivery, copy_root)
            shutil.rmtree(copy_root / "runs" / "b-s0-C0")
            missing = ab_gates.validation_pair_gate(copy_root, specs, self.cfg)
            self.assertNotEqual(missing["status"], "pass")

        # simulated cross-backend pair fails and is reported separately
        with tempfile.TemporaryDirectory() as tmpdir:
            copy_root = Path(tmpdir) / "delivery"
            shutil.copytree(delivery, copy_root)
            prov_path = ab_evidence.attempt_dir(copy_root, "b-s0-A", 1) / "provenance.json"
            prov = json.loads(prov_path.read_text(encoding="utf-8"))
            prov["environment"]["device_actual"] = "cuda"
            prov_path.write_text(json.dumps(prov), encoding="utf-8")
            gate2 = ab_gates.validation_pair_gate(copy_root, specs, self.cfg)
            self.assertEqual(gate2["status"], "fail")
            self.assertTrue(gate2["cross_backend_reported_separately"])

        # cross-GPU-model same-backend pair is allowed and retains the device difference
        with tempfile.TemporaryDirectory() as tmpdir:
            copy_root = Path(tmpdir) / "delivery"
            shutil.copytree(delivery, copy_root)
            for tid in ("a-s0-A", "b-s0-A"):
                prov_path = ab_evidence.attempt_dir(copy_root, tid, 1) / "provenance.json"
                prov = json.loads(prov_path.read_text(encoding="utf-8"))
                prov["environment"]["device_actual"] = "cuda"
                prov["environment"]["gpu_model"] = f"simulated-GPU-{tid}"
                prov_path.write_text(json.dumps(prov), encoding="utf-8")
            gate3 = ab_gates.validation_pair_gate(copy_root, specs, self.cfg)
            self.assertEqual(gate3["status"], "pass")
            pair_a = next(p for p in gate3["pairs"] if p["trajectory_a"] == "a-s0-A")
            self.assertTrue(pair_a["gpu_model_differs"])
            self.assertEqual(pair_a["tolerance"], ab_protocol.REPETITION_TOLERANCE_CUDA)

        # copying a's attempt directory into b's path is detected by identity fields
        with tempfile.TemporaryDirectory() as tmpdir:
            copy_root = Path(tmpdir) / "delivery"
            shutil.copytree(delivery, copy_root)
            shutil.rmtree(ab_evidence.attempt_dir(copy_root, "b-s0-A", 1))
            shutil.copytree(
                ab_evidence.attempt_dir(copy_root, "a-s0-A", 1),
                ab_evidence.attempt_dir(copy_root, "b-s0-A", 1),
            )
            spec_b = ab_protocol.spec_by_id("r0", "fixture", 6, "b-s0-A")
            data = ab_evidence.load_attempt(copy_root, "b-s0-A", 1)
            checked = ab_gates.check_history(data, config=self.cfg)
            self.assertEqual(checked["status"], "fail")
            self.assertTrue(
                any("trajectory_id" in problem for problem in checked["problems"])
            )

    def test_learning_gates_controlled_curves_zero_target_and_tail(self) -> None:
        def _evidence(init_train, best_train, init_val, best_val, zero_mae, history):
            return {
                "run_id": "x",
                "scores": {
                    "init": {
                        "train": {"MSE": init_train},
                        "validation": {"MSE": init_val},
                    },
                    "best": {
                        "train": {"MSE": best_train},
                        "validation": {"MSE": best_val},
                    },
                },
                "validation_metrics": {"best": {"MAE": best_val ** 0.5}},
                "baselines": {"scores": {"Zero": {"MAE": zero_mae}}},
                "history": {"epochs": history},
            }

        history = [
            {"epoch": i, "validation_MSE": 5.0} for i in range(1, 501)
        ]
        ev = _evidence(100.0, 90.0, 100.0, 95.0, 20.0, history)
        # build a tier-like object for gate_budget_tail
        class Tier:
            epochs = 500
            tail_start_epoch = 400
            tail_end_epoch = 500

        runs = {seed: ev for seed in (0, 1, 2)}
        gates = ab_gates.learning_gates(runs, Tier())
        self.assertEqual(gates["gates"]["learning"]["status"], "pass")
        self.assertEqual(gates["gates"]["beyond_zero"]["status"], "pass")
        self.assertEqual(gates["gates"]["budget_tail"]["status"], "pass")
        # Below the 10% training threshold on two of three seeds -> overall fail.
        weak = _evidence(100.0, 90.5, 100.0, 95.0, 20.0, history)
        gates2 = ab_gates.learning_gates({0: ev, 1: weak, 2: weak}, Tier())
        self.assertEqual(gates2["gates"]["learning"]["status"], "fail")
        # Zero-target Zero MAE is non-informative and must not pass beyond-zero.
        zero_zero = _evidence(100.0, 90.0, 100.0, 95.0, 0.0, history)
        gates3 = ab_gates.learning_gates({0: zero_zero, 1: zero_zero, 2: zero_zero}, Tier())
        self.assertNotEqual(gates3["gates"]["beyond_zero"]["status"], "pass")
        # 400/500 tail: a 1.5% post-400 drop fails the 1% budget tail gate.
        tail_history = [
            {"epoch": i, "validation_MSE": 5.0 if i <= 400 else (4.925 if i == 500 else 5.0)}
            for i in range(1, 501)
        ]
        tail_ev = _evidence(100.0, 90.0, 100.0, 95.0, 20.0, tail_history)
        tail_gate = t008_diagnostics.gate_budget_tail(
            {0: tail_ev, 1: tail_ev, 2: tail_ev}, tier=Tier()
        )
        self.assertEqual(tail_gate["status"], "fail")


if __name__ == "__main__":
    unittest.main()
