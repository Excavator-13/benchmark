"""Region tiers: ledger cost projection, resource stops, report gate and flow."""

from __future__ import annotations

import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import temporal_fixtures as fx
import temporal_plan_fixtures as pfx
from benchmark.multivariate_time_series.temporal import (
    checks,
    cli,
    diagnostics,
    engine,
    plan as temporal_plan,
    protocol,
    report as temporal_report,
    resources,
    runner,
    selection as temporal_selection,
    stages,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
MODULE = "benchmark.multivariate_time_series.effective_temporal_training"


def run_cli(*arguments: str) -> object:
    import subprocess
    import sys

    environment = dict(os.environ)
    environment["PYTHONPATH"] = os.pathsep.join(
        value for value in (str(REPO_ROOT), environment.get("PYTHONPATH")) if value
    )
    return subprocess.run(
        [sys.executable, "-m", MODULE, *arguments],
        cwd=REPO_ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )


def invoke_cli(*arguments):
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        code = cli.main(list(arguments))
    return code, output.getvalue()


def history(epochs: int, *, wall: float = 1.0, end: float = 100.0) -> list:
    return [
        {"epoch": index + 1, "validation_MSE": end - index, "wall_seconds": wall}
        for index in range(epochs)
    ]


class CostProjectionTests(unittest.TestCase):
    def test_caller_cannot_shrink_the_matrix_projection(self):
        payload = resources.cost_gate(
            history(20), epochs=20, remaining_fits=1, outstanding_fits=7,
            batch_active_seconds=0.0,
        )
        self.assertEqual(payload["projected_fits"], 7)
        larger = resources.cost_gate(
            history(20), epochs=20, remaining_fits=9, outstanding_fits=7,
            batch_active_seconds=0.0,
        )
        self.assertEqual(larger["projected_fits"], 9)
        self.assertEqual(payload["status"], "ok")

    def test_measured_and_estimated_amounts_stay_separate_and_bill_once(self):
        payload = resources.cost_gate(
            history(20), epochs=20, setup_seconds=10.0, remaining_fits=7,
            outstanding_fits=7, batch_active_seconds=100.0,
            batch_measured_seconds=100.0, deduct_seconds=5.0,
        )
        estimate = payload["estimate_seconds"]
        self.assertAlmostEqual(payload["measured"]["epoch_median_seconds"], 1.0)
        self.assertEqual(payload["estimated"]["fit_seconds"], estimate)
        self.assertAlmostEqual(
            payload["checks"]["batch"]["projected_seconds"],
            100.0 + 7 * estimate - 5.0,
        )
        self.assertEqual(payload["deducted_seconds"], 5.0)
        # A deduction can never exceed one fit's estimate.
        capped = resources.cost_gate(
            history(20), epochs=20, setup_seconds=0.0, remaining_fits=7,
            outstanding_fits=7, deduct_seconds=1e9,
        )
        self.assertEqual(capped["deducted_seconds"], capped["estimate_seconds"])

    def test_next_tier_projection_uses_predecessor_measurements(self):
        predecessor = history(400, wall=0.5)
        payload = resources.next_tier_projection(
            predecessor, predecessor_epochs=400, successor_epochs=600,
            setup_seconds=10.0, remaining_seconds=1e6, outstanding_fits=7,
            tier_fit_limit=7,
        )
        self.assertEqual(payload["status"], "ok")
        expected = 1.3 * (10.0 + 2.0 * 600 * 0.5)
        self.assertAlmostEqual(payload["estimate_seconds"], expected)
        self.assertAlmostEqual(payload["projected_seconds"], 7 * expected)
        refused = resources.next_tier_projection(
            predecessor, predecessor_epochs=400, successor_epochs=600,
            setup_seconds=10.0, remaining_seconds=1.0, outstanding_fits=7,
            tier_fit_limit=7,
        )
        self.assertEqual(refused["status"], "fail")
        incomplete = resources.next_tier_projection(
            predecessor[:100], predecessor_epochs=400, successor_epochs=600,
            setup_seconds=0.0, remaining_seconds=1e6, outstanding_fits=7,
            tier_fit_limit=7,
        )
        self.assertEqual(incomplete["status"], "incomplete")

    def test_real_fit_stops_at_the_cost_gate_with_the_last_complete_epoch(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            plan = pfx.make_plan()
            tier = plan.tier("20")
            ledger = resources.Ledger(root / "ledger.json", batch_id="p02-t006")
            ledger.record(execution_id="prior", run_id="prior",
                          seconds=protocol.BATCH_SECONDS - 8.0)
            data = fx.in_memory("region", 2, seed=3)
            result = runner.run_fit(
                {
                    "run_id": "cost-stop",
                    "purpose": "development",
                    "operation": "fit",
                    "data_name": "region",
                    "output_root": str(root / "runs"),
                    "config": protocol.FitConfig(
                        model="GRU", seed=0, learning_rate=1e-3, epochs=tier.epochs,
                        hidden_size=4, layers=1, node_chunk=3, grad_clip=1.0,
                        threads=1, diagnostic_epochs=tier.diagnostic_epochs,
                    ).to_payload(),
                    "roles": {"candidate_role": "confirmation", "repeat_role": "a"},
                    "monitor_interval": 1.0,
                    "argv": ["fixture"],
                    "plan": plan.snapshot(),
                    "tier_id": tier.id,
                    "ledger_path": str(ledger.path),
                    "batch_id": "p02-t006",
                    "setup_seconds": 100.0,
                },
                data=data,
                sampler=lambda: {"rss_bytes": 0},
                clock=lambda: 0.0,
            )
            self.assertEqual(result["status"], "paused")
            self.assertEqual(result["completed_epoch"], protocol.COST_SAMPLE_EPOCHS)
            directory = Path(result["run_dir"])
            self.assertEqual(
                fx.read_json(directory / "report.json")["paused"]["reason"],
                result["paused"]["reason"],
            )
            cost = fx.read_json(directory / "cost.json")
            self.assertEqual(cost["status"], "fail")
            saved = resources.Ledger(ledger.path, batch_id="p02-t006",
                                     require_existing=True)
            self.assertTrue(any(entry["status"] == "paused"
                                for entry in saved.payload["entries"]))
            # The projected tier matrix no longer fits the remaining balance.
            self.assertGreater(cost["checks"]["batch"]["projected_seconds"],
                               saved.remaining_seconds())

    def test_monitoring_failure_pauses_at_the_last_complete_epoch(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            plan = pfx.make_plan()
            tier = plan.tier("20")
            data = fx.in_memory("region", 2, seed=3)
            monitoring = {}

            def sampler():
                if monitoring.get("fail"):
                    raise RuntimeError("probe failed")
                return {"rss_bytes": 0}

            # Drive the watchdog after one published checkpoint, independently of
            # how quickly the host starts PyTorch or writes the scratch files.
            class ControlledWatchdog(resources.Watchdog):
                def start(self):
                    monitoring["watchdog"] = self

            def fail_after_checkpoint(_trajectory, epoch, window):
                if epoch == 2 and window == 0:
                    monitoring["fail"] = True
                    monitoring["watchdog"].sample_once()

            with patch.object(resources, "Watchdog", ControlledWatchdog):
                result = runner.run_fit(
                    {
                        "run_id": "monitor-stop",
                        "purpose": "development",
                        "operation": "fit",
                        "data_name": "region",
                        "output_root": str(root / "runs"),
                        "config": protocol.FitConfig(
                            model="GRU", seed=0, learning_rate=1e-3, epochs=tier.epochs,
                            hidden_size=4, layers=1, node_chunk=3, grad_clip=1.0,
                            threads=1, diagnostic_epochs=tier.diagnostic_epochs,
                        ).to_payload(),
                        "roles": {"candidate_role": "confirmation", "repeat_role": "a"},
                        "argv": ["fixture"],
                        "plan": plan.snapshot(),
                        "tier_id": tier.id,
                    },
                    data=data,
                    sampler=sampler,
                    after_update=fail_after_checkpoint,
                )
            self.assertEqual(result["status"], "paused")
            directory = Path(result["run_dir"])
            history_doc = fx.read_json(directory / "history.json")
            self.assertEqual(len(history_doc["epochs"]), 1)
            monitor = fx.read_json(directory / "monitor.json")
            self.assertIsNotNone(monitor["monitor_failure"])

    def test_resource_thresholds_are_the_inherited_values(self):
        memory = protocol.AVAILABLE_MEMORY_MIN_BYTES
        disk = protocol.DISK_FREE_MIN_BYTES
        self.assertEqual(
            resources.resource_availability(
                memory_available_bytes=memory, disk_free_bytes=disk,
                psutil_available=True,
            )["status"],
            "pass",
        )
        self.assertEqual(
            resources.resource_availability(
                memory_available_bytes=memory - 1, disk_free_bytes=disk,
                psutil_available=True,
            )["status"],
            "fail",
        )
        self.assertEqual(
            resources.resource_availability(
                memory_available_bytes=memory, disk_free_bytes=disk - 1,
                psutil_available=True,
            )["status"],
            "fail",
        )
        self.assertEqual(
            resources.resource_availability(
                memory_available_bytes=memory, disk_free_bytes=disk,
                psutil_available=False,
            )["status"],
            "fail",
        )
        with self.assertRaises(resources.ResourceError):
            resources.Watchdog(
                sampler=lambda: {"rss_bytes": 0}, interval=6.0
            )
        watchdog = resources.Watchdog(
            sampler=lambda: {"rss_bytes": protocol.MEMORY_STOP_BYTES + 1}
        )
        self.assertEqual(watchdog.sample_once()["status"], "breach")
        self.assertIsNotNone(watchdog.pause_reason())


class ReportGateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.plan = pfx.make_plan()
        self.tier = self.plan.tier("20")

    def _block_and_winner(self):
        low = pfx.synthetic_plan_run(
            self.root, "cand-low", self.plan, self.tier.id, seed=0,
            learning_rate=1e-3, candidate_role="screening", best_validation=18.0,
        )
        high = pfx.synthetic_plan_run(
            self.root, "cand-high", self.plan, self.tier.id, seed=0,
            learning_rate=3e-3, candidate_role="screening", best_validation=19.0,
        )
        block = self.root / "block"
        selection = pfx.build_selection(block, [low, high], self.plan, self.tier.id)
        return block, selection, Path(selection["winner"]["run_dir"])

    def _diagnostics(self, block, winner, *, ready):
        selection = temporal_selection.load_selection(
            block, resolved_plan=self.plan, tier_id=self.tier.id
        )
        a = {
            seed: diagnostics.load_run_evidence(
                pfx.synthetic_plan_run(
                    self.root, f"a{seed}", self.plan, self.tier.id, seed=seed,
                    validation_mae=9.0,
                    history_values=[100.0 - 0.001 * index for index in range(20)],
                ),
                resolved_plan=self.plan, tier_id=self.tier.id,
            )
            for seed in protocol.SEEDS
        }
        b = {
            seed: diagnostics.load_run_evidence(
                pfx.synthetic_plan_run(
                    self.root, f"b{seed}", self.plan, self.tier.id, seed=seed,
                    repeat_role="b", validation_mae=9.0 if ready else 9.5,
                ),
                resolved_plan=self.plan, tier_id=self.tier.id,
            )
            for seed in protocol.SEEDS
        }
        return diagnostics.build_diagnostics(
            selection=selection, block_id=block.name, a_runs=a, b_runs=b,
            ridge=pfx.compatible_ridge(dataset=self.plan.dataset), tier=self.tier,
        )

    def test_failed_readiness_never_reaches_test_observation(self):
        block, selection, winner = self._block_and_winner()
        payload = self._diagnostics(block, winner, ready=False)
        self.assertFalse(payload["learning_ready"])
        (block / "diagnostics.json").write_text(
            json.dumps({"kind": "diagnose", "result": payload}), encoding="utf-8"
        )

        class Sentinel:
            accessed = False

            def report_arrays(self):
                Sentinel.accessed = True
                raise AssertionError("test observations must stay inaccessible")

        with self.assertRaises(temporal_report.ReportError):
            runner.run_report(
                {
                    "block_dir": str(block),
                    "run_dir": str(winner),
                    "run_id": "refused-report",
                    "purpose": "development",
                    "output_root": str(self.root / "runs"),
                    "data_name": "region",
                    "plan": self.plan.snapshot(),
                    "tier_id": self.tier.id,
                    "diagnostics_dir": str(block / "diagnostics.json"),
                    "argv": ["fixture"],
                },
                data=Sentinel(),
            )
        self.assertFalse(Sentinel.accessed)
        self.assertFalse((self.root / "runs" / "refused-report").exists())

    def test_diagnostics_of_another_tier_are_refused(self):
        block, selection, winner = self._block_and_winner()
        payload = self._diagnostics(block, winner, ready=False)
        payload["plan"]["tier_id"] = "30"
        (block / "diagnostics.json").write_text(
            json.dumps({"kind": "diagnose", "result": payload}), encoding="utf-8"
        )
        with self.assertRaises(protocol.ProtocolError):
            runner.run_report(
                {
                    "block_dir": str(block), "run_dir": str(winner),
                    "run_id": "tier-mismatch", "purpose": "development",
                    "output_root": str(self.root / "runs"),
                    "data_name": "region",
                    "plan": self.plan.snapshot(), "tier_id": self.tier.id,
                    "diagnostics_dir": str(block / "diagnostics.json"),
                    "argv": ["fixture"],
                }
            )

    def test_four_windows_aggregate_and_saved_only_recompute(self):
        starts = list(protocol.split_payload()["test_starts"])
        self.assertEqual(starts, [24, 25, 26, 27])
        nodes = 3
        prediction = np.zeros((4, nodes, 3), dtype=np.float64)
        gold = np.zeros_like(prediction)
        errors = [1.0, 2.0, 3.0, 4.0]
        for index, error in enumerate(errors):
            prediction[index] = error
        activity = {
            "activity_low": np.array([True, False, True]),
            "activity_high": np.array([False, True, False]),
        }
        constants = {
            "constant_train27": np.array([True, False, False]),
            "nonconstant_train27": np.array([False, True, True]),
        }
        masked = temporal_report.build_report(
            prediction=prediction,
            gold=gold,
            starts=starts,
            key_array=np.array([[0, 0], [0, 1], [1, 2]], dtype=np.int64),
            activity_masks=activity,
            constant_masks=constants,
            coverage=np.array([True, False, True]),
            coverage_provenance={"available": True, "source": "synthetic"},
            scale=1.0,
            protocol_complete=True,
            purpose="development",
        )
        expected_mae = float(np.mean(errors))
        expected_mse = float(np.mean(np.square(errors)))
        self.assertAlmostEqual(masked["metrics"]["MAE"], expected_mae)
        self.assertAlmostEqual(masked["metrics"]["MSE"], expected_mse)
        self.assertAlmostEqual(masked["metrics"]["RMSE"], expected_mse ** 0.5)
        self.assertEqual(masked["metrics"]["sample_counts"]["elements"], 4 * nodes * 3)
        self.assertEqual(len(masked["metrics"]["windows"]), 4)
        self.assertTrue(masked["metrics"]["activity_groups"])
        self.assertTrue(masked["metrics"]["constant_groups"])

        # Persist a synthetic report run and recompute it with no source data.
        directory = self.root / "report-run"
        run_plan = temporal_plan.plan_block(self.plan, self.tier)
        config_doc = {
            "artifact_format_version": protocol.ARTIFACT_FORMAT_VERSION,
            "scientific_version": self.plan.scientific_version,
            "run_id": "report-run",
            "operation": "report",
            "purpose": "development",
            "dataset": {"name": "region", "mode": "count", "nodes": nodes},
            "config": protocol.FitConfig(
                model="GRU", seed=0, learning_rate=1e-3, epochs=20,
                hidden_size=4, layers=1, node_chunk=3, grad_clip=1.0, threads=1,
                diagnostic_epochs=self.tier.diagnostic_epochs,
            ).to_payload(),
            "protocol_controls": {"complete": True, "deviations": []},
            "roles": {"candidate_role": "confirmation", "repeat_role": "a"},
            "condition": {"condition_id": "c" * 64},
            "split": protocol.split_payload(),
            "plan": run_plan,
        }
        directory.mkdir(parents=True, exist_ok=True)
        pfx._write(directory / "config.json", config_doc)
        pfx._write(
            directory / temporal_plan.PLAN_FILE_NAME,
            temporal_plan.snapshot_document(self.plan, self.tier),
        )
        pfx._write(directory / "report.json", {"metrics": masked["metrics"],
                                               "clipped_nonnegative": masked["clipped_nonnegative"]})
        pfx._write(directory / "test" / "windows.json", {"starts": starts})
        np.save(directory / "test" / "prediction.npy", prediction)
        np.save(directory / "test" / "gold.npy", gold)
        np.save(directory / "keys.npy", np.array([[0, 0], [0, 1], [1, 2]], dtype=np.int64))
        np.savez(
            directory / "masks.npz",
            has_nonself_neighbor=np.array([True, False, True]),
            no_nonself_neighbor=np.array([False, True, False]),
            **activity,
            **constants,
        )
        pfx._write(directory / "splits.json", protocol.split_payload())
        result = checks.run_recompute(
            run_dir=directory,
            report_path=self.root / "recompute.json",
            argv=["fixture"],
        )
        self.assertEqual(
            result["status"], "pass",
            result["result"].get("comparison", {}).get("differences", [])[:10],
        )
        self.assertTrue((self.root / "recompute.json").is_file())


class RegionFlowTests(unittest.TestCase):
    """Public-entry flow over the frozen 400/600 region tiers."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.plan = temporal_plan.frozen_region_plan()
        self.ledger = resources.Ledger(self.root / "ledger.json", batch_id="p02-t006")
        self.ledger.record(execution_id="prior", run_id="prior", seconds=1.0)
        self.ridge = pfx.compatible_ridge(dataset="region")
        self.ridge_path = pfx._write(self.root / "ridge.json", self.ridge)

    def _tier_evidence(self, tier_id, *, tail_fails=False, data_identity=None):
        tier = self.plan.tier(tier_id)
        if tail_fails:
            history_values = [100.0 - 0.1 * index for index in range(tier.epochs)]
        else:
            history_values = [100.0 - 0.001 * index for index in range(tier.epochs)]
        fixture = {}
        if data_identity is not None:
            fixture = {
                "data_sha": data_identity["source_sha256"],
                "keys_sha": data_identity["node_keys_sha256"],
                "node_count": data_identity["nodes"],
            }
            pfx._write(self.ridge_path, pfx.compatible_ridge(
                dataset=self.plan.dataset, data_sha=fixture["data_sha"], keys_sha=fixture["keys_sha"],
            ))
        low = pfx.synthetic_plan_run(
            self.root / tier_id, "cand-low", self.plan, tier.id, seed=0,
            learning_rate=1e-3, candidate_role="screening",
            best_validation=18.0, history_values=history_values, **fixture,
        )
        high = pfx.synthetic_plan_run(
            self.root / tier_id, "cand-high", self.plan, tier.id, seed=0,
            learning_rate=3e-3, candidate_role="screening",
            best_validation=19.0, history_values=history_values, **fixture,
        )
        block = self.root / tier_id / "block"
        selection = pfx.build_selection(block, [low, high], self.plan, tier.id)
        winner = Path(selection["winner"]["run_dir"])
        a_runs = {
            0: winner,
            1: pfx.synthetic_plan_run(
                self.root / tier_id, "a1", self.plan, tier.id, seed=1,
                validation_mae=9.0, history_values=history_values, **fixture,
            ),
            2: pfx.synthetic_plan_run(
                self.root / tier_id, "a2", self.plan, tier.id, seed=2,
                validation_mae=9.0, history_values=history_values, **fixture,
            ),
        }
        b_runs = {
            seed: pfx.synthetic_plan_run(
                self.root / tier_id, f"b{seed}", self.plan, tier.id, seed=seed,
                repeat_role="b", validation_mae=9.0, history_values=history_values, **fixture,
            )
            for seed in protocol.SEEDS
        }
        return block, a_runs, b_runs

    def _stage(self, tier_id, block, a_runs, b_runs, out):
        arguments = [
            "stage", "--plan", str(temporal_plan.D045_REGION_PLAN_PATH),
            "--tier", tier_id, "--block", str(block),
            "--ridge", str(self.ridge_path), "--ledger", str(self.ledger.path),
            "--batch-id", "p02-t006", "--purpose", "development",
            "--out", str(out), "--output-root", str(self.root / "outputs"),
        ]
        for seed, path in a_runs.items():
            arguments += ["--a-run", f"{seed}={path}"]
        for seed, path in b_runs.items():
            arguments += ["--b-run", f"{seed}={path}"]
        return run_cli(*arguments)

    def test_formal_preflight_checks_frozen_binding_and_original_ledger(self):
        data = fx.write_demand(self.root / "formal-region.parquet", "region",
                               fx.region_keys(1, 2), fx.synthetic_signal(2))
        args = (
            "preflight", "--plan", str(temporal_plan.D045_REGION_PLAN_PATH), "--tier", "400",
            "--purpose", "formal", "--data-name", "region", "--data", str(data),
        )
        with pfx.formal_region_policy(self.root, history_seconds=31) as (_, ledger, binding, paths):
            draft = self.root / "draft-region.md"
            draft.write_text("# Draft synthetic region protocol\n", encoding="utf-8")
            with patch.object(protocol, "P02_REGION_PROTOCOL_PATH", draft):
                code, message = invoke_cli(*args)
                self.assertNotEqual(code, 0)
                self.assertIn("draft", message)
            with patch.object(resources, "resource_availability", return_value={"status": "pass"}):
                code, message = invoke_cli(*args)
                self.assertEqual(code, 0, message)
                self.assertEqual(json.loads(message)["checks"]["budget"]["remaining_seconds"],
                                 protocol.BATCH_SECONDS - 31)
                for alternate in (
                    ("--ledger", str(self.ledger.path), "--batch-id", ledger.batch_id),
                    ("--ledger", str(ledger.path), "--batch-id", "other"),
                ):
                    code, message = invoke_cli(*args, *alternate)
                    self.assertNotEqual(code, 0)
                    self.assertIn("original T006 ledger path and batch", message)
                saved = fx.read_json(binding)
                binding.unlink()
                self.assertIn("requires a frozen binding", invoke_cli(*args)[1])
                pfx._write(binding, {**saved, "plan_sha256": "0" * 64})
                self.assertIn("differs from the plan or its ancestry", invoke_cli(*args)[1])
                pfx._write(binding, saved)
                ancestor = paths[1].read_text()
                paths[1].write_text("# Changed ancestry\n")
                self.assertIn("differs from the plan or its ancestry", invoke_cli(*args)[1])
                paths[1].write_text(ancestor)
                ledger.register_debit(debit_id="budget", seconds=protocol.BATCH_SECONDS - 31,
                                      reason="synthetic debit")
                code, message = invoke_cli(*args)
                self.assertNotEqual(code, 0)
                self.assertEqual(json.loads(message)["checks"]["budget"]["remaining_seconds"], 0)
                altered = fx.read_json(ledger.path)
                pfx._write(ledger.path, {**altered, "ledger_id": "incorrect"})
                self.assertIn("original T006 ledger identity", invoke_cli(*args)[1])

    def test_400_pass_path_admits_b_and_readiness(self):
        block, a_runs, b_runs = self._tier_evidence("400")
        decision = self._stage("400", block, a_runs, {}, self.root / "decision-b.json")
        self.assertEqual(decision.returncode, 0, decision.stdout + decision.stderr)
        self.assertEqual(json.loads(decision.stdout)["next"], "b")
        diagnose = run_cli(
            "diagnose", "--plan", str(temporal_plan.D045_REGION_PLAN_PATH),
            "--tier", "400", "--block", str(block),
            "--ridge", str(self.ridge_path),
            "--report", str(self.root / "diagnose.json"),
            "--purpose", "development",
            *[
                item
                for seed, path in a_runs.items()
                for item in ("--a-run", f"{seed}={path}")
            ],
            *[
                item
                for seed, path in b_runs.items()
                for item in ("--b-run", f"{seed}={path}")
            ],
        )
        self.assertEqual(diagnose.returncode, 0, diagnose.stdout + diagnose.stderr)
        payload = fx.read_json(self.root / "diagnose.json")["result"]
        self.assertTrue(payload["learning_ready"])
        self.assertEqual(payload["plan"]["tier_id"], "400")
        self.assertEqual(payload["plan"]["plan_sha256"], self.plan.sha256)
        self.assertEqual(payload["stage"]["next"], "report")

    def test_tail_only_failure_records_one_follow_up_and_rejects_repeat(self):
        block, a_runs, _ = self._tier_evidence("400", tail_fails=True)
        decision = self._stage("400", block, a_runs, {}, self.root / "decision.json")
        self.assertEqual(decision.returncode, 0, decision.stdout + decision.stderr)
        summary = json.loads(decision.stdout)
        self.assertEqual(summary["next"], "next-tier")
        self.assertTrue(summary["transition_recorded"])
        document = fx.read_json(self.root / "decision.json")
        self.assertEqual(document["decision"]["cost"]["status"], "ok")
        self.assertEqual(
            document["decision"]["completed_tier_fits"]["count"], 4
        )
        # A second request cannot reopen the one-shot transition.
        repeat = self._stage("400", block, a_runs, {}, self.root / "repeat.json")
        self.assertNotEqual(repeat.returncode, 0, repeat.stdout + repeat.stderr)
        self.assertIn("already recorded", repeat.stdout)
        self.assertFalse((self.root / "repeat.json").exists())
        # The 600-epoch fit needs the recorded transition and its decision.
        base = [
            "fit", "--plan", str(temporal_plan.D045_REGION_PLAN_PATH),
            "--tier", "600", "--data-name", "region",
            "--output-root", str(self.root / "runs"),
            "--purpose", "development",
        ]
        missing = run_cli(*base, "--run-id", "f600")
        self.assertNotEqual(missing.returncode, 0)
        wrong = run_cli(
            *base, "--run-id", "f600", "--admission",
            str(self.root / "decision-b.json"),
        )
        self.assertNotEqual(wrong.returncode, 0)
        self.assertFalse((self.root / "runs" / "f600").exists())
        # Cross-tier evidence is refused by a 600-tier selection.
        cross = run_cli(
            "select", "--plan", str(temporal_plan.D045_REGION_PLAN_PATH),
            "--tier", "600", "--block-id", "cross",
            "--output-root", str(self.root / "blocks"),
            "--purpose", "development",
            "--candidate", str(block / ".." / "cand-low"),
            "--candidate", str(block / ".." / "cand-high"),
        )
        self.assertNotEqual(cross.returncode, 0)

    def test_published_follow_up_reaches_a_fresh_cost_sample(self):
        keys = fx.region_keys(1, 3)
        signal = fx.synthetic_signal(3)
        data = fx.write_demand(self.root / "region.parquet", "region", keys, signal)
        original = runner.temporal_data.load_temporal_data("region", demand_path=data)
        identity = original.identity()
        block, a_runs, _ = self._tier_evidence("400", tail_fails=True, data_identity=identity)
        out = self.root / "follow-up.json"
        self.assertEqual(self._stage("400", block, a_runs, {}, out).returncode, 0)
        admission = fx.read_json(out)
        self.assertEqual(admission["decision"]["transition"]["predecessor_data"], {
            "dataset": "region", "mode": "count", "source_sha256": identity["source_sha256"],
            "node_keys_sha256": identity["node_keys_sha256"], "split": protocol.split_payload(),
        })
        base = (
            "--plan", str(temporal_plan.D045_REGION_PLAN_PATH), "--tier", "600",
            "--data-name", "region", "--output-root", str(self.root / "runs"),
            "--memory-available-bytes", str(8 << 30), "--disk-free-bytes", str(6 << 30),
        )
        changed_source = fx.write_demand(self.root / "changed-source.parquet", "region", keys, signal + 1)
        changed_keys = fx.write_demand(
            self.root / "changed-keys.parquet", "region", fx.region_keys(1, 4), fx.synthetic_signal(4),
        )
        changed = runner.temporal_data.load_temporal_data("region", demand_path=changed_source)
        self.assertEqual(changed.keys_sha256, original.keys_sha256)
        for run_id, path, field in (
            ("changed-source", changed_source, "source_sha256"),
            ("changed-keys", changed_keys, "node_keys_sha256"),
        ):
            with self.subTest(run_id=run_id):
                refused = run_cli(
                    "fit", *base, "--admission", str(out), "--ledger", str(self.ledger.path),
                    "--data", str(path), "--candidate-role", "screening", "--run-id", run_id,
                )
                self.assertEqual(refused.returncode, cli.EXIT_FAIL, refused.stdout + refused.stderr)
                failure = json.loads(refused.stdout)
                self.assertEqual(failure["stage"], "preflight")
                self.assertIn(field, failure["preflight"]["checks"]["data"]["reason"])
                self.assertFalse((self.root / "runs" / run_id).exists())

        tier = self.plan.tier("600")
        with self.assertRaisesRegex(protocol.ProtocolError, "predecessor data identity"):
            runner.run_fit({
                "purpose": "development", "run_id": "worker-refused",
                "output_root": str(self.root / "runs"),
                "config": protocol.FitConfig(epochs=tier.epochs, diagnostic_epochs=tier.diagnostic_epochs).to_payload(),
                "roles": {"candidate_role": "screening", "repeat_role": "a"},
                "plan": self.plan.snapshot(), "tier_id": tier.id, "transition_admission": admission,
                "ledger_path": str(self.ledger.path), "batch_id": self.ledger.batch_id,
            }, data=changed)
        self.assertFalse((self.root / "runs" / "worker-refused").exists())
        fit = run_cli(
            "fit", *base,
            "--admission", str(out), "--ledger", str(self.ledger.path),
            "--data", str(data), "--candidate-role", "screening",
            "--run-id", "successor", "--setup-seconds", "3000",
        )
        self.assertEqual(fit.returncode, cli.EXIT_PAUSED, fit.stdout + fit.stderr)
        run = self.root / "runs" / "successor"
        self.assertEqual(fx.read_json(run / "status.json")["completed_epoch"], 10)
        cost = fx.read_json(run / "cost.json")
        self.assertEqual(cost["sample_epochs"], 10)
        self.assertEqual(cost["epochs"], 600)
        self.assertEqual(fx.read_json(run / "config.json")["budget"]["ledger_id"],
                         self.ledger.payload["ledger_id"])
        refused = run_cli(
            "resume", *base, "--parent", str(run), "--run-id", "resume-changed", "--data", str(changed_source),
        )
        self.assertEqual(refused.returncode, cli.EXIT_FAIL, refused.stdout + refused.stderr)
        failure = json.loads(refused.stdout)
        self.assertEqual(failure["stage"], "preflight")
        self.assertIn("source_sha256", failure["preflight"]["checks"]["data"]["reason"])
        self.assertFalse((self.root / "runs" / "resume-changed").exists())
        resumed = run_cli(
            "resume", *base, "--parent", str(run), "--run-id", "resume-matching", "--data", str(data),
        )
        self.assertEqual(resumed.returncode, cli.EXIT_PAUSED, resumed.stdout + resumed.stderr)
        child = self.root / "runs" / "resume-matching"
        self.assertEqual(fx.read_json(child / "config.json")["parent"]["completed_epoch"], 10)
        self.assertEqual(fx.read_json(child / "cost.json")["sample_epochs"], 10)

    def test_stage_stops_after_a_failed_pair_even_with_missing_b(self):
        block, a_runs, _ = self._tier_evidence("400")
        bad = pfx.synthetic_plan_run(
            self.root, "bad", self.plan, "400", seed=1, repeat_role="b", validation_mae=90.0,
        )
        out = self.root / "failed-pair.json"
        result = self._stage("400", block, a_runs, {1: bad}, out)
        self.assertEqual(result.returncode, cli.EXIT_INCOMPLETE, result.stdout + result.stderr)
        self.assertEqual(fx.read_json(out)["decision"]["next"], "stop")

    def test_b_fit_checks_its_own_tier_frozen_selection_and_configuration(self):
        from benchmark.multivariate_time_series.temporal import artifacts

        data = fx.in_memory("region", 3, seed=8)
        identity = data.identity()
        fixture = {
            "data_sha": identity["source_sha256"], "keys_sha": identity["node_keys_sha256"],
            "node_count": data.node_count, "history_values": [100 - i * 0.001 for i in range(400)],
        }
        low = pfx.synthetic_plan_run(self.root, "b-low", self.plan, "400",
                                     candidate_role="screening", **fixture)
        high = pfx.synthetic_plan_run(self.root, "b-high", self.plan, "400",
                                      candidate_role="screening", learning_rate=3e-3,
                                      best_validation=19, **fixture)
        block = self.root / "b-selection"
        pfx.build_selection(block, [low, high], self.plan, "400")
        a_runs = {0: low, **{
            seed: pfx.synthetic_plan_run(self.root, f"b-a{seed}", self.plan, "400", seed=seed, **fixture)
            for seed in (1, 2)
        }}
        pfx._write(self.ridge_path, pfx.compatible_ridge(
            dataset="region", data_sha=identity["source_sha256"], keys_sha=identity["node_keys_sha256"],
        ))
        admission_path = self.root / "admit-b.json"
        self.assertEqual(self._stage("400", block, a_runs, {}, admission_path).returncode, 0)
        base = (
            "fit", "--plan", str(temporal_plan.D045_REGION_PLAN_PATH), "--data-name", "region",
            "--ledger", str(self.ledger.path), "--run-id", "b", "--output-root", str(self.root / "runs"),
            "--repeat-role", "b", "--node-chunk", "3",
        )
        for tier in ("400", "600"):
            self.assertIn("requires --admission", invoke_cli(*base, "--tier", tier)[1])
        self.assertIn("requested tier is '600'", invoke_cli(
            *base, "--tier", "600", "--admission", str(admission_path),
        )[1])
        self.assertIn("frozen same-seed a configuration", invoke_cli(
            *base, "--tier", "400", "--admission", str(admission_path), "--learning-rate", "0.003",
        )[1])
        admission = fx.read_json(admission_path)
        saved = fx.read_json(low / "provenance.json")
        with patch.object(artifacts, "capture_source", return_value=saved["source"]), patch.object(
            artifacts, "capture_environment", return_value=saved["environment"]
        ):
            result = runner.run_fit(
                {
                    "purpose": "development", "config": fx.read_json(low / "config.json")["config"],
                    "roles": {"candidate_role": "confirmation", "repeat_role": "b"},
                    "run_id": "valid-b", "output_root": str(self.root / "runs"),
                    "ledger_path": str(self.ledger.path), "batch_id": self.ledger.batch_id,
                    "plan": self.plan.snapshot(), "tier_id": "400", "b_admission": admission,
                    "setup_seconds": 3000,
                },
                data=data, sampler=lambda: {"rss_bytes": 0},
            )
        self.assertEqual((result["status"], result["completed_epoch"]), ("paused", 10))
        pfx._write(a_runs[1] / "scores.json", {"stale": True})
        self.assertIn("stale saved evidence", invoke_cli(
            *base, "--tier", "400", "--admission", str(admission_path),
        )[1])

    def test_failed_publication_can_retry_only_the_original_decision(self):
        block, a_runs, _ = self._tier_evidence("400", tail_fails=True)
        out = self.root / "retry.json"
        args = [
            "stage", "--plan", str(temporal_plan.D045_REGION_PLAN_PATH), "--tier", "400",
            "--block", str(block), "--ridge", str(self.ridge_path),
            "--ledger", str(self.ledger.path), "--out", str(out),
        ]
        for seed, path in a_runs.items():
            args.extend(("--a-run", f"{seed}={path}"))
        with patch.object(checks, "write_report", side_effect=OSError("publication failed")):
            self.assertEqual(invoke_cli(*args)[0], cli.EXIT_FAIL)
        self.assertFalse(out.exists())
        entry = stages.find_transition(
            ledger_path=self.ledger.path, batch_id=self.ledger.batch_id,
            plan=self.plan, from_tier_id="400", to_tier_id="600",
        )
        self.assertEqual(invoke_cli(*args)[0], cli.EXIT_OK)
        self.assertEqual(fx.read_json(out), entry["transition"]["decision"])

    def test_fixed_complete_trajectories_keep_the_tier_identity(self):
        """7,600 / 11,400 updates from a fixed complete synthetic trajectory."""
        for tier_id, updates in (("400", 7600), ("600", 11400)):
            with self.subTest(tier=tier_id):
                tier = self.plan.tier(tier_id)
                directory = pfx.synthetic_plan_run(
                    self.root / "fixed", f"trajectory-{tier_id}",
                    self.plan, tier.id,
                )
                records = fx.read_json(directory / "history.json")["epochs"]
                self.assertEqual(len(records), tier.epochs)
                self.assertEqual(records[-1]["updates"], updates)
                self.assertEqual(
                    sorted(
                        int(name)
                        for name in fx.read_json(directory / "scores.json")
                        if name.isdigit()
                    ),
                    [int(epoch) for epoch in tier.diagnostic_epochs],
                )
                binding = temporal_plan.verify_plan_binding(directory)
                self.assertEqual(binding["tier"].updates, updates)
                self.assertEqual(binding["plan_sha256"], self.plan.sha256)


class RegionConfigReuseTests(unittest.TestCase):
    """A temporary r2 configuration needs no Python or registration change."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.documents = pfx.write_protocol_documents(self.root / "protocol")
        self.plan = pfx.make_plan(
            dataset="r2", model="GRU", scientific_version=pfx.SYNTHETIC_VERSION,
            protocol_documents=self.documents,
        )
        self.plan_path = pfx.write_plan(
            self.root / "r2-20-30.json",
            pfx.plan_payload(
                dataset="r2", model="GRU",
                scientific_version=pfx.SYNTHETIC_VERSION,
                protocol_documents=self.documents,
            ),
        )
        self.ledger = resources.Ledger(self.root / "ledger.json", batch_id="p02-t006")
        self.ledger.record(execution_id="prior", run_id="prior", seconds=1.0)
        self.data = fx.in_memory("r2", 3, seed=21)

    def _request(self, run_id, *, seed=0, learning_rate=1e-3, role="a",
                 candidate="confirmation", operation="fit", parent=None):
        return {
            "run_id": run_id,
            "purpose": "development",
            "operation": operation,
            "data_name": "r2",
            "output_root": str(self.root / "runs"),
            "config": protocol.FitConfig(
                model="GRU", seed=seed, learning_rate=learning_rate,
                epochs=20, hidden_size=4, layers=1, node_chunk=3,
                grad_clip=1.0, threads=1, diagnostic_epochs=(10, 20),
            ).to_payload(),
            "roles": {"candidate_role": candidate, "repeat_role": role},
            "monitor_interval": 1.0,
            "argv": ["fixture"],
            "plan": self.plan.snapshot(),
            "tier_id": "20",
            "ledger_path": str(self.ledger.path),
            "batch_id": "p02-t006",
            **({"parent_dir": parent} if parent else {}),
        }

    def test_training_selection_recovery_and_ab_from_configuration_alone(self):
        low = runner.run_fit(
            self._request("low", learning_rate=1e-3, candidate="screening"),
            data=self.data, sampler=lambda: {"rss_bytes": 0},
        )
        high = runner.run_fit(
            self._request("high", learning_rate=3e-3, candidate="screening"),
            data=self.data, sampler=lambda: {"rss_bytes": 0},
        )
        block = self.root / "block"
        selection = pfx.build_selection(
            block, [Path(low["run_dir"]), Path(high["run_dir"])], self.plan, "20"
        )
        self.assertEqual(selection["status"], "frozen")
        # Same-tier recovery on the winning trajectory.
        def interrupt(trajectory, epoch, window):
            if epoch == 4 and window == 1:
                raise engine.PauseRequest("synthetic_interrupt")

        parent = runner.run_fit(
            {**self._request("recover"), "run_id": "recover"},
            data=self.data, sampler=lambda: {"rss_bytes": 0},
            after_update=interrupt,
        )
        self.assertEqual(parent["status"], "paused")
        child = runner.run_fit(
            self._request("recover-child", operation="resume",
                          parent=parent["run_dir"]),
            data=self.data, sampler=lambda: {"rss_bytes": 0},
        )
        self.assertEqual(child["status"], "completed")
        self.assertEqual(fx.read_json(Path(child["run_dir"]) / "config.json")["plan"]["tier_id"], "20")
        # Synthetic complete a/b trajectories reuse the same entry and gates.
        a_runs = {
            0: Path(selection["winner"]["run_dir"]),
            1: pfx.synthetic_plan_run(self.root, "a1", self.plan, "20", seed=1,
                                      validation_mae=9.0),
            2: pfx.synthetic_plan_run(self.root, "a2", self.plan, "20", seed=2,
                                      validation_mae=9.0),
        }
        b_runs = {
            seed: pfx.synthetic_plan_run(self.root, f"b{seed}", self.plan, "20",
                                         seed=seed, repeat_role="b",
                                         validation_mae=9.0)
            for seed in protocol.SEEDS
        }
        decision = stages.evaluate_stage(
            plan=self.plan,
            tier=self.plan.tier("20"),
            selection=selection,
            a_runs={
                seed: diagnostics.load_run_evidence(path) for seed, path in a_runs.items()
            },
            b_runs={},
            ridge=None,
            ledger_path=self.ledger.path,
            batch_id="p02-t006",
        )
        self.assertEqual(decision["next"], "stop")
        self.assertEqual(decision["plan_sha256"], self.plan.sha256)
        self.assertEqual(decision["tier_id"], "20")
        self.assertEqual(decision["gates"]["baseline_compatibility"], "incomplete")

    def test_public_r2_follow_up_and_same_tier_resume(self):
        source = fx.write_demand(self.root / "r2.parquet", "r2",
                                 fx.r2_keys(1, 3), fx.synthetic_signal(3, seed=21))
        self.data = runner.temporal_data.load_temporal_data("r2", demand_path=source)
        identity = self.data.identity()
        fixture = {
            "data_sha": identity["source_sha256"], "keys_sha": identity["node_keys_sha256"],
            "node_count": self.data.node_count,
            "history_values": [100.0 - index for index in range(20)],
        }
        a0 = pfx.synthetic_plan_run(self.root, "first-low", self.plan, "20",
                                    candidate_role="screening", **fixture)
        high = pfx.synthetic_plan_run(self.root, "first-high", self.plan, "20",
                                      candidate_role="screening", learning_rate=3e-3,
                                      best_validation=19.0, **fixture)
        a1, a2 = [
            pfx.synthetic_plan_run(self.root, f"first-a{seed}", self.plan, "20", seed=seed, **fixture)
            for seed in (1, 2)
        ]
        block = self.root / "first-selection"
        pfx.build_selection(block, [a0, high], self.plan, "20")
        ridge = pfx._write(self.root / "ridge.json", pfx.compatible_ridge(
            dataset="r2", data_sha=identity["source_sha256"], keys_sha=identity["node_keys_sha256"],
        ))
        admission_path = self.root / "r2-admission.json"
        code, message = invoke_cli(
            "stage", "--plan", str(self.plan_path), "--tier", "20", "--block", str(block),
            "--ridge", str(ridge), "--out", str(admission_path), "--ledger", str(self.ledger.path),
            "--a-run", f"0={a0}", "--a-run", f"1={a1}", "--a-run", f"2={a2}",
        )
        self.assertEqual(code, 0, message)
        admission = fx.read_json(admission_path)
        self.assertEqual(admission["decision"]["next"], "next-tier")
        self.assertEqual(admission["decision"]["next_tier"]["tier_id"], "30")
        base = [
            "--plan", str(self.plan_path), "--tier", "30", "--data-name", "r2",
            "--data", str(source), "--output-root", str(self.root / "runs"),
            "--memory-available-bytes", str(8 << 30), "--disk-free-bytes", str(6 << 30),
        ]
        low = run_cli(
            "fit", *base, "--admission", str(admission_path), "--ledger", str(self.ledger.path),
            "--run-id", "successor-low", "--candidate-role", "screening",
        )
        self.assertEqual(low.returncode, 0, low.stdout + low.stderr)
        run_path = self.root / "runs" / "successor-low"
        config = fx.read_json(run_path / "config.json")
        self.assertEqual(config["config"]["diagnostic_epochs"], [10, 20, 30])
        self.assertEqual(config["plan"]["tier"]["tail_start_epoch"], 24)
        self.assertEqual(fx.read_json(run_path / "cost.json")["projected_fits"], 7)
        self.assertEqual(config["plan"]["plan_sha256"], self.plan.sha256)

        def interrupt(trajectory, epoch, window):
            if epoch == 6 and window == 2:
                raise engine.PauseRequest("synthetic_interrupt")

        request = self._request("successor-high-parent", learning_rate=3e-3, candidate="screening")
        parent = runner.run_fit(
            {**request, "tier_id": "30", "config": {**config["config"], "learning_rate": 3e-3},
             "transition_admission": admission, "tier_evidence": [str(run_path)] * 6},
            data=self.data, sampler=lambda: {"rss_bytes": 0}, after_update=interrupt,
        )
        self.assertEqual((parent["status"], parent["completed_epoch"]), ("paused", 5))
        child = run_cli("resume", *base, "--parent", parent["run_dir"], "--run-id", "successor-high")
        self.assertEqual(child.returncode, 0, child.stdout + child.stderr)
        child_path = self.root / "runs" / "successor-high"
        self.assertEqual(fx.read_json(child_path / "cost.json")["projected_fits"], 6)
        self.assertEqual(fx.read_json(child_path / "config.json")["parent"]["completed_epoch"], 5)
        result = run_cli(
            "select", "--plan", str(self.plan_path), "--tier", "30",
            "--block-id", "successor-selection", "--output-root", str(self.root / "blocks"),
            "--candidate", str(run_path), "--candidate", str(child_path),
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self._report_and_recompute("30")

    def test_four_window_report_and_saved_only_recompute_from_configuration(self):
        self._report_and_recompute("30")

    def test_formal_600_four_window_report_and_stale_evidence(self):
        with pfx.formal_region_policy(self.root) as (plan, ledger, _, _):
            self.plan = plan
            self.plan_path = temporal_plan.D045_REGION_PLAN_PATH
            self.ledger = ledger
            self.data = fx.in_memory("region", 3, seed=21)
            with patch.object(resources, "resource_availability", return_value={"status": "pass"}):
                self._report_and_recompute("600", purpose="formal")

    def _report_and_recompute(self, tier_id, *, purpose="development"):
        from benchmark.multivariate_time_series.temporal import checkpoints
        from benchmark.multivariate_time_series.temporal import model as temporal_model

        tier = self.plan.tier(tier_id)
        identity = self.data.identity()
        flat = [100.0 - 0.001 * index for index in range(tier.epochs)]
        fixture = {
            "purpose": purpose, "budget": self.ledger.payload_view(),
            "data_sha": identity["source_sha256"], "keys_sha": identity["node_keys_sha256"],
            "history_values": flat, "node_count": self.data.node_count,
        }
        low = pfx.synthetic_plan_run(
            self.root, "cand-low", self.plan, tier.id, seed=0,
            learning_rate=1e-3, candidate_role="screening", best_validation=18.0,
            validation_mae=9.0, **fixture,
        )
        high = pfx.synthetic_plan_run(
            self.root, "cand-high", self.plan, tier.id, seed=0,
            learning_rate=3e-3, candidate_role="screening", best_validation=19.0,
            validation_mae=9.0, **fixture,
        )
        block = self.root / "block"
        selection = pfx.build_selection(block, [low, high], self.plan, tier.id, purpose=purpose)
        winner = Path(selection["winner"]["run_dir"])
        winner_config_doc = fx.read_json(winner / "config.json")
        winner_config = protocol.FitConfig.from_payload(
            winner_config_doc["config"], tier=tier
        )
        # A deterministic synthetic checkpoint makes the report path exercise
        # prediction and aggregation without any training.
        built = temporal_model.build_model(winner_config)
        best = checkpoints.best_payload(
            winner_config,
            best={"epoch": 1, "updates": 19,
                  "validation": {"MSE": 18.0, "MAE": 9.0}},
            model_state=built.state_dict(),
            optimizer_state={},
            scale=1.0,
            condition={"condition_id": "c" * 64},
            plan=temporal_plan.plan_block(self.plan, tier),
        )
        checkpoints.save_best(winner / "weights" / "best.pt", best)
        pfx._write(winner / "preprocessing.json", {"scale": 1.0})
        np.savez(winner / "masks.npz",
                 activity_low=np.array([True, False, True]),
                 constant_train27=np.array([True, False, False]),
                 nonconstant_train27=np.array([False, True, True]))

        a_runs = {
            0: diagnostics.load_run_evidence(
                winner, resolved_plan=self.plan, tier_id=tier.id
            ),
            1: diagnostics.load_run_evidence(
                pfx.synthetic_plan_run(
                    self.root, "a1", self.plan, tier.id, seed=1, validation_mae=9.0,
                    **fixture,
                ),
                resolved_plan=self.plan, tier_id=tier.id,
            ),
            2: diagnostics.load_run_evidence(
                pfx.synthetic_plan_run(
                    self.root, "a2", self.plan, tier.id, seed=2, validation_mae=9.0,
                    **fixture,
                ),
                resolved_plan=self.plan, tier_id=tier.id,
            ),
        }
        b_runs = {
            seed: diagnostics.load_run_evidence(
                pfx.synthetic_plan_run(
                    self.root, f"b{seed}", self.plan, tier.id, seed=seed,
                    repeat_role="b", validation_mae=9.0,
                    **fixture,
                ),
                resolved_plan=self.plan, tier_id=tier.id,
            )
            for seed in protocol.SEEDS
        }
        payload = diagnostics.build_diagnostics(
            selection=selection, block_id=block.name, a_runs=a_runs,
            b_runs=b_runs, ridge=pfx.compatible_ridge(
                dataset=self.plan.dataset,
                data_sha=identity["source_sha256"],
                keys_sha=identity["node_keys_sha256"],
            ),
            tier=tier,
        )
        self.assertTrue(payload["learning_ready"], payload["incomplete_reasons"])
        pfx._write(block / "diagnostics.json", {"kind": "diagnose", "result": payload})
        self.assertTrue((block / "diagnostics.json").is_file())
        self.assertTrue(payload["learning_ready"], payload["incomplete_reasons"])
        loaded = runner.load_block_diagnostics(
            block / "diagnostics.json", resolved_plan=self.plan, tier_id=tier.id
        )
        self.assertIsNotNone(loaded, "diagnostics envelope did not load")
        args = (
            "report", "--block", str(block), "--run", str(winner),
            "--purpose", purpose, "--output-root", str(self.root / "reports"),
            "--data-name", self.plan.dataset, "--plan", str(self.plan_path),
            "--tier", tier.id, "--diagnostics", str(block / "diagnostics.json"),
        )
        with patch.object(runner.temporal_data, "load_temporal_data", return_value=self.data):
            code, message = invoke_cli(*args, "--run-id", "window-report")
        self.assertEqual(code, cli.EXIT_OK, message)
        report_run = Path(json.loads(message)["run_dir"])
        report_doc = fx.read_json(report_run / "report.json")
        self.assertEqual(report_doc["test_windows"]["starts"], [24, 25, 26, 27])
        self.assertEqual(report_doc["metrics"]["sample_counts"]["elements"],
                         4 * self.data.node_count * protocol.p01.HORIZON)
        self.assertEqual(report_doc["plan"]["tier_id"], tier.id)
        prediction = np.load(report_run / "test" / "prediction.npy")
        gold = np.load(report_run / "test" / "gold.npy")
        errors = prediction.astype(np.float64) - gold
        self.assertGreater(len(set(np.mean(np.abs(errors), axis=(1, 2)))), 1)
        self.assertAlmostEqual(report_doc["metrics"]["MAE"], np.mean(np.abs(errors)))
        self.assertAlmostEqual(report_doc["metrics"]["MSE"], np.mean(errors ** 2))
        self.assertAlmostEqual(report_doc["metrics"]["RMSE"], np.sqrt(np.mean(errors ** 2)))
        recompute = checks.run_recompute(
            run_dir=report_run,
            report_path=self.root / "r2-recompute.json",
            argv=["fixture"],
        )
        self.assertEqual(
            recompute["status"], "pass",
            recompute["result"].get("comparison", {}).get("differences", [])[:10],
        )
        stale = Path(b_runs[1]["run_dir"]) / "scores.json"
        pfx._write(stale, {**fx.read_json(stale), "changed": True})
        with patch.object(runner.temporal_data, "load_temporal_data") as sentinel:
            code, message = invoke_cli(*args, "--run-id", "stale-report")
            self.assertNotEqual(code, cli.EXIT_OK)
            self.assertIn("stale saved evidence", message)
            sentinel.assert_not_called()

    def test_formal_entry_rejects_the_temporary_configuration(self):
        with contextlib.redirect_stdout(io.StringIO()) as output:
            code = cli.main(
                [
                    "preflight", "--purpose", "formal", "--plan",
                    str(self.plan_path), "--tier", "20", "--data-name", "r2",
                    "--model", "GRU", "--output-root", str(self.root / "runs"),
                ]
            )
        self.assertNotEqual(code, cli.EXIT_OK, output.getvalue())
        self.assertFalse((self.root / "runs").exists())

    def test_the_same_entry_reads_the_temporary_configuration(self):
        loaded = temporal_plan.ExperimentPlan.load(self.plan_path)
        self.assertEqual(loaded.sha256, self.plan.sha256)
        self.assertEqual(loaded.dataset, "r2")
        self.assertNotEqual(loaded.sha256, temporal_plan.D045_REGION_PLAN_SHA256)

        with contextlib.redirect_stdout(io.StringIO()):
            code = cli.main(
                [
                    "fit", "--plan", str(self.plan_path), "--tier", "20",
                    "--data-name", "r2", "--run-id", "cli-r2",
                    "--output-root", str(self.root / "runs"),
                    "--data", str(self.root / "r2.parquet"),
                    "--purpose", "development", "--model", "GRU",
                    "--epochs", "20", "--hidden-size", "4", "--node-chunk", "3",
                ]
            )
        # The fit needs real data; the run must fail without creating a worker
        # run (the parquet is absent), proving the configuration resolves first.
        self.assertNotEqual(code, cli.EXIT_OK)
        self.assertFalse((self.root / "runs" / "cli-r2").exists())


if __name__ == "__main__":
    unittest.main()
