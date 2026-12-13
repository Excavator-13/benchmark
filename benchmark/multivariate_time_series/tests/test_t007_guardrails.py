"""Refusal paths: control failures, CUDA preflight, T006 evidence, budget and gates."""

from __future__ import annotations

import io
import json
import shutil
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

import t007_fixtures as fx
from benchmark.multivariate_time_series.published_graph_comparison import artifacts
from benchmark.multivariate_time_series.published_graph_comparison import cli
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


R0_PLATFORM = "Linux-5.4.0-182-generic-x86_64-with-glibc2.35"
REGION_PLATFORM = "Linux-5.4.0-126-generic-x86_64-with-glibc2.35"
KERNEL_RELEASES = {"previous": "5.4.0-182-generic", "current": "5.4.0-126-generic"}


class PrecedingRuntimeTests(unittest.TestCase):
    def test_only_a_recognized_linux_kernel_release_can_differ(self) -> None:
        saved = {
            "platform": R0_PLATFORM, "device": "NVIDIA GeForce RTX 2080 Ti",
            "torch": "2.8.0+cu128", "numpy": "1.26.4", "cuda": "12.8",
            "cudnn": 91002, "capability": [7, 5], "total_memory_bytes": 11548655616,
        }
        current = {**saved, "platform": REGION_PLATFORM}
        self.assertEqual(stages._preceding_runtime_evidence(saved, current), KERNEL_RELEASES)
        for platform_identity in (R0_PLATFORM, "Darwin-test"):
            exact = {**saved, "platform": platform_identity}
            self.assertEqual(stages._preceding_runtime_evidence(exact, exact.copy()), {})

        mismatches = (
            {"device": "NVIDIA A100"}, {"torch": "2.8.1"}, {"numpy": "2.0.0"},
            {"cuda": "12.9"}, {"cudnn": 91003}, {"capability": [8, 0]},
            {"total_memory_bytes": 0},
            {"platform": REGION_PLATFORM.replace("x86_64", "aarch64")},
            {"platform": REGION_PLATFORM.replace("glibc2.35", "glibc2.36")},
            {"platform": REGION_PLATFORM.replace("glibc", "musl")},
            {"platform": REGION_PLATFORM.replace("Linux", "FreeBSD")},
            {"platform": "Linux-5.4.0-126-generic"},
            {"platform": "Linux-5.4.0-126-generic-unknown-with-glibc2.35"},
            {"platform": "Linux-5.4.0-126-generic-aarch64-x86_64-with-glibc2.35"},
            {"platform": None},
        )
        for mismatch in mismatches:
            with self.subTest(mismatch=mismatch):
                self.assertIsNone(stages._preceding_runtime_evidence(saved, {**current, **mismatch}))
        self.assertIsNone(stages._preceding_runtime_evidence(saved, {"platform": REGION_PLATFORM}))


def _write_completed_predecessor(context, dataset, runtime, *, settings=None):
    root = context.batch_dir if dataset == "r0" else context.batch_dir / dataset
    paths = artifacts.RunPaths(root)
    run = {
        "run_id": context.run_id, "dataset": dataset, "purpose": context.purpose,
        "protocol": protocol.protocol_identity_payload(),
        "settings": context.settings.payload() if settings is None else settings,
        "runtime": runtime,
    }
    preflight = {"run": run, "status": "pass"}
    preflight["preflight_id"] = protocol.content_sha256(preflight)
    decision = {
        "run_id": context.run_id, "dataset": dataset, "status": "pass",
        "admitted": True, "preflight_id": preflight["preflight_id"],
    }
    decision["decision_id"] = protocol.content_sha256(decision)
    admission = {"status": "pass"}
    admission["admission_id"] = protocol.content_sha256(admission)
    report = {"status": "pass", "admission": {"admission_id": admission["admission_id"]}}
    report["report_id"] = protocol.content_sha256(report)
    recompute = {"status": "pass", "saved_report_id": report["report_id"]}
    for key, receipt in (
        ("run", run), ("preflight", preflight), ("admission", admission),
        ("report", report), ("recompute", recompute),
    ):
        artifacts.atomic_write_json(paths.file(key), receipt)
    artifacts.atomic_write_json(paths.decision(dataset), decision)
    return paths


class PrecedingDecisionTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory(prefix="t007-preceding-")
        self.addCleanup(temporary.cleanup)
        batch = Path(temporary.name)
        self.context = stages.RunContext(
            run_dir=batch / "region", batch_dir=batch, dataset="region", run_id="guards",
        )
        self.runtime = {"platform": REGION_PLATFORM, "device": "CPU"}
        for mocked in (
            patch.object(t006_resources, "sample_process_tree_rss", return_value={"rss_bytes": 1024**2}),
            patch.object(stages, "_runtime_identity", return_value=self.runtime),
            patch.object(
                stages, "_require_preflight",
                return_value={"status": "pass", "preflight_id": "local", "checks": {
                    "resources": {"status": "pass"},
                }},
            ),
        ):
            mocked.start()
            self.addCleanup(mocked.stop)
        for condition in stages._sample_conditions("region"):
            artifacts.atomic_write_json(
                self.context.paths.sample(condition.slug()), {"condition_slug": condition.slug()}
            )

    def _write_decision(self, previous_evidence):
        decision = {
            "dataset": "region", "run_id": self.context.run_id,
            "preflight_id": "local", "status": "pass", "admitted": True,
            "sample_ids": {
                sample["condition_slug"]: protocol.content_sha256(sample)
                for sample in stages._samples(self.context)
            },
            "previous_evidence": previous_evidence,
        }
        decision["decision_id"] = protocol.content_sha256(decision)
        artifacts.atomic_write_json(self.context.paths.decision("region"), decision)
        return decision

    def test_saved_exact_match_decision_stays_readable(self) -> None:
        paths = _write_completed_predecessor(self.context, "r0", self.runtime)
        evidence = {"r0": {
            "status": "pass",
            "preflight_id": artifacts.read_json(paths.file("preflight"))["preflight_id"],
            "decision_id": artifacts.read_json(paths.decision("r0"))["decision_id"],
            "report_id": artifacts.read_json(paths.file("report"))["report_id"],
        }}
        decision = self._write_decision(evidence)
        self.assertEqual(stages._require_decision(self.context), decision)

    def test_recomputed_evidence_must_agree_with_saved_kernel_pair(self) -> None:
        _write_completed_predecessor(self.context, "r0", {**self.runtime, "platform": R0_PLATFORM})
        evidence = stages._previous_evidence(self.context)
        self.assertEqual(evidence["r0"]["kernel_releases"], KERNEL_RELEASES)
        decision = self._write_decision(evidence)
        self.assertEqual(stages._require_decision(self.context), decision)
        evidence["r0"]["kernel_releases"] = {**KERNEL_RELEASES, "previous": "5.4.0-100-generic"}
        self._write_decision(evidence)
        with self.assertRaisesRegex(protocol.ProtocolError, "preceding-grain evidence"):
            stages.run_fit(self.context)

    def test_invalid_predecessor_refuses_sampling_and_fitting(self) -> None:
        runtime = {**self.runtime, "platform": R0_PLATFORM}
        _write_completed_predecessor(self.context, "r0", runtime)
        evidence = stages._previous_evidence(self.context)
        for case in ("settings", "missing", "failed", "tampered", "empty evidence"):
            with self.subTest(case=case):
                settings = self.context.settings.payload()
                if case == "settings":
                    settings["node_chunk"] += 1
                paths = _write_completed_predecessor(self.context, "r0", runtime, settings=settings)
                if case in {"missing", "empty evidence"}:
                    paths.file("recompute").unlink()
                elif case == "failed":
                    path = paths.file("recompute")
                    artifacts.atomic_write_json(path, {**artifacts.read_json(path), "status": "fail"})
                elif case == "tampered":
                    path = paths.file("report")
                    artifacts.atomic_write_json(path, {**artifacts.read_json(path), "extra": True})

                self._write_decision({} if case == "empty evidence" else evidence)
                with patch.object(stages, "_run_sample") as sample:
                    with self.assertRaisesRegex(protocol.ProtocolError, "no comparable completed evidence"):
                        stages.run_cost_sample(self.context)
                    sample.assert_not_called()
                with self.assertRaisesRegex(protocol.ProtocolError, "preceding-grain evidence"):
                    stages.run_fit(self.context)

    def test_malformed_preceding_receipts_write_a_cost_pause(self) -> None:
        arguments = [
            "cost-sample", "--run-dir", str(self.context.batch_dir),
            "--dataset", "region", "--run-id", self.context.run_id,
        ]
        pause = self.context.run_dir / "pause.json"
        invalid_receipts = (
            ("recompute", b"{"),
            ("recompute", b"[]"),
            ("report", b'{"status":"pass","admission":[]}'),
            ("report", None),
        )
        for key, payload in invalid_receipts:
            with self.subTest(receipt=key, payload=payload):
                paths = _write_completed_predecessor(self.context, "r0", self.runtime)
                evidence = stages._previous_evidence(self.context)
                self._write_decision(evidence)
                path = paths.file(key)
                if payload is None:
                    report = artifacts.read_json(path)
                    report["invalid_text"] = chr(0xD800)
                    path.write_text(json.dumps(report, ensure_ascii=True), encoding="ascii")
                else:
                    path.write_bytes(payload)
                pause.unlink(missing_ok=True)

                with patch.object(stages, "_run_sample") as sample, redirect_stdout(io.StringIO()):
                    exit_code = cli.main(arguments)
                sample.assert_not_called()
                self.assertTrue(pause.is_file())
                self.assertEqual(artifacts.read_json(pause)["reason"], "previous_granularity")
                self.assertEqual(exit_code, cli.EXIT_USAGE)

                with self.assertRaisesRegex(protocol.ProtocolError, "preceding-grain evidence"):
                    stages.run_fit(self.context)


class CrossGranularityCostTests(unittest.TestCase):
    def test_region_cost_entry_reuses_the_completed_r0_batch(self) -> None:
        source = protocol.REPO_ROOT / "research/runs/p02-t007-r0-20261212T074123Z"
        receipts = (
            "run.json", "preflight.json", "cost/decision-r0.json",
            "validation/admission.json", "report/report.json", "recompute.json", "ledger.json",
            "region/run.json", "region/preflight.json",
        )
        missing = [name for name in receipts if not (source / name).is_file()]
        if missing:
            self.skipTest(f"local cloud batch artifacts unavailable: {', '.join(missing)}")

        with tempfile.TemporaryDirectory(prefix="t007-cloud-receipts-") as temporary:
            batch = Path(temporary)
            for name in receipts:
                target = batch / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source / name, target)

            region = artifacts.RunPaths(batch / "region")
            run = artifacts.read_json(region.file("run"))
            preflight = artifacts.read_json(region.file("preflight"))
            self.assertEqual(run["runtime"]["platform"], REGION_PLATFORM)
            self.assertEqual(artifacts.read_json(batch / "run.json")["runtime"]["platform"], R0_PLATFORM)
            controls = {
                int(seed): SimpleNamespace(identity_payload=lambda value=value: value)
                for seed, value in preflight["checks"]["graph"]["controls"].items()
            }
            original_ledger = cost.Ledger.load(batch / "ledger.json")
            arguments = [
                "cost-sample", "--run-dir", str(batch), "--dataset", "region",
                "--run-id", run["run_id"], "--purpose", "formal", "--device", "cuda",
            ]
            with (
                patch.object(stages, "_runtime_identity", return_value=run["runtime"]),
                patch.object(stages.RunContext, "run_identity", return_value=run),
                patch.object(stages.RunContext, "controls", return_value=controls),
                patch.object(stages.RunContext, "fit_data"),
                patch.object(t006_resources, "sample_process_tree_rss", return_value={"rss_bytes": 1024**2}),
                patch.object(stages, "_execute_trajectory", side_effect=self._mock_trajectory) as train,
                redirect_stdout(io.StringIO()) as output,
            ):
                self.assertEqual(cli.main(arguments), cli.EXIT_OK, output.getvalue())
                self.assertEqual(
                    [call.args[1] for call in train.call_args_list], stages._sample_conditions("region")
                )
                self.assertTrue(all(
                    call.kwargs == {"restore": None, "limit": 10, "sample": True}
                    for call in train.call_args_list
                ))
                context = cli._context(cli.build_parser().parse_args(arguments))
                decision = stages._require_decision(context)

            self.assertEqual(decision["previous_evidence"]["r0"]["kernel_releases"], KERNEL_RELEASES)
            ledger = cost.Ledger.load(batch / "ledger.json")
            self.assertEqual(ledger.used_seconds("r0"), original_ledger.used_seconds("r0"))
            self.assertEqual(ledger.data["decisions"]["r0"], original_ledger.data["decisions"]["r0"])
            self.assertEqual(ledger.data["decisions"]["region"]["decision_id"], decision["decision_id"])
            self.assertFalse(region.file("ledger").exists())
            self.assertEqual(
                sum(row["kind"] == "sample-epoch" and row["dataset"] == "region"
                    for row in ledger.data["segments"].values()),
                30,
            )

    @staticmethod
    def _mock_trajectory(context, condition, *, restore, limit, sample):
        ledger = context.ledger()
        slug = condition.slug()
        for epoch in range(1, limit + 1):
            ledger.charge(
                f"epoch:{condition.condition_id()}:{epoch}", seconds=0.01,
                kind="sample-epoch", dataset=context.dataset, condition=slug, epoch=epoch,
            )
        ledger.save()
        artifacts.atomic_write_bytes(context.checkpoint_path(condition), b"mock checkpoint")
        values = np.zeros((1, 1))
        metrics = {"MSE": 0.0, "MAE": 0.0}
        return SimpleNamespace(
            condition=condition, completed_epoch=limit,
            validation_prediction=values, validation_targets=values, validation_metrics=metrics,
            identity_id="mock identity", status="sampled", scale=1.0, updates=limit,
            budget_epochs=condition.epochs, parameter_report={}, fit_diagnostics={},
            best={"epoch": limit, "updates": limit, "validation": metrics}, history=[], warnings=[],
        )

    def test_r1_requires_region_as_its_predecessor(self) -> None:
        with tempfile.TemporaryDirectory(prefix="t007-r1-preceding-") as temporary:
            batch = Path(temporary)
            context = stages.RunContext(
                run_dir=batch / "r1", batch_dir=batch, dataset="r1", run_id="r1-test",
            )
            with patch.object(stages, "_runtime_identity", return_value={"platform": REGION_PLATFORM}):
                _write_completed_predecessor(context, "r0", {"platform": REGION_PLATFORM})
                self.assertEqual(stages._previous_evidence(context), {})
                paths = _write_completed_predecessor(context, "region", {"platform": R0_PLATFORM})
                evidence = stages._previous_evidence(context)
                self.assertEqual(set(evidence), {"region"})
                self.assertEqual(evidence["region"]["kernel_releases"], KERNEL_RELEASES)
                paths.decision("region").unlink()
                self.assertEqual(stages._previous_evidence(context), {})


class PreflightRefusalTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="t007-guards-")
        self.root = Path(self.temporary.name)
        t007_data.TEST_ACCESS.reset()

    def tearDown(self) -> None:
        t007_data.TEST_ACCESS.reset()
        self.temporary.cleanup()

    def test_same_granularity_rejects_a_kernel_change_after_preflight(self) -> None:
        fixture = fx.build_fixture(self.root / "data", nodes=8)
        context = _context(self.root, fixture)
        runtime = {**stages._runtime_identity("cpu"), "platform": R0_PLATFORM}
        with patch.object(stages, "_runtime_identity", return_value=runtime):
            self.assertEqual(stages.run_preflight(context)["status"], "pass")

        with (
            patch.object(stages, "_runtime_identity", return_value={**runtime, "platform": REGION_PLATFORM}),
            patch.object(stages, "_run_sample") as sample,
        ):
            with self.assertRaisesRegex(protocol.ProtocolError, "preflight receipt differs"):
                stages.run_cost_sample(context)
            sample.assert_not_called()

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
