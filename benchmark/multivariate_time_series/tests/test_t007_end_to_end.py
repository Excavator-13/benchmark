"""End-to-end staged T007 run on a small fixture plus the public CLI entry."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

import t007_fixtures as fx
from benchmark.multivariate_time_series.published_graph_comparison import artifacts
from benchmark.multivariate_time_series.published_graph_comparison import cli
from benchmark.multivariate_time_series.published_graph_comparison import data as t007_data
from benchmark.multivariate_time_series.published_graph_comparison import engine
from benchmark.multivariate_time_series.published_graph_comparison import protocol
from benchmark.multivariate_time_series.published_graph_comparison import report as t007_report
from benchmark.multivariate_time_series.published_graph_comparison import stages


class StagedEndToEndTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.temporary = tempfile.TemporaryDirectory(prefix="t007-e2e-")
        cls.root = Path(cls.temporary.name)
        cls.fixture = fx.build_fixture(
            cls.root / "data", nodes=8, signal=np.full((8, 36), 0.001)
        )
        cls.context = stages.RunContext(
            run_dir=cls.root / "run",
            dataset="r0",
            purpose="development",
            hidden_size=4,
            node_chunk=100,
            epoch_override=40,
            demand_path=cls.fixture["demand"],
            graph_path=cls.fixture["graph"],
            coverage_path=cls.fixture["coverage"],
            run_id="e2e",
        )
        t007_data.TEST_ACCESS.reset()
        cls.identity = stages.new_run_identity(cls.context)
        cls.preflight = stages.run_preflight(cls.context)
        cls.decision = stages.run_cost_sample(cls.context)
        cls.fit = stages.run_fit(cls.context)
        cls.admission = stages.run_validate(cls.context)
        keys = np.asarray(cls.fixture["keys"], dtype=np.int64)
        signal = cls.fixture["signal"]
        cls.report_data = t007_data.report_arrays_from_signal(
            "r0", keys, signal, arm=True
        )
        cls.baselines = cls.root / "baselines.npz"
        last_value = t007_report.last_value(cls.report_data.test_inputs)
        with open(cls.baselines, "wb") as handle:
            np.savez(
                handle,
                SharedRidge=last_value.copy(),
                labels=cls.report_data.test_targets,
                identity=np.array(
                    [
                        json.dumps(
                            {
                                "dataset": "r0",
                                "mode": protocol.MODE,
                                "data_sha256": cls.context.fit_data().identity["source_sha256"],
                                "node_keys_sha256": t007_data.node_keys_sha256(keys),
                                "windows": list(protocol.TEST_STARTS),
                            }
                        )
                    ]
                ),
            )
        t007_data.TEST_ACCESS.disarm()
        cls.report = stages.run_report(
            cls.context, baselines_path=cls.baselines
        )
        cls.recompute = stages.run_recompute(cls.context)

    @classmethod
    def tearDownClass(cls) -> None:
        t007_data.TEST_ACCESS.reset()
        cls.temporary.cleanup()

    def test_preflight_checks_the_frozen_geometry(self) -> None:
        self.assertEqual(self.preflight["status"], "pass")
        checks = self.preflight["checks"]
        self.assertGreaterEqual(checks["alpha_zero_equivalence"]["max_absolute_difference"], 0)
        self.assertTrue(checks["alpha_zero_equivalence"]["pass"])
        self.assertTrue(checks["chunk_boundary_invariance"]["pass"])
        self.assertEqual(checks["graph"]["unique_edges"], 7)
        self.assertEqual(checks["data"]["test_month_count_decoded"], 0)
        self.assertEqual(
            self.preflight["matrix"]["conditions"]["per_dataset"], 54
        )

    def test_cost_gate_admits_the_full_matrix(self) -> None:
        self.assertTrue(self.decision["admitted"], self.decision["problems"])
        self.assertEqual(
            sorted(self.decision["checks"]["samples"]),
            ["published", "self", "shuffled"],
        )
        self.assertTrue(self.decision["matrix_may_expand"])

    def test_all_54_trajectories_complete(self) -> None:
        self.assertEqual(self.fit["status"], "pass")
        self.assertEqual(len(self.fit["completed_conditions"]), 54)
        for condition in protocol.condition_matrix("r0"):
            self.assertTrue(
                self.context.paths.fit_summary(condition.slug()).is_file(),
                condition.slug(),
            )
        summary = artifacts.read_json(
            self.context.paths.fit_summary("r0-self-a0-s0-a")
        )
        self.assertEqual(summary["status"], "completed")
        self.assertEqual(summary["budget_epochs"], 40)
        self.assertEqual(summary["history_epochs"], 40)

    def test_validation_admission_is_frozen_before_test_access(self) -> None:
        self.assertEqual(self.admission["status"], "pass", self.admission["cohort_problems"])
        self.assertTrue(self.admission["frozen"])
        self.assertFalse(self.admission["test_observations_used"])
        self.assertEqual(self.admission["cohort"]["observed_a"], 27)
        self.assertEqual(self.admission["cohort"]["observed_b"], 27)
        self.assertEqual(self.admission["repetition"]["status"], "pass")

    def test_report_uses_the_common_grid_and_saves_evidence(self) -> None:
        self.assertIn(self.report["status"], {"pass", "test_repetition_failed"})
        self.assertEqual(self.report["grid"]["windows"], [24, 25, 26, 27])
        self.assertEqual(self.report["grid"]["nodes"], 8)
        self.assertEqual(self.report["admission"]["selected_alpha"], self.admission["selection"]["selected_alpha"])
        for filename in (
            self.context.paths.file("report"),
            self.context.paths.file("report_predictions"),
            self.context.paths.file("report_evidence"),
        ):
            self.assertTrue(filename.is_file(), str(filename))
        self.assertTrue(
            self.report["graph_cutoff"]["construction_cutoff_unknown"]
        )

    def test_recompute_reproduces_the_saved_report(self) -> None:
        self.assertEqual(self.recompute["status"], "pass", self.recompute["problems"])
        self.assertFalse(self.recompute["raw_data_access"])
        self.assertFalse(self.recompute["model_access"])

    def test_validation_and_report_reject_modified_fit_evidence(self) -> None:
        slug = "r0-self-a0-s0-b"
        summary_path = self.context.paths.fit_summary(slug)
        checkpoint = self.context.paths.fit_checkpoint(slug)
        admission_path = self.context.paths.file("admission")
        summary_bytes = summary_path.read_bytes()
        checkpoint_bytes = checkpoint.read_bytes()
        admission_bytes = admission_path.read_bytes()
        for fault in ("summary", "history", "settings", "graph"):
            with self.subTest(fault=fault):
                context = self.context
                summary = json.loads(summary_bytes)
                if fault == "summary":
                    summary["scientific_version"] = "unrelated"
                    summary["best"]["reproduction"]["status"] = "fail"
                    del summary["checkpoint_sha256"]
                elif fault == "history":
                    payload = engine.load_checkpoint(checkpoint)
                    payload["history"].pop()
                    engine.atomic_torch_save(payload, checkpoint)
                    summary["checkpoint_sha256"] = protocol.sha256_file(checkpoint)
                elif fault == "settings":
                    context = replace(context, node_chunk=7)
                else:
                    context = replace(context, graph_path=self.fixture["coverage"])
                artifacts.atomic_write_json(summary_path, summary)
                try:
                    with patch.object(t007_data, "load_report_arrays") as load_test:
                        with self.assertRaises(protocol.ProtocolError):
                            stages.run_report(context, baselines_path=self.baselines)
                        load_test.assert_not_called()
                    self.assertEqual(stages.run_validate(context)["status"], "fail")
                finally:
                    summary_path.write_bytes(summary_bytes)
                    checkpoint.write_bytes(checkpoint_bytes)
                    admission_path.write_bytes(admission_bytes)

    def test_failed_test_repetition_persists_original_selection(self) -> None:
        original = stages._predict_test
        admission_path = self.context.paths.file("admission")
        saved = admission_path.read_bytes()

        def predict(context, data, condition):
            values = original(context, data, condition)
            return values + 0.2 if condition.slug() == "r0-self-a0-s0-b" else values

        with patch.object(stages, "_predict_test", side_effect=predict):
            failed = stages.run_report(self.context, baselines_path=self.baselines)
        self.assertEqual(failed["status"], "test_repetition_failed")
        pause = artifacts.read_json(self.context.run_dir / "pause.json")
        self.assertEqual(pause["reason"], "test_repetition_failed")
        self.assertEqual(pause["detail"]["selection"], self.admission["selection"])
        self.assertEqual(admission_path.read_bytes(), saved)
        stages.run_report(self.context, baselines_path=self.baselines)

    def test_recompute_rejects_changed_saved_inputs(self) -> None:
        path = self.context.paths.file("report_evidence")
        original = path.read_bytes()
        with np.load(path, allow_pickle=False) as bundle:
            arrays = dict(bundle)
        for key, alternate in {
            "coverage": ~arrays["coverage"],
            "labels": arrays["labels"] + 1.0,
            "keys": arrays["keys"][::-1],
        }.items():
            with self.subTest(key=key):
                try:
                    artifacts.atomic_write_npz(path, {**arrays, key: alternate})
                    self.assertEqual(stages.run_recompute(self.context)["status"], "fail")
                finally:
                    path.write_bytes(original)

    def test_sealed_baselines_check_identity_and_label_values(self) -> None:
        with np.load(self.baselines, allow_pickle=False) as bundle:
            arrays = dict(bundle)
        path = self.root / "modified-baseline.npz"
        identity = json.loads(arrays["identity"][0])
        for change in (
            {"identity": [json.dumps(dict(identity, data_sha256="unrelated"))]},
            {"identity": [json.dumps(dict(identity, mode="unrelated"))]},
            {"labels": arrays["labels"] + 1.0},
        ):
            artifacts.atomic_write_npz(path, {**arrays, **change})
            with self.assertRaises(protocol.ProtocolError):
                stages._baseline_predictions(self.context, self.report_data, path, None)

    def test_manifest_covers_the_run_directory(self) -> None:
        manifest = artifacts.read_json(self.context.paths.file("manifest"))
        self.assertEqual(manifest["kind"], "t007-manifest")
        self.assertIn("report/report.json", manifest["files"])
        self.assertIn("validation/admission.json", manifest["files"])

    def test_test_observations_were_only_decoded_by_the_report(self) -> None:
        log = t007_data.TEST_ACCESS.decode_log
        report_decodes = [
            entry for entry in log if entry.get("stage") == "report" and entry.get("months")
        ]
        fit_decodes = [
            entry for entry in log if entry.get("stage") == "fit" and entry.get("test_months_decoded")
        ]
        self.assertTrue(report_decodes)
        self.assertEqual(fit_decodes, [])
        self.assertEqual(t007_data.TEST_ACCESS.blocked_attempts, [])


class CliEntryTests(unittest.TestCase):
    def test_help_and_version(self) -> None:
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            self.assertEqual(cli.main(["--version"]), cli.EXIT_OK)
        self.assertEqual(buffer.getvalue().strip(), protocol.SCIENTIFIC_VERSION)
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            self.assertEqual(cli.main(["--help"]), cli.EXIT_OK)
        self.assertIn("preflight", buffer.getvalue())

    def test_preflight_subcommand_prints_machine_readable_json(self) -> None:
        with tempfile.TemporaryDirectory(prefix="t007-cli-") as temporary:
            root = Path(temporary)
            fixture = fx.build_fixture(root / "data", nodes=8)
            buffer = io.StringIO()
            with redirect_stdout(buffer):
                code = cli.main(
                    [
                        "preflight",
                        "--run-dir",
                        str(root / "run"),
                        "--dataset",
                        "r0",
                        "--hidden-size",
                        "4",
                        "--node-chunk",
                        "100",
                        "--epochs",
                        "10",
                        "--data",
                        str(fixture["demand"]),
                        "--graph",
                        str(fixture["graph"]),
                        "--coverage",
                        str(fixture["coverage"]),
                        "--run-id",
                        "cli",
                    ]
                )
            self.assertEqual(code, cli.EXIT_OK, buffer.getvalue())
            payload = json.loads(buffer.getvalue())
            self.assertEqual(payload["stage"], "preflight")
            self.assertEqual(payload["status"], "pass")
            self.assertTrue((root / "run" / "preflight.json").is_file())


if __name__ == "__main__":
    unittest.main()
