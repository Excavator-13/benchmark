"""T007 historical read-only adapter, portable anchor, report and baselines."""

from __future__ import annotations

import dataclasses
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from benchmark.multivariate_time_series.shared_graph_comparison import data
from benchmark.multivariate_time_series.shared_graph_comparison import historical as h
from benchmark.multivariate_time_series.shared_graph_comparison.tests import fixtures as fx


class HistoricalPreflightTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.temporary = tempfile.TemporaryDirectory(prefix="t010-historical-")
        cls.fixture = fx.build_t007_fixture(Path(cls.temporary.name) / "run")
        data.TEST_ACCESS.reset()
        cls.audit = h.validate_historical_run(
            cls.fixture["root"], read_checkpoints=True, **cls.fixture["expected"]
        )

    @classmethod
    def tearDownClass(cls) -> None:
        data.TEST_ACCESS.reset()
        cls.temporary.cleanup()

    def test_complete_historical_matrix_and_comparison_table(self) -> None:
        audit = self.audit
        self.assertEqual(len(audit.records["a"]), 27)
        self.assertEqual(len(audit.records["b"]), 27)
        self.assertEqual(len(audit.conditions), 54)
        self.assertEqual(len(audit.checkpoint_audits), 54)
        self.assertEqual(len(audit.fit_checks), 54)
        self.assertEqual(audit.selection["selected_alpha"], 0.5)
        self.assertEqual(audit.selection["sensitivity_alpha"], 1.0)
        score_by_alpha = {item["alpha"]: item["score"] for item in audit.selection["scores"]}
        self.assertLess(score_by_alpha[0.5], score_by_alpha[1.0])
        self.assertEqual(audit.selection_scores["selected_alpha"], 0.5)
        self.assertTrue(audit.comparisons)
        self.assertTrue(all(item["match"] for item in audit.comparisons))
        self.assertTrue(all("field" in item and "historical" in item and "t010" in item
                            for item in audit.comparisons))
        self.assertTrue(any(item["field"] == "training_rms.scale_source_identity" for item in audit.comparisons))
        self.assertEqual(audit.selection["b_used"], False)
        summary = audit.as_dict()
        self.assertEqual(summary["status"], "pass")
        self.assertFalse(summary["test_arrays_decoded"])
        self.assertEqual(summary["conditions"], 54)
        self.assertFalse(summary["historical_retraining_performed"])
        self.assertFalse(summary["aggregate_substitution_used"])
        self.assertEqual(audit.archive_reference["found"], True)
        self.assertIn("research/archives/index.md", audit.archive_reference["index_path"])

    def test_preflight_read_probe_never_decodes_report_arrays(self) -> None:
        seen = []
        original = np.load

        def probe(file, *args, **kwargs):
            seen.append(str(getattr(file, "name", file)))
            return original(file, *args, **kwargs)

        with mock.patch.object(h.np, "load", probe):
            audit = h.validate_historical_run(
                self.fixture["root"],
                read_checkpoints=False,
                **self.fixture["expected"],
            )
        self.assertFalse(any("report" in path for path in seen))
        self.assertTrue(any("validation-prediction.npz" in path for path in seen))
        self.assertFalse(audit.as_dict()["test_arrays_decoded"])
        self.assertIn("report/predictions.npz", audit.manifest["files"])
        self.assertIn("report/evidence.npz", audit.manifest["files"])

    def test_missing_evidence_pauses_with_archive_recovery_pointer(self) -> None:
        with tempfile.TemporaryDirectory(prefix="t010-historical-missing-") as temporary:
            root = Path(temporary) / "run"
            shutil.copytree(self.fixture["root"], root)
            (root / "fits" / "r0-self-a0-s0-a" / "validation-prediction.npz").unlink()
            with self.assertRaises(h.HistoricalError) as context:
                h.validate_historical_run(root, read_checkpoints=False, **self.fixture["expected"])
            error = context.exception
            self.assertTrue(any("validation-prediction.npz" in item for item in error.missing))
            self.assertEqual(error.receipt["status"], "paused")
            self.assertTrue(error.receipt["archive_index"]["found"])
            self.assertTrue(error.receipt["no_historical_retraining"])
            self.assertTrue(error.receipt["no_aggregate_substitution"])
            self.assertIn("research/archives/index.md", error.receipt["archive_index"]["index_path"])

    def test_bad_repeat_receipt_is_rejected_without_retraining(self) -> None:
        with tempfile.TemporaryDirectory(prefix="t010-historical-repeat-") as temporary:
            root = Path(temporary) / "run"
            shutil.copytree(self.fixture["root"], root)
            path = root / "validation" / "admission.json"
            receipt = json.loads(path.read_text())
            first = next(iter(receipt["repetition"]["entries"]))
            receipt["repetition"]["entries"][first]["normalized_difference"] = 0.25
            receipt["repetition"]["entries"][first]["status"] = "fail"
            path.write_text(json.dumps(receipt), encoding="utf-8")
            with self.assertRaises(h.HistoricalError) as context:
                h.validate_historical_run(root, read_checkpoints=False, **self.fixture["expected"])
            self.assertTrue(any("repetition.normalized_difference" in item for item in context.exception.problems))
            self.assertFalse(context.exception.receipt["test_arrays_decoded"])

    def test_wrong_seed_and_incomplete_matrix_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory(prefix="t010-historical-seed-") as temporary:
            root = Path(temporary) / "run"
            shutil.copytree(self.fixture["root"], root)
            path = root / "validation" / "records.json"
            records = json.loads(path.read_text())
            victim = records["b"][0]
            victim["graph_seed"] = 2
            path.write_text(json.dumps(records), encoding="utf-8")
            with self.assertRaises(h.HistoricalError) as context:
                h.validate_historical_run(root, read_checkpoints=False, **self.fixture["expected"])
            self.assertTrue(any("incomplete" in item or "extra" in item for item in context.exception.problems))

    def test_manifest_tamper_is_detected(self) -> None:
        with tempfile.TemporaryDirectory(prefix="t010-historical-tamper-") as temporary:
            root = Path(temporary) / "run"
            shutil.copytree(self.fixture["root"], root)
            manifest_path = root / "manifest.json"
            manifest = json.loads(manifest_path.read_text())
            manifest["files"]["fits/r0-self-a0-s0-a/summary.json"] = "0" * 64
            manifest["manifest_id"] = h.protocol.content_sha256(
                {key: value for key, value in manifest.items() if key != "manifest_id"}
            )
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaises(h.HistoricalError) as context:
                h.validate_historical_run(root, read_checkpoints=False, **self.fixture["expected"])
            self.assertTrue(any("manifest digest differs" in item for item in context.exception.problems))


class HistoricalAnchorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.temporary = tempfile.TemporaryDirectory(prefix="t010-anchor-test-")
        cls.fixture = fx.build_t007_fixture(Path(cls.temporary.name) / "run")
        cls.audit = h.validate_historical_run(
            cls.fixture["root"], read_checkpoints=False, **cls.fixture["expected"]
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls.temporary.cleanup()

    def test_extract_and_load_anchor_with_weight_and_index_binding(self) -> None:
        with tempfile.TemporaryDirectory(prefix="t010-anchor-out-") as temporary:
            destination = Path(temporary) / "anchor"
            anchor = h.extract_historical_anchor(
                self.fixture["root"], destination, audit=self.audit
            )
            self.assertTrue((destination / "anchor.npz").is_file())
            self.assertTrue((destination / "anchor.json").is_file())
            metadata = json.loads((destination / "anchor.json").read_text())
            slug = h.ANCHOR_SLUG
            self.assertEqual(metadata["source_condition_slug"], slug)
            self.assertEqual(metadata["best_epoch"], self.audit.summary(slug)["best"]["epoch"])
            self.assertEqual(metadata["parameter_count"], 3459)
            self.assertEqual(metadata["node_keys_sha256"], self.fixture["node_keys_sha256"])
            self.assertEqual(metadata["validation_prediction_sha256"],
                             self.audit.summary(slug)["validation"]["prediction_sha256"])
            self.assertFalse(metadata["test_arrays_decoded"])
            self.assertEqual(metadata["source_run_id"], h.T007_R0_RUN_ID)
            self.assertEqual(metadata["paths_are_not_identity"], True)
            loaded = h.load_historical_anchor(destination)
            self.assertEqual(loaded.metadata["anchor_id"], metadata["anchor_id"])
            self.assertEqual(len(loaded.parameters), 6)
            self.assertEqual(loaded.validation_prediction.shape, (1, fx.T007_FIXTURE_NODES, 3))
            self.assertTrue(np.array_equal(
                loaded.validation_prediction,
                self.audit.validation_predictions[slug],
            ))
            self.assertTrue(np.array_equal(
                loaded.validation_targets, self.audit.validation_targets
            ))
            self.assertTrue(np.array_equal(loaded.node_keys, self.audit.node_keys))
            with self.assertRaises(h.HistoricalError):
                h.extract_historical_anchor(
                    self.fixture["root"], destination, audit=self.audit
                )

            tampered = json.loads((destination / "anchor.json").read_text())
            tampered["best_epoch"] = int(tampered["best_epoch"]) + 1
            (destination / "anchor.json").write_text(json.dumps(tampered), encoding="utf-8")
            with self.assertRaises(h.HistoricalError):
                h.load_historical_anchor(destination)


class HistoricalReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.temporary = tempfile.TemporaryDirectory(prefix="t010-hist-report-")
        cls.fixture = fx.build_t007_fixture(Path(cls.temporary.name) / "run")
        data.TEST_ACCESS.reset()
        cls.audit = h.validate_historical_run(
            cls.fixture["root"], read_checkpoints=False, **cls.fixture["expected"]
        )

    @classmethod
    def tearDownClass(cls) -> None:
        data.TEST_ACCESS.reset()
        cls.temporary.cleanup()

    def setUp(self) -> None:
        data.TEST_ACCESS.reset()

    def tearDown(self) -> None:
        data.TEST_ACCESS.reset()

    def _bundle(self, **overrides):
        report_data = overrides.pop("report_data", self.fixture["report_data"])
        admission = overrides.pop("admission", self.fixture["admission"])
        audit = overrides.pop("audit", self.audit)
        root = overrides.pop("run_dir", overrides.pop("root", self.fixture["root"]))
        self.assertFalse(overrides)
        return h.load_historical_report(
            root,
            admission=admission,
            report_data=report_data,
            audit=audit,
        )

    def test_report_arrays_are_verified_and_all_predictions_persist(self) -> None:
        bundle = self._bundle()
        self.assertEqual(len(bundle.predictions), 56)
        self.assertEqual(bundle.receipt["status"], "pass")
        self.assertEqual(bundle.receipt["prediction_count"], 56)
        self.assertTrue(bundle.receipt["old_scores_match"])
        self.assertTrue(bundle.receipt["test_repetition_match"])
        self.assertTrue(bundle.receipt["test_arrays_decoded"])
        self.assertTrue(all(item["match"] for item in bundle.comparisons))
        self.assertTrue(np.array_equal(bundle.keys, self.fixture["report_data"].node_keys))
        self.assertTrue(np.array_equal(bundle.labels, self.fixture["report_data"].test_targets))
        self.assertIn("r0-self-a0-s0-a", bundle.audit.record_by_slug)
        with tempfile.TemporaryDirectory(prefix="t010-hist-persist-") as temporary:
            destination = Path(temporary) / "import"
            receipt = h.persist_historical_report(bundle, destination)
            self.assertEqual(receipt["all_old_predictions_saved"], 56)
            self.assertTrue((destination / "historical-predictions.npz").is_file())
            self.assertTrue((destination / "historical-evidence.npz").is_file())
            self.assertTrue((destination / "historical-report-audit.json").is_file())
            with np.load(destination / "historical-predictions.npz", allow_pickle=False) as saved:
                self.assertEqual(set(saved.files), set(bundle.predictions))
                self.assertTrue(np.array_equal(saved["self-a0-s0"], bundle.predictions["self-a0-s0"]))
            with np.load(destination / "historical-evidence.npz", allow_pickle=False) as saved:
                self.assertTrue(np.array_equal(saved["labels"], bundle.labels))
                self.assertTrue(np.array_equal(saved["keys"], bundle.keys))
            with self.assertRaises(h.HistoricalError):
                h.persist_historical_report(bundle, destination)

    def test_unadmitted_report_never_calls_np_load(self) -> None:
        called = []
        original = np.load

        def probe(file, *args, **kwargs):
            called.append(str(file))
            return original(file, *args, **kwargs)

        with mock.patch.object(h.np, "load", probe):
            with self.assertRaises(data.TestAccessError):
                self._bundle(admission={"status": "fail", "admission_id": "no"})
            with self.assertRaises(data.TestAccessError):
                self._bundle(admission=None)
        self.assertEqual(called, [])
        self.assertGreaterEqual(len(data.TEST_ACCESS.blocked_attempts), 2)

    def test_same_shape_key_or_label_permutation_is_rejected(self) -> None:
        rolled_keys = dataclasses.replace(
            self.fixture["report_data"],
            node_keys=np.roll(self.fixture["report_data"].node_keys, 1, axis=0),
        )
        with self.assertRaises(h.HistoricalError) as key_error:
            self._bundle(report_data=rolled_keys)
        self.assertTrue(any("keys_elementwise" in item for item in key_error.exception.problems))
        self.assertTrue(any("keys" in item.lower() for item in key_error.exception.problems))
        self.assertTrue(key_error.exception.receipt["test_arrays_decoded"])

        rolled_labels = dataclasses.replace(
            self.fixture["report_data"],
            test_targets=np.roll(self.fixture["report_data"].test_targets, 1, axis=0),
        )
        data.TEST_ACCESS.reset()
        with self.assertRaises(h.HistoricalError) as label_error:
            self._bundle(report_data=rolled_labels)
        self.assertTrue(any("labels_elementwise" in item for item in label_error.exception.problems))

    def test_missing_or_corrupt_report_files_block_before_reuse(self) -> None:
        with tempfile.TemporaryDirectory(prefix="t010-hist-missing-report-") as temporary:
            root = Path(temporary) / "run"
            shutil.copytree(self.fixture["root"], root)
            audit_copy = h.validate_historical_run(
                root, read_checkpoints=False, **self.fixture["expected"]
            )
            (root / "report" / "predictions.npz").unlink()
            data.TEST_ACCESS.reset()
            with self.assertRaises(h.HistoricalError) as missing:
                self._bundle(root=root, audit=audit_copy)
            self.assertTrue(any("predictions.npz" in item for item in missing.exception.missing))
            self.assertTrue(missing.exception.receipt["test_arrays_decoded"])
        with tempfile.TemporaryDirectory(prefix="t010-hist-corrupt-report-") as temporary:
            root = Path(temporary) / "run"
            shutil.copytree(self.fixture["root"], root)
            audit_copy = h.validate_historical_run(
                root, read_checkpoints=False, **self.fixture["expected"]
            )
            path = root / "report" / "predictions.npz"
            path.write_bytes(b"corrupt historical predictions")
            audit_copy.manifest["files"]["report/predictions.npz"] = h.protocol.sha256_file(path)
            data.TEST_ACCESS.reset()
            with self.assertRaises(h.HistoricalError) as corrupt:
                self._bundle(root=root, audit=audit_copy)
            self.assertIn("cannot decode", str(corrupt.exception))

    def test_score_tamper_is_detected_by_array_recomputation(self) -> None:
        with tempfile.TemporaryDirectory(prefix="t010-hist-score-") as temporary:
            root = Path(temporary) / "run"
            shutil.copytree(self.fixture["root"], root)
            audit_copy = h.validate_historical_run(
                root, read_checkpoints=False, **self.fixture["expected"]
            )
            report_path = root / "report" / "report.json"
            report = json.loads(report_path.read_text())
            report["methods"]["self-a0-s0"]["overall"]["MAE"] += 1.0
            report_path.write_text(json.dumps(report), encoding="utf-8")
            audit_copy.manifest["files"]["report/report.json"] = h.protocol.sha256_file(report_path)
            data.TEST_ACCESS.reset()
            with self.assertRaises(h.HistoricalError) as context:
                self._bundle(root=root, audit=audit_copy)
            self.assertTrue(any("report scores differ" in item for item in context.exception.problems))

    def test_last_value_and_frozen_sharedridge_are_identity_matched(self) -> None:
        data.TEST_ACCESS.reset()
        bundle = self._bundle()
        lv = h.verify_last_value_reference(
            admission=self.fixture["admission"],
            test_inputs=self.fixture["report_data"].test_inputs,
            labels=self.fixture["report_data"].test_targets,
            saved_prediction=bundle.predictions["LastValue"],
        )
        self.assertTrue(np.array_equal(lv.prediction, bundle.predictions["LastValue"]))
        self.assertEqual(lv.receipt["status"], "pass")
        self.assertTrue(np.isfinite(lv.receipt["MAE"]))
        self.assertTrue(np.isfinite(lv.receipt["MSE"]))
        reference = h.load_frozen_shared_ridge(
            self.fixture["sharedridge_archive"],
            admission=self.fixture["admission"],
            fit_data=self.fixture["fit_data"],
            report_data=self.fixture["report_data"],
            historical_report=bundle,
        )
        self.assertTrue(np.array_equal(
            reference.prediction, bundle.predictions["SharedRidge"]
        ))
        self.assertEqual(reference.receipt["status"], "pass")
        self.assertTrue(reference.receipt["saved_metrics_recomputed"])
        self.assertEqual(reference.receipt["identity"]["dataset"], "r0")
        self.assertEqual(reference.receipt["identity"]["nodes"], fx.T007_FIXTURE_NODES)

    def test_mismatched_baselines_are_rejected(self) -> None:
        data.TEST_ACCESS.reset()
        with self.assertRaises(h.HistoricalError):
            h.verify_last_value_reference(
                admission=self.fixture["admission"],
                test_inputs=self.fixture["report_data"].test_inputs,
                labels=self.fixture["report_data"].test_targets,
                saved_prediction=np.zeros_like(self.fixture["report_data"].test_targets),
            )
        fit = self.fixture["fit_data"]
        report = self.fixture["report_data"]
        with tempfile.TemporaryDirectory(prefix="t010-ridge-bad-") as temporary:
            directory = Path(temporary)
            cases = {
                "source": {"source_sha256": "f" * 64},
                "split": {"test_split": [23, 24, 25, 26]},
                "labels": {"test_labels": np.roll(report.test_targets, 1, axis=0)},
                "metric": {"invalid_metric_mae": 9999.0},
            }
            for name, overrides in cases.items():
                with self.subTest(name=name):
                    path = directory / f"p01-r0-sharedridge-{name}.tar.gz"
                    fx.build_sharedridge_archive(
                        path, fit_data=fit, report_data=report, **overrides
                    )
                    data.TEST_ACCESS.reset()
                    with self.assertRaises(h.HistoricalError):
                        h.load_frozen_shared_ridge(
                            path,
                            admission=self.fixture["admission"],
                            fit_data=fit,
                            report_data=report,
                        )


if __name__ == "__main__":
    unittest.main()
