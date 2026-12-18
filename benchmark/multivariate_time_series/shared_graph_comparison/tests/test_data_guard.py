"""T010 data projection, canonical grid, RMS/masks and test-access probing."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from benchmark.nograph_baseline import protocol as p01
from benchmark.multivariate_time_series.shared_graph_comparison import data
from benchmark.multivariate_time_series.shared_graph_comparison.tests import fixtures as fx


class FitDataTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="t010-data-")
        self.root = Path(self.temporary.name)
        self.fixture = fx.fixture_data(self.root / "r0.parquet")
        self.keys = self.fixture["keys"]
        self.signal = self.fixture["signal"]
        self.fit = self.fixture["fit"]
        data.TEST_ACCESS.reset()

    def tearDown(self) -> None:
        data.TEST_ACCESS.reset()
        self.temporary.cleanup()

    def test_fit_stages_decode_only_first_30_months(self) -> None:
        expected_columns = ["r0_id", "skill_id", *data.protocol.FIT_OBSERVATION_MONTHS]
        for stage in data.FIT_STAGES:
            data.TEST_ACCESS.reset()
            fit = data.load_fit_arrays(stage=stage, demand_path=self.fixture["path"])
            record = data.TEST_ACCESS.decode_log[-1]
            self.assertEqual(record["stage"], stage)
            self.assertEqual(record["decoded_columns"], expected_columns)
            self.assertEqual(record["test_months_decoded"], [])
            self.assertEqual(data.TEST_ACCESS.blocked_attempts, [])
            self.assertEqual(tuple(fit.arrays.observation_months), data.protocol.FIT_OBSERVATION_MONTHS)
            fit.arrays.assert_no_test_labels()
        decoded = [
            month
            for record in data.TEST_ACCESS.decode_log
            for month in record.get("decoded_columns", [])
        ]
        for month in p01.MONTHS[data.protocol.FIT_OBSERVATION_MONTH_COUNT :]:
            self.assertNotIn(month, decoded)

    def test_read_probe_records_only_projected_columns(self) -> None:
        import pandas as pd

        original = pd.read_parquet
        calls = []

        def probe(*args, **kwargs):
            calls.append(list(kwargs.get("columns", [])))
            return original(*args, **kwargs)

        for stage in data.FIT_STAGES:
            with mock.patch.object(pd, "read_parquet", probe):
                data.load_fit_arrays(stage=stage, demand_path=self.fixture["path"])
        self.assertEqual(len(calls), len(data.FIT_STAGES))
        for columns in calls:
            self.assertNotIn("2023-07", columns)
            self.assertNotIn("2023-12", columns)
            self.assertTrue(all(month in columns for month in data.protocol.FIT_OBSERVATION_MONTHS))
            self.assertEqual(len(columns), 32)

    def test_window_shapes_starts_and_float64_rms(self) -> None:
        arrays = self.fit.arrays
        nodes = len(self.keys)
        self.assertEqual(nodes, 36)
        self.assertEqual(arrays.train_inputs.shape, (19, nodes, 6))
        self.assertEqual(arrays.train_targets.shape, (19, nodes, 3))
        self.assertEqual(arrays.validation_inputs.shape, (1, nodes, 6))
        self.assertEqual(arrays.validation_targets.shape, (1, nodes, 3))
        self.assertEqual(arrays.train_starts, tuple(range(19)))
        self.assertEqual(arrays.validation_starts, (21,))
        self.assertTrue(np.array_equal(arrays.train_inputs[0], self.signal[:, :6]))
        self.assertTrue(np.array_equal(arrays.train_targets[0], self.signal[:, 6:9]))
        self.assertTrue(np.array_equal(arrays.validation_inputs[0], self.signal[:, 21:27]))
        self.assertTrue(np.array_equal(arrays.validation_targets[0], self.signal[:, 27:30]))
        self.assertEqual(arrays.preprocessing_values.shape, (nodes, 27))
        rms = data.training_rms(arrays.preprocessing_values)
        manual = max(1.0, float(np.sqrt(np.sum(self.signal[:, :27] ** 2) / (nodes * 27))))
        self.assertEqual(rms["elements"], nodes * 27)
        self.assertEqual(rms["months"], list(data.protocol.TRAIN_OBSERVATION_MONTHS))
        self.assertAlmostEqual(rms["scale"], manual, places=12)
        self.assertEqual(self.fit.scale, rms["scale"])
        node = self.keys[0]
        self.assertEqual(node[0], 0)
        self.assertEqual(tuple(int(value) for value in node), (0, 3))

    def test_canonical_order_and_complete_grid_validation(self) -> None:
        order = np.random.default_rng(3).permutation(len(self.keys))
        shuffled = fx.write_demand(
            self.root / "shuffled.parquet",
            self.keys[order],
            self.signal[order],
        )
        fit = data.load_fit_arrays(stage="fit", demand_path=shuffled)
        self.assertTrue(np.array_equal(fit.arrays.node_keys, self.keys))
        self.assertTrue(np.array_equal(fit.arrays.preprocessing_values, self.signal[:, :27]))

        missing = fx.write_demand(
            self.root / "missing.parquet",
            self.keys[:-1],
            self.signal[:-1],
        )
        with self.assertRaises(data.protocol.ProtocolError):
            data.load_fit_arrays(stage="fit", demand_path=missing)
        duplicate = fx.write_demand(
            self.root / "duplicate.parquet",
            np.concatenate([self.keys[:-1], self.keys[:1]]),
            np.concatenate([self.signal[:-1], self.signal[:1]]),
        )
        with self.assertRaises(data.protocol.ProtocolError):
            data.load_fit_arrays(stage="fit", demand_path=duplicate)

    def test_training_masks_are_exact_and_cover_every_node(self) -> None:
        masks = data.training_masks(self.signal[:, :27])
        expected_fraction = (self.signal[:, :27] > 0).mean(axis=1)
        self.assertTrue(np.array_equal(masks["nonzero_activity_train27"], expected_fraction))
        self.assertTrue(np.array_equal(masks["constant_train27"], self.signal[:, :27].std(axis=1, ddof=0) == 0))
        self.assertTrue(np.array_equal(masks["nonconstant_train27"], ~masks["constant_train27"]))
        groups = [mask for name, mask in masks.items() if name.startswith("activity_")]
        self.assertEqual(len(groups), 4)
        totals = np.sum(np.stack(groups), axis=0)
        self.assertTrue(np.array_equal(totals, np.ones(len(self.keys), dtype=np.int64)))
        self.assertIn("activity_inactive", masks)

    def test_nonfinite_or_negative_values_are_rejected(self) -> None:
        for bad_value in (np.nan, np.inf, -1.0):
            signal = self.signal.copy()
            signal[0, 0] = bad_value
            path = fx.write_demand(self.root / f"bad-{bad_value}.parquet", self.keys, signal)
            with self.assertRaises(data.protocol.ProtocolError):
                data.load_fit_arrays(stage="fit", demand_path=path)


class TestAccessTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="t010-access-")
        self.root = Path(self.temporary.name)
        self.fixture = fx.fixture_data(self.root / "r0.parquet")
        data.TEST_ACCESS.reset()

    def tearDown(self) -> None:
        data.TEST_ACCESS.reset()
        self.temporary.cleanup()

    def test_unarmed_report_is_blocked_and_logged(self) -> None:
        with self.assertRaises(data.TestAccessError):
            data.report_arrays_from_signal(self.fixture["keys"], self.fixture["signal"], arm=False)
        self.assertEqual(len(data.TEST_ACCESS.blocked_attempts), 1)
        self.assertIn("2023-07", data.TEST_ACCESS.blocked_attempts[0]["months"])
        self.assertNotIn("2023-06", data.TEST_ACCESS.blocked_attempts[0]["months"])
        with self.assertRaises(data.TestAccessError):
            data.load_report_arrays(demand_path=self.fixture["path"])
        self.assertEqual(len(data.TEST_ACCESS.blocked_attempts), 2)

    def test_armed_report_has_four_windows_and_matches_fit_scale(self) -> None:
        data.TEST_ACCESS.arm("report")
        report = data.load_report_arrays(demand_path=self.fixture["path"])
        self.assertEqual(report.test_inputs.shape, (4, 36, 6))
        self.assertEqual(report.test_targets.shape, (4, 36, 3))
        self.assertEqual(report.starts, (24, 25, 26, 27))
        self.assertTrue(np.array_equal(report.node_keys, self.fixture["keys"]))
        self.assertEqual(report.scale, self.fixture["fit"].scale)
        self.assertEqual(report.identity["content_id"], report.identity["content_id"])
        self.assertTrue(any(
            record.get("armed_stage") == "report"
            for record in data.TEST_ACCESS.decode_log
            if "months" in record
        ))

    def test_admission_requirement_is_explicit(self) -> None:
        for bad in (None, {}, {"status": "fail", "admission_id": "x"},
                    {"status": "pass"},
                    {"status": "pass", "admission_id": "x", "test_observations_used": True}):
            with self.subTest(bad=bad):
                with self.assertRaises(data.TestAccessError):
                    data.require_admission(bad)
        self.assertEqual(data.require_admission({"status": "pass", "admission_id": "admit-1"}), "admit-1")

    def test_historical_gate_rejects_before_reading(self) -> None:
        with self.assertRaises(data.TestAccessError):
            data.TEST_ACCESS.require_historical("historical-report", None, "historical/predictions.npz")
        self.assertEqual(len(data.TEST_ACCESS.blocked_attempts), 1)
        artifact = "historical/predictions.npz"
        self.assertEqual(
            data.TEST_ACCESS.require_historical(
                "historical-report", {"status": "pass", "admission_id": "admit-1"}, artifact
            ),
            "admit-1",
        )
        record = data.TEST_ACCESS.decode_log[-1]
        self.assertTrue(record["historical_test_artifact_read"])
        self.assertEqual(record["admission_id"], "admit-1")


if __name__ == "__main__":
    unittest.main()
