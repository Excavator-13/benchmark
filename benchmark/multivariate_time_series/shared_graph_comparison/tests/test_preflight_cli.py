"""Integrated chapter 1-3 preflight, CLI matrix and isolated run initialization."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from benchmark.multivariate_time_series.shared_graph_comparison import artifacts
from benchmark.multivariate_time_series.shared_graph_comparison import cli
from benchmark.multivariate_time_series.shared_graph_comparison import data
from benchmark.multivariate_time_series.shared_graph_comparison import historical
from benchmark.multivariate_time_series.shared_graph_comparison import preflight
from benchmark.multivariate_time_series.shared_graph_comparison.tests import fixtures as fx


class PreflightIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="t010-preflight-")
        self.root = Path(self.temporary.name).resolve()
        data.TEST_ACCESS.reset()
        self.data_fixture = fx.fixture_data(self.root / "r0.parquet")
        source_sha = self.data_fixture["fit"].identity["source_sha256"]
        self.t007 = fx.build_t007_fixture(
            self.root / "t007", source_sha256=source_sha
        )
        self.t009 = fx.build_t009_fixture(self.root / "t009")
        self.run = artifacts.create_run(
            purpose="fixture", run_id="fixture-run", run_dir=self.root / "fixture-run"
        )

    def tearDown(self) -> None:
        data.TEST_ACCESS.reset()
        self.temporary.cleanup()

    def test_integrated_preflight_matches_all_inputs_without_test_decoding(self) -> None:
        seen = []
        original = np.load

        def probe(file, *args, **kwargs):
            seen.append(str(getattr(file, "name", file)))
            return original(file, *args, **kwargs)

        with mock.patch.object(np, "load", probe):
            result = preflight.run_input_preflight(
                self.run,
                data_path=self.data_fixture["path"],
                t009_dir=self.root / "t009",
                t007_run=self.root / "t007",
                read_checkpoints=False,
                historical_expected=self.t007["expected"],
            )
        self.assertEqual(result["status"], "pass")
        self.assertEqual(result["run_id"], "fixture-run")
        self.assertEqual(result["checks"]["data"]["training_rms"]["elements"], 36 * 27)
        self.assertEqual(result["checks"]["data"]["test_month_count_decoded"], 0)
        self.assertTrue(result["checks"]["historical"]["manifest_warnings"] == [])
        self.assertFalse(result["checks"]["historical"]["test_arrays_decoded"])
        self.assertFalse(result["test_arrays_decoded"])
        self.assertFalse(result["historical_test_arrays_decoded"])
        self.assertEqual(result["checks"]["config"]["matrix"]["total"], 48)
        self.assertEqual(result["checks"]["graph"]["skills"], len(fx.FIXTURE_SKILLS))
        self.assertEqual(result["checks"]["graph_cache"]["status"], "pass")
        self.assertEqual(
            set(result["checks"]["graph_cache"]["indexes"]),
            {"cosine", "shuffled_cosine-g0", "shuffled_cosine-g1", "shuffled_cosine-g2"},
        )
        self.assertTrue((self.run.root / "preflight.json").is_file())
        self.assertTrue((self.run.root / "inputs" / "historical-preflight.json").is_file())
        self.assertTrue((self.run.root / "inputs" / "graph-identity.json").is_file())
        self.assertFalse(any("report" in path for path in seen))
        self.assertEqual(data.TEST_ACCESS.blocked_attempts, [])
        self.assertFalse(
            any(record.get("historical_test_artifact_read") for record in data.TEST_ACCESS.decode_log)
        )
        # The persisted comparison table contains the explicit T010 data matches.
        audit_table = json.loads(
            (self.run.root / "inputs" / "historical-preflight.json").read_text()
        )
        self.assertEqual(audit_table["status"], "pass")
        self.assertGreater(
            len([item for item in audit_table["comparisons"]
                 if item["field"].startswith("t010_data_match.")]),
            20,
        )
        self.assertTrue(all(
            item["match"] for item in audit_table["comparisons"]
            if item["field"].startswith("t010_data_match.")
        ))

    def test_t010_data_mismatch_pauses_with_receipt(self) -> None:
        wrong = dict(self.t007["expected"])
        wrong["expected_source_sha256"] = "0" * 64
        with self.assertRaises(historical.HistoricalError) as context:
            preflight.run_input_preflight(
                self.run,
                data_path=self.data_fixture["path"],
                t009_dir=self.root / "t009",
                t007_run=self.root / "t007",
                read_checkpoints=False,
                build_graph_cache=False,
                historical_expected=wrong,
            )
        self.assertTrue(context.exception.problems)
        self.assertFalse(context.exception.receipt["test_arrays_decoded"])
        self.assertFalse((self.run.root / "preflight.json").exists())


class CliTests(unittest.TestCase):
    def test_plan_prints_the_exact_matrix_and_samples(self) -> None:
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = cli.main(["plan"])
        self.assertEqual(code, cli.EXIT_OK)
        payload = json.loads(output.getvalue())
        self.assertEqual(payload["status"], "pass")
        self.assertEqual(payload["matrix"]["total"], 48)
        self.assertEqual(payload["matrix"]["main_a"], 24)
        self.assertEqual(payload["sample_count"], 2)
        self.assertEqual(payload["historical_control_count"], 54)
        self.assertEqual(payload["historical_roles"]["original_selected_alpha"], 0.5)
        self.assertEqual(len(payload["conditions"]), 48)
        self.assertEqual(len({item["slug"] for item in payload["conditions"]}), 48)

    def test_version_and_help_do_not_touch_external_inputs(self) -> None:
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.assertEqual(cli.main(["--version"]), cli.EXIT_OK)
        self.assertEqual(output.getvalue().strip(), "P2-shared-graph-L6-H3-v1")
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.assertEqual(cli.main([]), cli.EXIT_OK)
        self.assertIn("preflight", output.getvalue())

    def test_init_run_cli_uses_temporary_fixture_destination(self) -> None:
        with tempfile.TemporaryDirectory(prefix="t010-cli-") as temporary:
            path = Path(temporary).resolve() / "cli-run"
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                code = cli.main([
                    "init-run", "--purpose", "fixture",
                    "--run-id", "cli-run", "--run-dir", str(path),
                ])
            self.assertEqual(code, cli.EXIT_OK)
            payload = json.loads(output.getvalue())
            self.assertEqual(payload["status"], "pass")
            self.assertEqual(payload["run_dir"], str(path))
            opened = artifacts.open_run(path)
            self.assertEqual(opened.run_id, "cli-run")
            self.assertEqual(opened.purpose, "fixture")
            self.assertTrue((path / "ledger.json").is_file())

    def test_graph_prepare_cli_uses_fixture_identity(self) -> None:
        with tempfile.TemporaryDirectory(prefix="t010-cli-graph-") as temporary:
            root = Path(temporary).resolve()
            t009 = fx.build_t009_fixture(root / "t009")
            cache = root / "cache"
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                code = cli.main([
                    "graph-prepare", "--fixture",
                    "--t009-dir", str(root / "t009"),
                    "--cache-dir", str(cache),
                ])
            self.assertEqual(code, cli.EXIT_OK)
            payload = json.loads(output.getvalue())
            self.assertEqual(payload["status"], "pass")
            self.assertEqual(len(payload["indexes"]), 4)
            self.assertTrue((cache / "graph-cache.json").is_file())
            self.assertTrue((cache / "controls" / "shuffled-g0.npz").is_file())

    def test_helper_destinations_reject_unsafe_paths(self) -> None:
        with tempfile.TemporaryDirectory(prefix="other-task-") as other, tempfile.TemporaryDirectory(prefix="t010-cli-") as temporary:
            root = Path(temporary).resolve()
            other_root = Path(other).resolve()
            fx.build_t009_fixture(root / "t009")
            marker = root / "marker.json"
            marker.write_bytes(b"sentinel")
            link = root / "link"
            link.symlink_to(other_root, target_is_directory=True)
            for destination in (other_root / "cache", marker, root / ".." / "cache", link / "cache"):
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(cli.main(["graph-prepare", "--fixture", "--t009-dir", str(root / "t009"),
                                               "--cache-dir", str(destination)]), cli.EXIT_USAGE)
                    self.assertEqual(cli.main(["historical-check", "--output", str(destination)]), cli.EXIT_USAGE)
                self.assertEqual(marker.read_bytes(), b"sentinel")
                self.assertFalse((other_root / "cache").exists())


if __name__ == "__main__":
    unittest.main()
