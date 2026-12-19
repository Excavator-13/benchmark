"""T010 destination isolation, attempts, ledger and manifest integrity."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from benchmark.multivariate_time_series.shared_graph_comparison import artifacts
from benchmark.multivariate_time_series.shared_graph_comparison import protocol


class PathIsolationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="t010-run-tests-")
        self.base = Path(self.temporary.name).resolve()

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_default_fixture_and_formal_destinations(self) -> None:
        fixture = artifacts.resolve_run_dir("fixture", "fixture-run")
        self.assertEqual(fixture.parent, protocol.REPO_ROOT / "scratch" / "t010-shared-graph")
        formal = artifacts.resolve_run_dir("formal", "p02-t010-shared-graph-001")
        self.assertEqual(formal.parent, protocol.REPO_ROOT / "research" / "runs")
        self.assertEqual(formal.name, "p02-t010-shared-graph-001")
        with self.assertRaises(artifacts.RunPathError):
            artifacts.resolve_run_dir("formal", "t010-short-name")
        with self.assertRaises(artifacts.RunPathError):
            artifacts.resolve_run_dir("formal", "p02-t007-r0-20261212T074123Z")
        with self.assertRaises(artifacts.RunPathError):
            artifacts.resolve_run_dir("fixture", "fixture-run", run_dir=protocol.REPO_ROOT / "research" / "runs" / "fixture-run")

    def test_rejects_traversal_unsafe_ids_and_other_task_shapes(self) -> None:
        for bad in ("../escape", "a/b", "a\\b", ".", "..", "", "x" * 129):
            with self.subTest(bad=bad):
                with self.assertRaises(artifacts.RunPathError):
                    artifacts.resolve_run_dir("fixture", bad)
        with self.assertRaises(artifacts.RunPathError):
            artifacts.resolve_run_dir(
                "fixture",
                "fixture-run",
                run_dir=self.base / "inner" / ".." / "fixture-run",
            )
        wrong_name = self.base / "other-name"
        with self.assertRaises(artifacts.RunPathError):
            artifacts.resolve_run_dir("fixture", "fixture-run", run_dir=wrong_name)

    def test_rejects_symlink_destination_and_parent(self) -> None:
        real = self.base / "real-run"
        real.mkdir()
        link = self.base / "link-run"
        link.symlink_to(real, target_is_directory=True)
        with self.assertRaises(artifacts.RunPathError):
            artifacts.resolve_run_dir("fixture", "link-run", run_dir=link)
        parent_link = self.base / "linked-parent"
        parent_link.symlink_to(real, target_is_directory=True)
        with self.assertRaises(artifacts.RunPathError):
            artifacts.resolve_run_dir("fixture", "run-1", run_dir=parent_link / "run-1")

    def test_refuses_overwrite_and_unowned_directory(self) -> None:
        path = self.base / "run-1"
        run = artifacts.create_run(purpose="fixture", run_id="run-1", run_dir=path)
        self.assertTrue((path / "run.json").is_file())
        with self.assertRaises(artifacts.RunPathError):
            artifacts.create_run(purpose="fixture", run_id="run-1", run_dir=path)
        orphan = self.base / "orphan"
        orphan.mkdir()
        with self.assertRaises(artifacts.RunPathError):
            artifacts.open_or_create_run(purpose="fixture", run_id="orphan", run_dir=orphan)
        reopened = artifacts.open_or_create_run(purpose="fixture", run_id="run-1", run_dir=path)
        self.assertEqual(reopened.identity, run.identity)

    def test_run_identity_is_t010_task_local_and_roundtrips(self) -> None:
        path = self.base / "run-1"
        run = artifacts.create_run(
            purpose="fixture",
            run_id="run-1",
            run_dir=path,
            command={"argv": ["fixture"]},
        )
        identity = run.identity
        self.assertEqual(identity["kind"], artifacts.RUN_KIND)
        self.assertEqual(identity["task_id"], protocol.TASK_ID)
        self.assertEqual(identity["change"], protocol.CHANGE_NAME)
        self.assertEqual(identity["scientific_version"], protocol.SCIENTIFIC_VERSION)
        self.assertEqual(identity["purpose"], "fixture")
        self.assertEqual(identity["identity_id"], artifacts.run_identity_id(identity))
        self.assertTrue(identity["source"]["files"])
        self.assertTrue(
            all(item["path"].startswith(protocol.PACKAGE_RELATIVE + "/") for item in identity["source"]["files"])
        )
        opened = artifacts.open_run(path)
        self.assertEqual(opened.identity["identity_id"], identity["identity_id"])
        for directory in ("inputs", "graph", "fits", "cost", "validation", "report"):
            self.assertTrue((path / directory).is_dir(), directory)


class AttemptAndLedgerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="t010-attempt-tests-")
        self.base = Path(self.temporary.name).resolve()
        self.run = artifacts.create_run(
            purpose="fixture", run_id="run-1", run_dir=self.base / "run-1"
        )
        self.condition = protocol.condition_matrix()[0]

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_attempts_are_independent_numbered_and_never_overwritten(self) -> None:
        first = self.run.new_attempt(self.condition)
        second = self.run.new_attempt(self.condition)
        self.assertEqual(first.attempt_id, "attempt-001")
        self.assertEqual(second.attempt_id, "attempt-002")
        self.assertNotEqual(first.root, second.root)
        self.assertEqual(first.root.parent, self.run.paths.fits_dir / self.condition.slug())
        self.assertTrue(first.attempt_json.is_file())
        self.assertTrue(first.root.resolve().is_relative_to(self.run.root))
        opened = artifacts.open_attempt(first.root)
        self.assertEqual(opened.attempt_id, "attempt-001")
        self.assertEqual(opened.condition_id, self.condition.condition_id())
        with self.assertRaises(artifacts.RunPathError):
            self.run.new_attempt(self.condition, attempt_id="attempt-001")
        self.assertEqual(self.run.latest_attempt(self.condition.slug()).attempt_id, "attempt-002")
        with self.assertRaises(artifacts.RunPathError):
            artifacts.open_attempt(second.root.parent / "not-an-attempt")

    def test_ledger_charge_is_idempotent_conflict_checked_and_per_run(self) -> None:
        ledger = self.run.ledger()
        self.assertEqual(ledger.total_seconds, 0.0)
        entry = ledger.charge("charge-1", 12.5, kind="preflight", detail={"unit": "test"})
        self.assertEqual(entry["sequence"], 1)
        again = ledger.charge("charge-1", 12.5, kind="preflight", detail={"unit": "test"})
        self.assertEqual(again["sequence"], 1)
        self.assertEqual(ledger.total_seconds, 12.5)
        ledger.charge("charge-2", 2.5, kind="report")
        self.assertEqual(ledger.total_seconds, 15.0)
        self.assertEqual(len(ledger.entries), 2)
        reloaded = artifacts.Ledger.load(self.run.root, run_identity=self.run.identity)
        self.assertEqual(reloaded.total_seconds, 15.0)
        with self.assertRaises(artifacts.RunPathError):
            reloaded.charge("charge-1", 99.0, kind="preflight")
        with self.assertRaises(artifacts.RunPathError):
            reloaded.charge("charge-x", -1.0, kind="bad")
        self.assertEqual(reloaded.total_seconds, 15.0)
        other = artifacts.create_run(
            purpose="fixture", run_id="run-2", run_dir=self.base / "run-2"
        )
        self.assertEqual(other.ledger().total_seconds, 0.0)
        other.ledger().charge("other-charge", 1.0, kind="preflight")
        self.assertEqual(self.run.ledger().total_seconds, 15.0)

    def test_tampered_ledger_is_rejected(self) -> None:
        ledger = self.run.ledger()
        ledger.charge("charge-1", 1.0, kind="fit")
        payload = artifacts.read_json(self.run.paths.ledger_json)
        payload["total_seconds"] = 999.0
        artifacts.atomic_write_json(self.run.paths.ledger_json, payload)
        with self.assertRaises(artifacts.RunPathError):
            artifacts.Ledger.load(self.run.root, run_identity=self.run.identity)


class ManifestTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="t010-manifest-tests-")
        self.base = Path(self.temporary.name).resolve()
        self.run = artifacts.create_run(
            purpose="fixture", run_id="run-1", run_dir=self.base / "run-1"
        )

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_manifest_detects_change_missing_extra_and_has_traversal_protection(self) -> None:
        artifacts.atomic_write_json(self.run.root / "inputs" / "a.json", {"value": 1})
        payload = artifacts.write_manifest(self.run.root)
        self.assertEqual(payload["kind"], artifacts.MANIFEST_KIND)
        self.assertIn("inputs/a.json", payload["files"])
        self.assertEqual(artifacts.verify_manifest(self.run.root)["status"], "pass")
        artifacts.atomic_write_json(self.run.root / "inputs" / "a.json", {"value": 2})
        result = artifacts.verify_manifest(self.run.root)
        self.assertEqual(result["status"], "fail")
        self.assertIn("inputs/a.json", result["mismatch"])
        artifacts.atomic_write_json(self.run.root / "extra.txt", {"new": True})
        artifacts.atomic_write_json(self.run.root / "inputs" / "a.json", {"value": 1})
        result = artifacts.verify_manifest(self.run.root)
        self.assertIn("extra.txt", result["extra"])
        self.assertEqual(result["status"], "fail")
        self.assertEqual(artifacts.verify_manifest(self.run.root, allow_extra=True)["status"], "pass")

        manifest = artifacts.read_json(self.run.paths.manifest_json)
        manifest["files"]["../escape.txt"] = "0" * 64
        manifest["manifest_id"] = protocol.content_sha256(
            {key: value for key, value in manifest.items() if key != "manifest_id"}
        )
        artifacts.atomic_write_json(self.run.paths.manifest_json, manifest)
        result = artifacts.verify_manifest(self.run.root, allow_extra=True)
        self.assertEqual(result["status"], "fail")
        self.assertIn("../escape.txt", result["unsafe"])

    def test_manifest_refuses_symlink_files(self) -> None:
        outside = self.base / "outside.txt"
        outside.write_text("outside", encoding="utf-8")
        link = self.run.root / "inputs" / "link.txt"
        link.symlink_to(outside)
        with self.assertRaises(artifacts.RunPathError):
            artifacts.write_manifest(self.run.root)
        self.assertTrue((outside).exists())
        self.assertTrue(link.is_symlink())

    def test_manifest_rejects_missing_file(self) -> None:
        artifacts.atomic_write_json(self.run.root / "inputs" / "required.json", {"x": 1})
        artifacts.write_manifest(self.run.root)
        (self.run.root / "inputs" / "required.json").unlink()
        result = artifacts.verify_manifest(self.run.root)
        self.assertEqual(result["status"], "fail")
        self.assertIn("inputs/required.json", result["missing"])


if __name__ == "__main__":
    unittest.main()
