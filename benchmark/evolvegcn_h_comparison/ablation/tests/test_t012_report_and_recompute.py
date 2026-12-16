"""T012 report evidence and saved-only recomputation tests (tasks 4.3-4.4, 5.2)."""

from __future__ import annotations

import atexit
import json
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

import numpy as np

from benchmark.evolvegcn_h_comparison.ablation import checks as ab_checks
from benchmark.evolvegcn_h_comparison.ablation import evidence as ab_evidence
from benchmark.evolvegcn_h_comparison.ablation import protocol as ab_protocol
from benchmark.evolvegcn_h_comparison.ablation import report as ab_report
from benchmark.evolvegcn_h_comparison.ablation import state as ab_state

REPO = ab_protocol.t008_artifacts.repo_root()
EVIDENCE_ROOT = (
    REPO
    / "research"
    / "analyses"
    / "p02-t012-evolvegcnh-ablation-fixture-20261216-01"
)
ARCHIVE = EVIDENCE_ROOT / "fixture-deliveries.tar.gz"
_EXTRACTED: Path | None = None
if not (EVIDENCE_ROOT / "r1" / "delivery").is_dir() and ARCHIVE.is_file():
    _EXTRACTED = Path(tempfile.mkdtemp(prefix="t012-fixture-evidence-"))
    with tarfile.open(ARCHIVE, "r:gz") as _tf:
        _tf.extractall(_EXTRACTED)
    atexit.register(shutil.rmtree, _EXTRACTED, ignore_errors=True)
    EVIDENCE_ROOT = _EXTRACTED
R1 = EVIDENCE_ROOT / "r1" / "delivery"
READY = R1.is_dir()


def _copy_delivery(destination: Path) -> Path:
    target = destination / "delivery"
    shutil.copytree(R1, target)
    return target


def _rewrite_arrays(path: Path, transform) -> None:
    with np.load(path, allow_pickle=False) as loaded:
        arrays = {key: np.array(loaded[key]) for key in loaded.files}
    transform(arrays)
    np.savez(path, **arrays)


@unittest.skipUnless(READY, "r1 fixture delivery evidence is not present")
class ReportEvidenceTests(unittest.TestCase):
    def test_r1_report_contains_required_evidence_and_disclosures(self) -> None:
        selection = json.loads(
            (R1 / "selection.json").read_text(encoding="utf-8")
        )
        report = json.loads(
            (R1 / "report" / "report.json").read_text(encoding="utf-8")
        )
        self.assertEqual(selection["validation_status"], "pass")
        self.assertTrue(selection["test_unlocked"])
        self.assertEqual(len(selection["selected"]), 18)
        self.assertEqual(len(report["per_a"]), 15)
        self.assertEqual(len(report["per_b"]), 3)
        self.assertEqual(report["test_grid"]["starts"], [24, 25, 26, 27])
        self.assertTrue(report["test_labels_used"])
        self.assertEqual(report["claims"]["status"], "valid_no_gain")
        self.assertTrue(report["claims"]["formal_conclusion_allowed"])
        self.assertFalse(report["claims"]["overall_gain"])
        self.assertEqual(report["test_repetition"]["status"], "pass")
        self.assertEqual(len(report["test_repetition"]["pairs"]), 3)

        # Baselines: identity-matched LastValue, SharedRidge and Zero on the same grid
        baselines = report["baselines"]
        self.assertEqual(baselines["names"], ["LastValue", "SharedRidge", "Zero"])
        self.assertIn("shared_ridge_selected_lambda", baselines)
        self.assertIn("identity", baselines)
        self.assertIn("prediction_sha256", baselines)
        # P01/T008 scoring reuse: group metrics include sample counts and errors.
        record = report["per_a"]["a-s0-A"]
        self.assertIn("test_metrics", record)
        self.assertIn("clipping_sensitivity", record)
        self.assertIn("negative_prediction_fraction", record["test_overall"])
        self.assertGreaterEqual(record["test_overall"]["negative_prediction_fraction"], 0.0)
        for group in ("inactive", "low", "medium", "high", "covered_nonself_neighbor", "uncovered_no_nonself_neighbor"):
            self.assertIn(group, record["groups"])
            self.assertIn("nodes", record["groups"][group])
            self.assertIn("MAE", record["groups"][group])
        self.assertIn("activity_groups", record["test_metrics"])
        self.assertIn("horizons", record["test_metrics"])
        self.assertIn("windows", record["test_metrics"])
        # Costs by device and ledger records are retained.
        self.assertIn("by_device", report["cost"])
        self.assertGreater(report["cost"]["ledger_summary"]["entry_count"], 0)
        # Disclosure of viewed test period, unknown cutoff, retained global summary,
        # T008 learning-rate provenance and the P01 five-seed requirement.
        text = " ".join(report["disclosures"])
        self.assertIn("test period has been viewed", text)
        self.assertIn("cutoff", text)
        self.assertIn("TopK", text)
        self.assertIn("selected on the T008 real graph", text)
        self.assertIn("five-seed", text)
        self.assertIn("may favor", text)
        # Recomputation evidence written by report.
        recompute = json.loads(
            (R1 / "report" / "recompute.json").read_text(encoding="utf-8")
        )
        self.assertTrue(recompute["passed"])
        self.assertTrue(recompute["saved_only"])
        self.assertFalse(recompute["source_parquet_touched"])
        self.assertEqual(recompute["selection_sha256"], selection["selection_sha256"])
        # Manifest covers the report artifacts.
        manifest = json.loads(
            (R1 / "report" / "artifacts-sha256.json").read_text(encoding="utf-8")
        )
        for required in ("report.json", "arrays.npz", "provenance.json"):
            self.assertIn(required, manifest["files"])

    def _copy_grain(self, destination: Path):
        source = EVIDENCE_ROOT / "r1"
        if not source.is_dir():
            self.skipTest("r1 extracted grain is unavailable")
        target = destination / "r1"
        shutil.copytree(source, target)
        return ab_protocol.AblationConfig.load(target / "config.json"), target

    def test_report_is_locked_for_invalid_validation_evidence_or_changed_test_sample(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            # 1. a locked selection (test_unlocked=false with a valid content hash)
            cfg, grain = self._copy_grain(root / "locked")
            sp = grain / "delivery" / "selection.json"
            selection = json.loads(sp.read_text(encoding="utf-8"))
            selection.pop("selection_sha256", None)
            selection["test_unlocked"] = False
            selection["selection_sha256"] = ab_protocol.content_sha256(selection)
            sp.write_text(json.dumps(selection), encoding="utf-8")
            with self.assertRaises(ab_protocol.T012Paused) as ctx:
                ab_report.build_report(cfg)
            self.assertEqual(ctx.exception.reason, "test_access_locked")

            # 2. an A learning gate fails after tampering the recorded curve
            cfg2, grain2 = self._copy_grain(root / "gate_fail")
            hp = grain2 / "delivery" / "runs" / "a-s0-A" / "attempt-01" / "history.json"
            hist = json.loads(hp.read_text(encoding="utf-8"))
            hist["epochs"][-1]["validation_MSE"] = 1e-6
            hp.write_text(json.dumps(hist), encoding="utf-8")
            with self.assertRaises(ab_protocol.T012Paused) as ctx2:
                ab_report.build_report(cfg2)
            self.assertEqual(ctx2.exception.reason, "frozen_selection_invalid")

            # 3. a missing trajectory blocks re-derived validation gates
            cfg3, grain3 = self._copy_grain(root / "missing")
            shutil.rmtree(grain3 / "delivery" / "runs" / "a-s1-C2")
            with self.assertRaises(ab_protocol.T012Paused) as ctx3:
                ab_report.build_report(cfg3)
            self.assertEqual(ctx3.exception.reason, "frozen_selection_invalid")

            # 4. changing a test-period demand value after freeze changes the data
            # identity and blocks report before any test decoding.
            cfg4, grain4 = self._copy_grain(root / "changed_data")
            import pandas as pd
            from benchmark.nograph_baseline import protocol as p01

            demand_path = grain4 / "fixture" / "demand.parquet"
            frame = pd.read_parquet(demand_path)
            month = p01.MONTHS[33]
            frame.loc[0, month] = float(frame.loc[0, month]) + 10.0
            frame.to_parquet(demand_path, index=False)
            with self.assertRaises(ab_protocol.T012Paused) as ctx4:
                ab_report.build_report(cfg4)
            self.assertEqual(ctx4.exception.reason, "data_identity_changed")

    def test_baseline_identity_mismatch_is_rejected(self) -> None:
        report = json.loads(
            (R1 / "report" / "report.json").read_text(encoding="utf-8")
        )
        with np.load(R1 / "report" / "arrays.npz", allow_pickle=False) as loaded:
            arrays = {key: np.array(loaded[key]) for key in loaded.files}
        report_arrays = type(
            "A",
            (),
            {
                "starts": (24, 25, 26, 27),
                "test_inputs": arrays["test_inputs"],
                "test_targets": arrays["test_targets"],
            },
        )()
        identity = dict(report["baselines"]["identity"])
        identity["node_keys_sha256"] = "0" * 64
        with self.assertRaises(ab_protocol.T012Error):
            ab_report.verify_baseline_identity(
                identity,
                data_identity={"node_keys_sha256": report["baselines"]["identity"]["node_keys_sha256"],
                               "source_sha256": report["baselines"]["identity"]["source_sha256"]},
                report_arrays=report_arrays,
            )

    def test_report_and_recompute_resolve_actual_training_environments(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            config, _ = self._copy_grain(Path(tmpdir))
            delivery = config.output_dir
            selection = ab_evidence.read_json(delivery / "selection.json")
            specs = ab_protocol.trajectory_specs(config.grain, purpose=config.purpose, epochs=config.epochs)

            def set_round_environments(layout):
                for spec in specs:
                    attempt = selection["selected"][spec.trajectory_id]["attempt"]
                    root = ab_evidence.attempt_dir(delivery, spec.trajectory_id, attempt)
                    provenance = ab_evidence.read_json(root / "provenance.json")["environment"]
                    timing_path = root / ab_protocol.RUN_FILES["timing"]
                    timing = ab_evidence.read_json(timing_path)
                    timing["full_rounds"] = {}
                    for epochs, host in layout(spec):
                        segment = ab_state.append_environment_segment(delivery, {
                            **provenance, "hostname": host, "device_actual": "cuda",
                            "gpu_model": "simulated CUDA", "trajectory_id": spec.trajectory_id,
                            "attempt": attempt,
                        })
                        for epoch in epochs:
                            timing["full_rounds"][str(epoch)] = {
                                "segment_id": segment["segment_id"], "device": "cuda", "seconds": 0.1,
                            }
                    timing_path.write_text(json.dumps(timing), encoding="utf-8")

            all_rounds = range(1, config.epochs + 1)
            configurations = (
                ("disjoint", lambda s: [(all_rounds, f"host-{s.branch}")], True),
                ("shared", lambda s: [(all_rounds, "shared-host")], False),
                ("mixed", lambda s: [(range(1, 2), "shared-host"),
                                     (range(2, config.epochs + 1), f"host-{s.branch}")], False),
            )
            for name, layout, confounded in configurations:
                with self.subTest(name=name):
                    set_round_environments(layout)
                    ab_report.build_report(config)
                    report = ab_evidence.read_json(delivery / "report" / "report.json")
                    self.assertEqual(report["environment"]["confounding"]["confounded"], confounded)
                    self.assertEqual(report["claims"]["conditional_only"], confounded)
                    self.assertEqual(report["claims"]["attribution_allowed"], not confounded)
                    recomputed = ab_checks.recompute_delivery(delivery)
                    self.assertTrue(recomputed["passed"], recomputed["reasons"])


@unittest.skipUnless(READY, "r1 fixture delivery evidence is not present")
class RecomputeTests(unittest.TestCase):
    def test_required_provenance_missing_from_delivery_copy(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = _copy_delivery(Path(tmpdir))
            self.assertTrue(ab_checks.recompute_delivery(root)["passed"])
            for relative in (
                "commands.jsonl", "ledger.json", "source", ab_protocol.ENV_SEGMENTS_FILE,
                f"source/{ab_protocol.PROTOCOL_REL}", "source/git-diff.patch",
                "runs/a-s0-A/attempt-01/billing.json", "runs/a-s0-A/attempt-01/provenance.json",
            ):
                with self.subTest(relative=relative):
                    path = root / relative
                    backup = root / "omitted"
                    path.rename(backup)
                    result = ab_checks.recompute_delivery(root)
                    self.assertFalse(result["passed"])
                    self.assertTrue(any(relative in reason for reason in result["reasons"]), result["reasons"])
                    backup.rename(path)

    def test_recompute_passes_and_does_not_need_torch_pandas_or_source_inputs(self) -> None:
        result = ab_checks.recompute_delivery(R1)
        self.assertTrue(result["passed"], result["reasons"])
        self.assertEqual(result["checked"]["trajectories"], 15)
        self.assertEqual(result["checked"]["pairs"], 3)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            grain_copy = tmp / "r1"
            shutil.copytree(EVIDENCE_ROOT / "r1", grain_copy)
            # Remove the original input fixture from the copied grain namespace.
            shutil.rmtree(grain_copy / "fixture")
            script = (
                "import sys\n"
                "class Blocker:\n"
                "    def find_spec(self, name, path=None, target=None):\n"
                "        if name.split('.')[0] in {'torch','pandas','pyarrow','torch_geometric','torch_geometric_temporal'}:\n"
                "            raise ImportError('blocked offline import: ' + name)\n"
                "        return None\n"
                "sys.meta_path.insert(0, Blocker())\n"
                "from benchmark.evolvegcn_h_comparison.ablation import checks\n"
                "r = checks.recompute_delivery(r'" + str(grain_copy / "delivery") + "')\n"
                "print('PASSED' if r['passed'] else 'FAILED:' + ';'.join(r['reasons'][:3]))\n"
                "sys.exit(0 if r['passed'] else 3)\n"
            )
            proc = subprocess.run(
                [sys.executable, "-c", script],
                cwd=str(REPO),
                capture_output=True,
                text=True,
                timeout=600,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr[-1000:] + proc.stdout[-1000:])
            self.assertIn("PASSED", proc.stdout)

            # Exclusive output behaviour
            out = tmp / "recompute-out.json"
            result2 = ab_checks.recompute_delivery(
                grain_copy / "delivery", output_path=out
            )
            self.assertTrue(result2["passed"])
            self.assertTrue(out.is_file())
            with self.assertRaises(ab_checks.RecomputeError):
                ab_checks.recompute_delivery(grain_copy / "delivery", output_path=out)

    def _copy_and_mutate(self, root: Path, name: str):
        target = _copy_delivery(root / name)
        return target

    def test_missing_trajectory_epoch_weight_prediction_or_label_blocks(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            # 1. whole trajectory missing
            d1 = self._copy_and_mutate(root, "d1")
            shutil.rmtree(d1 / "runs" / "a-s1-C2")
            r1 = ab_checks.recompute_delivery(d1)
            self.assertFalse(r1["passed"])
            self.assertTrue(any("a-s1-C2" in reason for reason in r1["reasons"]))
            # 2. one epoch missing from history.json
            d2 = self._copy_and_mutate(root, "d2")
            hist_path = d2 / "runs" / "a-s0-A" / "attempt-01" / "history.json"
            hist = json.loads(hist_path.read_text(encoding="utf-8"))
            del hist["epochs"][50]
            hist_path.write_text(json.dumps(hist), encoding="utf-8")
            r2 = ab_checks.recompute_delivery(d2)
            self.assertFalse(r2["passed"])
            self.assertTrue(any("history" in reason or "epoch" in reason for reason in r2["reasons"]))
            # 3. missing best weights
            d3 = self._copy_and_mutate(root, "d3")
            (d3 / "runs" / "a-s0-A" / "attempt-01" / "weights" / "best.pt").unlink()
            r3 = ab_checks.recompute_delivery(d3)
            self.assertFalse(r3["passed"])
            self.assertTrue(any("weights" in reason for reason in r3["reasons"]))
            # 4. missing test prediction array
            d4 = self._copy_and_mutate(root, "d4")
            _rewrite_arrays(
                d4 / "report" / "arrays.npz",
                lambda arrs: arrs.pop("test_prediction__traj__a_s0_A"),
            )
            r4 = ab_checks.recompute_delivery(d4)
            self.assertFalse(r4["passed"])
            # 5. missing label array
            d5 = self._copy_and_mutate(root, "d5")
            _rewrite_arrays(d5 / "report" / "arrays.npz", lambda arrs: arrs.pop("test_targets"))
            r5 = ab_checks.recompute_delivery(d5)
            self.assertFalse(r5["passed"])
            # 6. summary-only copy cannot establish the delivery
            d6 = root / "d6"
            (d6 / "report").mkdir(parents=True)
            shutil.copyfile(R1 / "report" / "report.json", d6 / "report" / "report.json")
            r6 = ab_checks.recompute_delivery(d6)
            self.assertFalse(r6["passed"])
            self.assertTrue(r6["reasons"])

    def test_tampered_report_array_or_forged_selection_receipt_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            # tamper saved per-trajectory metric in report.json
            d1 = self._copy_and_mutate(root, "d1")
            rp = d1 / "report" / "report.json"
            report = json.loads(rp.read_text(encoding="utf-8"))
            report["per_a"]["a-s0-A"]["test_overall"]["MAE"] += 0.5
            rp.write_text(json.dumps(report), encoding="utf-8")
            r1 = ab_checks.recompute_delivery(d1)
            self.assertFalse(r1["passed"])
            self.assertTrue(any("report.json" in reason for reason in r1["reasons"]))

            # tamper a saved prediction value
            d2 = self._copy_and_mutate(root, "d2")

            def mutate(arrs):
                arrs["test_prediction__traj__a_s0_A"] = (
                    arrs["test_prediction__traj__a_s0_A"] + 0.01
                )

            _rewrite_arrays(d2 / "report" / "arrays.npz", mutate)
            r2 = ab_checks.recompute_delivery(d2)
            self.assertFalse(r2["passed"])
            self.assertTrue(any("hash" in reason for reason in r2["reasons"]))

            # forged selection receipt: unlock flag with a recomputed content hash, but
            # the validation gates cannot re-derive to pass from delivered evidence.
            d3 = self._copy_and_mutate(root, "d3")
            sp = d3 / "selection.json"
            selection = json.loads(sp.read_text(encoding="utf-8"))
            selection.pop("selection_sha256", None)
            selection["validation_gates_sha256"] = "0" * 64
            selection["selection_sha256"] = ab_protocol.content_sha256(selection)
            sp.write_text(json.dumps(selection), encoding="utf-8")
            r3 = ab_checks.recompute_delivery(d3)
            self.assertFalse(r3["passed"])
            self.assertTrue(any("gate" in reason or "receipt" in reason for reason in r3["reasons"]))

            # tampered selection content with a stale hash
            d4 = self._copy_and_mutate(root, "d4")
            sp4 = d4 / "selection.json"
            selection4 = json.loads(sp4.read_text(encoding="utf-8"))
            selection4["selected"]["a-s0-A"]["selected_epoch"] = 1
            sp4.write_text(json.dumps(selection4), encoding="utf-8")
            r4 = ab_checks.recompute_delivery(d4)
            self.assertFalse(r4["passed"])
            self.assertTrue(any("selection" in reason for reason in r4["reasons"]))

    def test_validation_gates_pass_and_all_grains_share_formal_constants(self) -> None:
        for grain in ("r1", "region", "r0"):
            delivery = EVIDENCE_ROOT / grain / "delivery"
            selection = json.loads((delivery / "selection.json").read_text(encoding="utf-8"))
            report = json.loads(
                (delivery / "report" / "report.json").read_text(encoding="utf-8")
            )
            plan = json.loads((delivery / "plan.json").read_text(encoding="utf-8"))
            self.assertEqual(selection["validation_status"], "pass")
            self.assertEqual(selection["selected"] and len(selection["selected"]), 18)
            self.assertEqual(plan["learning_rate"], ab_protocol.GRAIN_LEARNING_RATES[grain])
            self.assertEqual(plan["epochs"], 150)
            self.assertEqual(plan["total_updates"], 18 * 150)
            self.assertEqual(report["claims"]["formal_conclusion_allowed"], True)
            r = ab_checks.recompute_delivery(delivery)
            self.assertTrue(r["passed"], f"{grain}: {r['reasons'][:3]}")


if __name__ == "__main__":
    unittest.main()
