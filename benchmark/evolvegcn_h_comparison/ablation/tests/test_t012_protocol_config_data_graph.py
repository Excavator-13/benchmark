"""T012 protocol/config, data alignment and graph audit tests (tasks 1.1-1.3)."""

from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from benchmark.evolvegcn_h_comparison import protocol as t008_protocol
from benchmark.evolvegcn_h_comparison.ablation import data as ab_data
from benchmark.evolvegcn_h_comparison.ablation import graphs as ab_graphs
from benchmark.evolvegcn_h_comparison.ablation import protocol as ab_protocol
from benchmark.evolvegcn_h_comparison.ablation import runner as ab_runner
from benchmark.evolvegcn_h_comparison.ablation import state as ab_state
from benchmark.evolvegcn_h_comparison.ablation.tests import fixtures as fx
from benchmark.multivariate_time_series.tests import t007_fixtures as t007f


class ProtocolAndConfigTests(unittest.TestCase):
    def test_frozen_matrix_for_all_grains(self) -> None:
        for grain in ("r0", "region", "r1"):
            specs = ab_protocol.trajectory_specs(grain)
            self.assertEqual(len(specs), 18)
            self.assertEqual(sum(1 for s in specs if s.repeat_role == "a"), 15)
            self.assertEqual(sum(1 for s in specs if s.repeat_role == "b"), 3)
            self.assertEqual(
                [s.trajectory_id for s in specs if s.is_sampled],
                ["a-s0-A", "a-s0-B", "a-s0-C0"],
            )
            self.assertTrue(all(s.learning_rate == ab_protocol.GRAIN_LEARNING_RATES[grain] for s in specs))
            self.assertTrue(all(s.epochs == 500 for s in specs))
            plan = ab_protocol.plan_payload(
                ab_protocol.AblationConfig.from_payload(
                    {
                        "schema_version": 1,
                        "scientific_version": ab_protocol.SCIENTIFIC_VERSION,
                        "grain": grain,
                        "purpose": "formal",
                        "device": "cpu",
                        "output_root": str(Path(t008_protocol.__file__).parents[2] / "research" / "runs" / f"t012-{grain}-test"),
                        "published_inputs": True,
                    }
                )
            )
            ab_protocol.assert_formal_plan(plan)
            self.assertEqual(plan["total_updates"], 9000)
            self.assertEqual(plan["tail_start_epoch"], 400)
            self.assertEqual(plan["tail_end_epoch"], 500)
            self.assertEqual(sorted(set(s["graph_seed"] for s in plan["trajectories"] if s["branch"] == "C")), [0, 1, 2])
            ab_protocol.assert_formal_plan(plan)
        self.assertEqual(ab_protocol.GRAIN_LEARNING_RATES, {"r0": 0.003, "region": 0.01, "r1": 0.01})

    def test_config_rejects_frozen_overrides_and_wrong_namespace(self) -> None:
        base = {
            "schema_version": 1,
            "scientific_version": ab_protocol.SCIENTIFIC_VERSION,
            "grain": "r0",
            "purpose": "fixture",
            "device": "cpu",
            "output_root": "scratch/t012-config-test",
            "epochs": 12,
            "sample_epochs": 10,
        }
        for field, value in (
            ("learning_rate", 0.01),
            ("matrix", []),
            ("tail_start_epoch", 1),
            ("seeds", [0]),
            ("grad_clip", 2.0),
            ("epochs", 501),
        ):
            payload = dict(base)
            payload[field] = value
            with self.assertRaises(ab_protocol.T012Error, msg=field):
                ab_protocol.AblationConfig.from_payload(payload, base_dir=Path.cwd())
        formal_bad_epochs = dict(base, purpose="formal", published_inputs=True, epochs=400)
        with self.assertRaises(ab_protocol.T012Error):
            ab_protocol.AblationConfig.from_payload(formal_bad_epochs, base_dir=Path.cwd())
        formal_bad_sample = dict(base, purpose="formal", published_inputs=True, sample_epochs=3)
        with self.assertRaises(ab_protocol.T012Error):
            ab_protocol.AblationConfig.from_payload(formal_bad_sample, base_dir=Path.cwd())
        repo = Path(t008_protocol.__file__).resolve().parents[2]
        with self.assertRaises(ab_protocol.T012Error):
            ab_protocol.AblationConfig.from_payload(
                dict(base, output_root=str(repo / "research" / "runs" / "t012-fixture-bad")),
                base_dir=Path.cwd(),
            )
        with self.assertRaises(ab_protocol.T012Error):
            ab_protocol.AblationConfig.from_payload(
                dict(base, output_root=str(repo / "scratch" / "formal-bad"), purpose="formal", published_inputs=True, epochs=500, sample_epochs=10),
                base_dir=Path.cwd(),
            )

    def test_t008_config_checkpoint_and_delivery_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            cfg = ab_protocol.AblationConfig.from_payload(
                {
                    "schema_version": 1,
                    "scientific_version": ab_protocol.SCIENTIFIC_VERSION,
                    "grain": "r0",
                    "purpose": "fixture",
                    "device": "cpu",
                    "output_root": str(tmp / "delivery"),
                    "epochs": 12,
                    "sample_epochs": 10,
                },
                base_dir=tmp,
            )
            # An existing delivery root whose config claims T008 is rejected.
            (tmp / "delivery").mkdir()
            (tmp / "delivery" / "config.json").write_text(
                json.dumps({"scientific_version": t008_protocol.SCIENTIFIC_VERSION}), encoding="utf-8"
            )
            with self.assertRaises(ab_protocol.T012Error):
                ab_runner._ensure_config_binding(cfg)

            import torch

            ckpt = tmp / "t008_best.pt"
            torch.save(
                {
                    "artifact_format_version": 2,
                    "scientific_version": t008_protocol.SCIENTIFIC_VERSION,
                    "kind": "best",
                    "config": {},
                    "model_state": {"x": torch.zeros(1)},
                },
                ckpt,
            )
            with self.assertRaises(ab_state.CheckpointError):
                ab_state.load_checkpoint(ckpt)


class DataAndGraphTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_reordered_rows_cross_context_duplicate_skills_and_float64_rms(self) -> None:
        fixture = fx.build_ablation_fixture(
            self.tmp / "fx", grain="region", contexts=(0, 1), skills_per_ctx=8, reorder_rows=True
        )
        from benchmark.multivariate_time_series.published_graph_comparison import data as t007_data

        t007_data.TEST_ACCESS.reset()
        bundle = ab_data.load_fit_bundle("region", demand_path=fixture["demand"])
        self.assertTrue(np.array_equal(bundle.arrays.node_keys, np.asarray(fixture["keys"], dtype=np.int64)))
        # Same skill id occurs in both contexts and stays in canonical key order.
        self.assertEqual(
            [tuple(v) for v in bundle.arrays.node_keys.tolist()[:3]], [(0, 0), (0, 1), (0, 2)]
        )
        signal = np.asarray(fixture["signal"], dtype=np.float64)
        self.assertTrue(np.allclose(bundle.arrays.train_inputs[0], signal[:, 0:6]))
        self.assertTrue(np.allclose(bundle.arrays.train_targets[0], signal[:, 6:9]))
        self.assertTrue(np.allclose(bundle.arrays.validation_inputs[0], signal[:, 21:27]))
        self.assertTrue(np.allclose(bundle.arrays.validation_targets[0], signal[:, 27:30]))
        self.assertEqual(bundle.arrays.train_inputs.shape, (19, 16, 6))
        self.assertEqual(bundle.arrays.validation_inputs.shape, (1, 16, 6))
        expected_rms = max(1.0, float(np.sqrt(np.sum(signal[:, :27] ** 2, dtype=np.float64) / (16 * 27))))
        self.assertAlmostEqual(float(bundle.training_rms["scale"]), expected_rms, places=12)
        self.assertEqual(bundle.training_rms["elements"], 16 * 27)
        self.assertEqual(bundle.training_rms["months"], list(t007_data.p01.TRAIN_OBSERVATION_MONTHS))
        self.assertEqual(bundle.arrays.preprocessing_values.dtype, np.float64)
        # Fit loader decoded only the 30 fit months and never touched the test period.
        self.assertEqual(t007_data.TEST_ACCESS.blocked_attempts, [])
        decoded = [entry for entry in t007_data.TEST_ACCESS.decode_log if entry.get("stage") == "fit"]
        self.assertTrue(decoded)
        self.assertTrue(all(not entry.get("test_months_decoded") for entry in decoded))
        with self.assertRaises(t007_data.TestAccessError):
            ab_data.load_report_bundle("region", demand_path=fixture["demand"])
        t007_data.TEST_ACCESS.reset()
        t007_data.TEST_ACCESS.arm("test-report")
        report = ab_data.load_report_bundle("region", demand_path=fixture["demand"])
        self.assertEqual(tuple(report.report_arrays.starts), (24, 25, 26, 27))
        self.assertTrue(np.allclose(report.report_arrays.test_inputs[0], signal[:, 24:30]))
        self.assertTrue(np.allclose(report.report_arrays.test_targets[0], signal[:, 30:33]))
        ab_data.verify_report_identity(bundle.identity, report.identity)
        t007_data.TEST_ACCESS.reset()

    def test_graph_branches_loops_degree_empty_context_distinctness_and_reuse(self) -> None:
        fixture = fx.build_ablation_fixture(
            self.tmp / "fx", grain="region", contexts=(0, 1), skills_per_ctx=8, edges_contexts=(0,)
        )
        bundle = ab_data.load_fit_bundle("region", demand_path=fixture["demand"])
        graph = ab_graphs.build_graph_bundle(
            "region",
            bundle.arrays,
            graph_path=fixture["graph"],
            coverage_path=fixture["coverage"],
            published=False,
        )
        n = int(bundle.arrays.node_count)
        self.assertEqual(set(graph.graphs), {"A", "B", "C0", "C1", "C2"})
        self.assertTrue(np.array_equal(graph.coverage, graph.published.coverage))
        for label, exec_graph in graph.graphs.items():
            edges = np.asarray(exec_graph.exec_edges)
            loops = edges[edges[:, 0] == edges[:, 1]]
            self.assertEqual(loops.shape[0], n, label)
            self.assertTrue(np.array_equal(np.sort(loops[:, 0]), np.arange(n)))
            self.assertTrue(np.array_equal(exec_graph.has_nonself_neighbor, graph.coverage))
        a_edges = graph.graphs["A"].exec_edges
        self.assertTrue(np.all(a_edges[:, 0] == a_edges[:, 1]))
        b_nonself = graph.audits["B"]["nonself"]
        self.assertEqual(b_nonself["edge_count"], len(fixture["edges"]))
        b_in = np.asarray(b_nonself["in_degree"])
        b_out = np.asarray(b_nonself["out_degree"])
        c_hashes = []
        for seed in (0, 1, 2):
            audit = graph.audits[f"C{seed}"]
            self.assertTrue(np.array_equal(np.asarray(audit["nonself"]["in_degree"]), b_in))
            self.assertTrue(np.array_equal(np.asarray(audit["nonself"]["out_degree"]), b_out))
            self.assertEqual(audit["nonself"]["edge_count"], b_nonself["edge_count"])
            self.assertGreater(
                sum(int(c.get("attempts", 0)) for c in audit["audit"]["shuffle"]["contexts"]), 0
            )
            self.assertTrue(audit["audit"]["shuffle"]["contexts"])
            c_hashes.append(audit["nonself"]["edges_sha256"])
        self.assertEqual(len(set(c_hashes)), 3)
        self.assertNotIn(b_nonself["edges_sha256"], c_hashes)
        # Empty context stays empty and isolated nodes keep their loop.
        empty_ctx = [c for c in graph.audits["B"]["audit"]["contexts"] if c["empty"]]
        self.assertTrue(empty_ctx)
        self.assertEqual(empty_ctx[0]["context"], 1)
        isolated = np.where((b_in == 0) & (b_out == 0))[0]
        self.assertGreater(isolated.size, 0)
        for index in isolated.tolist():
            self.assertIn([index, index], graph.graphs["B"].exec_edges.tolist())
        # Rebuilding gives byte-identical bindings: the graph is reused across trajectories.
        again = ab_graphs.build_graph_bundle(
            "region",
            bundle.arrays,
            graph_path=fixture["graph"],
            coverage_path=fixture["coverage"],
            published=False,
        )
        self.assertEqual(again.bindings, graph.bindings)

    def test_graph_audit_rejection_paths(self) -> None:
        fixture = fx.build_ablation_fixture(
            self.tmp / "fx", grain="region", contexts=(0, 1), skills_per_ctx=8
        )
        bundle = ab_data.load_fit_bundle("region", demand_path=fixture["demand"])
        # cross-context edge
        with self.assertRaises(ab_graphs.GraphAuditError):
            ab_graphs._validate_nonself(
                np.array([[0, 8]], dtype=np.int64), bundle.arrays.node_keys, label="cross"
            )
        # self-loop / unsorted nonself
        with self.assertRaises(ab_graphs.GraphAuditError):
            ab_graphs._validate_nonself(np.array([[0, 0]]), bundle.arrays.node_keys, label="loop")
        with self.assertRaises(ab_graphs.GraphAuditError):
            ab_graphs._validate_nonself(
                np.array([[2, 3], [0, 1]]), bundle.arrays.node_keys, label="order"
            )

        real_edges = np.asarray(fixture["edges"], dtype=np.int64)

        def _raise(*args, **kwargs):
            raise RuntimeError("shuffle exploded")

        with mock.patch.object(
            ab_graphs.t007_graph, "build_shuffled_control", side_effect=_raise
        ):
            with self.assertRaises(ab_graphs.GraphAuditError) as ctx:
                ab_graphs.build_graph_bundle(
                    "region",
                    bundle.arrays,
                    graph_path=fixture["graph"],
                    coverage_path=fixture["coverage"],
                    published=False,
                )
            self.assertIn("shuffle exploded", str(ctx.exception))

        def _unchanged(graph, seed, **kwargs):
            return SimpleNamespace(
                edges=real_edges.copy(),
                audit={
                    "source_edges_unchanged": True,
                    "contexts": [],
                    "totals": {},
                    "algorithm": "dds-v2",
                    "algorithm_version": "dds-v2",
                },
                graph_seed=int(seed),
            )

        with mock.patch.object(
            ab_graphs.t007_graph, "build_shuffled_control", side_effect=_unchanged
        ):
            with self.assertRaises(ab_graphs.GraphAuditError):
                ab_graphs.build_graph_bundle(
                    "region",
                    bundle.arrays,
                    graph_path=fixture["graph"],
                    coverage_path=fixture["coverage"],
                    published=False,
                )

        # degree-breaking control (same edge count, different degree sequence)
        def _break_degree(graph, seed, **kwargs):
            from benchmark.multivariate_time_series.published_graph_comparison import graph as t7g

            control = t7g.build_shuffled_control(graph, int(seed), **kwargs)
            if int(seed) == 0:
                edges = np.asarray(control.edges).copy()
                keys = np.asarray(bundle.arrays.node_keys)
                ctx = keys[edges[0, 0], 0]
                nodes = np.where(keys[:, 0] == ctx)[0]
                lookup = set(map(tuple, edges.tolist()))
                for u in nodes.tolist():
                    for v in nodes.tolist():
                        if u != v and (u, v) not in lookup:
                            edges[0] = [u, v]
                            break
                    else:
                        continue
                    break
                edges = np.asarray(sorted(map(tuple, edges.tolist())), dtype=np.int64)
                control.edges = edges
            return control

        with mock.patch.object(
            ab_graphs.t007_graph, "build_shuffled_control", side_effect=_break_degree
        ):
            with self.assertRaises(ab_graphs.GraphAuditError):
                ab_graphs.build_graph_bundle(
                    "region",
                    bundle.arrays,
                    graph_path=fixture["graph"],
                    coverage_path=fixture["coverage"],
                    published=False,
                )

        # wrong coverage source digest is rejected by the T007 loader
        bad_cov = self.tmp / "bad_coverage.npz"
        with np.load(fixture["coverage"], allow_pickle=False) as loaded:
            mask = np.array(loaded["mask"])
            keys = np.array(loaded["node_keys"])
            meta = json.loads(str(loaded["metadata"][0]))
        meta["provenance"]["source_sha256"] = "0" * 64
        with open(bad_cov, "wb") as handle:
            np.savez(
                handle,
                mask=mask,
                node_keys=keys,
                metadata=np.array([json.dumps(meta)]),
            )
        with self.assertRaises(Exception):
            ab_graphs.build_graph_bundle(
                "region",
                bundle.arrays,
                graph_path=fixture["graph"],
                coverage_path=bad_cov,
                published=False,
            )

    def test_preflight_graph_failure_records_pause(self) -> None:
        fixture = fx.build_ablation_fixture(self.tmp / "fx", grain="region", contexts=(0, 1))
        bad_cov = self.tmp / "bad_coverage.npz"
        with np.load(fixture["coverage"], allow_pickle=False) as loaded:
            mask = np.array(loaded["mask"])
            keys = np.array(loaded["node_keys"])
            meta = json.loads(str(loaded["metadata"][0]))
        meta["provenance"]["source_sha256"] = "f" * 64
        with open(bad_cov, "wb") as handle:
            np.savez(handle, mask=mask, node_keys=keys, metadata=np.array([json.dumps(meta)]))
        payload = fx.make_config_payload(
            dict(fixture, coverage=bad_cov),
            output_root=self.tmp / "delivery",
            grain="region",
            epochs=6,
            sample_epochs=5,
        )
        cfg = ab_protocol.AblationConfig.from_payload(payload, base_dir=self.tmp)
        with self.assertRaises(ab_protocol.T012Paused) as ctx:
            ab_runner.run_preflight(cfg)
        self.assertEqual(ctx.exception.reason, "graph_audit_failed")
        pause = json.loads(
            (self.tmp / "delivery" / "pauses" / "latest.json").read_text(encoding="utf-8")
        )
        self.assertEqual(pause["reason"], "graph_audit_failed")
        self.assertIn("error", pause["detail"])


if __name__ == "__main__":
    unittest.main()
