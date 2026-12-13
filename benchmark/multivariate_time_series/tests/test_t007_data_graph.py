"""Stage-scoped data loading, published graph evidence and DDS v2 controls."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import t007_fixtures as fx
from benchmark.multivariate_time_series.published_graph_comparison import data as t007_data
from benchmark.multivariate_time_series.published_graph_comparison import graph as t007_graph
from benchmark.multivariate_time_series.published_graph_comparison import protocol
from benchmark.nograph_baseline import protocol as p01


class ProjectedFitLoadingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="t007-data-")
        self.root = Path(self.temporary.name)
        self.fixture = fx.build_fixture(self.root, nodes=8)
        t007_data.TEST_ACCESS.reset()

    def tearDown(self) -> None:
        t007_data.TEST_ACCESS.reset()
        self.temporary.cleanup()

    def test_fit_loader_decodes_only_months_through_validation(self) -> None:
        fit = t007_data.load_fit_arrays("r0", demand_path=self.fixture["demand"])
        self.assertEqual(
            list(fit.arrays.observation_months), list(protocol.FIT_OBSERVATION_MONTHS)
        )
        self.assertEqual(fit.arrays.observation_months[-1], "2023-06")
        decoded = t007_data.TEST_ACCESS.decode_log[-1]["decoded_columns"]
        for month in p01.MONTHS[protocol.FIT_OBSERVATION_MONTH_COUNT :]:
            self.assertNotIn(month, decoded)
        self.assertEqual(
            t007_data.TEST_ACCESS.decode_log[-1]["test_months_decoded"], []
        )
        fit.arrays.assert_no_test_labels()

    def test_windows_shapes_split_and_rms(self) -> None:
        fit = t007_data.load_fit_arrays("r0", demand_path=self.fixture["demand"])
        arrays = fit.arrays
        self.assertEqual(arrays.train_inputs.shape, (19, 8, 6))
        self.assertEqual(arrays.train_targets.shape, (19, 8, 3))
        self.assertEqual(arrays.validation_inputs.shape, (1, 8, 6))
        self.assertEqual(arrays.validation_targets.shape, (1, 8, 3))
        self.assertEqual(arrays.train_starts, tuple(range(19)))
        self.assertEqual(arrays.validation_starts, (21,))
        values = np.concatenate(
            [fit.arrays.preprocessing_values], axis=1
        )
        rms = t007_data.training_rms(values)
        manual = max(
            1.0,
            float(np.sqrt(np.sum(values[:, :27] ** 2) / (8 * 27))),
        )
        self.assertAlmostEqual(rms["scale"], manual, places=12)

    def test_canonical_order_follows_the_key_columns(self) -> None:
        keys = [(0, index) for index in range(8)]
        signal = fx.synthetic_signal(8, seed=3)
        order = [7, 0, 5, 2, 6, 1, 4, 3]
        shuffled_keys = [keys[index] for index in order]
        shuffled_signal = signal[order]
        path = fx.write_demand(self.root / "shuffled.parquet", "r0", shuffled_keys, shuffled_signal)
        fit = t007_data.load_fit_arrays("r0", demand_path=path)
        self.assertTrue(np.array_equal(fit.arrays.node_keys[:, 1], np.arange(8)))
        self.assertTrue(np.array_equal(fit.arrays.preprocessing_values, signal[:, :27]))

    def test_unarmed_report_access_is_blocked_and_logged(self) -> None:
        keys = np.asarray(self.fixture["keys"])
        signal = self.fixture["signal"]
        with self.assertRaises(t007_data.TestAccessError):
            t007_data.report_arrays_from_signal("r0", keys, signal, arm=False)
        self.assertEqual(len(t007_data.TEST_ACCESS.blocked_attempts), 1)
        self.assertIn("2023-07", t007_data.TEST_ACCESS.blocked_attempts[0]["months"])
        t007_data.TEST_ACCESS.arm("report")
        report = t007_data.report_arrays_from_signal("r0", keys, signal, arm=True)
        self.assertEqual(report.test_inputs.shape, (4, 8, 6))
        self.assertEqual(report.test_targets.shape, (4, 8, 3))
        self.assertEqual(report.starts, (24, 25, 26, 27))

    def test_masks_use_the_training_observation_range(self) -> None:
        fit = t007_data.load_fit_arrays("r0", demand_path=self.fixture["demand"])
        masks = t007_data.training_masks(
            np.concatenate([fit.arrays.preprocessing_values, fit.arrays.preprocessing_values[:, :3]], axis=1)
        )
        self.assertIn("activity_high", masks)
        self.assertIn("nonconstant_train27", masks)
        self.assertTrue(masks["nonzero_activity_train27"].shape == (8,))


class PublishedGraphEvidenceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="t007-graph-")
        self.root = Path(self.temporary.name)
        self.fixture = fx.build_fixture(self.root, nodes=8)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def _graph(self, **overrides):
        fit = t007_data.load_fit_arrays("r0", demand_path=self.fixture["demand"])
        return t007_graph.load_published_graph(
            "r0",
            fit.arrays.node_keys,
            graph_path=self.fixture["graph"],
            coverage_path=overrides.get("coverage", self.fixture["coverage"]),
            published=False,
        )

    def test_coverage_bits_match_the_computed_endpoint_mask(self) -> None:
        graph = self._graph()
        expected = fx.coverage_mask(self.fixture["keys"], self.fixture["edges"])
        self.assertTrue(np.array_equal(graph.coverage, expected))
        self.assertEqual(graph.covered_nodes, int(expected.sum()))
        self.assertEqual(graph.edge_count, 7)
        self.assertEqual(graph.audit["coverage_definition_id"], protocol.COVERAGE_DEFINITION_ID)

    def test_same_count_wrong_mask_is_rejected(self) -> None:
        fixture = fx.build_fixture(self.root / "wrong", nodes=10)
        correct = fx.coverage_mask(fixture["keys"], fixture["edges"])
        wrong = correct.copy()
        wrong[0] = False
        isolated = np.flatnonzero(~correct)
        self.assertTrue(isolated.size)
        wrong[int(isolated[0])] = True
        self.assertEqual(int(wrong.sum()), int(correct.sum()))
        coverage = fx.write_coverage(
            self.root / "wrong-mask.npz",
            "r0",
            fixture["keys"],
            fixture["edges"],
            graph_sha256=protocol.sha256_file(fixture["graph"]),
            graph_rows=len(fixture["rows"]),
            mask=wrong,
        )
        with self.assertRaises(t007_graph.GraphError):
            self._graph(coverage=coverage)

    def test_reordered_bundle_keys_are_rejected(self) -> None:
        keys = np.asarray(self.fixture["keys"], dtype=np.int64)
        reordered = keys[::-1].copy()
        definition = "ignored"
        metadata = {
            "dataset": "r0",
            "definition": definition,
            "definition_id": protocol.COVERAGE_DEFINITION_ID,
            "key_columns": ["r0_id", "skill_id"],
            "nodes": 8,
            "provenance": {
                "definition": definition,
                "node_keys_sha256": protocol.content_sha256(["not", "the", "keys"]),
                "source_sha256": protocol.sha256_file(self.fixture["graph"]),
                "directed_source_rows": 7,
                "self_loop_rows": 0,
            },
        }
        path = self.root / "reordered.npz"
        with open(path, "wb") as handle:
            np.savez(
                handle,
                mask=fx.coverage_mask(self.fixture["keys"], self.fixture["edges"]),
                node_keys=reordered,
                metadata=np.array([json.dumps(metadata)]),
            )
        with self.assertRaises(t007_graph.GraphError):
            self._graph(coverage=path)

    def test_wrong_source_hash_is_rejected(self) -> None:
        coverage = fx.write_coverage(
            self.root / "wrong-source.npz",
            "r0",
            self.fixture["keys"],
            self.fixture["edges"],
            graph_sha256="0" * 64,
            graph_rows=7,
        )
        with self.assertRaises(t007_graph.GraphError):
            self._graph(coverage=coverage)

    def test_r1_endpoints_map_row_and_col_ids_as_skills(self) -> None:
        fixture = fx.build_fixture(
            self.root / "r1",
            dataset="r1",
            nodes=6,
            edges=((1, 0), (2, 0), (3, 1), (4, 5)),
        )
        fit = t007_data.load_fit_arrays("r1", demand_path=fixture["demand"])
        graph = t007_graph.load_published_graph(
            "r1",
            fit.arrays.node_keys,
            graph_path=fixture["graph"],
            coverage_path=fixture["coverage"],
            published=False,
        )
        self.assertEqual(graph.node_count, 6)
        self.assertEqual(graph.edge_count, 4)
        self.assertTrue(
            np.array_equal(
                graph.coverage,
                fx.coverage_mask(fixture["keys"], fixture["edges"]),
            )
        )

    def test_graph_identity_ignores_the_bundle_path(self) -> None:
        first = self._graph()
        copied = self.root / "copied-coverage.npz"
        copied.write_bytes(Path(self.fixture["coverage"]).read_bytes())
        second = self._graph(coverage=copied)
        self.assertEqual(first.identity_payload(), second.identity_payload())


class ShuffleControlTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory(prefix="t007-shuffle-")
        self.root = Path(self.temporary.name)
        self.fixture = fx.build_fixture(self.root, nodes=8)
        fit = t007_data.load_fit_arrays("r0", demand_path=self.fixture["demand"])
        self.graph = t007_graph.load_published_graph(
            "r0",
            fit.arrays.node_keys,
            graph_path=self.fixture["graph"],
            coverage_path=self.fixture["coverage"],
            published=False,
        )

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_fixed_seed_rebuilds_the_same_control(self) -> None:
        first = t007_graph.build_shuffled_control(self.graph, 0)
        second = t007_graph.build_shuffled_control(self.graph, 0)
        self.assertTrue(np.array_equal(first.edges, second.edges))
        self.assertEqual(first.identity_id(), second.identity_id())

    def test_degree_preserved_and_edge_set_changed(self) -> None:
        source = self.graph.edges
        for seed in protocol.SHUFFLE_SEEDS:
            control = t007_graph.build_shuffled_control(self.graph, seed)
            self.assertEqual(control.edge_count, source.shape[0])
            for column in (0, 1):
                self.assertTrue(
                    np.array_equal(
                        np.bincount(source[:, column], minlength=8),
                        np.bincount(control.edges[:, column], minlength=8),
                    )
                )
            self.assertFalse(np.array_equal(control.edges, source))
            self.assertTrue(control.audit["totals"]["changed_edges"] > 0)
            self.assertTrue(
                all(entry["in_degree_preserved"] for entry in control.audit["contexts"])
            )

    def test_three_seeds_are_distinct(self) -> None:
        controls = [
            t007_graph.build_shuffled_control(self.graph, seed)
            for seed in protocol.SHUFFLE_SEEDS
        ]
        t007_graph.assert_distinct_controls(controls)
        self.assertEqual(len({control.identity_id() for control in controls}), 3)

    def test_cache_reuse_returns_the_same_identity(self) -> None:
        cache = self.root / "cache"
        first = t007_graph.build_shuffled_control(self.graph, 1, cache_dir=cache)
        second = t007_graph.build_shuffled_control(self.graph, 1, cache_dir=cache)
        self.assertEqual(first.identity_id(), second.identity_id())
        self.assertEqual(first.cache_path, second.cache_path)
        self.assertTrue(Path(first.cache_path).is_file())

    def test_cache_rejects_replayed_source_and_degree_changes(self) -> None:
        cache = self.root / "cache"
        control = t007_graph.build_shuffled_control(self.graph, 1, cache_dir=cache)
        changed_degrees = control.edges.copy()
        source, target = changed_degrees[0]
        occupied = set(map(tuple, changed_degrees))
        changed_degrees[0, 1] = next(
            node for node in range(self.graph.node_count)
            if node != source and node != target and (source, node) not in occupied
        )
        order = np.lexsort((changed_degrees[:, 1], changed_degrees[:, 0]))
        for edges in (control.source_edges, changed_degrees[order]):
            audit = dict(control.audit, result_edges_sha256=t007_graph.edge_set_sha256(edges))
            np.savez(control.cache_path, edges=edges, audit=[json.dumps(audit)])
            with self.assertRaises(t007_graph.ControlError):
                t007_graph.build_shuffled_control(self.graph, 1, cache_dir=cache)

    def test_duplicate_control_edge_sets_are_rejected(self) -> None:
        control = t007_graph.build_shuffled_control(self.graph, 0)
        clone = t007_graph.ShuffledControl(
            dataset=control.dataset,
            graph_seed=1,
            source_edges=control.source_edges,
            edges=control.edges.copy(),
            audit=control.audit,
        )
        with self.assertRaises(t007_graph.ControlError):
            t007_graph.assert_distinct_controls([control, clone])

    def test_control_identity_is_shared_across_alpha_seed_and_repeat(self) -> None:
        control = t007_graph.build_shuffled_control(self.graph, 2)
        conditions = [
            protocol.Condition("r0", protocol.METHOD_SHUFFLED, alpha, seed, repeat, 2)
            for alpha in protocol.FUSION_ALPHAS
            for seed in protocol.MODEL_SEEDS
            for repeat in protocol.REPEAT_ROLES
        ]
        self.assertEqual(len(conditions), 12)
        self.assertEqual(len({control.identity_id() for _ in conditions}), 1)


if __name__ == "__main__":
    unittest.main()
