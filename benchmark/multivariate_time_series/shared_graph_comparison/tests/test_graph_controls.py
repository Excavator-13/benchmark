"""T009 frozen graph validation, skill-level shuffles and weighted index caches."""

from __future__ import annotations

import dataclasses
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from benchmark.multivariate_time_series.shared_graph_comparison import graph
from benchmark.multivariate_time_series.shared_graph_comparison import protocol
from benchmark.multivariate_time_series.shared_graph_comparison.tests import fixtures as fx


def _save_npy(path: Path, value: np.ndarray) -> None:
    with open(path, "wb") as handle:
        np.save(handle, value)


def _refresh_t009_manifest(root: Path) -> None:
    files = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.name != "artifacts-sha256.json":
            files[path.relative_to(root).as_posix()] = protocol.sha256_file(path)
    (root / "artifacts-sha256.json").write_text(
        json.dumps({"algorithm": "sha256", "files": files}, indent=2, sort_keys=True),
        encoding="utf-8",
    )


class FrozenGraphTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.temporary = tempfile.TemporaryDirectory(prefix="t010-graph-")
        cls.root = Path(cls.temporary.name) / "t009"
        cls.fixture = fx.build_t009_fixture(cls.root)
        cls.frozen = cls.fixture["frozen"]

    @classmethod
    def tearDownClass(cls) -> None:
        cls.temporary.cleanup()

    def test_loads_non_dense_skills_full_population_and_identity(self) -> None:
        frozen = self.frozen
        self.assertEqual(tuple(frozen.skills.tolist()), fx.FIXTURE_SKILLS)
        self.assertEqual(tuple(frozen.contexts.tolist()), fx.FIXTURE_CONTEXTS)
        self.assertEqual(frozen.node_count, len(fx.FIXTURE_SKILLS) * len(fx.FIXTURE_CONTEXTS))
        self.assertEqual(frozen.source.edge_count, len(fx.FIXTURE_EDGES))
        self.assertEqual(frozen.directed_edge_count, 2 * len(fx.FIXTURE_EDGES))
        self.assertEqual(frozen.edge_score.dtype, np.float64)
        self.assertEqual(frozen.target_skills.tolist(), frozen.skills.tolist())
        self.assertTrue(np.array_equal(
            frozen.target_keys,
            np.array([(c, s) for c in fx.FIXTURE_CONTEXTS for s in fx.FIXTURE_SKILLS]),
        ))
        self.assertEqual(frozen.identity["target_keys_sha256"], graph.t009_canonical_key_sha256(frozen.target_keys))
        self.assertEqual(frozen.identity["edge_index_sha256"], graph.t009_array_sha256(frozen.edge_index))
        self.assertEqual(frozen.identity["training_months"], list(protocol.TRAIN_OBSERVATION_MONTHS))
        self.assertEqual(frozen.identity["main_split_cutoff"], "2023-03")
        self.assertFalse(frozen.identity["formal"])
        self.assertEqual(len(frozen.skill_coverage()), len(fx.FIXTURE_SKILLS))
        self.assertEqual(int(frozen.skill_coverage().sum()), 16)

    def test_manifest_digest_expected_digest_and_graph_hash_mismatch_are_rejected(self) -> None:
        with self.assertRaises(graph.GraphError):
            graph.load_frozen_graph(
                self.root, formal=False, expected_manifest_sha256="0" * 64
            )
        with self.assertRaises(graph.GraphError):
            graph.load_frozen_graph(
                self.root, formal=False, expected_edge_index_sha256="0" * 64
            )
        with self.assertRaises(graph.GraphError):
            graph.load_frozen_graph(
                self.root, formal=False, expected_edge_score_sha256="0" * 64
            )
        with tempfile.TemporaryDirectory(prefix="t010-graph-badhash-") as temporary:
            root = Path(temporary) / "t009"
            shutil.copytree(self.root, root)
            hashes_path = root / "artifacts" / "candidates" / "cosine" / "graph-hashes.json"
            payload = json.loads(hashes_path.read_text())
            payload["payload"]["edge_index"] = "0" * 64
            hashes_path.write_text(json.dumps(payload), encoding="utf-8")
            _refresh_t009_manifest(root)
            with self.assertRaises(graph.GraphError):
                graph.load_frozen_graph(root, formal=False)

    def test_rejects_invalid_endpoints_self_loops_duplicates_weights_and_skills(self) -> None:
        base_edges = np.asarray(fx.FIXTURE_EDGES, dtype=np.int64)
        base_scores = np.asarray(fx.FIXTURE_SCORES, dtype=np.float64)
        mutations = [
            ("endpoint", "edge_index", np.concatenate([[[0, 999]], base_edges[1:]])),
            ("self-loop", "edge_index", np.concatenate([[[0, 0]], base_edges[1:]])),
            ("duplicate", "edge_index", np.concatenate([base_edges[:1], base_edges[:1], base_edges[2:]])),
            ("reversed", "edge_index", np.concatenate([[[1, 0]], base_edges[1:]])),
            ("zero-weight", "edge_score", np.array([0.0, *base_scores[1:]])),
            ("negative-weight", "edge_score", np.array([-0.1, *base_scores[1:]])),
            ("nan-weight", "edge_score", np.array([np.nan, *base_scores[1:]])),
            ("inf-weight", "edge_score", np.array([np.inf, *base_scores[1:]])),
            ("float32-weight", "edge_score", base_scores.astype(np.float32)),
        ]
        for name, member, replacement in mutations:
            with self.subTest(name=name):
                with tempfile.TemporaryDirectory(prefix="t010-graph-bad-") as temporary:
                    root = Path(temporary) / "t009"
                    shutil.copytree(self.root, root)
                    target = root / "artifacts" / "candidates" / "cosine" / f"{member}.npy"
                    _save_npy(target, replacement)
                    _refresh_t009_manifest(root)
                    with self.assertRaises(graph.GraphError):
                        graph.load_frozen_graph(root, formal=False)
        with tempfile.TemporaryDirectory(prefix="t010-graph-skill-") as temporary:
            root = Path(temporary) / "t009"
            shutil.copytree(self.root, root)
            target = root / "artifacts" / "targets" / "r0" / "skills.npy"
            _save_npy(target, np.asarray(fx.FIXTURE_SKILLS[:-1], dtype=np.int64))
            _refresh_t009_manifest(root)
            with self.assertRaises(graph.GraphError):
                graph.load_frozen_graph(root, formal=False)

    def test_duplicate_or_corrupt_graph_files_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory(prefix="t010-graph-corrupt-") as temporary:
            root = Path(temporary) / "t009"
            shutil.copytree(self.root, root)
            path = root / "artifacts" / "candidates" / "cosine" / "edge_score.npy"
            path.write_bytes(b"not a numpy array")
            _refresh_t009_manifest(root)
            with self.assertRaises(graph.GraphError):
                graph.load_frozen_graph(root, formal=False)


class ShuffleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.temporary = tempfile.TemporaryDirectory(prefix="t010-shuffle-")
        cls.root = Path(cls.temporary.name) / "t009"
        cls.fixture = fx.build_t009_fixture(cls.root)
        cls.source = cls.fixture["frozen"].source
        cls.edge_count = cls.source.edge_count
        cls.controls = graph.build_control_set(cls.source)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.temporary.cleanup()

    def test_all_three_controls_meet_exact_targets_and_invariants(self) -> None:
        self.assertEqual(len(self.controls.controls), 3)
        self.assertTrue(self.controls.audit["four_edge_sets_distinct"])
        self.assertEqual(len(self.controls.audit["pairwise_overlap"]), 6)
        self.assertEqual(self.controls.audit["status"], "pass")
        for control in self.controls.controls:
            with self.subTest(seed=control.seed):
                self.assertIn(control.seed, (0, 1, 2))
                self.assertEqual(control.audit["successes"], 10 * self.edge_count)
                self.assertLessEqual(control.audit["attempts"], 100 * self.edge_count)
                self.assertTrue(control.audit["degrees_equal"])
                self.assertTrue(control.audit["weight_multiset_equal"])
                self.assertTrue(control.audit["distinct_from_source"])
                self.assertEqual(control.audit["numpy_version"], np.__version__)
                self.assertEqual(control.audit["status"], "pass")
                self.assertTrue(np.array_equal(
                    np.sort(control.edge_score), np.sort(self.source.edge_score)
                ))
                self.assertGreater(control.audit["strength"]["changed_nodes"], 0)
                self.assertEqual(control.audit["overlap_with_source"]["overlap_fraction_of_left"],
                                 control.audit["overlap_with_source"]["intersection"] / self.edge_count)
                self.assertEqual(len(control.edge_index), self.edge_count)
        self.assertEqual(len({
            graph.t009_array_sha256(control.edge_index) for control in [self.source, *self.controls.controls]
        }), 4)

    def test_same_seed_regenerates_identical_arrays_and_audit(self) -> None:
        first = graph.shuffle_skill_graph(self.source, 0)
        second = graph.shuffle_skill_graph(self.source, 0)
        self.assertTrue(np.array_equal(first.edge_index, second.edge_index))
        self.assertTrue(np.array_equal(first.edge_score, second.edge_score))
        self.assertEqual(first.audit, second.audit)
        self.assertEqual(first.identity_id(), second.identity_id())

    def test_exhausted_or_impossible_shuffle_failure_writes_audit(self) -> None:
        tiny = graph.frozen_graph_from_arrays(
            [10, 20, 30], [(0, 1)], [0.5], contexts=[0]
        ).source
        with tempfile.TemporaryDirectory(prefix="t010-shuffle-fail-") as temporary:
            audit_path = Path(temporary) / "failed-audit.json"
            with self.assertRaises(graph.GraphShuffleError) as context:
                graph.shuffle_skill_graph(tiny, 0, audit_path=audit_path)
            self.assertEqual(context.exception.audit["status"], "fail")
            self.assertTrue(audit_path.is_file())
            saved = json.loads(audit_path.read_text())
            self.assertEqual(saved["status"], "fail")
            self.assertIn("exchange", saved["failure_reason"])
            self.assertEqual(saved["successes"], 0)

    def test_duplicate_control_set_is_rejected_and_audit_is_retained(self) -> None:
        duplicate = dataclasses.replace(self.controls.controls[0], seed=1)
        bad = (self.controls.controls[0], duplicate, self.controls.controls[2])
        with tempfile.TemporaryDirectory(prefix="t010-control-dupe-") as temporary:
            audit_path = Path(temporary) / "control-set-fail.json"
            with self.assertRaises(graph.ControlSetError) as context:
                graph.validate_control_set(self.source, bad, audit_path=audit_path)
            self.assertEqual(context.exception.audit["status"], "fail")
            saved = json.loads(audit_path.read_text())
            self.assertFalse(saved["four_edge_sets_distinct"])
            self.assertEqual(saved["status"], "fail")
            self.assertTrue(saved["problems"])

    def test_control_cache_is_generated_once_and_reused(self) -> None:
        with tempfile.TemporaryDirectory(prefix="t010-control-cache-") as temporary:
            cache = Path(temporary) / "controls"
            first = graph.build_control_set(self.source, cache_dir=cache)
            before = {
                path.name: (path.stat().st_mtime_ns, path.stat().st_size)
                for path in cache.iterdir()
                if path.is_file()
            }
            second = graph.build_control_set(self.source, cache_dir=cache)
            after = {
                path.name: (path.stat().st_mtime_ns, path.stat().st_size)
                for path in cache.iterdir()
                if path.is_file()
            }
            self.assertEqual(before, after)
            self.assertEqual(first.audit["audit_id"], second.audit["audit_id"])
            for left, right in zip(first.controls, second.controls):
                self.assertTrue(np.array_equal(left.edge_index, right.edge_index))
                self.assertTrue(np.array_equal(left.edge_score, right.edge_score))
            self.assertEqual(len(list(cache.glob("shuffled-g*.npz"))), 3)

    def test_insufficient_partial_cache_is_refused_not_regenerated(self) -> None:
        with tempfile.TemporaryDirectory(prefix="t010-control-partial-") as temporary:
            cache = Path(temporary) / "controls"
            graph.build_control_set(self.source, cache_dir=cache)
            (cache / "shuffled-g1.npz").unlink()
            with self.assertRaises(graph.ControlSetError):
                graph.build_control_set(self.source, cache_dir=cache)
            self.assertFalse((cache / "shuffled-g1.npz").exists())


class WeightedIndexTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.temporary = tempfile.TemporaryDirectory(prefix="t010-weighted-")
        cls.root = Path(cls.temporary.name) / "t009"
        cls.fixture = fx.build_t009_fixture(cls.root)
        cls.frozen = cls.fixture["frozen"]
        cls.controls = graph.build_control_set(cls.frozen.source)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.temporary.cleanup()

    def test_expansion_is_bidirectional_identical_per_context_and_complete(self) -> None:
        index = graph.build_weighted_index(self.frozen.source, target_keys=self.frozen.target_keys)
        contexts = len(fx.FIXTURE_CONTEXTS)
        skills = len(fx.FIXTURE_SKILLS)
        nodes = contexts * skills
        edges = len(fx.FIXTURE_EDGES)
        self.assertEqual(index.node_count, nodes)
        self.assertEqual(index.context_count, contexts)
        self.assertEqual(index.directed_edge_count, 2 * edges * contexts)
        self.assertTrue(np.array_equal(index.node_keys, self.frozen.target_keys))
        self.assertTrue(np.array_equal(index.contexts, np.asarray(fx.FIXTURE_CONTEXTS)))
        self.assertEqual(
            int((np.bincount(index.target, minlength=nodes) > 0).sum()),
            int(index.coverage.sum()),
        )
        order = np.lexsort((index.source, index.target))
        self.assertTrue(np.array_equal(order, np.arange(index.directed_edge_count)))
        self.assertTrue(np.array_equal(index.target // skills, index.source // skills))
        per_context = index.directed_edge_count // contexts
        coverage = index.coverage.reshape(contexts, skills)
        self.assertTrue(np.all(coverage == coverage[0]))
        expected_coverage = np.tile(self.frozen.skill_coverage(), contexts)
        self.assertTrue(np.array_equal(index.coverage, expected_coverage))
        for context_index in range(1, contexts):
            start = context_index * per_context
            self.assertTrue(np.array_equal(
                index.target[start:start + per_context] % skills,
                index.target[:per_context] % skills,
            ))
            self.assertTrue(np.array_equal(
                index.source[start:start + per_context] % skills,
                index.source[:per_context] % skills,
            ))
        self.assertIn(False, coverage[0].tolist())
        self.assertTrue(index.identity["contexts_identical"])
        self.assertTrue(index.identity["no_cross_context_edges"])
        self.assertTrue(index.identity["all_nodes_retained"])
        self.assertTrue(index.identity["node_count_is_contexts_times_skills"])
        self.assertEqual(index.identity["nodes"], nodes)

    def test_destination_normalization_is_float64_then_fp32(self) -> None:
        index = graph.build_weighted_index(self.frozen.source, target_keys=self.frozen.target_keys)
        nodes = index.node_count
        sums = np.bincount(index.target, weights=index.raw_weight, minlength=nodes).astype(np.float64)
        self.assertTrue(np.array_equal(sums, index.destination_weight_sum))
        self.assertTrue(np.array_equal(index.coverage, sums > 0))
        expected = index.raw_weight / sums[index.target]
        self.assertTrue(np.array_equal(expected, index.coefficient_unrounded))
        self.assertEqual(index.coefficient_unrounded.dtype, np.float64)
        self.assertEqual(index.coefficient.dtype, np.float32)
        self.assertTrue(np.array_equal(index.coefficient, expected.astype(np.float32)))
        sums_fp32 = np.bincount(
            index.target,
            weights=index.coefficient.astype(np.float64),
            minlength=nodes,
        )
        self.assertTrue(np.allclose(sums_fp32[index.coverage], 1.0, atol=1e-6, rtol=0.0))
        self.assertEqual(index.identity["coefficient_fp32_sha256"], graph.t009_array_sha256(index.coefficient))
        self.assertEqual(index.identity["coefficient_unrounded_sha256"], graph.t009_array_sha256(expected))
        self.assertEqual(index.identity["raw_weight_sha256"], graph.t009_array_sha256(index.raw_weight))
        # Each directed edge carries exactly one raw source weight; both
        # directions per context use the same score.
        expected_weights = np.sort(np.tile(
            np.concatenate([self.frozen.edge_score, self.frozen.edge_score]),
            len(fx.FIXTURE_CONTEXTS),
        ))
        self.assertTrue(np.array_equal(np.sort(index.raw_weight), expected_weights))

    def test_every_shuffled_control_maps_to_same_coverage_and_normalized_form(self) -> None:
        original = graph.build_weighted_index(self.frozen.source, target_keys=self.frozen.target_keys)
        for control in self.controls.controls:
            with self.subTest(seed=control.seed):
                index = graph.build_weighted_index(control, target_keys=self.frozen.target_keys)
                self.assertTrue(np.array_equal(index.coverage, original.coverage))
                self.assertEqual(index.directed_edge_count, original.directed_edge_count)
                self.assertTrue(index.identity["contexts_identical"])
                sums_fp32 = np.bincount(
                    index.target,
                    weights=index.coefficient.astype(np.float64),
                    minlength=index.node_count,
                )
                self.assertTrue(np.allclose(sums_fp32[index.coverage], 1.0, atol=1e-6))
                self.assertNotEqual(index.identity_id(), original.identity_id())

    def test_save_read_and_cache_reuse_do_not_regenerate_controls(self) -> None:
        with tempfile.TemporaryDirectory(prefix="t010-index-cache-") as temporary:
            cache = Path(temporary) / "graph"
            summary = graph.prepare_graph_cache(self.frozen, cache)
            self.assertEqual(set(summary["indexes"]), {
                "cosine", "shuffled_cosine-g0", "shuffled_cosine-g1", "shuffled_cosine-g2"
            })
            control_dir = cache / "controls"
            before_controls = {
                path.name: path.stat().st_mtime_ns
                for path in control_dir.iterdir()
                if path.is_file()
            }
            index_path = cache / "indexes" / "cosine.npz"
            before_index = index_path.stat().st_mtime_ns
            second = graph.prepare_graph_cache(self.frozen, cache)
            after_controls = {
                path.name: path.stat().st_mtime_ns
                for path in control_dir.iterdir()
                if path.is_file()
            }
            self.assertEqual(before_controls, after_controls)
            self.assertEqual(before_index, index_path.stat().st_mtime_ns)
            self.assertEqual(summary["indexes"], second["indexes"])
            self.assertTrue(second["three_controls_generated_once"])
            cached = graph.read_weighted_index(index_path)
            direct = graph.build_weighted_index(self.frozen.source, target_keys=self.frozen.target_keys)
            self.assertEqual(cached.identity_id(), direct.identity_id())
            for name in direct.as_arrays():
                self.assertTrue(np.array_equal(getattr(cached, name), getattr(direct, name)))
            with self.assertRaises(graph.GraphError):
                graph.read_weighted_index(index_path, expected_identity_id="0" * 64)

            index_path.write_bytes(b"tampered")
            with self.assertRaises(graph.GraphError):
                graph.read_weighted_index(index_path)


if __name__ == "__main__":
    unittest.main()
