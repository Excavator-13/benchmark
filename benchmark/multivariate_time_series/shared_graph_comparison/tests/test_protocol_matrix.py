"""Frozen T010 condition matrix, config rejection and task-local source scope."""

from __future__ import annotations

import dataclasses
import unittest

from benchmark.multivariate_time_series.shared_graph_comparison import protocol


class ConditionMatrixTests(unittest.TestCase):
    def test_exact_48_condition_matrix_and_sample_axes(self) -> None:
        matrix = protocol.condition_matrix()
        counts = protocol.condition_counts()
        self.assertEqual(len(matrix), 48)
        self.assertEqual(counts, {
            "total": 48,
            "main_a": 24,
            "repeat_b": 24,
            "cosine_a": 6,
            "cosine_b": 6,
            "shuffled_a": 18,
            "shuffled_b": 18,
        })
        cosine = [item for item in matrix if item.method == protocol.METHOD_COSINE]
        shuffled = [item for item in matrix if item.method == protocol.METHOD_SHUFFLED_COSINE]
        self.assertEqual(len(cosine), 12)
        self.assertEqual(len(shuffled), 36)
        self.assertEqual({item.alpha for item in matrix}, {0.5, 1.0})
        self.assertEqual({item.model_seed for item in matrix}, {0, 1, 2})
        self.assertEqual({item.graph_seed for item in shuffled}, {0, 1, 2})
        self.assertTrue(all(item.graph_seed is None for item in cosine))
        self.assertEqual(len({item.condition_id() for item in matrix}), 48)
        self.assertEqual(len({item.slug() for item in matrix}), 48)
        self.assertEqual(
            len({item.npz_key() for item in matrix}), 48
        )

    def test_two_cost_samples_are_exact_seed_zero_alpha_one_a(self) -> None:
        samples = protocol.sample_conditions()
        self.assertEqual(len(samples), 2)
        self.assertEqual(
            [(item.method, item.graph_seed, item.model_seed, item.alpha, item.repeat)
             for item in samples],
            [
                (protocol.METHOD_COSINE, None, 0, 1.0, "a"),
                (protocol.METHOD_SHUFFLED_COSINE, 0, 0, 1.0, "a"),
            ],
        )
        matrix_ids = {item.condition_id() for item in protocol.condition_matrix()}
        self.assertTrue(all(item.condition_id() in matrix_ids for item in samples))

    def test_a_b_pairs_share_identity_except_repeat(self) -> None:
        lookup = {
            item.slug(): item for item in protocol.condition_matrix()
        }
        for item in protocol.condition_matrix():
            if item.repeat != "a":
                continue
            other = lookup[item.slug()[:-1] + "b"]
            left = item.identity_payload()
            right = other.identity_payload()
            left.pop("repeat")
            right.pop("repeat")
            self.assertEqual(left, right)
            self.assertEqual(item.predict_key(), other.predict_key())
            self.assertTrue(other.npz_key().startswith("repeat-b-"))

    def test_epoch_update_parameter_and_model_detail_are_fixed(self) -> None:
        self.assertEqual(protocol.EPOCHS, 400)
        self.assertEqual(protocol.UPDATES_PER_EPOCH, 19)
        self.assertEqual(protocol.UPDATES, 7600)
        self.assertEqual(protocol.PARAMETER_COUNT, 3459)
        self.assertEqual(protocol.INPUT_LENGTH, 6)
        self.assertEqual(protocol.HORIZON, 3)
        self.assertEqual(protocol.TRAIN_STARTS, tuple(range(19)))
        self.assertEqual(protocol.VALIDATION_STARTS, (21,))
        self.assertEqual(protocol.TEST_STARTS, (24, 25, 26, 27))
        for item in protocol.condition_matrix():
            self.assertEqual(item.epochs, 400)
            self.assertEqual(item.updates, 7600)
        self.assertEqual(protocol.condition_by_id(protocol.condition_matrix()[13].condition_id()),
                         protocol.condition_matrix()[13])

    def test_rejects_other_datasets_methods_alphas_and_seeds(self) -> None:
        with self.assertRaises(protocol.ProtocolError):
            protocol.condition_matrix("region")
        cases = [
            lambda: protocol.Condition("cosine", 0.5, 0, "a", 0).validate(),
            lambda: protocol.Condition("shuffled_cosine", 0.5, 0, "a", None).validate(),
            lambda: protocol.Condition("cosine", 0.25, 0, "a").validate(),
            lambda: protocol.Condition("shuffled_cosine", 0.5, 0, "a", 3).validate(),
            lambda: protocol.Condition("cosine", 0.5, True, "a").validate(),
            lambda: protocol.Condition("cosine", 0.5, 0, "c").validate(),
            lambda: protocol.Condition("cosine", 0.5, 0, "a", dataset="r1").validate(),
        ]
        for case in cases:
            with self.assertRaises(protocol.ProtocolError):
                case()
        with self.assertRaises(protocol.ProtocolError):
            protocol.condition_by_id("0" * 64)


class FormalConfigTests(unittest.TestCase):
    def test_default_formal_config_passes(self) -> None:
        config = protocol.FormalConfig()
        self.assertEqual(config.validate(), config)
        self.assertEqual(protocol.FORMAL_CONFIG["dataset"], "r0")
        self.assertEqual(protocol.FORMAL_CONFIG["model"], "GRU")
        self.assertEqual(protocol.FORMAL_CONFIG["hidden_size"], 32)
        self.assertEqual(protocol.FORMAL_CONFIG["epochs"], 400)
        self.assertEqual(protocol.FORMAL_CONFIG["updates"], 7600)
        self.assertFalse(protocol.FORMAL_CONFIG["amp"])
        self.assertFalse(protocol.FORMAL_CONFIG["tf32"])

    def test_rejects_changed_formal_scientific_fields(self) -> None:
        for changes in (
            {"dataset": "region"},
            {"model": "LSTM"},
            {"precision": "bf16"},
            {"amp": True},
            {"tf32": True},
            {"epochs": 399},
            {"updates": 7599},
            {"hidden_size": 64},
            {"learning_rate": 0.01},
            {"device": "cpu"},
            {"node_chunk": 1024},
            {"model_seeds": (0, 1)},
            {"alphas": (1.0,)},
        ):
            with self.subTest(changes=changes):
                bad = dataclasses.replace(protocol.FormalConfig(), **changes)
                with self.assertRaises(protocol.ProtocolError):
                    bad.validate()

    def test_rejects_historical_checkpoint_parent_and_unknown_setting(self) -> None:
        with self.assertRaises(protocol.ProtocolError):
            protocol.FormalConfig.from_mapping({"historical_parent": "last.pt"})
        with self.assertRaises(protocol.ProtocolError):
            protocol.FormalConfig.from_mapping({"dataset": "r1"})
        self.assertEqual(
            protocol.FormalConfig.from_mapping(protocol.FormalConfig().as_dict()),
            protocol.FormalConfig(),
        )


class SourceBindingTests(unittest.TestCase):
    def test_protocol_documents_match_all_frozen_hashes(self) -> None:
        identities = protocol.protocol_document_identities()
        self.assertEqual(len(identities), 4)
        self.assertEqual(
            {item["path"] for item in identities},
            set(protocol.PROTOCOL_DOCUMENT_SHA256),
        )
        for item in identities:
            self.assertEqual(item["sha256"], protocol.PROTOCOL_DOCUMENT_SHA256[item["path"]])
        payload = protocol.protocol_identity_payload()
        self.assertEqual(payload["scientific_version"], "P2-shared-graph-L6-H3-v1")
        self.assertNotIn("T013", protocol.canonical_json(payload))
        self.assertEqual(protocol.protocol_content_sha256(), protocol.content_sha256(payload))

    def test_source_inventory_only_lives_in_t010_package(self) -> None:
        files = protocol.source_inventory()
        self.assertGreater(len(files), 5)
        for item in files:
            self.assertTrue(item["path"].startswith(protocol.PACKAGE_RELATIVE + "/"), item)
        with_tests = protocol.package_inventory(include_tests=True)
        self.assertGreater(len(with_tests), len(files))
        test_paths = [item["path"] for item in with_tests if "/tests/" in item["path"]]
        self.assertTrue(test_paths)
        self.assertTrue(any("test_protocol_matrix" in path for path in test_paths))
        self.assertEqual(protocol.source_inventory_id(), protocol.source_inventory_id())
        self.assertNotEqual(
            protocol.source_inventory_id(include_tests=True),
            protocol.source_inventory_id(include_tests=False),
        )
        with self.assertRaises(protocol.ProtocolError):
            protocol.assert_package_scope(
                ["benchmark/multivariate_time_series/shared_graph_comparison/protocol.py",
                 "benchmark/multivariate_time_series/published_graph_comparison/protocol.py"]
            )
        with self.assertRaises(protocol.ProtocolError):
            protocol.assert_package_scope(["benchmark/evolvegcn_h_comparison/ablation/state.py"])
        protocol.assert_package_scope([item["path"] for item in files])


if __name__ == "__main__":
    unittest.main()
