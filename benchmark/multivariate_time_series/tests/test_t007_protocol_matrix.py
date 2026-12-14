"""Frozen T007 condition matrix and protocol-identity guards."""

from __future__ import annotations

import unittest

from benchmark.multivariate_time_series.published_graph_comparison import protocol


class ConditionMatrixTests(unittest.TestCase):
    def test_each_granularity_has_the_frozen_54_trajectories(self) -> None:
        for dataset in protocol.DATASETS:
            matrix = protocol.condition_matrix(dataset)
            self.assertEqual(len(matrix), 54)
            self.assertEqual(sum(1 for item in matrix if item.repeat == "a"), 27)
            self.assertEqual(sum(1 for item in matrix if item.repeat == "b"), 27)
            self.assertEqual(len({item.condition_id() for item in matrix}), 54)

    def test_axes_are_the_protocol_axes(self) -> None:
        matrix = protocol.condition_matrix("r0")
        self.assertEqual(
            {item.alpha for item in matrix if item.method == protocol.METHOD_SELF},
            {0.0},
        )
        self.assertEqual(
            {item.alpha for item in matrix if item.method == protocol.METHOD_PUBLISHED},
            {0.5, 1.0},
        )
        self.assertEqual(
            {item.graph_seed for item in matrix if item.method == protocol.METHOD_SHUFFLED},
            {0, 1, 2},
        )
        self.assertEqual(
            len([item for item in matrix if item.method == protocol.METHOD_SHUFFLED]),
            36,
        )
        self.assertEqual(
            {item.model_seed for item in matrix}, {0, 1, 2}
        )

    def test_budget_and_update_counts(self) -> None:
        self.assertEqual(protocol.epochs_for("r0"), 400)
        self.assertEqual(protocol.updates_for("r0"), 7600)
        self.assertEqual(protocol.epochs_for("region"), 600)
        self.assertEqual(protocol.updates_for("region"), 11400)
        self.assertEqual(protocol.updates_for("r1"), 11400)
        for dataset in protocol.DATASETS:
            for condition in protocol.condition_matrix(dataset):
                self.assertEqual(condition.epochs, protocol.epochs_for(dataset))
                self.assertEqual(condition.updates, protocol.updates_for(dataset))

    def test_every_pair_shares_only_the_repeat_axis(self) -> None:
        matrix = protocol.condition_matrix("r0")
        lookup = {
            (item.method, item.alpha, item.model_seed, item.graph_seed, item.repeat): item
            for item in matrix
        }
        for item in matrix:
            if item.repeat != "a":
                continue
            b = lookup[(item.method, item.alpha, item.model_seed, item.graph_seed, "b")]
            self.assertNotEqual(item.slug(), b.slug())
            payload_a = dict(item.identity_payload())
            payload_b = dict(b.identity_payload())
            payload_a.pop("repeat")
            payload_b.pop("repeat")
            self.assertEqual(payload_a, payload_b)


class ConditionRejectionTests(unittest.TestCase):
    def test_reject_conditions_outside_the_protocol(self) -> None:
        cases = [
            lambda: protocol.Condition("r2", protocol.METHOD_SELF, 0.0, 0, "a"),
            lambda: protocol.Condition("r0", protocol.METHOD_SELF, 1.0, 0, "a"),
            lambda: protocol.Condition(
                "r0", protocol.METHOD_PUBLISHED, 1.0, 0, "a", graph_seed=0
            ),
            lambda: protocol.Condition("r0", protocol.METHOD_SHUFFLED, 1.0, 0, "a"),
            lambda: protocol.Condition(
                "r0", protocol.METHOD_SHUFFLED, 0.75, 0, "a", graph_seed=0
            ),
            lambda: protocol.Condition("r0", protocol.METHOD_SELF, 0.0, 3, "a"),
            lambda: protocol.Condition("r0", protocol.METHOD_SELF, 0.0, 0, "c"),
        ]
        for case in cases:
            with self.assertRaises(protocol.ProtocolError):
                case().validate()

    def test_bool_model_seed_is_not_an_integer_seed(self) -> None:
        with self.assertRaises(protocol.ProtocolError):
            protocol.Condition("r0", protocol.METHOD_SELF, 0.0, True, "a").validate()

    def test_condition_lookup_by_id(self) -> None:
        condition = protocol.condition_matrix("region")[17]
        found = protocol.condition_by_id("region", condition.condition_id())
        self.assertEqual(found, condition)
        with self.assertRaises(protocol.ProtocolError):
            protocol.condition_by_id("region", "0" * 64)


class DocumentIdentityTests(unittest.TestCase):
    def test_protocol_documents_are_present_and_hashed(self) -> None:
        identities = protocol.protocol_document_identities()
        self.assertEqual(len(identities), 3)
        self.assertEqual(
            identities[0]["path"], "research/phases/P02/t007-published-graph-protocol.md"
        )
        for entry in identities:
            self.assertEqual(len(entry["sha256"]), 64)
        payload = protocol.protocol_identity_payload()
        self.assertEqual(payload["scientific_version"], protocol.SCIENTIFIC_VERSION)

    def test_protocol_content_hash_is_stable(self) -> None:
        self.assertEqual(protocol.protocol_content_sha256(), protocol.protocol_content_sha256())


if __name__ == "__main__":
    unittest.main()
