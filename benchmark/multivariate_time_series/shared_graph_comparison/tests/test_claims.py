import unittest

import numpy as np

from .. import protocol, report, selection, historical


class ClaimTests(unittest.TestCase):
    def test_paired_thresholds(self):
        self.assertTrue(report.paired_benefit([99, 99, 100], [100, 100, 100])['pass'])
        self.assertFalse(report.paired_benefit([100, 100, 100], [100, 100, 100])['pass'])
        self.assertFalse(report.paired_benefit([101, 101, 101], [100, 100, 100])['pass'])
        result = report.paired_benefit([0, 0, 0], [0, 100, 100])
        self.assertIsNone(result['relative'][0])
        self.assertFalse(result['pass'])

    def test_hand_computed_group_claim(self):
        labels = np.zeros((4, 2, 3))
        predictions = {'LastValue': np.full_like(labels, 20), 'SharedRidge': np.full_like(labels, 20)}
        for condition in historical.historical_conditions():
            values = [10., 10.] if condition.method != 'published' else [10., 5.]
            predictions[condition.npz_key()] = np.broadcast_to(np.array(values)[None, :, None], labels.shape).copy()
        for condition in protocol.condition_matrix():
            values = [5., 10.] if condition.is_cosine else [10., 10.]
            predictions[condition.npz_key()] = np.broadcast_to(np.array(values)[None, :, None], labels.shape).copy()
        masks = {'first': np.array([True, False]), 'second': np.array([False, True])}
        result = report.summarize(predictions, labels, masks, .5)
        self.assertTrue(result['comparisons']['first']['pass'])
        self.assertFalse(result['comparisons']['second']['pass'])
        self.assertEqual(result['fusion_candidate_groups'], ['second'])

    def test_incomplete_matrix_rejected(self):
        with self.assertRaises(protocol.ProtocolError):
            selection.choose({})
