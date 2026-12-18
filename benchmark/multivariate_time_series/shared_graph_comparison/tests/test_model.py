import unittest

import numpy as np
import torch

from benchmark.multivariate_time_series.published_graph_comparison import model as old
from .. import graph, model, protocol


class WeightedModelTests(unittest.TestCase):
    def index(self, weights):
        return graph.build_weighted_index(graph.frozen_graph_from_arrays(
            [10, 20, 30, 40], [[0, 1], [0, 2]], weights, contexts=[0, 1]
        ))

    def test_hand_computed_residual(self):
        index = self.index([1., 3.])
        hidden = torch.arange(8, dtype=torch.float32).unsqueeze(1)
        actual = model.fuse_hidden(hidden, 0.5, index, 'cpu')
        expected = hidden + 0.5 * torch.tensor([[1.75], [0], [0], [0], [5.75], [4], [4], [0]])
        torch.testing.assert_close(actual, expected, atol=1e-7, rtol=1e-6)
        self.assertIs(model.fuse_hidden(hidden, 0, index, 'cpu'), hidden)

    def test_unit_weight_and_self_reference(self):
        index = self.index([1., 1.])
        net = model.build_model(seed=0)
        reference = old.build_model(seed=0)
        self.assertEqual(model.parameter_report(net)['observed'], protocol.PARAMETER_COUNT)
        inputs = np.arange(48).reshape(8, 6) / 10
        kwargs = dict(scale=2., chunk=2, contexts=index.node_keys[:, 0])
        old_index = old.neighbor_index(np.column_stack((index.source, index.target)), 8)
        for alpha in (0., .5, 1.):
            actual = model.forward_window(net, inputs, alpha=alpha, index=index, **kwargs)
            expected = old.forward_window(reference, inputs, alpha=alpha, index=old_index, **kwargs)
            torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(
            model.forward_window(net, inputs, alpha=0., index=index, **kwargs),
            model.forward_window(net, inputs, alpha=0., index=None, **kwargs), atol=0, rtol=0)

    def test_cross_chunk_gradients(self):
        index = self.index([1., 3.])
        net = model.build_model(seed=1)
        reference = model.build_model(seed=1)
        inputs = np.arange(48).reshape(8, 6) / 10
        inputs[2] = 0
        labels = np.arange(24).reshape(8, 3) / 10
        actual = model.window_squared_error(net, inputs, labels, scale=2., alpha=1.,
            index=index, chunk=2, contexts=index.node_keys[:, 0], denominator=24)
        h = reference.encode(torch.tensor(inputs / 2, dtype=torch.float32).unsqueeze(-1))
        adjacency = torch.zeros(8, 8)
        adjacency[index.target, index.source] = torch.from_numpy(index.coefficient)
        expected = (reference.head(h + adjacency @ h) - torch.tensor(labels / 2, dtype=torch.float32)).square().mean()
        actual.backward()
        expected.backward()
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
        for a, b in zip(net.parameters(), reference.parameters()):
            torch.testing.assert_close(a.grad, b.grad, atol=1e-6, rtol=1e-5)
