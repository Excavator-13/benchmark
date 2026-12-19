import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from .. import engine, graph, protocol
from . import fixtures


class EngineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.fit = fixtures.fixture_data(root / 'demand.parquet')['fit']
        self.index = graph.build_weighted_index(fixtures.build_t009_fixture(root / 't009')['frozen'])
        self.settings = engine.FitSettings('fixture', 'cpu', 2, 8)

    def trajectory(self):
        return engine.Trajectory(self.fit, protocol.sample_conditions()[0], self.index, self.settings)

    def test_independent_initializations(self):
        digests = {}
        for condition in protocol.condition_matrix():
            run = engine.Trajectory(self.fit, condition, self.index, self.settings)
            digests.setdefault(condition.model_seed, []).append(run.initial_digest)
            self.assertEqual(len(run.optimizer.state), 0)
        for values in digests.values():
            self.assertEqual(len(values), 16)
            self.assertEqual(len(set(values)), 1)
        self.assertEqual(len({values[0] for values in digests.values()}), 3)

    def test_window_updates_and_diagnostics(self):
        run = self.trajectory()
        with patch.object(run.optimizer, 'step', wraps=run.optimizer.step) as step:
            run.run()
            self.assertEqual(step.call_count, 38)
        self.assertEqual(engine.validate_history(run.history, run.updates, 2)['epoch'], run.best['epoch'])
        self.assertEqual(run.selected_diagnostics()['completed_epochs'], 2)
        path = Path(self.temp.name) / 'diagnostics.json'
        saved = run.save_diagnostics(path)
        self.assertEqual(saved['best_epoch'], run.best['epoch'])
        self.assertTrue(path.is_file())
        self.assertTrue(all(torch.isfinite(p).all() for p in run.model.parameters()))
        with self.assertRaises(protocol.ProtocolError):
            engine.validate_history(run.history, run.updates[:-1], 2)

    def test_interrupted_epoch_and_invalid_formal_budget(self):
        run = self.trajectory()
        checks = []
        def stop():
            checks.append(1)
            if len(checks) > 25:
                raise RuntimeError('interrupted')
        run.check_stop = stop
        with self.assertRaisesRegex(RuntimeError, 'interrupted'):
            run.run()
        self.assertEqual(run.history, [])
        self.assertEqual(run.updates, [])
        with self.assertRaises(protocol.ProtocolError):
            engine.FitSettings(epochs=2).validate()

    def test_tie_and_nonfinite(self):
        history = [{'epoch': 1, 'validation_MSE': 1.}, {'epoch': 2, 'validation_MSE': 1.}]
        self.assertEqual(engine.earliest_best(history)['epoch'], 1)
        history[1]['validation_MSE'] = np.nan
        with self.assertRaises(protocol.ProtocolError):
            engine.earliest_best(history)

    def test_tail_and_learning_anomalies(self):
        initial = {'train': {'MSE': 10}, 'validation': {'MSE': 10}}
        selected = {'train': {'MSE': 10}, 'validation': {'MSE': 5, 'MAE': 5}}
        history = [{'epoch': i, 'validation_MSE': 5 if i == 400 else 10}
                   for i in range(1, 401)]
        result = engine.diagnostics(initial, selected, history, 400, 5)
        self.assertEqual(result['tail']['relative_improvement'], .5)
        self.assertTrue(result['graph_anomaly'])
        self.assertFalse(result['checks']['train_reduction'])
        self.assertFalse(result['checks']['zero_gain'])
