import tempfile
import unittest
import shutil
from unittest.mock import patch
from pathlib import Path

import numpy as np

from .. import artifacts, engine, graph, historical, protocol, resources, state
from . import fixtures


class StateTests(unittest.TestCase):
    def test_checkpoint_resume(self):
        with tempfile.TemporaryDirectory(prefix='t010-state-') as tmp:
            root = Path(tmp)
            fit = fixtures.fixture_data(root / 'demand.parquet')['fit']
            index = graph.build_weighted_index(fixtures.build_t009_fixture(root / 't009')['frozen'])
            run = artifacts.create_run(purpose='fixture', run_id='state', run_dir=root / 'state')
            condition = protocol.sample_conditions()[0]
            attempt = run.new_attempt(condition)
            settings = engine.FitSettings('fixture', 'cpu', 2, 8)
            continuous = engine.Trajectory(fit, condition, index, settings).run()
            interrupted = engine.Trajectory(fit, condition, index, settings).run(limit_epochs=1)
            identity = state.scientific_identity(run, attempt, interrupted)
            ledger = run.ledger()
            charge = ledger.charge('epoch-1', 1., kind='fit')
            state.save_checkpoint(attempt.checkpoint, state.snapshot(interrupted, identity, charge))
            resumed = engine.Trajectory(fit, condition, index, settings)
            payload = state.load_checkpoint(attempt.checkpoint, identity, ledger)
            original = attempt.checkpoint.read_bytes()
            with patch('benchmark.multivariate_time_series.shared_graph_comparison.artifacts.os.replace', side_effect=OSError('interruption')):
                with self.assertRaises(OSError):
                    state.save_checkpoint(attempt.checkpoint, payload)
            self.assertEqual(attempt.checkpoint.read_bytes(), original)
            self.assertEqual(state.restore(resumed, payload)['status'], 'pass')
            resumed.run()
            np.testing.assert_array_equal(resumed.latest_prediction, continuous.latest_prediction)
            self.assertEqual(resumed.best['epoch'], continuous.best['epoch'])
            state.migration_manifest(run)
            moved = root / 'moved' / 'state'
            shutil.copytree(run.root, moved)
            transferred = artifacts.open_run(moved)
            self.assertEqual(state.verify_migration(transferred)['status'], 'pass')
            moved_attempt = transferred.latest_attempt(condition.slug())
            self.assertEqual(state.scientific_identity(transferred, moved_attempt, interrupted), identity)
            with self.assertRaises(protocol.ProtocolError):
                with resources.worker(run):
                    pass
            with resources.worker(transferred):
                relocated = engine.Trajectory(fit, condition, index, settings)
                moved_payload = state.load_checkpoint(moved_attempt.checkpoint, identity, transferred.ledger())
                self.assertEqual(moved_payload['next_epoch'], 2)
                self.assertEqual(moved_payload['best']['epoch'], interrupted.best['epoch'])
                self.assertEqual(state.restore(relocated, moved_payload)['status'], 'pass')
                relocated.run()
                np.testing.assert_array_equal(relocated.latest_prediction, continuous.latest_prediction)
                self.assertEqual(transferred.ledger().total_seconds, ledger.total_seconds)
            for field in ('graph', 'initial_digest', 'condition'):
                with self.assertRaises(protocol.ProtocolError):
                    state.load_checkpoint(attempt.checkpoint, {**identity, field: 'wrong'}, ledger)
            other = run.ledger()
            other.payload['entries'] = []
            with self.assertRaises(protocol.ProtocolError):
                state.load_checkpoint(attempt.checkpoint, identity, other)
            self.assertEqual(state.replay_receipt(np.zeros((1, 2, 3)), np.ones((1, 2, 3)), np.zeros((1, 2, 3)))['status'], 'fail')
            with self.assertRaises(protocol.ProtocolError):
                state.load_checkpoint(attempt.checkpoint, {**identity, 'scale': 0}, ledger)
            attempt.checkpoint.write_bytes(b'partial')
            with self.assertRaises(protocol.ProtocolError):
                state.load_checkpoint(attempt.checkpoint)

    def test_anchor_probe(self):
        with tempfile.TemporaryDirectory(prefix='t010-anchor-') as tmp:
            root = Path(tmp)
            fit = fixtures.fixture_data(root / 'demand.parquet')['fit']
            fixture = fixtures.build_t007_fixture(root / 't007', source_sha256=fit.identity['source_sha256'])
            audit = historical.validate_historical_run(root / 't007', expected_nodes=fit.arrays.node_count,
                expected_node_keys_sha256=fit.identity['node_keys_sha256'], expected_source_sha256=fit.identity['source_sha256'])
            anchor = historical.extract_historical_anchor(root / 't007', root / 'anchor', audit=audit)
            index = graph.build_weighted_index(fixtures.build_t009_fixture(root / 't009')['frozen'])
            receipt = state.probe(fit, index, anchor, engine.FitSettings('fixture', 'cpu', 2))
            self.assertEqual(receipt['status'], 'pass')
    def test_simulated_cuda_environment(self):
        record = {'device': 'cuda', 'gpu': protocol.ALLOWED_FORMAL_GPUS[0], 'driver': 'fixture',
                  'cuda': 'fixture', 'cudnn': 'fixture', 'precision': 'float32', 'amp': False,
                  'deterministic': True, 'cudnn_deterministic': True, 'matmul_tf32': False,
                  'cudnn_tf32': False, 'workspace': ':4096:8', 'threads': 1}
        for gpu in protocol.ALLOWED_FORMAL_GPUS:
            state.validate_environment({**record, 'gpu': gpu}, 'formal')
        with self.assertRaises(protocol.ProtocolError):
            state.validate_environment({**record, 'gpu': 'unsupported'}, 'formal')
        with self.assertRaises(protocol.ProtocolError):
            state.validate_environment({**record, 'amp': True}, 'formal')
