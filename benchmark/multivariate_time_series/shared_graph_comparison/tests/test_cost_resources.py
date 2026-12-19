import tempfile
import unittest
import time
from unittest.mock import patch
from pathlib import Path

from .. import artifacts, cost, protocol, resources


class CostResourceTests(unittest.TestCase):
    def test_cost_arithmetic(self):
        self.assertEqual(cost.projection([1.] * 10, 12., 400), 792.)
        self.assertEqual(cost.gate(0, {'a': 792}, {})['status'], 'pass')
        self.assertEqual(cost.gate(28000, {'a': 792}, {})['status'], 'fail')
        condition = protocol.sample_conditions()[0]
        slug = condition.slug()
        rows = [{'seconds': 3., 'detail': {'condition': slug, 'attempt': 'a', 'epoch': e, 'gpu': 'new'}} for e in range(1, 11)]
        committed = {slug: (10, 'a')}
        self.assertEqual(cost.remaining_projection(rows, [condition], 400, 800., 'new', committed)[slug], 2340.)
        self.assertEqual(cost.remaining_projection(rows, [condition], 400, 800., 'other', committed)[slug], 2340.)
        self.assertEqual(cost.remaining_projection(rows, [condition], 400, 800., 'new', committed, 'new')[slug], 770.)
        complete = rows + [{'seconds': 0., 'detail': {'condition': slug, 'attempt': 'a',
                    'checkpoint_epoch': e, 'gpu': 'new'}} for e in range(1, 11)]
        restarted = cost.remaining_projection(complete, [condition], 400, 800., 'old', {slug: (0, 'b')}, 'old')
        self.assertEqual(restarted[slug], 2370.)
        self.assertEqual(cost.gate(27000, restarted, {})['status'], 'fail')
        self.assertEqual(cost.remaining_projection(complete[:9], [condition], 400, 800., 'new',
                         {slug: (9, 'a')}, 'old')[slug], 773.)

    def test_monitor_interrupts_long_stage(self):
        with tempfile.TemporaryDirectory(prefix='t010-deadline-') as tmp:
            run = artifacts.create_run(purpose='fixture', run_id='run', run_dir=Path(tmp) / 'run')
            now = [0.]
            with patch.object(protocol, 'MONITOR_INTERVAL_SECONDS', .01):
                with self.assertRaises(protocol.ProtocolError):
                    with resources.ActiveStage(run, 'recompute', limit=10., clock=lambda: now[0]):
                        now[0] = 100.
                        time.sleep(.2)
                        self.fail('long stage continued after deadline')
            self.assertEqual(run.ledger().total_seconds, 100.)
            self.assertEqual(artifacts.read_json(run.paths.pause_json)['stage'], 'recompute')

    def test_active_cost_and_reconciliation(self):
        with tempfile.TemporaryDirectory(prefix='t010-cost-') as tmp:
            run = artifacts.create_run(purpose='fixture', run_id='run', run_dir=Path(tmp) / 'run')
            now = [0.]
            with resources.worker(run):
                with self.assertRaises(protocol.ProtocolError):
                    with resources.ActiveStage(run, 'fit', limit=3, clock=lambda: now[0]) as active:
                        now[0] = 2.
                        active.charge(epoch=1)
                        now[0] = 4.
                        active.check()
            self.assertEqual(run.ledger().total_seconds, 4.)
            artifacts.atomic_write_json(run.root / 'active-stage.json', {'charge_id': 'interrupted', 'elapsed': 2., 'kind': 'resume', 'detail': {}})
            with resources.worker(run):
                pass
            with resources.worker(run):
                pass
            self.assertEqual(run.ledger().total_seconds, 6.)
            with self.assertRaises(protocol.ProtocolError):
                resources.verify_resources({'memory': 0, 'disk': 0, 'rss': 0})

            with resources.worker(run):
                with self.assertRaises(protocol.ProtocolError):
                    with resources.worker(run):
                        pass
                with self.assertRaises(protocol.ProtocolError):
                    with resources.ActiveStage(run, 'fit', clock=lambda: now[0]) as active:
                        active.failure = 'injected monitor failure'
                        active.check()
