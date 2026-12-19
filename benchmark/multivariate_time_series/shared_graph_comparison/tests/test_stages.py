import tempfile
import unittest
import shutil
import contextlib
import io
import subprocess
import sys
import numpy as np
from unittest.mock import patch
from pathlib import Path

from .. import artifacts, cli, data, report, selection, stages, protocol, state, engine
from . import fixtures


class StageTests(unittest.TestCase):
    def test_abrupt_exit_recovers_segments(self):
        with tempfile.TemporaryDirectory(prefix='t010-abrupt-') as tmp:
            root = Path(tmp).resolve()
            fixture = fixtures.fixture_data(root / 'data.parquet')
            old = fixtures.build_t007_fixture(root / 't007', source_sha256=fixture['fit'].identity['source_sha256'])
            fixtures.build_t009_fixture(root / 't009')
            run = artifacts.create_run(purpose='fixture', run_id='run', run_dir=root / 'run',
                                       config={'fixture_epochs': 11})

            def command(*args, expected=0):
                with contextlib.redirect_stdout(io.StringIO()) as output:
                    code = cli.main(list(map(str, args)))
                self.assertEqual(code, expected, output.getvalue())

            command('prepare', '--run-dir', run.root, '--data', fixture['path'],
                    '--t009-dir', root / 't009', '--t007-run', root / 't007', '--device', 'cpu')
            script = """
import os
import sys
from benchmark.multivariate_time_series.shared_graph_comparison import cli, resources
original = resources.ActiveStage.charge
def charge(self, **detail):
    result = original(self, **detail)
    if self.kind == 'sample' and detail.get('checkpoint_epoch') == 3:
        os._exit(77)
    return result
resources.ActiveStage.charge = charge
sys.exit(cli.main(sys.argv[1:]))
"""
            args = ['sample', '--run-dir', str(run.root), '--data', str(fixture['path']), '--device', 'cpu']
            child = subprocess.run([sys.executable, '-c', script, *args], capture_output=True, text=True)
            self.assertEqual(child.returncode, 77, child.stdout + child.stderr)
            condition = protocol.sample_conditions()[0]
            attempt = run.latest_attempt(condition.slug())
            self.assertEqual(state.load_checkpoint(attempt.checkpoint)['next_epoch'], 4)
            original_charges = run.ledger().entries
            original_environment = artifacts.read_json(attempt.root / 'environment-probe.json')
            command('resume', '--run-dir', run.root, '--data', fixture['path'], '--device', 'cpu')
            path = attempt.root / 'segments.json'
            segments = artifacts.read_json(path)['segments']
            self.assertEqual([(s['start_epoch'], s['end_epoch']) for s in segments], [(1, 3), (4, 10), (11, 11)])
            self.assertEqual(segments[0]['environment'], original_environment)
            self.assertEqual(segments[0]['status'], 'fail')
            self.assertGreater(segments[0]['seconds'], 0)
            ledger = run.ledger()
            self.assertEqual(ledger.entries[:len(original_charges)], original_charges)
            self.assertEqual(len({e['charge_id'] for e in ledger.entries}), len(ledger.entries))
            self.assertEqual(state.load_checkpoint(attempt.checkpoint)['next_epoch'], 12)
            command('validate', '--run-dir', run.root)
            command('report', '--run-dir', run.root, '--data', fixture['path'], '--t007-run', root / 't007',
                    '--ridge-archive', old['sharedridge_archive'], '--device', 'cpu')
            command('recompute', '--run-dir', run.root, '--output', root / 'recompute.json')
            original = path.read_bytes()
            artifacts.atomic_write_json(path, {'segments': segments[1:]})
            artifacts.write_manifest(run.root)
            with self.assertRaisesRegex(protocol.ProtocolError, 'segment epoch bounds'):
                state.require_saved_evidence(run, reported=True)
            command('recompute', '--run-dir', run.root, '--output', root / 'missing-segment.json', expected=2)
            path.write_bytes(original)
            run.ledger().charge('unlinked-fit-charge', 1., kind='fit',
                                detail={'condition': condition.slug(), 'attempt': attempt.attempt_id, 'gpu': None})
            artifacts.write_manifest(run.root)
            with self.assertRaisesRegex(protocol.ProtocolError, 'segment ledger coverage'):
                state.require_saved_evidence(run, reported=True)
            command('recompute', '--run-dir', run.root, '--output', root / 'unlinked-charge.json', expected=2)

    def test_abrupt_exit_before_checkpoint_io_charge(self):
        with tempfile.TemporaryDirectory(prefix='t010-publish-') as tmp:
            root = Path(tmp).resolve()
            fixture = fixtures.fixture_data(root / 'data.parquet')
            fixtures.build_t007_fixture(root / 't007', source_sha256=fixture['fit'].identity['source_sha256'])
            fixtures.build_t009_fixture(root / 't009')
            run = artifacts.create_run(purpose='fixture', run_id='run', run_dir=root / 'run',
                                       config={'fixture_epochs': 2})
            stages.prepare(run, fixture['path'], root / 't009', root / 't007', 'cpu')
            script = """
import os
import sys
from benchmark.multivariate_time_series.shared_graph_comparison import cli, resources
original = resources.ActiveStage.charge
def charge(self, **detail):
    if self.kind == 'sample' and detail.get('checkpoint_epoch') == 1:
        os._exit(77)
    return original(self, **detail)
resources.ActiveStage.charge = charge
sys.exit(cli.main(sys.argv[1:]))
"""
            args = ['sample', '--run-dir', str(run.root), '--data', str(fixture['path']), '--device', 'cpu']
            child = subprocess.run([sys.executable, '-c', script, *args], capture_output=True, text=True)
            self.assertEqual(child.returncode, 77, child.stdout + child.stderr)
            condition = protocol.sample_conditions()[0]
            attempt = run.latest_attempt(condition.slug())
            payload = state.load_checkpoint(attempt.checkpoint)
            self.assertEqual(payload['next_epoch'], 2)
            from .. import resources
            with resources.worker(run):
                segments = artifacts.read_json(attempt.root / 'segments.json')['segments']
                self.assertEqual(segments[0]['recovered_publication']['checkpoint_digest'], state.payload_digest(payload))
                before = run.ledger().entries
            with resources.worker(run):
                self.assertEqual(run.ledger().entries, before)
            stages.sample_and_fit(run, fixture['path'], 'cpu', samples_only=True)
            segments = artifacts.read_json(attempt.root / 'segments.json')['segments']
            self.assertEqual([(s['start_epoch'], s['end_epoch']) for s in segments], [(1, 1), (2, 2)])
            state.require_saved_evidence(run)

    def test_simulated_card_transfer_and_sample_restart(self):
        with tempfile.TemporaryDirectory(prefix='t010-transfer-') as tmp:
            root = Path(tmp).resolve()
            fixture = fixtures.fixture_data(root / 'data.parquet')
            old = fixtures.build_t007_fixture(root / 't007', source_sha256=fixture['fit'].identity['source_sha256'])
            fixtures.build_t009_fixture(root / 't009')
            run = artifacts.create_run(purpose='fixture', run_id='run', run_dir=root / 'run',
                                       config={'fixture_epochs': 11})
            environment = state.environment
            gpu = [protocol.ALLOWED_FORMAL_GPUS[0]]

            def simulated(device):
                return {**environment(device), 'gpu': gpu[0], 'simulated': True}

            def command(*args, expected=0):
                with contextlib.redirect_stdout(io.StringIO()) as output:
                    code = cli.main(list(map(str, args)))
                self.assertEqual(code, expected, output.getvalue())

            with patch.object(state, 'environment', side_effect=simulated):
                command('prepare', '--run-dir', run.root, '--data', fixture['path'],
                        '--t009-dir', root / 't009', '--t007-run', root / 't007', '--device', 'cpu')
                command('sample', '--run-dir', run.root, '--data', fixture['path'], '--device', 'cpu')
                condition = protocol.sample_conditions()[0]
                slug = condition.slug()
                samples_path = run.paths.cost_dir / 'samples.json'
                old_sample = artifacts.read_json(samples_path)[slug]
                command('migration-manifest', '--run-dir', run.root)
                moved = root / 'moved' / 'run'
                shutil.copytree(run.root, moved)
                target = artifacts.open_run(moved)
                probe_file = target.paths.inputs_dir / 'environment-probe.json'
                probe_bytes = probe_file.read_bytes()
                probe_file.unlink()
                before = target.ledger().total_seconds
                command('verify-migration', '--run-dir', moved, expected=2)
                self.assertGreater(target.ledger().total_seconds, before)
                probe_file.write_bytes(probe_bytes)
                command('verify-migration', '--run-dir', moved)
                gpu[0] = protocol.ALLOWED_FORMAL_GPUS[1]
                old_attempt = target.latest_attempt(slug)
                with patch.object(state, 'restore', return_value={'status': 'fail'}):
                    with self.assertRaises(protocol.ProtocolError):
                        stages.fit_condition(target, condition, fixture['fit'], stages.settings_for(target, 'cpu'))
                failed = artifacts.read_json(old_attempt.root / 'segments.json')['segments'][-1]
                self.assertEqual(failed['status'], 'fail')
                self.assertEqual(failed['environment']['environment']['gpu'], gpu[0])
                self.assertEqual((failed['start_epoch'], failed['end_epoch']), (11, 10))
                self.assertGreater(failed['seconds'], 0)
                command('resume', '--run-dir', moved, '--data', fixture['path'], '--device', 'cpu', '--new-attempt', slug)
                new_sample = artifacts.read_json(target.paths.cost_dir / 'samples.json')[slug]
                self.assertNotEqual(new_sample['attempt'], old_sample['attempt'])
                self.assertEqual(new_sample['previous_samples'][-1], {k: v for k, v in old_sample.items() if k != 'previous_samples'})
                other = protocol.sample_conditions()[1]
                segments = artifacts.read_json(target.latest_attempt(other.slug()).root / 'segments.json')['segments']
                self.assertEqual([(s['start_epoch'], s['end_epoch']) for s in segments], [(1, 10), (11, 11)])
                self.assertEqual([s['environment']['environment']['gpu'] for s in segments], list(protocol.ALLOWED_FORMAL_GPUS))
                self.assertEqual(segments[-1]['replay']['status'], 'pass')
                command('validate', '--run-dir', moved)
                self.assertIn(other.slug(), report.device_costs(target, {})['cross_card_repeats'])
                command('report', '--run-dir', moved, '--data', fixture['path'], '--t007-run', root / 't007',
                        '--ridge-archive', old['sharedridge_archive'], '--device', 'cpu')
                command('recompute', '--run-dir', moved, '--output', root / 'simulated-recompute.json')

    def test_full_matrix(self):
        with tempfile.TemporaryDirectory(prefix='t010-stages-') as tmp:
            root = Path(tmp)
            fixture = fixtures.fixture_data(root / 'data.parquet')
            old = fixtures.build_t007_fixture(root / 't007', source_sha256=fixture['fit'].identity['source_sha256'])
            fixtures.build_t009_fixture(root / 't009')
            run = artifacts.create_run(purpose='fixture', run_id='run', run_dir=root / 'run',
                                       config={'fixture_epochs': 2})
            data.TEST_ACCESS.reset()
            stages.prepare(run, fixture['path'], root / 't009', root / 't007', 'cpu')
            condition = protocol.sample_conditions()[0]
            settings = engine.FitSettings('fixture', 'cpu', 2)
            original_run = engine.Trajectory.run
            def stop_after_one(trajectory, *, limit_epochs=None, on_checkpoint=None):
                return original_run(trajectory, limit_epochs=1, on_checkpoint=on_checkpoint)
            with patch.object(engine.Trajectory, 'run', stop_after_one):
                partial = stages.fit_condition(run, condition, fixture['fit'], settings)
            old_bytes = partial.checkpoint.read_bytes()
            with patch.object(state, 'restore', return_value={'status': 'fail'}):
                with self.assertRaises(protocol.ProtocolError):
                    stages.fit_condition(run, condition, fixture['fit'], settings)
            self.assertEqual(partial.checkpoint.read_bytes(), old_bytes)
            self.assertTrue((partial.root / 'failed-replay.json').exists())
            failed_segment = artifacts.read_json(partial.root / 'segments.json')['segments'][-1]
            self.assertEqual(failed_segment['status'], 'fail')
            self.assertEqual((failed_segment['start_epoch'], failed_segment['end_epoch']), (2, 1))
            self.assertGreater(failed_segment['seconds'], 0.)
            self.assertTrue(failed_segment['charge_ids'])
            finished = stages.fit_condition(run, condition, fixture['fit'], settings, new_attempt=True)
            self.assertNotEqual(finished.attempt_id, partial.attempt_id)
            self.assertEqual(stages.fit_condition(run, condition, fixture['fit'], settings).attempt_id, finished.attempt_id)
            # Charge both reporting stages under the same portable ledger.
            self.assertEqual(stages.sample_and_fit(run, fixture['path'], 'cpu')['status'], 'pass')
            choice = selection.validate(run)
            self.assertEqual(choice['status'], 'pass')
            for path in (run.paths.inputs_dir / 'historical-validation.npz',
                         run.latest_attempt(protocol.condition_matrix()[0].slug()).root / 'diagnostics.json'):
                original = path.read_bytes()
                if path.suffix == '.json':
                    invalid = artifacts.read_json(path)
                    del invalid['diagnostics']
                    artifacts.atomic_write_json(path, invalid)
                else:
                    path.unlink()
                with self.assertRaises((protocol.ProtocolError, FileNotFoundError)):
                    selection.validate(run)
                path.write_bytes(original)
            self.assertEqual(selection.validate(run), choice)
            path = run.latest_attempt(protocol.condition_matrix()[0].slug()).root / 'diagnostics.json'
            original = path.read_bytes()
            changed = artifacts.read_json(path)
            payload = state.load_checkpoint(path.parent / 'last.pt')
            changed['diagnostics']['selected']['train']['MSE'] += 100000
            changed['diagnostics'] = engine.diagnostics(payload['initial'], changed['diagnostics']['selected'],
                payload['history'], payload['next_epoch'] - 1, changed['diagnostics']['zero_validation_MAE'])
            artifacts.atomic_write_json(path, changed)
            with self.assertRaises(protocol.ProtocolError):
                selection.validate(run)
            with patch.object(data.TEST_ACCESS, 'arm') as test_gate:
                with self.assertRaises(protocol.ProtocolError):
                    report.generate(run, fixture['path'], root / 't007', old['sharedridge_archive'], 'cpu')
                test_gate.assert_not_called()
            path.write_bytes(original)
            self.assertEqual(selection.validate(run), choice)
            # A corrupt unfinished non-sample attempt can be replaced explicitly.
            restart_root = root / 'restart' / 'run'
            shutil.copytree(run.root, restart_root)
            restart = artifacts.open_run(restart_root)
            restart_condition = protocol.condition_matrix()[0]
            corrupt = restart.latest_attempt(restart_condition.slug())
            (corrupt.root / 'diagnostics.json').unlink()
            corrupt.checkpoint.write_bytes(b'broken')
            before = restart.ledger().total_seconds
            self.assertEqual(stages.sample_and_fit(restart, fixture['path'], 'cpu',
                new_attempt=restart_condition.slug())['status'], 'pass')
            self.assertEqual(corrupt.checkpoint.read_bytes(), b'broken')
            self.assertTrue((corrupt.root / 'failed-checkpoint.json').exists())
            self.assertNotEqual(restart.latest_attempt(restart_condition.slug()).attempt_id, corrupt.attempt_id)
            self.assertGreater(restart.ledger().total_seconds, before)
            self.assertEqual(len(restart.attempts(protocol.condition_matrix()[1].slug())), 1)
            self.assertEqual(len(choice['repetition']), 24)
            self.assertEqual(data.TEST_ACCESS.blocked_attempts, [])
            payloads = selection.load_completed(run)
            # Equal validation predictions make both alpha scores tie exactly.
            tied = selection.load_completed(run)
            for value in tied.values():
                value['best']['prediction'] = value['validation_targets'].copy()
                value['best']['validation'] = {'MAE': 0., 'MSE': 0.}
                value['best']['epoch'] = 1
                for row in value['history']:
                    row['validation_MAE'] = 0.
                    row['validation_MSE'] = 0.
            self.assertEqual(selection.choose(tied)['selected_alpha'], .5)
            first_b = next(c for c in protocol.condition_matrix() if c.repeat == 'b')
            payload = payloads[first_b.slug()]
            payload['best']['prediction'] = payload['best']['prediction'] + 100000
            scores = engine.metrics(payload['best']['prediction'], payload['validation_targets'])
            payload['best']['validation'] = scores
            epoch = payload['best']['epoch']
            for row in payload['history']:
                row['validation_MAE'] = scores['MAE']
                row['validation_MSE'] = scores['MSE'] + (0 if row['epoch'] == epoch else 1)
            failed = selection.choose(payloads)
            self.assertEqual(failed['status'], 'fail')
            self.assertEqual(failed['selected_alpha'], choice['selected_alpha'])
            # A failed test repeat has no effect on the frozen validation choice.
            original_repeats = report.test_repeats
            def failing_repeats(predictions, labels):
                predictions[first_b.npz_key()] = labels + 100000
                return original_repeats(predictions, labels)
            failed_root = root / 'failed' / 'run'
            shutil.copytree(run.root, failed_root)
            failed_run = artifacts.open_run(failed_root)
            with patch.object(report, 'test_repeats', side_effect=failing_repeats):
                with self.assertRaises(protocol.ProtocolError):
                    report.generate(failed_run, fixture['path'], root / 't007', old['sharedridge_archive'], 'cpu')
            self.assertEqual(artifacts.read_json(failed_run.paths.validation_dir / 'admission.json'), choice)
            self.assertTrue((failed_run.paths.report_dir / 'test-repetitions.json').exists())
            self.assertFalse((failed_run.paths.report_dir / 'report.json').exists())
            result = report.generate(run, fixture['path'], root / 't007', old['sharedridge_archive'], 'cpu')
            self.assertEqual(result['selected_alpha'], choice['selected_alpha'])
            self.assertTrue(any(e['kind'] == 'report' for e in run.ledger().entries))
            moved = root / 'relocated' / 'run'
            shutil.copytree(run.root, moved)
            fixture['path'].unlink()
            shutil.rmtree(root / 't007')
            shutil.rmtree(root / 't009')
            relocated = artifacts.open_run(moved)
            self.assertEqual(report.recompute(relocated, root / 'recompute.json')['status'], 'pass')
            self.assertTrue(any(e['kind'] == 'recompute' for e in relocated.ledger().entries))
            before = relocated.ledger().total_seconds
            predictions_path = relocated.paths.report_dir / 'predictions.npz'
            prediction_bytes = predictions_path.read_bytes()
            predictions_path.unlink()
            with self.assertRaises(protocol.ProtocolError):
                report.recompute(relocated, root / 'failed-recompute.json')
            self.assertGreater(relocated.ledger().total_seconds, before)
            with self.assertRaises(protocol.ProtocolError):
                state.migration_manifest(relocated)
            predictions_path.write_bytes(prediction_bytes)
            self.assertEqual(report.recompute(relocated, root / 'retry-recompute.json')['status'], 'pass')
            # Resealing a changed receipt must not make it admissible.
            receipt_paths = [relocated.paths.report_dir / 'validation-replays.json',
                             relocated.paths.report_dir / 'ridge-receipt.json',
                             relocated.paths.report_dir / 'historical' / 'historical-import-receipt.json',
                             relocated.paths.inputs_dir / 'graph-identity.json',
                             relocated.latest_attempt(protocol.condition_matrix()[0].slug()).root / 'segments.json']
            for i, path in enumerate(receipt_paths):
                original = path.read_bytes()
                altered = artifacts.read_json(path)
                if path.name == 'segments.json':
                    altered['segments'][0]['charge_ids'] = ['nonexistent']
                    altered['segments'][0]['seconds'] = 0.
                elif path.name == 'validation-replays.json':
                    next(iter(altered.values()))['status'] = 'fail'
                elif path.name == 'graph-identity.json':
                    altered['identity_id'] = 'wrong'
                else:
                    altered['status'] = 'fail'
                artifacts.atomic_write_json(path, altered)
                artifacts.write_manifest(relocated.root)
                with self.assertRaises(protocol.ProtocolError):
                    report.recompute(relocated, root / f'bad-receipt-{i}.json')
                path.write_bytes(original)
                artifacts.write_manifest(relocated.root)
            self.assertEqual(report.recompute(relocated, root / 'restored-receipts.json')['status'], 'pass')
            path = relocated.paths.report_dir / 'evidence.npz'
            original = path.read_bytes()
            for name in ('horizons', 'activity_high', 'cosine_covered'):
                with np.load(path, allow_pickle=False) as bundle:
                    arrays = dict(bundle)
                arrays[name] = arrays[name].copy()
                arrays[name].flat[0] = not arrays[name].flat[0] if arrays[name].dtype == np.bool_ else 99
                artifacts.atomic_write_npz(path, arrays)
                artifacts.write_manifest(relocated.root)
                with self.assertRaises(protocol.ProtocolError):
                    report.recompute(relocated, root / f'bad-{name}.json')
                path.write_bytes(original)
                artifacts.write_manifest(relocated.root)
            self.assertEqual(report.recompute(relocated, root / 'restored-grid.json')['status'], 'pass')
