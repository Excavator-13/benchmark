"""Fit stages for the isolated T010 run lifecycle."""
from pathlib import Path
import shutil
import contextlib

import numpy as np

from . import artifacts, cost, data, engine, graph, historical, preflight, protocol, resources, state


def expected_history(fit, purpose):
    if purpose == 'formal':
        return {}
    return {'expected_nodes': fit.arrays.node_count,
            'expected_node_keys_sha256': fit.identity['node_keys_sha256'],
            'expected_source_sha256': fit.identity['source_sha256']}


def settings_for(run, device):
    epochs = protocol.EPOCHS if run.purpose == 'formal' else int(run.identity['config']['fixture_epochs'])
    return engine.FitSettings(run.purpose, device, epochs).validate()


def index_for(run, condition):
    cache = artifacts.read_json(run.paths.graph_dir / 'graph-cache.json')
    name = 'cosine' if condition.is_cosine else f'shuffled_cosine-g{condition.graph_seed}'
    index = graph.read_weighted_index(run.paths.graph_dir / 'indexes' / (name + '.npz'))
    if index.identity_id() != cache['indexes'][name]['identity_id']:
        raise protocol.ProtocolError('weighted index identity differs from preflight cache')
    return index


def checked_fit(run, demand_path):
    state.verify_source(run)
    fit = data.load_fit_arrays(stage='fit', demand_path=demand_path)
    receipt = artifacts.read_json(run.paths.preflight_json)
    expected = receipt['checks']['data']['identity']['content_id']
    if receipt['status'] != 'pass' or fit.identity['content_id'] != expected:
        raise protocol.ProtocolError('fit input differs from passing preflight')
    historical_receipt = artifacts.read_json(run.paths.inputs_dir / 'historical-preflight.json')
    if historical_receipt['status'] != 'pass' or len(historical_receipt['checkpoint_audits']) != 54:
        raise protocol.ProtocolError('historical preflight is incomplete')
    return fit


def prepare(run, demand_path, t009_dir, t007_run, device):
    with resources.worker(run), resources.ActiveStage(run, 'preflight') as active:
        state.verify_source(run)
        snapshot_dir = run.paths.inputs_dir / 'source-snapshot'
        files = run.identity['source']['runtime_files'] + run.identity['source']['dependencies']
        for entry in files:
            active.check()
            source = protocol.REPO_ROOT / entry['path']
            destination = snapshot_dir / entry['path']
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists() and protocol.sha256_file(destination) != entry['sha256']:
                raise protocol.ProtocolError('source snapshot differs')
            if not destination.exists():
                shutil.copyfile(source, destination)
        for relative, source in protocol.PROTOCOL_DOCUMENTS:
            destination = snapshot_dir / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not destination.exists():
                shutil.copyfile(source, destination)
            if protocol.sha256_file(destination) != protocol.sha256_file(source):
                raise protocol.ProtocolError('protocol snapshot differs')
        fit = data.load_fit_arrays(stage='preflight', demand_path=demand_path)
        active.check()
        expected = expected_history(fit, run.purpose)
        receipt = preflight.run_input_preflight(run, data_path=demand_path, t009_dir=t009_dir,
            t007_run=t007_run, historical_expected=expected)
        audit = historical.validate_historical_run(t007_run, **expected)
        active.check()
        artifacts.atomic_write_json(run.paths.inputs_dir / 'historical-validation.json', {
            'records': audit.records, 'admission': audit.admission, 'settings': audit.run['settings']})
        artifacts.atomic_write_npz(run.paths.inputs_dir / 'historical-validation.npz', {
            'targets': audit.validation_targets, 'keys': audit.node_keys, **audit.validation_predictions})
        anchor = historical.extract_historical_anchor(t007_run, run.paths.inputs_dir / 'anchor', audit=audit)
        probe = state.probe(fit, index_for(run, protocol.sample_conditions()[0]), anchor, settings_for(run, device))
        artifacts.atomic_write_json(run.paths.inputs_dir / 'environment-probe.json', probe)
        if probe['status'] != 'pass':
            raise protocol.ProtocolError('historical anchor replay failed')
    return receipt


@contextlib.contextmanager
def fit_segment(run, attempt, condition, settings, kind, limit, first):
    environment = state.environment(settings.device)
    segment = {'start_epoch': first, 'end_epoch': first - 1,
               'environment': {'environment': environment}, 'replay': None}
    active = resources.ActiveStage(run, kind, limit=limit, detail={
        'condition': condition.slug(), 'attempt': attempt.attempt_id, 'gpu': environment['gpu']})
    journal = run.root / 'active-segment.json'
    segment.update(stage_id=active.identifier, condition=condition.slug(), attempt=attempt.attempt_id)
    if journal.exists():
        raise protocol.ProtocolError('unreconciled active segment')
    artifacts.atomic_write_json(journal, segment)
    try:
        with active:
            yield active, segment
        segment['status'] = 'pass'
    except BaseException as exc:
        segment.update(status='fail', reason=str(exc))
        raise
    finally:
        artifacts.atomic_write_json(journal, segment)
        state.reconcile_segment(run)


def fit_condition(run, condition, fit, settings, *, sample=False, budget_check=None, new_attempt=False):
    attempts = run.attempts(condition.slug())
    attempt = next((a for a in attempts if (a.root / 'diagnostics.json').is_file()), None)
    if attempt is None:
        if new_attempt:
            attempt = run.new_attempt(condition)
        else:
            attempt = attempts[-1] if attempts else run.new_attempt(condition)
    if (attempt.root / 'failed-replay.json').exists():
        raise protocol.ProtocolError('attempt replay failed; explicitly start a new attempt')
    index = index_for(run, condition)
    stage_kind = 'sample' if sample else 'fit'
    end = min(settings.epochs, protocol.SAMPLE_EPOCHS) if sample else settings.epochs
    first = 1
    if attempt.checkpoint.exists():
        with resources.ActiveStage(run, 'checkpoint-check', detail={'condition': condition.slug(), 'attempt': attempt.attempt_id}):
            candidate = engine.Trajectory(fit, condition, index, settings)
            expected = state.scientific_identity(run, attempt, candidate)
            existing = state.load_checkpoint(attempt.checkpoint, expected, run.ledger())
            first = existing['next_epoch']
            if existing['next_epoch'] > end and (sample or (attempt.root / 'diagnostics.json').exists()):
                return attempt
    prior = sum(e['seconds'] for e in run.ledger().entries if e['detail'].get('condition') == condition.slug())
    limit = min(protocol.FIT_SECONDS - prior, protocol.SAMPLE_SECONDS - prior if sample else protocol.FIT_SECONDS)
    with fit_segment(run, attempt, condition, settings, stage_kind, limit, first) as (active, segment):
        anchor = historical.load_historical_anchor(run.paths.inputs_dir / 'anchor')
        probe = state.probe(fit, index, anchor, settings)
        segment['environment'] = probe
        artifacts.atomic_write_json(run.root / 'active-segment.json', segment)
        artifacts.atomic_write_json(attempt.root / 'environment-probe.json', probe)
        if probe['status'] != 'pass':
            raise protocol.ProtocolError('environment probe failed')
        trajectory = engine.Trajectory(fit, condition, index, settings, check_stop=active.check)
        identity = state.scientific_identity(run, attempt, trajectory)
        if attempt.checkpoint.exists():
            payload = state.load_checkpoint(attempt.checkpoint, identity, active.ledger)
            first = payload['next_epoch']
            replay = state.restore(trajectory, payload)
            segment['replay'] = replay
            artifacts.atomic_write_json(run.root / 'active-segment.json', segment)
            if replay['status'] != 'pass':
                artifacts.atomic_write_json(attempt.root / 'failed-replay.json', replay)
                raise protocol.ProtocolError('latest checkpoint replay failed')
        if first > end and (attempt.root / 'diagnostics.json').exists():
            return attempt

        def publish(current):
            charge = active.charge(epoch=len(current.history), gpu=probe['environment']['gpu'])
            state.save_checkpoint(attempt.checkpoint, state.snapshot(current, identity, charge))
            active.charge(checkpoint_epoch=len(current.history), gpu=probe['environment']['gpu'])
            segment['end_epoch'] = len(current.history)
            artifacts.atomic_write_json(run.root / 'active-segment.json', segment)
            active.check()
            if budget_check is not None:
                budget_check()

        trajectory.run(limit_epochs=max(len(trajectory.history), end), on_checkpoint=publish)
        if len(trajectory.history) == settings.epochs:
            final_payload = state.load_checkpoint(attempt.checkpoint, identity, active.ledger)
            diagnostics = trajectory.completion_diagnostics()
            final_payload['learning_diagnostics'] = diagnostics['diagnostics']
            state.save_checkpoint(attempt.checkpoint, final_payload)
            state.save_checkpoint(attempt.best_checkpoint, final_payload)
            artifacts.atomic_write_npz(attempt.validation_prediction, {'prediction': trajectory.best['prediction'],
                'targets': trajectory.arrays.validation_targets})
            artifacts.atomic_write_json(attempt.root / 'diagnostics.json', diagnostics)
    return attempt


def sample_and_fit(run, demand_path, device, *, samples_only=False, new_attempt=None):
    with resources.worker(run):
        with resources.ActiveStage(run, 'fit-input-check'):
            fit = checked_fit(run, demand_path)
            settings = settings_for(run, device)
        if new_attempt is not None and new_attempt not in {c.slug() for c in protocol.condition_matrix()}:
            raise protocol.ProtocolError('unknown condition for new attempt')
        samples = protocol.sample_conditions()
        samples_path = run.paths.cost_dir / 'samples.json'
        if samples_path.exists():
            sample_receipts = artifacts.read_json(samples_path)
        else:
            sample_receipts = {}
        for condition in samples:
            attempt = fit_condition(run, condition, fit, settings, sample=True, new_attempt=new_attempt == condition.slug())
            if new_attempt == condition.slug():
                new_attempt = None
            previous = sample_receipts.get(condition.slug())
            if previous and previous['attempt'] == attempt.attempt_id:
                continue
            payload = state.load_checkpoint(attempt.checkpoint)
            entries = [e for e in run.ledger().entries if e['detail'].get('condition') == condition.slug()
                       and e['detail'].get('attempt') == attempt.attempt_id and e['kind'] in ('sample', 'fit')]
            seconds = [sum(e['seconds'] for e in entries if e['detail'].get('epoch') == row['epoch'] or e['detail'].get('checkpoint_epoch') == row['epoch']) for row in payload['history']]
            total = sum(e['seconds'] for e in entries)
            sample_receipts[condition.slug()] = {'seconds': seconds, 'total': total,
                'projected': cost.projection(seconds, total, settings.epochs), 'attempt': attempt.attempt_id,
                'gpu': state.environment(device)['gpu'],
                'previous_samples': ([*previous.get('previous_samples', []),
                                      {k: v for k, v in previous.items() if k != 'previous_samples'}] if previous else []),
                'epoch_devices': {str(row['epoch']): [e['detail'].get('gpu') for e in entries if e['detail'].get('epoch') == row['epoch']]
                                  for row in payload['history']}}
            artifacts.atomic_write_json(samples_path, sample_receipts)
        matrix = sorted(protocol.condition_matrix(), key=lambda c: (c.model_seed, c.alpha, c.repeat, not c.is_cosine, c.graph_seed or 0))
        estimates = [receipt for value in sample_receipts.values() for receipt in [value, *value.get('previous_samples', [])]]
        estimate = max(value['projected'] for value in estimates)
        initial_gpu = max(estimates, key=lambda value: value['projected'])['gpu']
        gpu = state.environment(device)['gpu']
        committed = {}
        with resources.ActiveStage(run, 'fit-checkpoint-scan'):
            for condition in matrix:
                attempt = run.latest_attempt(condition.slug())
                if attempt and attempt.checkpoint.is_file():
                    try:
                        payload = state.load_checkpoint(attempt.checkpoint, ledger=run.ledger())
                    except protocol.ProtocolError as exc:
                        artifacts.atomic_write_json(attempt.root / 'failed-checkpoint.json',
                            {'status': 'fail', 'condition': condition.slug(), 'reason': str(exc)})
                        if new_attempt != condition.slug() or (attempt.root / 'diagnostics.json').exists():
                            raise
                        continue
                    if new_attempt == condition.slug() and not (attempt.root / 'diagnostics.json').exists():
                        continue
                    committed[condition.slug()] = (payload['next_epoch'] - 1, attempt.attempt_id)
        def check_cost():
            ledger = run.ledger()
            remaining = cost.remaining_projection(ledger.entries, matrix, settings.epochs, estimate, gpu, committed, initial_gpu)
            receipt = cost.gate(ledger.total_seconds, remaining, {})
            receipt['per_condition_remaining'] = remaining
            receipt['gpu'] = gpu
            artifacts.atomic_write_json(run.paths.cost_dir / 'admission.json', receipt)
            if receipt['status'] != 'pass':
                raise protocol.ProtocolError('fit cost projection exceeds budget')
            return receipt
        result = check_cost()
        if not samples_only:
            for condition in matrix:
                def check_current():
                    attempt = run.latest_attempt(condition.slug())
                    payload = state.load_checkpoint(attempt.checkpoint, ledger=run.ledger())
                    committed[condition.slug()] = (payload['next_epoch'] - 1, attempt.attempt_id)
                    return check_cost()
                fit_condition(run, condition, fit, settings, budget_check=check_current,
                              new_attempt=new_attempt == condition.slug())
                result = check_cost()
        return result
