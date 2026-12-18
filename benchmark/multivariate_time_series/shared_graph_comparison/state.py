"""Portable T010 scientific identity, runtime admission and epoch checkpoints."""
from __future__ import annotations

import hashlib
import io
import os
import platform
import socket
import subprocess
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from benchmark.multivariate_time_series.temporal import model as temporal

from . import artifacts, engine, model, protocol
from .historical import model_state_digest, _validate_model_state


def scientific_identity(run, attempt, trajectory):
    settings = asdict(trajectory.settings)
    settings.pop('device')
    return {
        'version': protocol.SCIENTIFIC_VERSION,
        'run_id': run.run_id,
        'run_identity': run.identity['identity_id'],
        'attempt_id': attempt.attempt_id,
        'condition': trajectory.condition.identity_payload(),
        'settings': settings,
        'source': {'runtime_files': run.identity['source']['runtime_files'],
                   'dependencies': run.identity['source']['dependencies']},
        'data': {k: v for k, v in trajectory.fit.identity.items() if k != 'source_path'},
        'scale': trajectory.fit.scale,
        'graph': trajectory.index.identity,
        'initial_digest': trajectory.initial_digest,
    }


def verify_source(run):
    if run.identity['source']['runtime_files'] != protocol.package_inventory(include_tests=False):
        raise protocol.ProtocolError('runtime source inventory differs from run identity')
    if run.identity['source'].get('dependencies') != protocol.dependency_inventory():
        raise protocol.ProtocolError('runtime dependency content differs from run identity')


def migration_manifest(run):
    if run.paths.preflight_json.exists():
        require_saved_evidence(run, reported=(run.paths.report_dir / 'report.json').exists())
    if run.paths.manifest_json.exists() and (run.paths.report_dir / 'report.json').exists():
        receipt = artifacts.verify_manifest(run.root, allow_extra=True)
        if receipt['status'] != 'pass':
            raise protocol.ProtocolError(f'cannot refresh damaged delivered evidence: {receipt}')
    artifacts.atomic_write_json(run.root / 'handoff.json', {'status': 'transferring',
        'owner': {'host': socket.gethostname(), 'path': str(run.root)}})
    return artifacts.write_manifest(run.root)


def verify_migration(run):
    receipt = artifacts.verify_manifest(run.root, allow_extra=True)
    if receipt['status'] != 'pass':
        raise protocol.ProtocolError(f'migration manifest failed: {receipt}')
    verify_source(run)
    handoff = artifacts.read_json(run.root / 'handoff.json')
    if handoff['status'] != 'transferring':
        raise protocol.ProtocolError('missing frozen handoff')
    destination = {'host': socket.gethostname(), 'path': str(run.root)}
    if destination == handoff['owner']:
        raise protocol.ProtocolError('migration destination is the original owner')
    artifacts.atomic_write_json(run.root / 'handoff.json', {'status': 'active', 'owner': destination,
        'previous_owner': handoff['owner'], 'verification': receipt})
    artifacts.write_manifest(run.root)
    return receipt


def require_saved_evidence(run, *, reported=False):
    required = ['preflight.json', 'inputs/data-identity.json', 'inputs/graph-identity.json',
                'inputs/historical-preflight.json', 'inputs/historical-validation.json',
                'inputs/historical-validation.npz', 'inputs/environment-probe.json',
                'inputs/anchor/anchor.json', 'inputs/anchor/anchor.npz', 'graph/graph-cache.json']
    required += ['graph/controls/control-set-audit.json', 'graph/controls/controls-manifest.json']
    for seed in protocol.SHUFFLE_SEEDS:
        required.extend(f'graph/controls/shuffled-g{seed}.{ext}' for ext in ('json', 'npz'))
    for name in ['cosine', *(f'shuffled_cosine-g{seed}' for seed in protocol.SHUFFLE_SEEDS)]:
        required.extend(f'graph/indexes/{name}.{ext}' for ext in ('json', 'npz'))
    for entry in run.identity['source']['runtime_files'] + run.identity['source']['dependencies']:
        relative = 'inputs/source-snapshot/' + entry['path']
        required.append(relative)
        if not (run.root / relative).is_file() or protocol.sha256_file(run.root / relative) != entry['sha256']:
            raise protocol.ProtocolError(f'saved source snapshot differs: {relative}')
    for relative, original in protocol.PROTOCOL_DOCUMENTS:
        path = run.paths.inputs_dir / 'source-snapshot' / relative
        if not path.is_file() or protocol.sha256_file(path) != protocol.sha256_file(original):
            raise protocol.ProtocolError(f'saved protocol snapshot differs: {relative}')
    for condition in protocol.condition_matrix():
        attempts = run.attempts(condition.slug())
        completed = False
        for attempt in attempts:
            if (attempt.root / 'diagnostics.json').is_file():
                completed = True
                for name in ('segments.json', 'environment-probe.json', 'last.pt', 'best.pt', 'validation-prediction.npz'):
                    required.append((attempt.root / name).relative_to(run.root).as_posix())
        if reported and not completed:
            raise protocol.ProtocolError(f'missing completed condition: {condition.slug()}')
    if reported:
        required += ['cost/samples.json', 'cost/admission.json', 'validation/admission.json']
        required += ['report/' + name for name in ('report.json', 'predictions.npz', 'evidence.npz',
            'environment-probe.json', 'validation-replays.json', 'inference.json', 'test-repetitions.json',
            'ridge-receipt.json', 'historical/original-report.json', 'historical/historical-evidence.npz',
            'historical/historical-predictions.npz', 'historical/historical-import-receipt.json',
            'historical/historical-report-audit.json')]
    missing = [name for name in required if not (run.root / name).is_file()]
    if missing:
        raise protocol.ProtocolError(f'mandatory saved evidence missing: {missing}')
    preflight = artifacts.read_json(run.paths.preflight_json)
    if preflight['status'] != 'pass' or preflight['preflight_id'] != protocol.content_sha256(
            {k: v for k, v in preflight.items() if k != 'preflight_id'}):
        raise protocol.ProtocolError('saved preflight identity differs')
    graph_receipt = artifacts.read_json(run.paths.inputs_dir / 'graph-identity.json')
    cache = artifacts.read_json(run.paths.graph_dir / 'graph-cache.json')
    graph_check = preflight['checks']['graph']
    if (graph_receipt['identity'] != graph_check['identity'] or graph_receipt['identity_id'] != graph_check['identity_id']
            or cache['source_identity'] != graph_check['identity'] or cache['source_identity_id'] != graph_check['identity_id']
            or cache['indexes'] != preflight['checks']['graph_cache']['indexes']
            or cache['control_audit']['audit_id'] != preflight['checks']['graph_cache']['control_audit_id']):
        raise protocol.ProtocolError('saved graph identity differs')
    if artifacts.read_json(run.paths.inputs_dir / 'data-identity.json') != preflight['checks']['data']['identity']:
        raise protocol.ProtocolError('saved data identity differs')
    verify_probe(artifacts.read_json(run.paths.inputs_dir / 'environment-probe.json'), run.purpose)
    ledger = {entry['charge_id']: entry for entry in run.ledger().entries}
    known_attempts = set()
    for condition in protocol.condition_matrix():
        for attempt in run.attempts(condition.slug()):
            known_attempts.add((condition.slug(), attempt.attempt_id))
            path = attempt.root / 'segments.json'
            if path.exists():
                verify_segments(run, condition, attempt, ledger)
            elif any(e['kind'] in ('sample', 'fit') and e['detail'].get('condition') == condition.slug()
                     and e['detail'].get('attempt') == attempt.attempt_id for e in ledger.values()):
                raise protocol.ProtocolError('missing segment evidence for charged attempt')
    if any(e['kind'] in ('sample', 'fit') and (e['detail'].get('condition'), e['detail'].get('attempt')) not in known_attempts
           for e in ledger.values()):
        raise protocol.ProtocolError('fit charge belongs to an unknown attempt')


def verify_replay(receipt, expected=None):
    a, b = receipt['saved'], receipt['observed']
    difference = abs(a['MAE'] - b['MAE']) / max(1., a['MAE'], b['MAE'])
    if (receipt['status'] != 'pass' or receipt['tolerance'] != protocol.CUDA_REPEAT_TOLERANCE
            or not all(np.isfinite(v) and v >= 0 for v in (*a.values(), *b.values(), receipt['max_prediction_difference']))
            or difference != receipt['normalized_mae_difference'] or difference > protocol.CUDA_REPEAT_TOLERANCE
            or (expected is not None and a != expected)):
        raise protocol.ProtocolError('saved replay receipt differs')


def verify_probe(probe, purpose):
    if probe['status'] != 'pass' or not all(np.isfinite(probe[k]) and probe[k] >= 0 for k in ('loss', 'gradient_norm')):
        raise protocol.ProtocolError('saved environment probe failed')
    validate_environment(probe['environment'], purpose)
    verify_replay(probe['anchor_replay'])


def reconcile_segment(run):
    """Close the durable in-flight segment using its ledger and checkpoint."""
    journal = run.root / 'active-segment.json'
    if not journal.exists():
        return
    segment = artifacts.read_json(journal)
    attempt = next((a for a in run.attempts(segment['condition'])
                    if a.attempt_id == segment['attempt']), None)
    if attempt is None:
        raise protocol.ProtocolError('active segment attempt missing')
    path = attempt.root / 'segments.json'
    segments = artifacts.read_json(path)['segments'] if path.exists() else []
    if any(s.get('stage_id') == segment['stage_id'] for s in segments):
        # A crash can follow the atomic segment write but precede journal removal.
        journal.unlink()
        return
    ledger = run.ledger()
    charges = [e for e in ledger.entries if e['charge_id'].startswith(segment['stage_id'] + '-')]
    if not charges:
        journal.unlink()
        return
    epochs = [e['detail']['checkpoint_epoch'] for e in charges if 'checkpoint_epoch' in e['detail']]
    segment['end_epoch'] = max([segment['start_epoch'] - 1, *epochs])
    # The checkpoint can be durable even when its I/O charge was interrupted.
    epoch_charges = [e for e in charges if 'epoch' in e['detail']]
    if epoch_charges and epoch_charges[-1]['detail']['epoch'] > segment['end_epoch'] and attempt.checkpoint.is_file():
        payload = load_checkpoint(attempt.checkpoint, ledger=ledger)
        entry = payload['ledger_entry']
        if entry == epoch_charges[-1] and payload['next_epoch'] - 1 == segment['end_epoch'] + 1:
            if payload['identity']['attempt_id'] != attempt.attempt_id or payload['identity']['run_identity'] != run.identity['identity_id']:
                raise protocol.ProtocolError('interrupted checkpoint identity differs')
            segment['end_epoch'] += 1
            segment['recovered_publication'] = {'epoch': segment['end_epoch'], 'charge_id': entry['charge_id'],
                                                'checkpoint_digest': payload_digest(payload)}
    if 'status' not in segment:
        terminal = charges[-1]['detail']
        if terminal.get('status') == 'finished':
            segment['status'] = 'pass'
        else:
            segment.update(status='fail', reason=terminal.get('reason', 'worker interrupted'))
    segment.update(seconds=sum(e['seconds'] for e in charges), charge_ids=[e['charge_id'] for e in charges])
    artifacts.atomic_write_json(path, {'segments': [*segments, segment]})
    journal.unlink()


def verify_segments(run, condition, attempt, ledger):
    segments = artifacts.read_json(attempt.root / 'segments.json')['segments']
    seen = set()
    last = 0
    for segment in segments:
        ids = segment['charge_ids']
        if not ids or len(set(ids)) != len(ids) or any(i in seen or i not in ledger for i in ids):
            raise protocol.ProtocolError('saved segment charge linkage differs')
        charges = [ledger[i] for i in ids]
        seen.update(ids)
        gpu = segment['environment']['environment']['gpu']
        if (any(e['kind'] not in ('sample', 'fit') or e['detail'].get('condition') != condition.slug() or e['detail'].get('attempt') != attempt.attempt_id
                or e['detail'].get('gpu') != gpu for e in charges)
                or not np.isclose(segment['seconds'], sum(e['seconds'] for e in charges), rtol=0, atol=1e-12)):
            raise protocol.ProtocolError('saved segment timing differs')
        first, end = segment['start_epoch'], segment['end_epoch']
        if first != last + 1 or end < first - 1:
            raise protocol.ProtocolError('saved segment epoch bounds differ')
        epochs = [e['detail']['checkpoint_epoch'] for e in charges if 'checkpoint_epoch' in e['detail']]
        recovered = segment.get('recovered_publication')
        if recovered:
            entry = ledger.get(recovered['charge_id'])
            if (segment['status'] != 'fail' or recovered['charge_id'] not in ids or
                    entry['detail'].get('epoch') != end or recovered['epoch'] != end or
                    len(recovered['checkpoint_digest']) != 64):
                raise protocol.ProtocolError('recovered checkpoint publication differs')
            epochs.append(end)
        if epochs != list(range(first, end + 1)):
            raise protocol.ProtocolError('saved segment committed epochs differ')
        last = end
        if segment['status'] == 'pass':
            verify_probe(segment['environment'], run.purpose)
            if first > 1:
                verify_replay(segment['replay'])
        elif segment['status'] != 'fail' or not segment.get('reason'):
            raise protocol.ProtocolError('saved failed segment lacks reason')
    expected = {e['charge_id'] for e in ledger.values() if e['kind'] in ('sample', 'fit')
                and e['detail'].get('condition') == condition.slug() and e['detail'].get('attempt') == attempt.attempt_id}
    if seen != expected:
        raise protocol.ProtocolError('saved segment ledger coverage differs')
    if (attempt.root / 'diagnostics.json').exists():
        payload = load_checkpoint(attempt.checkpoint, ledger=run.ledger())
        if last != payload['next_epoch'] - 1:
            raise protocol.ProtocolError('saved segment coverage differs from completed checkpoint')


def environment(device):
    cuda = device == 'cuda'
    driver = None
    if cuda:
        driver = subprocess.check_output(['nvidia-smi', '--query-gpu=driver_version',
                                          '--format=csv,noheader'], text=True).strip()
    return {'hostname': socket.gethostname(), 'platform': platform.platform(),
            'cwd': str(Path.cwd()), 'device': device,
            'gpu': torch.cuda.get_device_name() if cuda else None,
            'ordinal': torch.cuda.current_device() if cuda else None,
            'torch': str(torch.__version__), 'cuda': torch.version.cuda,
            'driver': driver, 'precision': 'float32', 'amp': False,
            'cudnn': torch.backends.cudnn.version(),
            'deterministic': torch.are_deterministic_algorithms_enabled(),
            'cudnn_deterministic': torch.backends.cudnn.deterministic,
            'matmul_tf32': torch.backends.cuda.matmul.allow_tf32,
            'cudnn_tf32': torch.backends.cudnn.allow_tf32,
            'workspace': os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
            'threads': torch.get_num_threads()}


def validate_environment(record, purpose):
    if purpose == 'formal':
        required = (record['device'] == 'cuda', record['gpu'] in protocol.ALLOWED_FORMAL_GPUS,
                    bool(record['driver']), bool(record['cuda']), bool(record['cudnn']),
                    record['precision'] == 'float32', not record['amp'],
                    record['deterministic'], record['cudnn_deterministic'],
                    not record['matmul_tf32'], not record['cudnn_tf32'],
                    record['workspace'] in (':4096:8', ':16:8'), record['threads'] == 1)
        if not all(required):
            raise protocol.ProtocolError('unsupported formal execution environment')
    return record


def replay_receipt(saved, observed, labels):
    a, b = engine.metrics(saved, labels), engine.metrics(observed, labels)
    difference = abs(a['MAE'] - b['MAE']) / max(1., a['MAE'], b['MAE'])
    return {'saved': a, 'observed': b, 'normalized_mae_difference': difference,
            'max_prediction_difference': float(np.max(np.abs(saved - observed))),
            'tolerance': protocol.CUDA_REPEAT_TOLERANCE,
            'status': 'pass' if difference <= protocol.CUDA_REPEAT_TOLERANCE else 'fail'}


def probe(fit, index, anchor, settings):
    settings.validate()
    net = model.build_model(seed=0, device=settings.device)
    opt = model.build_optimizer(net)
    loss = model.window_squared_error(net, fit.arrays.train_inputs[0], fit.arrays.train_targets[0],
        scale=fit.scale, alpha=1., index=index, chunk=settings.node_chunk,
        contexts=fit.arrays.node_keys[:, 0], denominator=fit.arrays.node_count * protocol.HORIZON,
        device=settings.device)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
    opt.step()
    if not torch.isfinite(loss) or not all(torch.isfinite(p).all() for p in net.parameters()):
        raise protocol.ProtocolError('operator probe nonfinite')
    if not np.array_equal(anchor.node_keys, fit.arrays.node_keys) or not np.array_equal(anchor.validation_targets, fit.arrays.validation_targets):
        raise protocol.ProtocolError('historical anchor grid differs')
    net.load_state_dict({k: torch.from_numpy(v) for k, v in anchor.parameters.items()})
    prediction = model.predict(net, fit.arrays.validation_inputs, scale=fit.scale, alpha=0., index=None,
        chunk=protocol.NODE_CHUNK, contexts=fit.arrays.node_keys[:, 0], device=settings.device)
    replay = replay_receipt(anchor.validation_prediction, prediction, fit.arrays.validation_targets)
    return {'environment': validate_environment(environment(settings.device), settings.purpose), 'loss': float(loss.detach()),
            'gradient_norm': float(norm), 'anchor_replay': replay, 'status': replay['status']}


def snapshot(trajectory, identity, ledger_entry):
    return {'kind': 't010-epoch-checkpoint', 'identity': identity,
            'identity_id': protocol.content_sha256(identity), 'ledger_entry': ledger_entry,
            'next_epoch': len(trajectory.history) + 1, 'update_number': len(trajectory.updates),
            'model': temporal.clone_state_dict(trajectory.model),
            'optimizer': temporal.deepcopy_state(trajectory.optimizer.state_dict()),
            'rng': temporal.random_states(trajectory.settings.device),
            'history': trajectory.history, 'updates': trajectory.updates,
            'best': trajectory.best, 'initial': trajectory.initial,
            'latest_prediction': trajectory.latest_prediction,
            'validation_targets': trajectory.arrays.validation_targets.copy()}


def save_checkpoint(path, payload):
    # A single atomic file binds the serialized payload and its complete byte digest.
    buffer = io.BytesIO()
    torch.save({**payload, 'payload_id': payload_digest(payload)}, buffer)
    body = buffer.getvalue()
    artifacts.atomic_write_bytes(path, body + b'\nT010-SHA256:' + hashlib.sha256(body).hexdigest().encode())


def load_checkpoint(path, identity=None, ledger=None):
    raw = Path(path).read_bytes()
    footer = b'\nT010-SHA256:'
    body, marker, digest = raw.rpartition(footer)
    if not marker or hashlib.sha256(body).hexdigest().encode() != digest:
        raise protocol.ProtocolError('checkpoint file digest differs')
    payload = torch.load(io.BytesIO(body), map_location='cpu', weights_only=False)
    if not isinstance(payload, dict) or payload.pop('payload_id', None) != payload_digest(payload):
        raise protocol.ProtocolError('checkpoint payload digest differs')
    if payload.get('kind') != 't010-epoch-checkpoint' or payload['identity_id'] != protocol.content_sha256(payload['identity']):
        raise protocol.ProtocolError('checkpoint scientific identity differs')
    if identity is not None and payload['identity'] != identity:
        raise protocol.ProtocolError('checkpoint belongs to different trajectory')
    if ledger is not None and payload['ledger_entry'] not in ledger.entries:
        raise protocol.ProtocolError('checkpoint ledger transaction missing')
    epochs = payload['next_epoch'] - 1
    if not 1 <= epochs <= payload['identity']['settings']['epochs']:
        raise protocol.ProtocolError('checkpoint epoch outside fixed budget')
    selected = engine.validate_history(payload['history'], payload['updates'], epochs)
    if payload['update_number'] != len(payload['updates']) or selected['epoch'] != payload['best']['epoch']:
        raise protocol.ProtocolError('checkpoint epoch or best mismatch')
    labels = payload['validation_targets']
    for prediction, row in ((payload['latest_prediction'], payload['history'][-1]),
                            (payload['best']['prediction'], selected)):
        scores = engine.metrics(prediction, labels)
        if scores != {'MAE': row['validation_MAE'], 'MSE': row['validation_MSE']}:
            raise protocol.ProtocolError('checkpoint validation scores differ')
    for weights in (payload['model'], payload['best']['model_state']):
        _validate_model_state(weights, 'T010 checkpoint')
    if engine.metrics(payload['best']['prediction'], labels) != payload['best']['validation']:
        raise protocol.ProtocolError('checkpoint best score differs')
    for item in payload['optimizer']['state'].values():
        if any(torch.is_tensor(v) and not torch.isfinite(v).all() for v in item.values()):
            raise protocol.ProtocolError('checkpoint optimizer nonfinite')
    return payload


def payload_digest(payload):
    """Hash the logical checkpoint contents independently of torch serialization."""
    h = hashlib.sha256()

    def visit(item):
        if torch.is_tensor(item):
            visit(item.detach().cpu().numpy())
        elif isinstance(item, np.ndarray):
            h.update(protocol.canonical_json(['array', str(item.dtype), list(item.shape)]).encode())
            h.update(item.tobytes())
        elif isinstance(item, dict):
            h.update(b'{')
            for key in sorted(item, key=str):
                visit(key)
                visit(item[key])
            h.update(b'}')
        elif isinstance(item, (tuple, list)):
            h.update(b'[')
            for value in item:
                visit(value)
            h.update(b']')
        else:
            h.update(protocol.canonical_json(item).encode() + b'\0')

    visit(payload)
    return h.hexdigest()


def restore(trajectory, payload):
    if not np.array_equal(payload['validation_targets'], trajectory.arrays.validation_targets):
        raise protocol.ProtocolError('checkpoint validation labels differ')
    trajectory.model.load_state_dict(payload['model'])
    replay = replay_receipt(payload['latest_prediction'], trajectory.predict(trajectory.arrays.validation_inputs),
                            trajectory.arrays.validation_targets)
    if replay['status'] != 'pass':
        return replay
    trajectory.optimizer.load_state_dict(payload['optimizer'])
    temporal.restore_random_states(payload['rng'], trajectory.settings.device)
    for field in ('history', 'updates', 'best', 'initial', 'latest_prediction'):
        setattr(trajectory, field, payload[field])
    return replay
