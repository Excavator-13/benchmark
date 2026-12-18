"""Validation-only admission for the exact T010 condition matrix."""
import numpy as np

from . import artifacts, data, engine, historical, protocol, state


def choose(payloads):
    matrix = protocol.condition_matrix()
    if set(payloads) != {c.slug() for c in matrix}:
        raise protocol.ProtocolError('validation requires exactly 48 trajectories')
    labels = payloads[matrix[0].slug()]['validation_targets']
    repeats = {}
    for seed in protocol.MODEL_SEEDS:
        digests = {payloads[c.slug()]['identity']['initial_digest'] for c in matrix if c.model_seed == seed}
        if len(digests) != 1:
            raise protocol.ProtocolError('paired initialization differs')
    for condition in matrix:
        payload = payloads[condition.slug()]
        if payload['identity']['condition'] != condition.identity_payload() or not np.array_equal(payload['validation_targets'], labels):
            raise protocol.ProtocolError('validation identity/grid differs')
        if payload['next_epoch'] != payload['identity']['settings']['epochs'] + 1:
            raise protocol.ProtocolError('validation trajectory incomplete')
        selected = engine.validate_history(payload['history'], payload['updates'], payload['next_epoch'] - 1)
        if selected['epoch'] != payload['best']['epoch'] or engine.metrics(payload['best']['prediction'], labels) != payload['best']['validation']:
            raise protocol.ProtocolError('validation selected evidence differs')
        if condition.repeat == 'a':
            pair = protocol.Condition(condition.method, condition.alpha, condition.model_seed, 'b', condition.graph_seed)
            repeats[condition.slug()] = state.replay_receipt(payload['best']['prediction'], payloads[pair.slug()]['best']['prediction'], labels)
    scores = {}
    for alpha in protocol.FUSION_ALPHAS:
        values = []
        for seed in protocol.MODEL_SEEDS:
            real = payloads[protocol.Condition('cosine', alpha, seed, 'a').slug()]['best']['validation']['MSE']
            shuffled = [payloads[protocol.Condition('shuffled_cosine', alpha, seed, 'a', g).slug()]['best']['validation']['MSE'] for g in protocol.SHUFFLE_SEEDS]
            values.append((real + float(np.mean(shuffled))) / 2)
        scores[str(alpha)] = float(np.mean(values))
    selected = min(protocol.FUSION_ALPHAS, key=lambda a: (scores[str(a)], a))
    result = {'status': 'pass' if all(r['status'] == 'pass' for r in repeats.values()) else 'fail',
              'selected_alpha': selected, 'sensitivity_alpha': next(a for a in protocol.FUSION_ALPHAS if a != selected),
              'scores': scores, 'repetition': repeats, 'test_observations_used': False,
              'checkpoints': {slug: state.payload_digest(payload) for slug, payload in payloads.items()}}
    result['admission_id'] = protocol.content_sha256(result)
    return result


def load_completed(run):
    result = {}
    ledger = run.ledger()
    from . import stages
    preflight = artifacts.read_json(run.paths.preflight_json)
    for condition in protocol.condition_matrix():
        for attempt in run.attempts(condition.slug()):
            if (attempt.root / 'diagnostics.json').is_file():
                payload = state.load_checkpoint(attempt.checkpoint, ledger=ledger)
                identity = payload['identity']
                if identity['run_identity'] != run.identity['identity_id'] or identity['attempt_id'] != attempt.attempt_id:
                    raise protocol.ProtocolError('validation checkpoint belongs to a different run or attempt')
                if identity['graph'] != stages.index_for(run, condition).identity or identity['data']['content_id'] != preflight['checks']['data']['identity']['content_id']:
                    raise protocol.ProtocolError('validation scientific graph or data identity differs')
                diagnostics = artifacts.read_json(attempt.root / 'diagnostics.json')
                if (diagnostics['history'] != payload['history'] or diagnostics['updates'] != payload['updates']
                    or diagnostics['initial_digest'] != identity['initial_digest']
                    or diagnostics['best_epoch'] != payload['best']['epoch']
                    or diagnostics['best_model_digest'] != historical.model_state_digest(payload['best']['model_state'])):
                    raise protocol.ProtocolError('validation diagnostics differ from sealed checkpoint')
                learning = diagnostics.get('diagnostics')
                if not isinstance(learning, dict):
                    raise protocol.ProtocolError('missing learning diagnostics')
                try:
                    for phase in ('initial', 'selected'):
                        for split in ('train', 'validation'):
                            scores = learning[phase][split]
                            if set(scores) != {'MAE', 'MSE'} or any(not np.isfinite(v) or v < 0 for v in scores.values()):
                                raise protocol.ProtocolError('invalid learning metrics')
                    if learning != payload.get('learning_diagnostics'):
                        raise protocol.ProtocolError('learning diagnostics differ from sealed completion evidence')
                    expected = engine.diagnostics(payload['initial'], payload['learning_diagnostics']['selected'], payload['history'],
                        payload['next_epoch'] - 1, float(np.mean(np.abs(payload['validation_targets'], dtype=np.float64))))
                    if learning != expected or learning['selected']['validation'] != payload['best']['validation']:
                        raise protocol.ProtocolError('learning diagnostics disagree with checkpoint/history')
                except (KeyError, TypeError, ValueError) as exc:
                    raise protocol.ProtocolError('invalid learning diagnostics') from exc
                chosen = state.load_checkpoint(attempt.best_checkpoint, ledger=ledger)
                if state.payload_digest(chosen) != state.payload_digest(payload):
                    raise protocol.ProtocolError('best checkpoint differs from epoch checkpoint')
                with np.load(attempt.validation_prediction, allow_pickle=False) as arrays:
                    if not np.array_equal(arrays['prediction'], payload['best']['prediction']) or not np.array_equal(arrays['targets'], payload['validation_targets']):
                        raise protocol.ProtocolError('validation prediction artifact differs')
                result[condition.slug()] = payload
                break
    return result


def validate_historical(run, labels):
    receipt = artifacts.read_json(run.paths.inputs_dir / 'historical-preflight.json')
    saved = artifacts.read_json(run.paths.inputs_dir / 'historical-validation.json')
    if receipt['status'] != 'pass' or len(receipt['checkpoint_audits']) != 54:
        raise protocol.ProtocolError('historical source has not passed validation')
    checks = {item['slug']: item for item in receipt['fit_checks']}
    validation_path = run.paths.inputs_dir / 'historical-validation.npz'
    if not validation_path.is_file():
        raise protocol.ProtocolError('missing historical validation predictions')
    with np.load(validation_path, allow_pickle=False) as arrays:
        if set(arrays.files) != {'targets', 'keys', *checks} or not np.array_equal(arrays['targets'], labels):
            raise protocol.ProtocolError('historical validation grid or inventory differs')
        if len(checks) != 54:
            raise protocol.ProtocolError('historical condition inventory differs')
        if data.node_keys_sha256(arrays['keys']) != artifacts.read_json(run.paths.inputs_dir / 'data-identity.json')['node_keys_sha256']:
            raise protocol.ProtocolError('historical validation keys differ')
        records = saved['records']['a'] + saved['records']['b']
        by_id = {row['condition_id']: row for row in records}
        for slug, check in checks.items():
            prediction = arrays[slug]
            scores = engine.metrics(prediction, labels)
            record = by_id.get(check['condition_id'])
            if (record is None or historical.summary_array_sha256(prediction) != receipt['validation_prediction_sha256'][slug]
                or historical.report_array_sha256(arrays['targets']) != check['targets_sha256']
                or any(not np.isclose(scores[k], record['validation'][k], rtol=1e-10, atol=1e-10) for k in scores)):
                raise protocol.ProtocolError(f'historical validation evidence differs: {slug}')
            if slug.endswith('a'):
                replay = state.replay_receipt(prediction, arrays[slug[:-1] + 'b'], labels)
                entry = saved['admission']['repetition']['entries'].get(slug)
                if (replay['status'] != 'pass' or entry is None
                    or not np.isclose(entry['normalized_difference'], replay['normalized_mae_difference'])
                    or not np.isclose(entry['max_absolute_prediction_difference'], replay['max_prediction_difference'])):
                    raise protocol.ProtocolError(f'historical validation repetition differs: {slug}')
        if saved['admission']['status'] != 'pass' or historical._recompute_t007_selection(records)['selected_alpha'] != .5:
            raise protocol.ProtocolError('historical admission differs')


def validate(run):
    payloads = load_completed(run)
    result = choose(payloads)
    validate_historical(run, next(iter(payloads.values()))['validation_targets'])
    path = run.paths.validation_dir / 'admission.json'
    if path.exists() and artifacts.read_json(path) != result:
        raise protocol.ProtocolError('frozen admission differs')
    artifacts.atomic_write_json(path, result)
    return result
