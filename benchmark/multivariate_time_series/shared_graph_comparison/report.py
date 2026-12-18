"""Raw-unit T010 reports and paired graph claims from aligned saved arrays."""
from pathlib import Path
import time

import numpy as np

from . import artifacts, data, historical, model, protocol, resources, selection, stages, state
from benchmark.nograph_baseline import protocol as p01


def paired_benefit(real, reference):
    absolute = [float(b - a) for a, b in zip(real, reference)]
    relative = [delta / b if b > 0 else None for delta, b in zip(absolute, reference)]
    passed = all(v is not None for v in relative) and sum(v > 0 for v in relative) >= 2 and float(np.median(relative)) >= .01
    return {'absolute': absolute, 'relative': relative, 'pass': passed,
            'median': float(np.median(relative)) if all(v is not None for v in relative) else None}


def summarize(predictions, labels, masks, alpha):
    methods = {key: historical._score_method(value, labels, masks) for key, value in predictions.items() if not key.startswith('repeat-b-')}
    for method in methods.values():
        method['overall']['nodes'] = labels.shape[1]
        method['overall']['element_share'] = 1.
        for axis in ('windows', 'horizons'):
            for row in method[axis].values():
                row['nodes'] = labels.shape[1]
                row['element_share'] = row['elements'] / labels.size
        for group in method['groups'].values():
            group['element_share'] = group['elements'] / labels.size
            group['node_share'] = group['nodes'] / labels.shape[1]
        method['baseline_differences'] = {name: {metric: method['overall'][metric] - methods[name]['overall'][metric]
            for metric in ('MAE', 'MSE', 'RMSE')} for name in ('LastValue', 'SharedRidge')}

    def compare(scope, selected, branch, shuffle):
        def mae(key):
            scores = methods[key]
            return scores['overall' if scope is None else 'groups']['MAE'] if scope is None else scores['groups'][scope]['MAE']
        real = [mae(protocol.Condition(branch, selected, s, 'a').predict_key()) if branch == 'cosine' else mae(f'published-a{selected:g}-s{s}') for s in protocol.MODEL_SEEDS]
        own = [mae(f'self-a0-s{s}') for s in protocol.MODEL_SEEDS]
        controls = [float(np.mean([mae(protocol.Condition(shuffle, selected, s, 'a', g).predict_key()) if branch == 'cosine' else mae(f'shuffled-a{selected:g}-s{s}-g{g}') for g in protocol.SHUFFLE_SEEDS])) for s in protocol.MODEL_SEEDS]
        return {'self': paired_benefit(real, own), 'shuffle': paired_benefit(real, controls)}

    selected = [methods[protocol.Condition('cosine', alpha, s, 'a').predict_key()]['overall']['RMSE'] for s in protocol.MODEL_SEEDS]
    rmse = float(np.mean(selected))
    baseline = methods['LastValue']['overall']['RMSE']
    rmse_pass = rmse <= 1.01 * baseline
    comparisons = {}
    for scope in [None, *masks]:
        if scope is not None and not masks[scope].any():
            continue
        comparison = compare(scope, alpha, 'cosine', 'shuffled_cosine')
        comparison['pass'] = comparison['self']['pass'] and comparison['shuffle']['pass'] and rmse_pass
        comparisons[scope or 'overall'] = comparison
    passing = [name for name, c in comparisons.items() if c['pass']]
    complementary = []
    published_groups = {}
    node_errors = {}
    if passing:
        for scope in masks:
            if not masks[scope].any() or comparisons[scope]['self']['pass']:
                continue
            published = compare(scope, .5, 'published', 'shuffled')
            published_groups[scope] = published
            if published['self']['pass'] and published['shuffle']['pass']:
                complementary.append(scope)
        for seed in protocol.MODEL_SEEDS:
            own = np.abs(predictions[f'self-a0-s{seed}'] - labels).mean(axis=(0, 2))
            cosine = np.abs(predictions[protocol.Condition('cosine', alpha, seed, 'a').predict_key()] - labels).mean(axis=(0, 2))
            published = np.abs(predictions[f'published-a0.5-s{seed}'] - labels).mean(axis=(0, 2))
            node_errors[str(seed)] = {'cosine_vs_self': (own - cosine).tolist(), 'published_vs_self': (own - published).tolist()}
    same_alpha = {}
    for candidate in protocol.FUSION_ALPHAS:
        same_alpha[str(candidate)] = {str(seed): {metric: methods[protocol.Condition('cosine', candidate, seed, 'a').predict_key()]['overall'][metric] - methods[f'published-a{candidate:g}-s{seed}']['overall'][metric]
            for metric in ('MAE', 'MSE', 'RMSE')} for seed in protocol.MODEL_SEEDS}
    return {'methods': methods, 'selected_alpha': alpha, 'historical_alpha': .5,
            'sensitivity_alpha': next(a for a in protocol.FUSION_ALPHAS if a != alpha),
            'claim_scope': 'overall' if 'overall' in passing else ('prespecified_groups' if passing else 'none'),
            'comparisons': comparisons, 'rmse': {'cosine_mean': rmse, 'lastvalue': baseline, 'pass': rmse_pass},
            'passing_scopes': passing, 'fusion_candidate_groups': complementary,
            'fusion_reason': 'independent published benefit in a qualifying complementary group' if complementary else 'no qualifying complementary group',
            'published_group_comparisons': published_groups, 'node_error_pairs': node_errors,
            'same_alpha_cosine_minus_published': same_alpha,
            'interpretation': ['fixed-period development evaluation; historical test data already viewed',
                'published graph cutoff unknown', 'shuffle changes topology and weight assignment',
                'whole weighted relation only; a direct occupational-input control and separate fusion protocol would be required']}


def test_repeats(predictions, labels):
    result = {}
    for condition in protocol.condition_matrix():
        if condition.repeat == 'a':
            b = protocol.Condition(condition.method, condition.alpha, condition.model_seed, 'b', condition.graph_seed)
            result[condition.slug()] = state.replay_receipt(predictions[condition.npz_key()], predictions[b.npz_key()], labels)
    return result


def generate(run, demand_path, t007_run, ridge_archive, device):
    with resources.worker(run), resources.ActiveStage(run, 'report') as active:
        fit = stages.checked_fit(run, demand_path)
        active.check()
        admission = selection.validate(run)
        data.require_admission(admission)
        settings = stages.settings_for(run, device)
        payloads = selection.load_completed(run)
        anchor = historical.load_historical_anchor(run.paths.inputs_dir / 'anchor')
        probe = state.probe(fit, stages.index_for(run, protocol.sample_conditions()[0]), anchor, settings)
        artifacts.atomic_write_json(run.paths.report_dir / 'environment-probe.json', probe)
        if probe['status'] != 'pass':
            raise protocol.ProtocolError('report environment anchor replay failed')
        replays = {}
        for condition in protocol.condition_matrix():
            active.check()
            net = model.build_model(seed=condition.model_seed, device=device)
            net.load_state_dict(payloads[condition.slug()]['best']['model_state'])
            observed = model.predict(net, fit.arrays.validation_inputs, scale=fit.scale,
                alpha=condition.alpha, index=stages.index_for(run, condition), chunk=settings.node_chunk,
                contexts=fit.arrays.node_keys[:, 0], device=device)
            replays[condition.slug()] = state.replay_receipt(payloads[condition.slug()]['best']['prediction'], observed, fit.arrays.validation_targets)
        artifacts.atomic_write_json(run.paths.report_dir / 'validation-replays.json', replays)
        if any(r['status'] != 'pass' for r in replays.values()):
            raise protocol.ProtocolError('report selected weights failed validation replay')
        data.TEST_ACCESS.arm('report')
        try:
            report_data = data.load_report_arrays(demand_path=demand_path)
            audit = historical.validate_historical_run(t007_run, **stages.expected_history(fit, run.purpose))
            active.check()
            if not np.array_equal(report_data.node_keys, fit.arrays.node_keys) or report_data.identity['source_sha256'] != fit.identity['source_sha256']:
                raise protocol.ProtocolError('report grid differs')
            old = historical.load_historical_report(t007_run, admission=admission, report_data=report_data, audit=audit)
            ridge = historical.load_frozen_shared_ridge(ridge_archive, admission=admission, fit_data=fit, report_data=report_data, historical_report=old)
            predictions = dict(old.predictions)
            predictions['LastValue'] = historical.verify_last_value_reference(admission=admission, test_inputs=report_data.test_inputs,
                labels=report_data.test_targets).prediction
            predictions['SharedRidge'] = ridge.prediction
            inference = {}
            for condition in protocol.condition_matrix():
                active.check()
                started = time.perf_counter()
                net = model.build_model(seed=condition.model_seed, device=device)
                net.load_state_dict(payloads[condition.slug()]['best']['model_state'])
                predictions[condition.npz_key()] = model.predict(net, report_data.test_inputs, scale=fit.scale,
                    alpha=condition.alpha, index=stages.index_for(run, condition), chunk=settings.node_chunk,
                    contexts=report_data.node_keys[:, 0], device=device)
                inference[condition.slug()] = {'gpu': state.environment(device)['gpu'], 'seconds': time.perf_counter() - started}
            masks = {k: v for k, v in old.activity_masks.items() if v.dtype == np.bool_}
            coverage = stages.index_for(run, protocol.sample_conditions()[0]).coverage
            masks.update({'published_covered': old.coverage, 'published_uncovered': ~old.coverage,
                          'cosine_covered': coverage, 'cosine_uncovered': ~coverage})
            labels = report_data.test_targets
            repeats = test_repeats(predictions, labels)
            artifacts.atomic_write_npz(run.paths.report_dir / 'predictions.npz', predictions)
            artifacts.atomic_write_npz(run.paths.report_dir / 'evidence.npz', {'labels': labels, 'keys': report_data.node_keys,
                'starts': np.array(protocol.TEST_STARTS), 'horizons': np.arange(1, protocol.HORIZON + 1),
                'target_months': np.array([p01.window_target_months(s) for s in protocol.TEST_STARTS]), **masks})
            artifacts.atomic_write_json(run.paths.report_dir / 'inference.json', inference)
            artifacts.atomic_write_json(run.paths.report_dir / 'test-repetitions.json', repeats)
            historical.persist_historical_report(old, run.paths.report_dir / 'historical')
            artifacts.atomic_write_json(run.paths.report_dir / 'historical' / 'original-report.json', old.report)
            artifacts.atomic_write_json(run.paths.report_dir / 'ridge-receipt.json', ridge.receipt)
            if any(r['status'] != 'pass' for r in repeats.values()):
                raise protocol.ProtocolError('test repetition failed')
            result = summarize(predictions, labels, masks, admission['selected_alpha'])
            result['device_costs'] = device_costs(run, inference)
            result['receipt_digests'] = receipt_digests(run)
            artifacts.atomic_write_json(run.paths.report_dir / 'report.json', result)
        finally:
            data.TEST_ACCESS.disarm()
        artifacts.write_manifest(run.root)
    return result


def receipt_digests(run):
    """Bind immutable supporting receipts to the reported result."""
    paths = [run.paths.preflight_json]
    for directory in (run.paths.inputs_dir, run.paths.graph_dir, run.paths.cost_dir,
                      run.paths.validation_dir, run.paths.fits_dir, run.paths.report_dir):
        paths.extend(path for path in directory.rglob('*.json') if path != run.paths.report_dir / 'report.json')
    paths.extend(run.paths.graph_dir.rglob('*.npz'))
    paths.extend(run.paths.inputs_dir.rglob('*.npz'))
    return {path.relative_to(run.root).as_posix(): protocol.sha256_file(path) for path in sorted(paths)}


def device_costs(run, inference):
    training = {}
    for entry in run.ledger().entries:
        detail = entry['detail']
        if 'condition' in detail and 'gpu' in detail:
            slug = detail['condition']
            gpu = str(detail['gpu'])
            training.setdefault(slug, {}).setdefault(gpu, 0.)
            training[slug][gpu] += entry['seconds']
    devices = {method: set() for method in protocol.METHODS}
    cross_card = []
    for condition in protocol.condition_matrix():
        devices[condition.method].update(training.get(condition.slug(), {}))
        if condition.repeat == 'a':
            b = protocol.Condition(condition.method, condition.alpha, condition.model_seed, 'b', condition.graph_seed)
            if len(set(training.get(condition.slug(), {})) | set(training.get(b.slug(), {}))) > 1:
                cross_card.append(condition.slug())
    confounded = bool(devices['cosine'] and devices['shuffled_cosine'] and devices['cosine'].isdisjoint(devices['shuffled_cosine']))
    return {'training': training, 'inference': inference, 'cross_card_repeats': cross_card,
            'device_distribution': {k: sorted(v) for k, v in devices.items()},
            'device_confounded': confounded,
            'interpretation_limit': 'Cosine versus shuffle benefits are conditional on fully confounded GPU allocation; graph attribution is unsupported.' if confounded else None}


def recompute(run, output):
    output = artifacts.resolve_helper_output(output)
    if output.is_relative_to(run.root.resolve()) or output.exists():
        raise protocol.ProtocolError('recompute needs a new external output path')
    with resources.worker(run):
        with resources.ActiveStage(run, 'recompute') as active:
            verification = artifacts.verify_manifest(run.root, allow_extra=True)
            if verification['status'] != 'pass':
                raise protocol.ProtocolError(f'saved evidence manifest differs: {verification}')
            active.check()
            state.require_saved_evidence(run, reported=True)
            payloads = selection.load_completed(run)
            choice = selection.choose(payloads)
            selection.validate_historical(run, next(iter(payloads.values()))['validation_targets'])
            if choice != artifacts.read_json(run.paths.validation_dir / 'admission.json') or choice['status'] != 'pass':
                raise protocol.ProtocolError('saved validation admission differs')
            state.verify_probe(artifacts.read_json(run.paths.report_dir / 'environment-probe.json'), run.purpose)
            replays = artifacts.read_json(run.paths.report_dir / 'validation-replays.json')
            if set(replays) != set(payloads):
                raise protocol.ProtocolError('saved validation replay inventory differs')
            for slug, replay in replays.items():
                state.verify_replay(replay, payloads[slug]['best']['validation'])
            with np.load(run.paths.report_dir / 'predictions.npz', allow_pickle=False) as archive:
                predictions = dict(archive)
            with np.load(run.paths.report_dir / 'evidence.npz', allow_pickle=False) as archive:
                labels = archive['labels']
                masks = {k: archive[k] for k in archive.files if archive[k].dtype == np.bool_}
                keys = archive['keys']
                if not np.array_equal(archive['starts'], protocol.TEST_STARTS) or not np.array_equal(archive['horizons'], np.arange(1, protocol.HORIZON + 1)) or not np.array_equal(archive['target_months'], [p01.window_target_months(s) for s in protocol.TEST_STARTS]):
                    raise protocol.ProtocolError('saved test coordinates differ')
                if data.node_keys_sha256(keys) != artifacts.read_json(run.paths.inputs_dir / 'data-identity.json')['node_keys_sha256']:
                    raise protocol.ProtocolError('saved test node keys differ')
                coverage = stages.index_for(run, protocol.sample_conditions()[0]).coverage
                if not np.array_equal(masks['cosine_covered'], coverage) or not np.array_equal(masks['cosine_uncovered'], ~coverage):
                    raise protocol.ProtocolError('saved cosine coverage differs')
            historical_dir = run.paths.report_dir / 'historical'
            original = artifacts.read_json(historical_dir / 'original-report.json')
            with np.load(historical_dir / 'historical-predictions.npz', allow_pickle=False) as bundle:
                old_predictions = dict(bundle)
            with np.load(historical_dir / 'historical-evidence.npz', allow_pickle=False) as bundle:
                if not np.array_equal(bundle['labels'], labels) or not np.array_equal(bundle['keys'], keys):
                    raise protocol.ProtocolError('saved historical grid differs')
                if not np.array_equal(bundle['coverage'], masks['published_covered']) or not np.array_equal(~bundle['coverage'], masks['published_uncovered']):
                    raise protocol.ProtocolError('saved published coverage differs')
                for name in ('activity_inactive', 'activity_low', 'activity_medium', 'activity_high', 'constant_train27', 'nonconstant_train27'):
                    if not np.array_equal(bundle['mask_' + name], masks[name]):
                        raise protocol.ProtocolError(f'saved historical mask differs: {name}')
                    from .graph import t009_array_sha256
                    expected = artifacts.read_json(run.paths.preflight_json)['checks']['data']['activity_masks'][name]
                    if t009_array_sha256(masks[name]) != expected['sha256']:
                        raise protocol.ProtocolError(f'saved preflight mask differs: {name}')
            active.check()
            if any(not np.array_equal(value, predictions[key]) for key, value in old_predictions.items()):
                raise protocol.ProtocolError('saved historical predictions differ from unified evidence')
            old_methods = historical._recompute_historical_methods(old_predictions, labels, masks['published_covered'],
                {k: v for k, v in masks.items() if k.startswith('activity_') or k in ('constant_train27', 'nonconstant_train27')})
            differences = historical._deep_numeric_difference(old_methods, original['methods'], 'methods')
            if differences:
                raise protocol.ProtocolError(f'historical metric recomputation differs: {differences[:5]}')
            old_validation = artifacts.read_json(run.paths.inputs_dir / 'historical-validation.json')
            old_repeats = historical._recompute_test_repetition(old_predictions, labels,
                device=old_validation['settings']['device'], admission=old_validation['admission'])
            differences = historical._deep_numeric_difference(old_repeats, original['test_repetition'], 'test_repetition')
            if differences:
                raise protocol.ProtocolError(f'historical repetition recomputation differs: {differences[:5]}')
            imported = artifacts.read_json(historical_dir / 'historical-import-receipt.json')
            audit = artifacts.read_json(historical_dir / 'historical-report-audit.json')
            if (imported['status'] != 'pass' or imported != audit['receipt']
                    or imported['admission_id'] != choice['admission_id']
                    or imported['report_id'] != original['report_id']
                    or imported['saved_prediction_file_sha256'] != protocol.sha256_file(historical_dir / 'historical-predictions.npz')
                    or imported['saved_evidence_file_sha256'] != protocol.sha256_file(historical_dir / 'historical-evidence.npz')
                    or not imported['old_scores_match'] or not imported['test_repetition_match']):
                raise protocol.ProtocolError('saved historical import receipt differs')
            ridge = artifacts.read_json(run.paths.report_dir / 'ridge-receipt.json')
            ridge_id = ridge['identity']
            if (ridge['status'] != 'pass' or not ridge['saved_metrics_recomputed']
                    or ridge_id['test_labels_sha256'] != historical.report_array_sha256(labels)
                    or ridge_id['test_prediction_sha256'] != historical.report_array_sha256(predictions['SharedRidge'])
                    or ridge_id['node_keys_sha256'] != data.node_keys_sha256(keys)
                    or ridge_id['source_sha256'] != artifacts.read_json(run.paths.inputs_dir / 'data-identity.json')['source_sha256']
                    or any(not np.isclose(v, historical.p01_metrics.error_metrics(predictions['SharedRidge'], labels)[k])
                           for k, v in ridge['test_metrics'].items())):
                raise protocol.ProtocolError('saved SharedRidge receipt differs')
            historical_selection = historical._recompute_t007_selection(old_validation['records']['a'] + old_validation['records']['b'])
            if historical_selection['selected_alpha'] != .5:
                raise protocol.ProtocolError('historical selected alpha differs')
            repeats = test_repeats(predictions, labels)
            if repeats != artifacts.read_json(run.paths.report_dir / 'test-repetitions.json'):
                raise protocol.ProtocolError('saved repetition differs')
            result = summarize(predictions, labels, masks, choice['selected_alpha'])
            result['device_costs'] = device_costs(run, artifacts.read_json(run.paths.report_dir / 'inference.json'))
            result['receipt_digests'] = receipt_digests(run)
            if result != artifacts.read_json(run.paths.report_dir / 'report.json'):
                raise protocol.ProtocolError('saved report differs')
            receipt = {'status': 'pass', 'admission_id': choice['admission_id'], 'manifest': verification,
                       'report': result}
            artifacts.atomic_write_json(output, receipt)
    return receipt
