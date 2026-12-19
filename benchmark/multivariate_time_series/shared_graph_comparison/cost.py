"""Frozen T010 two-sample projection and admission arithmetic."""
from statistics import median
import math

from . import protocol


def projection(epoch_seconds, total_seconds, budget):
    sample_epochs = min(protocol.SAMPLE_EPOCHS, budget)
    if len(epoch_seconds) < sample_epochs:
        raise protocol.ProtocolError('incomplete cost sample')
    if any(not math.isfinite(t) or t < 0 for t in epoch_seconds) or not math.isfinite(total_seconds) or total_seconds < 0:
        raise protocol.ProtocolError('invalid cost sample duration')
    return float(total_seconds + 2 * (budget - sample_epochs) * median(epoch_seconds[max(0, sample_epochs - 5):sample_epochs]))


def gate(spent, estimates, executed):
    remaining = sum(max(0., estimate - executed.get(slug, 0.)) for slug, estimate in estimates.items())
    projected = spent + protocol.PROJECTION_RESERVE_FACTOR * remaining
    return {'spent': spent, 'remaining': remaining, 'projected': projected,
            'limit': protocol.CUMULATIVE_SECONDS,
            'status': 'pass' if projected <= protocol.CUMULATIVE_SECONDS else 'fail'}


def remaining_projection(entries, matrix, budget, initial, gpu, committed, initial_gpu=None):
    """Use full epochs on the current card, preserving conservative estimates until ten exist."""
    remaining = {}
    card_epochs = {}
    executed = {}
    completed_io = {(e['detail'].get('condition'), e['detail'].get('attempt'), e['detail'].get('checkpoint_epoch'))
                    for e in entries if 'checkpoint_epoch' in e['detail']}
    for entry in entries:
        detail = entry['detail']
        completed, attempt_id = committed.get(detail.get('condition'), (0, None))
        key = (detail.get('condition'), detail.get('attempt'), detail.get('epoch'))
        if detail.get('epoch', 0) >= 1 and (key in completed_io or
                (detail.get('attempt') == attempt_id and detail['epoch'] <= completed)):
            card_epochs[key] = (detail.get('gpu'), entry['seconds'])
    for entry in entries:
        detail = entry['detail']
        key = (detail.get('condition'), detail.get('attempt'), detail.get('checkpoint_epoch'))
        if key in card_epochs:
            card, seconds = card_epochs[key]
            card_epochs[key] = (card, seconds + entry['seconds'])
    per_card = {}
    for (slug, attempt, epoch), (card, seconds) in card_epochs.items():
        per_card.setdefault(card, []).append(seconds)
        completed, active_attempt = committed.get(slug, (0, None))
        if attempt == active_attempt and epoch <= completed:
            executed[slug] = executed.get(slug, 0.) + seconds
    estimates = [initial]
    for card, seconds in per_card.items():
        if card != initial_gpu and len(seconds) >= protocol.SAMPLE_EPOCHS:
            estimates.append(projection(seconds[:10], sum(seconds[:10]), budget))
    estimate = max(estimates)
    for condition in matrix:
        slug = condition.slug()
        completed, _ = committed.get(slug, (0, None))
        if completed >= budget:
            remaining[slug] = 0.
        else:
            remaining[slug] = max(0., estimate - executed.get(slug, 0.))
    return remaining
