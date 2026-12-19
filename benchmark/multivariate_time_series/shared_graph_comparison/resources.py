"""T010 worker ownership and active time accounting."""
import contextlib
import fcntl
import time
import uuid
import os
import shutil
import threading
import socket
import signal

from . import artifacts, protocol


def measure(run):
    import psutil
    from benchmark.multivariate_time_series.temporal.resources import sample_process_tree_rss
    return {'memory': psutil.virtual_memory().available, 'disk': shutil.disk_usage(run.root).free,
            'rss': sample_process_tree_rss(os.getpid(), require_complete=True)['rss_bytes']}


def verify_resources(values):
    if values['memory'] < protocol.AVAILABLE_MEMORY_BYTES or values['disk'] < protocol.DISK_FREE_BYTES or values['rss'] > protocol.RSS_STOP_BYTES:
        raise protocol.ProtocolError(f'resource gate failed: {values}')


@contextlib.contextmanager
def worker(run, *, allow_handoff=False):
    with (run.root / '.worker.lock').open('a') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise protocol.ProtocolError('another T010 worker owns this run') from exc
        handoff = run.root / 'handoff.json'
        if handoff.exists() and not allow_handoff:
            info = artifacts.read_json(handoff)
            if info['status'] == 'transferring':
                raise protocol.ProtocolError('run is frozen for transfer; verify migration first')
            if info['owner'] != {'host': socket.gethostname(), 'path': str(run.root)}:
                raise protocol.ProtocolError('run belongs to another worker location')
        reconcile(run)
        yield


def reconcile(run):
    pending = run.root / 'active-stage.json'
    if pending.exists():
        record = artifacts.read_json(pending)
        ledger = run.ledger()
        stage_id = record['charge_id'].rsplit('-', 1)[0]
        if not any(e['charge_id'] == record['charge_id'] or
                   (e['charge_id'].startswith(stage_id + '-') and e['detail'].get('status') in ('finished', 'failed'))
                   for e in ledger.entries):
            allowance = record.get('unobserved_interval', 0.)
            ledger.charge(record['charge_id'], record['elapsed'] + allowance, kind=record['kind'],
                          detail={**record['detail'], 'status': 'interrupted', 'observed_seconds': record['elapsed'],
                                  'conservative_unobserved_seconds': allowance})
        pending.unlink()
    from . import state
    state.reconcile_segment(run)


class ActiveStage:
    def __init__(self, run, kind, *, limit=None, detail=None, clock=time.monotonic, measurement=None):
        self.run = run
        self.kind = kind
        self.clock = clock
        self.detail = detail or {}
        self.limit = limit
        self.ledger = run.ledger()
        self.started = self.clock()
        self.charged_until = self.started
        self.identifier = uuid.uuid4().hex
        self.sequence = 0
        self.measurement = measurement or (lambda: measure(run))
        self.measurement_is_injected = measurement is not None
        self.stop = threading.Event()
        self.failure = None
        self.thread = None
        self.lock = threading.Lock()
        self.pending = run.root / 'active-stage.json'
        self.alarm_handler = None
        self.charging = False

    def _deadline_alarm(self, signum, frame):
        if not self.charging:
            self.check()

    def _start_alarm(self):
        # The public CLI runs stages on the main thread. Interrupt Python work
        # between explicit training checks, including long file/graph loops.
        if threading.current_thread() is threading.main_thread() and not any(signal.getitimer(signal.ITIMER_REAL)):
            self.alarm_handler = signal.signal(signal.SIGALRM, self._deadline_alarm)
            interval = min(protocol.MONITOR_INTERVAL_SECONDS, 1.0)
            signal.setitimer(signal.ITIMER_REAL, interval, interval)

    def _stop_alarm(self):
        if self.alarm_handler is not None:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, self.alarm_handler)
            self.alarm_handler = None

    def heartbeat(self):
        artifacts.atomic_write_json(self.pending, {'charge_id': f'{self.identifier}-{self.sequence + 1}',
            'kind': self.kind, 'detail': self.detail, 'elapsed': self.clock() - self.charged_until,
            'unobserved_interval': protocol.MONITOR_INTERVAL_SECONDS})

    def monitor(self):
        while not self.stop.wait(protocol.MONITOR_INTERVAL_SECONDS):
            try:
                if self.run.purpose == 'formal' or self.measurement_is_injected:
                    verify_resources(self.measurement())
                with self.lock:
                    self.heartbeat()
                    self.check()
            except Exception as exc:
                self.failure = str(exc)
                return

    def check(self):
        if self.failure:
            raise protocol.ProtocolError(f'resource monitor failed: {self.failure}')
        now = self.clock()
        if self.ledger.total_seconds + now - self.charged_until >= self.ledger.limit_seconds:
            raise protocol.ProtocolError('T010 cumulative time exhausted')
        if self.limit is not None and now - self.started >= self.limit:
            raise protocol.ProtocolError('T010 stage time exhausted')

    def charge(self, **detail):
        self.charging = True
        try:
            with self.lock:
                now = self.clock()
                self.sequence += 1
                entry = self.ledger.charge(f'{self.identifier}-{self.sequence}', now - self.charged_until,
                    kind=self.kind, detail={**self.detail, **detail})
                self.charged_until = now
                self.heartbeat()
        finally:
            self.charging = False
        return entry

    def __enter__(self):
        try:
            self.check()
            if self.run.purpose == 'formal' or self.measurement_is_injected:
                verify_resources(self.measurement())
        except Exception as exc:
            self.charge(status='failed')
            self.pending.unlink()
            artifacts.atomic_write_json(self.run.paths.pause_json, {'stage': self.kind, 'reason': str(exc), **self.detail})
            raise
        self.heartbeat()
        self.thread = threading.Thread(target=self.monitor, daemon=True)
        self.thread.start()
        self._start_alarm()
        return self

    def __exit__(self, exc_type, exc, tb):
        self._stop_alarm()
        self.stop.set()
        if self.thread:
            self.thread.join()
        failure = None
        if exc is None:
            try:
                self.check()
            except protocol.ProtocolError as error:
                failure = error
        detail = {'status': 'failed', 'reason': str(exc or failure)} if exc or failure else {'status': 'finished'}
        self.charge(**detail)
        self.pending.unlink()
        if exc or failure:
            artifacts.atomic_write_json(self.run.paths.pause_json, {'stage': self.kind, 'reason': str(exc or failure), **self.detail})
        if failure:
            raise failure

