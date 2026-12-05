"""Opt-in GUI factory. A single child owns the soma model across sequential Hunt sessions."""
import atexit
from pathlib import Path
from threading import RLock

if __package__:
    from .isolated_runtime import IsolatedSomaTracker
else:
    from isolated_runtime import IsolatedSomaTracker


class _Lease:
    uses_capture_timestamps = True
    _operations = {'start','update','reset','infer','prime_roi','infer_roi'}
    _fields = {'anchor','inference_backend','model_sha256','child_settings','last_timing'}

    def __init__(self,pool,token):
        self._pool = pool
        self._token = token

    def __getattr__(self,name):
        if name in self._fields:
            return self._pool.access(self._token,name)
        if name in self._operations:
            def call(*args,**kwargs):
                return self._pool.access(self._token,name,(args,kwargs))
            return call
        raise AttributeError(name)

    def close(self):
        self._pool.release(self._token)

    def snapshot_for_roi(self):
        tracker = self._pool.access(self._token,'snapshot_for_roi',((),{}))
        tracker.infer = self.infer_roi
        return tracker


class _Pool:
    def __init__(self):
        self.lock = RLock()
        self.worker = self.profile = self.token = None

    def acquire(self,*,propagate,backend,sparse,manifest):
        profile = (bool(propagate),backend,bool(sparse),str(Path(manifest).resolve()))
        with self.lock:
            if self.token is not None:
                raise RuntimeError('An active Hunt already owns the isolated soma worker')
            if self.worker is not None and (profile!=self.profile or self.worker.channel is None):
                self.shutdown()
            if self.worker is None:
                self.worker = IsolatedSomaTracker(propagate=propagate,backend=backend,sparse=sparse,manifest=manifest)
                self.profile = profile
            self.token = object()
            return _Lease(self,self.token)

    def access(self,token,name,call=None):
        with self.lock:
            if token is not self.token:
                raise RuntimeError('This isolated soma Hunt has ended')
            value = getattr(self.worker,name)
            if call is None:
                return value
            args,kwargs = call
            return value(*args,**kwargs)

    def release(self,token):
        with self.lock:
            if token is not self.token:
                return
            self.token = None
            if self.worker.channel is None:
                self.shutdown()
                return
            try:
                self.worker.reset()
            except (OSError,EOFError,RuntimeError):
                self.shutdown()

    def shutdown(self):
        with self.lock:
            self.token = self.profile = None
            if self.worker is not None:
                self.worker.close()
                self.worker = None


_pool = _Pool()


def acquire_isolated_tracker(*,propagate=False,backend='tensorrt',sparse=True,manifest=None):
    """Provide this optional tracker to SomaTrackingSession. Its close releases association state."""
    manifest = manifest or Path(__file__).with_name('manifest.json')
    return _pool.acquire(propagate=propagate,backend=backend,sparse=sparse,manifest=manifest)


def shutdown_isolated_tracker():
    """Explicit GUI shutdown hook. Releases the process, GPU contexts and shared mappings."""
    _pool.shutdown()


atexit.register(shutdown_isolated_tracker)
