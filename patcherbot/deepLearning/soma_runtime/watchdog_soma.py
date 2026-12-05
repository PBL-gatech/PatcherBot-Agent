"""Opt-in same-exposure, bounded dual-engine inference for the selected original160."""
from concurrent.futures import ThreadPoolExecutor
from time import monotonic

import numpy as np

if __package__:
    from . import hybrid_soma as gate
else:
    import hybrid_soma as gate


_runners = {}


def _empty():
    return np.zeros((256,256),np.uint8),(0,0),None


class WatchdogRunner:
    def __init__(self, primary, intel, timeout_s=.033):
        self.primary,self.intel = primary,intel
        self.timeout_s = timeout_s
        self.pool = ThreadPoolExecutor(2,thread_name_prefix='soma-dual')
        self.busy = {'rtx':False,'intel':False}
        self.closed = False
        self.intel_calls = self.rtx_calls = self.dual_calls = self.timeouts = self.failures = 0
        self.wins = {'rtx':0,'intel':0}

    def healthy(self):
        return not self.closed and self.intel.healthy()

    def _execute(self, lane, image, box, request):
        result = None
        try:
            run = self.primary if lane=='rtx' else self.intel
            result = run(image,box)
            if lane=='intel' and not self.intel.healthy():
                result = None
        except Exception:
            result = None
        finally:
            with gate._gate:
                self.busy[lane] = False
                if lane=='rtx':
                    gate._wide_forwards -= 1
                request['pending'] -= 1
                if result is None:
                    self.failures += 1
                elif not request['finished'] and not self.closed and monotonic() <= request['deadline']:
                    request['finished'] = True
                    request['result'] = result
                    self.wins[lane] += 1
                gate._gate.notify_all()

    def __call__(self, gray, box):
        deadline = monotonic()+self.timeout_s
        # Camera callbacks may reuse or overwrite their input after the winner returns.
        image = np.array(gray,copy=True,order='C')
        image.flags.writeable = False
        box = tuple(box)
        request = dict(finished=False,result=None,pending=0,deadline=deadline)
        with gate._gate:
            started_in_search = gate._searches > 0
            def available():
                return (not self.busy['intel'] or
                        (not started_in_search and not gate._searches and not self.busy['rtx']))
            gate._gate.wait_for(lambda:self.closed or available(),max(0.,deadline-monotonic()))
            lanes = []
            if not self.closed and monotonic()<deadline:
                if not started_in_search and not gate._searches and not self.busy['rtx']:
                    lanes.append('rtx')
                if not self.busy['intel']:
                    lanes.append('intel')
            for lane in lanes:
                self.busy[lane] = True
                request['pending'] += 1
                if lane=='rtx':
                    self.rtx_calls += 1
                    gate._wide_forwards += 1
                else:
                    self.intel_calls += 1
                try:
                    self.pool.submit(self._execute,lane,image,box,request)
                except RuntimeError:
                    self.busy[lane] = False
                    request['pending'] -= 1
                    if lane=='rtx':
                        gate._wide_forwards -= 1
                    self.failures += 1
                    gate._gate.notify_all()
            self.dual_calls += int(len(lanes)==2)
            gate._gate.wait_for(lambda:self.closed or request['finished'] or request['pending']==0,
                                max(0.,deadline-monotonic()))
            request['finished'] = True
            if not self.closed and request['result'] is not None:
                return request['result']
            self.timeouts += int(monotonic()>=deadline)
            return _empty()

    def close(self):
        with gate._gate:
            self.closed = True
            gate._gate.notify_all()
        self.pool.shutdown(wait=True)


def shared_watchdog(primary,intel):
    # The production factory serializes creation. Both engines already have validated weights.
    key = (primary,intel)
    if key not in _runners:
        gate.shared_hybrid(primary,intel)
        _runners[key] = WatchdogRunner(primary,intel)
    return _runners[key]


def shutdown_watchdogs():
    for runner in tuple(_runners.values()):
        runner.close()
    _runners.clear()
