"""Route original160 to the isolated Intel GPU during an actual overlapping PIDNet Search."""
from contextlib import contextmanager
from functools import lru_cache
from threading import Condition

import numpy as np


_gate = Condition()
_searches = 0
_wide_forwards = 0


@contextmanager
def pidnet_search_burst():
    """Cover preprocessing, forward, copy and decode of the current real Search call."""
    global _searches
    with _gate:
        _searches += 1
    try:
        # A forward dispatched before Search won the gate must finish on the RTX.
        with _gate:
            _gate.wait_for(lambda: _wide_forwards == 0)
        yield
    finally:
        with _gate:
            _searches -= 1
            _gate.notify_all()


class HybridRunner:
    def __init__(self, primary, intel):
        self.primary = primary
        self.intel = intel
        self.intel_calls = self.rtx_calls = 0

    def healthy(self):
        return self.intel.healthy()

    def __call__(self, gray, box):
        global _wide_forwards
        with _gate:
            intel = _searches > 0
            if intel:
                self.intel_calls += 1
            else:
                self.rtx_calls += 1
                _wide_forwards += 1
        if intel:
            return self.intel(gray, box)
        try:
            return self.primary(gray, box)
        finally:
            with _gate:
                _wide_forwards -= 1
                _gate.notify_all()


@lru_cache(maxsize=2)
def shared_hybrid(primary, intel):
    # Load and warm before the first Hunt. This image never enters tracker history.
    intel(np.zeros((1280,1280),np.uint8),(540,540,740,740))
    if not intel.healthy():
        raise RuntimeError('Intel Search segmentation worker failed during warm-up')
    return HybridRunner(primary, intel)
