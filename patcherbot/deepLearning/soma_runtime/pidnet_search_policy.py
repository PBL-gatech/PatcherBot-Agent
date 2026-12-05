"""Select and retain one exact CUDA batch-of-ten PIDNet for an active hybrid Hunt."""
import atexit
from functools import lru_cache
import json
import os
from pathlib import Path
from threading import RLock

import numpy as np

from .hybrid_soma import pidnet_search_burst


HYBRID_DEVICES = {"hybrid_rtx_intel_search", "hybrid_rtx_intel_watchdog"}
NATIVE_SHAPE = (1280, 1280)


def _create_worker():
    # The transfer implementation uses WinSock and must stay lazy on other rigs.
    from .isolated_search import IsolatedPidnetSearch
    return IsolatedPidnetSearch(device="cuda:0", microbatch=10, threads=2,
                               capture_outputs=False)


@lru_cache(maxsize=1)
def selected():
    if os.name != "nt":
        return False
    path = Path(__file__).with_name("manifest.json")
    if not path.is_file():
        return False
    return json.loads(path.read_bytes()).get("inference_device") in HYBRID_DEVICES


class HuntSearch:
    def __init__(self):
        self.worker = None
        self.lock = RLock()
        self.registered = False

    def _ensure(self):
        if self.worker is None:
            self.worker = _create_worker()
            if not self.registered:
                atexit.register(self.close)
                self.registered = True
        return self.worker

    def preload(self):
        """Finish the first frozen forward at operator startup, before the first Hunt."""
        with self.lock:
            if self.worker is not None:
                return
            blank = np.zeros(NATIVE_SHAPE, np.uint8)
            try:
                self._ensure().detect_cells_batch([blank] * 10, include_boxes=True)
            except Exception:
                self.close()
                raise

    def detect(self, images, normal):
        """A single cause-scoped gate spans this captured batch and its final decode."""
        with self.lock, pidnet_search_burst():
            if len(images) != 10 or any(not isinstance(im, np.ndarray) or im.dtype != np.uint8
                                        or im.shape != NATIVE_SHAPE for im in images):
                return normal(images)
            try:
                return self._ensure().detect_cells_batch(images, include_boxes=True)
            except Exception:
                self.close()
                raise

    def close(self):
        with self.lock:
            worker, self.worker = self.worker, None
            if worker is not None:
                worker.close()


@lru_cache(maxsize=1)
def shared_search():
    return HuntSearch()
