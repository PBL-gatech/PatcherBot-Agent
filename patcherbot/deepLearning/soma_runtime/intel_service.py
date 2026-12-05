"""One Intel-only inference worker shared by sequential GUI Hunts; associations remain per-Hunt."""
import atexit
from hashlib import sha256
import json
from pathlib import Path
import sys
from threading import RLock

import numpy as np

if __package__:
    from .isolated_runtime import IsolatedSomaTracker, ORIGINAL
    from .rescue_ort import ONNX_SHA, CHECKPOINT_SHA
else:
    from isolated_runtime import IsolatedSomaTracker, ORIGINAL
    from rescue_ort import ONNX_SHA, CHECKPOINT_SHA


NAME = 'intel_openvino_fp32'
_lock = RLock()
_runner = None
_app = None


class IntelRunner:
    def __init__(self, manifest, settings):
        manifest = Path(manifest).resolve()
        profile = settings['intel_openvino']
        graph = manifest.with_name('original160.onnx')
        if (profile['model'] != 'original160' or profile['cpu_cores'] != 2 or
                settings['source_checkpoint_sha256'] != CHECKPOINT_SHA or
                settings['files']['selected.ts'] != ORIGINAL or settings['files'][graph.name] != ONNX_SHA or
                sha256(graph.read_bytes()).hexdigest() != ONNX_SHA):
            raise ValueError('Unexpected Intel soma deployment model, graph, or CPU core count')
        root = Path(profile['runtime_root']).resolve(strict=True)
        self.worker = IsolatedSomaTracker(backend='intelgpu2',manifest=manifest,ort_path=str(graph),intel_root=str(root))
        self.failed = False

    def healthy(self):
        return (not self.failed and self.worker.channel is not None and self.worker.process.poll() is None)

    def __call__(self, gray, box):
        if gray.dtype != np.uint8 or gray.shape not in ((1280,1280),(512,512),(640,640)):
            raise ValueError('Expected a native uint8 1280, 512, or 640 square field')
        if self.healthy():
            try:
                if gray.shape == (1280,1280):
                    return self.worker.infer(gray,box)
                return self.worker.infer_roi(gray,box)
            except (OSError,EOFError,RuntimeError,ValueError):
                self.failed = True
        # Empty foreground makes both seed and tracking withhold a point.
        return np.zeros((256,256),np.uint8),(0,0),None

    def close(self):
        self.failed = True
        self.worker.close()


def shutdown_intel():
    global _runner
    with _lock:
        watchdog = sys.modules.get(f'{__package__}.watchdog_soma' if __package__ else 'watchdog_soma')
        if watchdog is not None:
            watchdog.shutdown_watchdogs()
        hybrid = sys.modules.get(f'{__package__}.hybrid_soma' if __package__ else 'hybrid_soma')
        if hybrid is not None:
            hybrid.shared_hybrid.cache_clear()
        if _runner is not None:
            _runner.close()
            _runner = None


def selected_runner(manifest, settings, selected_digest):
    global _runner, _app
    if (selected_digest != ORIGINAL or settings['files']['selected.ts'] != ORIGINAL or
            settings['source_checkpoint_sha256'] != CHECKPOINT_SHA or
            settings['files']['original160.onnx'] != ONNX_SHA):
        raise ValueError('Intel runner requires the validated selected model and exported graph')
    key = (str(Path(manifest).resolve()),json.dumps(settings['intel_openvino'],sort_keys=True))
    with _lock:
        if _runner is None or not _runner.healthy() or _runner.key != key:
            shutdown_intel()
            _runner = IntelRunner(manifest,settings)
            _runner.key = key
        for qt_name in ('PyQt5.QtCore','PySide6.QtCore','PyQt6.QtCore','PySide2.QtCore'):
            qt = sys.modules.get(qt_name)
            app = qt.QCoreApplication.instance() if qt else None
            if app is not None and _app is not app:
                app.aboutToQuit.connect(shutdown_intel)
                _app = app
            if app is not None:
                break
        return _runner


atexit.register(shutdown_intel)
