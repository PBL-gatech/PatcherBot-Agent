"""A fake camera that replays a TIFF movie in real time, for testing
fluorescence protocols without the rig.

Frames advance with the monotonic clock at the movie's frame rate (``fps``, or
the TIFF metadata) and loop at the end. The clock is absolute (not reset at
start), so FakeDAQ's holding replay, which uses the same clock, stays in step
with the movie when both recordings have the same length (with ``loop=False``
the movie plays once from when the camera is created). Like a camera with an
on-board buffer it numbers every frame and ``read_new_frames`` returns all frames since the last
call, so a MovieRecorder gets a lossless copy. The live view gets 8-bit frames
scaled with fixed bounds from the movie's first frames.
"""
import threading
import time
from typing import Optional

import numpy as np

from .camera import Camera

__all__ = ["TiffReplayCamera"]


class TiffReplayCamera(Camera):
    def __init__(self, path: str, fps: Optional[float] = None, loop: bool = True,
                 pixel_per_um: Optional[float] = None, buffer_frames: int = 200):
        super().__init__()
        from patcherbot.fluorescence.tiff_io import load_tiff_series

        self.frames, meta = load_tiff_series(path)
        self.fps = float(fps or meta.get("fps") or 20.0)
        self.loop = bool(loop)
        self.buffer_frames = int(buffer_frames)
        self.height, self.width = (int(v) for v in self.frames.shape[1:])
        if pixel_per_um:
            self.pixel_per_um = float(pixel_per_um)
        sample = np.asarray(self.frames[:min(20, len(self.frames))], dtype=np.float32)
        self.lowerBound, self.upperBound = (float(v) for v in np.percentile(sample, [0.5, 99.9]))
        # looping: absolute clock, shared with FakeDAQ(holding_replay=...);
        # a single pass starts when the camera is created
        self._t0 = 0.0 if self.loop else time.monotonic()
        self._exposure_ms = 1000.0 / self.fps
        self._lock = threading.Lock()
        self.start_acquisition()

    # --- clock ---
    def _current_number(self) -> int:
        """1-based number of the newest frame 'acquired' so far."""
        n = int((time.monotonic() - self._t0) * self.fps) + 1
        return n if self.loop else min(n, len(self.frames))

    def _frame(self, number: int) -> np.ndarray:
        return np.asarray(self.frames[(number - 1) % len(self.frames)])

    # --- Camera API ---
    def get_frame_no(self) -> int:
        return self._current_number()

    def get_16bit_image(self) -> np.ndarray:
        return self._frame(self._current_number())

    def read_new_frames(self, last_number=None):
        newest = self._current_number()
        if last_number is None:
            last_number = newest - 1
        first = max(int(last_number) + 1, newest - self.buffer_frames + 1, 1)
        return [(n, self._frame(n)) for n in range(first, newest + 1)]

    def get_fake_pipette_tip_xy(self, pipette_id=None):
        """Marks this as a synthetic camera, so PipetteCalHelper uses its
        FakePipetteDetector instead of loading the real pipette models (which a
        test machine may not have). A replayed movie shows no pipette: None."""
        return None

    def raw_snap(self):
        img = self.get_16bit_image().astype(np.float32)
        span = max(self.upperBound - self.lowerBound, 1.0)
        return np.clip((img - self.lowerBound) / span * 255, 0, 255).astype(np.uint8)

    def set_exposure(self, value):
        self._exposure_ms = float(value)  # replay speed is fixed by the movie

    def get_exposure(self):
        return self._exposure_ms

    def normalize(self, img=None):
        img = self.get_16bit_image() if img is None else img
        self.lowerBound, self.upperBound = float(np.min(img)), float(np.max(img))

    def unnormalize(self):
        pass

    def autonormalize(self, state=None):
        self.auto_normalize = bool(state)
        return self.auto_normalize

    def close(self):
        self.stop_acquisition()
