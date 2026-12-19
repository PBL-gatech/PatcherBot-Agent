"""Record every camera frame to a TIFF movie, for fluorescence protocols.

The live-view path (Camera.AcquisitionThread) is unsuitable for analysis: it
reads only the newest image, sleeps 20 ms per loop and normalizes every frame
to its own min/max, so frames are lost and the 8-bit scale drifts. A
MovieRecorder instead

  * reads every frame through ``camera.read_new_frames`` (PcoCamera: each
    ring-buffer slot in turn; other cameras: latest-image polling), counting
    gaps in the frame numbers as dropped frames
  * bins it (``binning`` x ``binning`` average) and converts it to 8 bits with
    ONE linear scale for the whole recording, chosen from a few frames before
    the start: lo = 0.1th percentile, hi = lo + (99.9th percentile - lo) x
    (1 + headroom), so cells can brighten by ``headroom`` x before clipping
  * stamps every frame with time.perf_counter() when it is read (the DAQ
    stamps its start on the same clock, so movie and ephys can be aligned)
  * streams frames to a BigTIFF on a writer thread (never the whole movie in
    RAM); the file carries fps, binning and the scale as tifffile metadata, so
    patcherbot.fluorescence.tiff_io.load_tiff_series reloads it directly
  * slows the live view while recording (camera.set_live_throttle) and
    restores it, and the exposure, on stop

8-bit value v maps back to sensor counts as lo + v / 255 x (hi - lo).
"""
import json
import logging
import queue
import threading
import time
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


def bin_frame(img: np.ndarray, factor: int) -> np.ndarray:
    """``factor`` x ``factor`` average (float32); edge rows/cols that do not fill a bin are dropped."""
    img = np.asarray(img, dtype=np.float32)
    if img.ndim == 3:  # colour frames from some cameras: average the channels
        img = img.mean(axis=-1)
    if factor <= 1:
        return img
    h, w = (img.shape[0] // factor) * factor, (img.shape[1] // factor) * factor
    return img[:h, :w].reshape(h // factor, factor, w // factor, factor).mean(axis=(1, 3))


def choose_scale(frames, headroom: float = 1.0, low_pct: float = 0.1, high_pct: float = 99.9):
    """(lo, hi) sensor counts mapped to 8-bit 0 and 255."""
    data = np.asarray(frames, dtype=np.float32)
    lo, observed_hi = (float(v) for v in np.percentile(data, [low_pct, high_pct]))
    hi = lo + max(observed_hi - lo, 1.0) * (1.0 + float(headroom))
    return lo, hi


def to_uint8(img: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return np.clip((img - lo) * (255.0 / (hi - lo)) + 0.5, 0, 255).astype(np.uint8)


class MovieRecorder:
    def __init__(self, camera, path, binning: int = 2, exposure_ms: Optional[float] = None,
                 headroom: float = 1.0, live_interval_s: float = 0.25, calibration_frames: int = 5,
                 poll_s: float = 0.002, max_queue: int = 2000, settle_s: Optional[float] = None):
        self.camera, self.path = camera, Path(path)
        self.binning, self.exposure_ms, self.headroom = int(binning), exposure_ms, float(headroom)
        self.live_interval_s, self.calibration_frames, self.poll_s = live_interval_s, int(calibration_frames), poll_s
        self.settle_s = settle_s
        self._queue = queue.Queue(maxsize=max_queue)
        self._stop = threading.Event()
        self._reader = self._writer = None
        self._previous_exposure = None
        self.scale = None
        self.numbers, self.times = [], []
        self.dropped = 0
        self.clipped = 0
        self.max_backlog = 0
        self.latest = None
        self.error = None
        self.fps_estimate = None
        self._last_number = None
        self._started = False

    # --- control ---
    def start(self, timeout_s: float = 10.0):
        """Set exposure, slow the live view, pick the 8-bit scale, start
        recording. Raises RuntimeError if the camera delivers no frames."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            if self.exposure_ms:
                previous = self.camera.get_exposure()
                if previous is not None and previous > 0:
                    self._previous_exposure = previous
                    self.camera.set_exposure(float(self.exposure_ms))
                    time.sleep(self.settle_s if self.settle_s is not None
                               else 2 * float(self.exposure_ms) / 1000.0 + 0.1)
            self.camera.set_live_throttle(self.live_interval_s)
            calibration = self._read_calibration(timeout_s)
            self.scale = choose_scale([bin_frame(img, self.binning) for _, img in calibration], self.headroom)
            numbers = [n for n, _ in calibration]
            times = [t for _, t in self._calibration_times]
            if len(numbers) > 1 and times[-1] > times[0]:
                self.fps_estimate = (numbers[-1] - numbers[0]) / (times[-1] - times[0])
        except Exception:
            self._restore()
            raise
        self._writer = threading.Thread(target=self._write_loop, name="movie_writer", daemon=True)
        self._reader = threading.Thread(target=self._read_loop, name="movie_reader", daemon=True)
        self._started = True
        self._writer.start()
        self._reader.start()
        logger.info("Recording %s: binning %d, 8-bit scale %.0f..%.0f counts", self.path, self.binning, *self.scale)

    def wait_for_first_frame(self, timeout_s: float = 10.0) -> bool:
        end = time.monotonic() + timeout_s
        while time.monotonic() < end:
            if self.numbers or self.error:
                return bool(self.numbers)
            time.sleep(0.005)
        return False

    def stop(self) -> dict:
        """Stop recording, close the file, restore the camera. Returns a summary dict."""
        self._stop.set()
        try:
            if self._reader is not None:
                self._reader.join()
            if self._writer is not None:
                self._queue.put(None)
                self._writer.join()
        finally:
            self._restore()
        result = self.summary()
        if self._started and result["n_frames"]:
            self._finalize_metadata(result)
        return result

    def summary(self) -> dict:
        n = len(self.numbers)
        fps = None
        if n > 1 and self.times[-1] > self.times[0]:
            fps = (self.numbers[-1] - self.numbers[0]) / (self.times[-1] - self.times[0])
        fps = fps or self.fps_estimate
        lo, hi = self.scale if self.scale else (None, None)
        return dict(path=str(self.path), n_frames=n, fps=fps, dropped_frames=int(self.dropped),
                    clipped_fraction=float(self.clipped) / max(n * self._frame_pixels(), 1),
                    scale_lo=lo, scale_hi=hi, binning=self.binning, exposure_ms=self.exposure_ms,
                    max_writer_backlog=int(self.max_backlog), error=self.error,
                    frame_numbers=list(self.numbers), frame_times=list(self.times))

    # --- internals ---
    def _frame_pixels(self):
        return 0 if self.latest is None else int(self.latest.size)

    def _read_calibration(self, timeout_s):
        frames, self._calibration_times = [], []
        end = time.monotonic() + timeout_s
        while len(frames) < self.calibration_frames and time.monotonic() < end:
            for number, img in self.camera.read_new_frames(self._last_number):
                frames.append((number, img))
                self._calibration_times.append((number, time.perf_counter()))
                self._last_number = number
            time.sleep(self.poll_s)
        if not frames:
            raise RuntimeError("The camera delivered no frames for the recording")
        return frames

    def _read_loop(self):
        lo, hi = self.scale
        try:
            while not self._stop.is_set():
                new = self.camera.read_new_frames(self._last_number)
                now = time.perf_counter()
                for number, img in new:
                    if self._last_number is not None and number > self._last_number + 1:
                        self.dropped += number - self._last_number - 1
                    self._last_number = number
                    frame = to_uint8(bin_frame(img, self.binning), lo, hi)
                    self.clipped += int(np.count_nonzero(frame == 255))
                    self.numbers.append(number)
                    self.times.append(now)
                    self.latest = frame
                    self._queue.put(frame)
                    self.max_backlog = max(self.max_backlog, self._queue.qsize())
                if not new:
                    time.sleep(self.poll_s)
        except Exception as exc:  # keep what was recorded; report the error
            logger.exception("Recording stopped by an error")
            self.error = f"{type(exc).__name__}: {exc}"

    def _write_loop(self):
        import tifffile

        try:
            with tifffile.TiffWriter(self.path, bigtiff=True) as tw:
                first = True
                while True:
                    frame = self._queue.get()
                    if frame is None:
                        break
                    metadata = None
                    if first:  # placeholders; the real numbers are written by _finalize_metadata
                        metadata = dict(fps=self.fps_estimate or 0.0, binning=self.binning,
                                        scale_lo=self.scale[0], scale_hi=self.scale[1])
                    tw.write(frame, contiguous=True, metadata=metadata)
                    first = False
        except Exception as exc:
            logger.exception("Writing the movie failed")
            self.error = self.error or f"{type(exc).__name__}: {exc}"
            while self._queue.get() is not None:  # unblock the reader if it is waiting on a full queue
                pass

    def _finalize_metadata(self, result):
        import tifffile

        try:
            with tifffile.TiffFile(self.path) as tif:
                description = json.loads(tif.pages[0].description)
            description.update({k: v for k, v in result.items() if k not in ("frame_numbers", "frame_times")})
            tifffile.tiffcomment(self.path, json.dumps(description))
        except Exception:
            logger.exception("Could not write the recording metadata into %s", self.path)

    def _restore(self):
        try:
            self.camera.set_live_throttle(None)
        finally:
            if self._previous_exposure is not None:
                self.camera.set_exposure(self._previous_exposure)
                self._previous_exposure = None
