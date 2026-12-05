"""Use a triggered, full-field camera profile while the soma tracker subscribes."""
import math
import sys
import weakref
import time
from threading import Lock

import cv2
import numpy as np

from ...deepLearning.soma_runtime.pco_poll import CameraPoll
from .pco_frame_buffer import PcoFrameBuffer
from ...deepLearning.soma_runtime.pco_event import CapturePriority, EventBuffer


class _PublishedFrames:
    """Reuse owning ndarrays only when no external array, view, or weak reference survives."""

    def __init__(self):
        self._slots = []
        self._lock = Lock()

    def take(self, shape, dtype):
        if sys.implementation.name != "cpython":
            return np.empty(shape, dtype)
        with self._lock:
            for index in range(len(self._slots)):
                # The pool and getrefcount's argument are the only permitted strong references.
                if sys.getrefcount(self._slots[index]) != 2 or weakref.getweakrefcount(self._slots[index]):
                    continue
                frame = self._slots[index]
                if (frame.shape == shape and frame.dtype == dtype and frame.flags.c_contiguous
                        and frame.flags.owndata and frame.flags.writeable):
                    return frame
                # A previous recipient can change array metadata. Replace it before reuse.
                self._slots[index] = np.empty(shape, dtype)
                return self._slots[index]
            frame = np.empty(shape, dtype)
            if len(self._slots) < 4:
                self._slots.append(frame)
            return frame


def _work_array(work, key, shape, dtype):
    value = work.get(key)
    if value is None or value.shape != shape or value.dtype != dtype:
        value = work[key] = np.empty(shape, dtype)
    return value


class PcoSomaCapture:
    """The acquisition thread owns this recorder; all XY output remains in native coordinates."""

    def __init__(self, camera, exposure_ms, binning):
        self.camera = camera
        self.cam = camera.cam
        self.exposure_ms = float(exposure_ms)
        self.binning = tuple(binning)
        self.period = float(getattr(camera, "soma_frame_period_ms", 0.) or 0.)/1000.
        if not math.isfinite(self.period) or self.period<0:
            raise ValueError("Soma frame period must be finite and nonnegative")
        self.previous_trigger = None
        self.pacer = None
        if not math.isfinite(self.exposure_ms) or self.exposure_ms<=0:
            raise ValueError("Soma camera exposure must be finite and positive")
        if len(self.binning)!=2 or any(b not in (1,2,4) for b in self.binning):
            raise ValueError("Invalid PCO soma binning")
        self._read_lock=Lock()
        self._pending_exposure=None
        self.previous = None
        self.poll = None
        self.direct = bool(getattr(camera, 'soma_direct_transfer', False))
        self.transfer = self.priority = None
        self.private_rect = None
        self.roi_transitions = []
        self._wide_sensor = None
        self.mapping = self.latest16 = None
        self._work = {}  # acquisition thread only; none of these arrays are published
        self._raw_frames = _PublishedFrames()
        self._display_frames = _PublishedFrames()
        self._native_frames = _PublishedFrames()

    def _stop_buffer(self):
        if self.transfer is not None:
            self.transfer.close()
            self.transfer = None
        if self.cam.rec.recorder_handle.value:
            self.cam.stop()
            self.cam.rec.delete()

    def _configure(self, bins, config):
        sdk = self.cam.sdk
        if sdk.get_recording_state()['recording state'] == 'on':
            sdk.set_recording_state('off')
        sdk.set_binning(*bins)
        self.cam.configuration = config

    def _start_buffer(self):
        if self.direct:
            self.transfer = EventBuffer(self.cam, self.binned_shape)
            self.transfer.bounded_event_wait = bool(getattr(self.camera, "soma_bounded_event_wait", False))
            self.transfer.start()
            self.counter = self.transfer.sensor_count
            return
        rec = self.cam.rec
        rec.create('memory')
        rec.init(8, 'ring buffer')
        rec.start_record()
        self.buffer = PcoFrameBuffer(rec,self.binned_shape)
        self.counter = self.buffer.ready_count()

    def start(self):
        previous = self.cam.configuration
        l,t,r,b = previous['roi']
        bx,by = self.binning
        if previous['binning'] != (1,1) or (l-1)%bx or (t-1)%by or r%bx or b%by:
            raise ValueError("PCO soma mode requires an aligned, unbinned optical field")
        self.previous = previous
        self.logical_shape = (b-t+1,r-l+1)
        self.binned_roi = ((l-1)//bx+1,(t-1)//by+1,r//bx,b//by)
        self.binned_shape = (self.logical_shape[0]//by,self.logical_shape[1]//bx)
        try:
            if self.period:
                self.pacer = CameraPoll()
            if self.direct:
                self.priority = CapturePriority()
            else:
                self.poll = CameraPoll()
            self._stop_buffer()
            self._configure(self.binning,{'trigger':'software trigger','exposure time':self.exposure_ms/1000,
                                        'roi':self.binned_roi, **({'metadata':'off'} if self.direct else {})})
            config = self.cam.configuration
            if tuple(config['roi'])!=self.binned_roi or tuple(config['binning'])!=self.binning:
                raise RuntimeError("Camera did not apply requested full-field geometry")
            self._applied_geometry = (tuple(config["roi"]), tuple(config["binning"]), config["exposure time"])
            self._start_buffer()
        except Exception:
            self.restore()
            raise

    def set_private_field(self, rect, exposure_ms=None):
        """Change field on the acquisition thread; public geometry always describes the full image."""
        if self.private_rect == rect:
            return
        transition_started = time.perf_counter()
        if self._wide_sensor is None:
            self._wide_sensor = (self.binned_shape, self.binned_roi, self.binning,
                                 self.cam.configuration["exposure time"])
        if rect is None:
            shape, roi, bins, exposure = self._wide_sensor
        else:
            l, t, r, b = rect
            h, w = self.logical_shape
            if not 0 <= l < r <= w or not 0 <= t < b <= h:
                raise ValueError("Private rectangle outside full field")
            sx, sy, _, _ = self.previous["roi"]
            shape, bins = (b-t, r-l), (1, 1)
            roi = (sx+l, sy+t, sx+r-1, sy+b-1)
            exposure = exposure_ms/1000.
            self.private_rect = rect  # permit rollback even if the first SDK change fails
        self._stop_buffer()
        self.binned_shape = shape
        self._configure(bins, {"trigger":"software trigger", "exposure time":exposure, "roi":roi,
                               **({"metadata":"off"} if self.direct else {})})
        actual = self.cam.configuration
        if tuple(actual["roi"]) != roi or tuple(actual["binning"]) != bins:
            raise RuntimeError("SDK did not apply requested measured Shift geometry")
        self._applied_geometry = (tuple(actual["roi"]), tuple(actual["binning"]), actual["exposure time"])
        verified = time.perf_counter()
        self._start_buffer()
        self.roi_transitions.append(dict(field="private" if rect is not None else "full",
            started_qpc=transition_started, sdk_geometry_verified_qpc=verified, buffer_ready_qpc=time.perf_counter(),
            sdk_roi=tuple(actual["roi"]), binning=tuple(actual["binning"]), exposure_s=actual["exposure time"]))
        del self.roi_transitions[:-16]
        self.private_rect = rect
        self.previous_trigger = None
        if rect is None:
            self._wide_sensor = None

    def request_exposure(self, milliseconds):
        if not math.isfinite(milliseconds) or milliseconds<=0:
            raise ValueError("Exposure must be finite and positive")
        with self._read_lock:
            self._pending_exposure=float(milliseconds)

    def snap(self, *, private=False):
        if not private and self.private_rect is not None:
            self.set_private_field(None)
        if private and self.private_rect is None:
            raise RuntimeError("No measured private geometry")
        with self._read_lock:
            requested = None if private else self._pending_exposure
            if not private:
                self._pending_exposure = None
        if requested is not None:
            self._stop_buffer()
            self._configure(self.binning,{'trigger':'software trigger','exposure time':requested/1000,
                                         'roi':self.binned_roi, **({'metadata':'off'} if self.direct else {})})
            applied = self.cam.configuration
            self.previous['exposure time'] = applied['exposure time']
            self._applied_geometry = (tuple(applied["roi"]), tuple(applied["binning"]), applied["exposure time"])
            self._start_buffer()
        if self.pacer is not None and self.previous_trigger is not None:
            self.pacer.wait_for(self.previous_trigger+self.period-time.perf_counter())
        acquired = time.monotonic()
        acquired_qpc = time.perf_counter()
        self.previous_trigger = acquired_qpc
        if self.direct:
            captured,_,_,ready = self.transfer.snap()
            count = self.transfer.sensor_count
        else:
            if self.cam.sdk.force_trigger()['triggered']!='successful':
                raise RuntimeError("Soma camera declined trigger")
            while self.buffer.ready_count()==self.counter:
                if time.perf_counter()-acquired_qpc>.25:
                    raise TimeoutError("Soma camera did not deliver a new triggered frame")
                self.poll.wait()
            ready = time.perf_counter()
            count,captured=self.buffer.read_latest()
        if ((count-self.counter) & 0xffffffff) != 1:
            raise RuntimeError("Unexpected frame number in triggered acquisition")
        self.counter = count
        timing = dict(acquired_at=acquired, acquired_qpc=acquired_qpc, recorder_ready_qpc=ready,
            source_frame_number=count, sdk_roi=self._applied_geometry[0], sdk_binning=self._applied_geometry[1],
            sdk_exposure_s=self._applied_geometry[2], timestamp_basis='host_before_PCO_software_trigger',
            transfer_basis='PCO SDK image-ready event' if self.direct else 'PCO recorder-ready count')
        if private:
            if captured.shape != self.binned_shape or self.mapping is None:
                raise RuntimeError("Private image and measured field disagree")
            gray = self._raw_frames.take(captured.shape, np.uint8)
            self.normalize(captured, dst=gray, work=self._work)
            return gray, timing
        with self._read_lock:
            if self.latest16 is None:
                self.latest16 = np.empty_like(captured)
            np.copyto(self.latest16, captured)
        if self.mapping is None or self.camera.auto_normalize:
            self.set_bounds(float(captured.min()),float(captured.max()))
        gray = self._raw_frames.take(self.logical_shape, np.uint8)
        if captured.shape == self.logical_shape:
            self.normalize(captured, dst=gray, work=self._work)
        else:
            binned = _work_array(self._work, "binned", captured.shape, np.uint8)
            self.normalize(captured, dst=binned, work=self._work)
            cv2.resize(binned, self.logical_shape[::-1], dst=gray, interpolation=cv2.INTER_LINEAR)
        return gray, timing

    def set_bounds(self, lo, hi):
        if self.mapping is not None and self.mapping[:2]==(lo,hi):
            return
        lut = np.uint8(np.clip((np.arange(65536,dtype=np.float32)-lo)/max(1.,hi-lo)*255,0,255))
        small = (lut[np.minimum(65535,int(lo)+np.arange(256))]
                 if 0<=lo<=hi and hi-lo<=255 and int(lo)==lo else None)
        self.mapping = lo,hi,lut,small

    def normalize(self, captured, *, dst=None, work=None):
        # Standalone calls own their working memory. Snap supplies private acquisition-thread arrays.
        if dst is None:
            dst = np.empty(captured.shape, np.uint8)
        if work is None:
            work = {}
        lo, hi, lut, small = self.mapping
        if small is not None:
            if (lo, hi) == (0, 255):
                return cv2.convertScaleAbs(captured, dst=dst)
            offset = _work_array(work, "offset", captured.shape, np.uint8)
            cv2.subtract(captured, float(lo), dst=offset, dtype=cv2.CV_8U)
            return cv2.LUT(offset, small, dst=dst)
        h, w = captured.shape
        byte_pairs = np.ascontiguousarray(captured).view(np.uint8).reshape(h, w, 2)
        indices = _work_array(work, "indices", (h, w, 2), np.int16)
        np.copyto(indices, byte_pairs)
        return cv2.remap(lut.reshape(256, 256), indices, None, cv2.INTER_NEAREST, dst=dst)

    def copy_for_display(self, raw):
        display = self._display_frames.take(raw.shape, raw.dtype)
        return cv2.copyTo(raw, None, dst=display)

    def latest_native16(self):
        with self._read_lock:
            if self.latest16 is None:
                return None
            output = self._native_frames.take(self.logical_shape, np.uint16)
            if self.latest16.shape == self.logical_shape:
                np.copyto(output, self.latest16)
            else:
                cv2.resize(self.latest16, self.logical_shape[::-1], dst=output, interpolation=cv2.INTER_LINEAR)
            return output

    def _restore_recorder(self):
        if self.previous is not None:
            saved=self.previous
            with self._read_lock:
                if self._pending_exposure is not None:
                    saved['exposure time']=self._pending_exposure/1000
                    self._pending_exposure=None
            self._stop_buffer()
            self._configure(saved['binning'],{'trigger':saved['trigger'],'exposure time':saved['exposure time'],
                                              'roi':saved['roi'], **({'metadata':saved['metadata']} if self.direct else {})})
            self.camera.cam.record(number_of_images=10,mode='ring buffer')
            self.camera.cam.wait_for_first_image()
            self.previous=None

    def restore(self):
        try:
            self._restore_recorder()
        finally:
            if self.pacer is not None:
                self.pacer.close()
                self.pacer = None
            if self.priority is not None:
                self.priority.close()
                self.priority = None
            if self.poll is not None:
                self.poll.close()
                self.poll = None
