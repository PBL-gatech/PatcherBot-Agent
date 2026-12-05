"""A private measured sensor field for one stationary Hunt Shift. Only the acquisition thread reconfigures the camera."""
from dataclasses import dataclass
from threading import Event
import logging
import math
import time


@dataclass(frozen=True)
class RoiGeometry:
    # Half-open XYXY relative to the previously configured full field, in unbinned pixels.
    rect: tuple
    wide_shape: tuple

    @classmethod
    def around(cls, center, wide_shape, side):
        h, w = wide_shape
        if side not in (512, 640) or h < side or w < side:
            raise ValueError("Private Shift supports a measured 512 or 640 pixel square")
        x, y = center
        if not all(math.isfinite(v) for v in (x, y)):
            raise ValueError("Invalid native soma location")
        # Origin aligned to 16 sensor pixels. The caller compares exact applied SDK geometry.
        left = max(0, min((w-side)//16*16, int(round((x-side/2)/16))*16))
        top = max(0, min((h-side)//16*16, int(round((y-side/2)/16))*16))
        return cls((left, top, left+side, top+side), (h, w))

    def contains_support(self, native_xy):
        # Covers 64px registration + farthest 88px tissue landmark + 53px search half-width,
        # plus interpolation neighbors. Prevent getRectSubPix extrapolation from a private edge.
        x, y = native_xy
        l, t, r, b = self.rect
        return min(x-l, y-t, r-1-x, b-1-y) >= 208


class ShiftRoiLease:
    def __init__(self, camera, callback, geometry, stationary, profile):
        self.camera = camera
        self.callback = callback
        self.geometry = geometry
        self.stationary = stationary
        self.exposure_ms = float(profile["exposure_ms"])
        self.max_frames = int(profile.get("max_frames", 4))
        self.opened_qpc = time.perf_counter()
        self.expires = self.opened_qpc + .75
        if not math.isfinite(self.exposure_ms) or self.exposure_ms <= 0 or not 1 <= self.max_frames <= 8:
            raise ValueError("Invalid private Shift exposure or frame count")
        self.exposures = []  # bounded by max_frames, includes withdrawn in-flight exposures
        self.count = 0
        self.cancelled = Event()
        self.capture_paused = Event()

    def cancel(self):
        self.cancelled.set()

    def eligible(self):
        # All final stage/DAQ checks are independently repeated at the serial-write boundary.
        recording = getattr(self.camera, "_soma_recording_event", None)
        if recording is not None and recording.is_set():
            self.cancel()
        return not self.cancelled.is_set() and time.perf_counter() <= self.expires

    def can_capture(self):
        if not self.eligible() or self.capture_paused.is_set() or self.count >= self.max_frames:
            return False
        camera = self.camera
        wide_required = getattr(camera, "_soma_wide_recording", None)
        if (camera._soma_callbacks != (self.callback,) or camera.auto_normalize or
                getattr(camera, "_file_queue", None) is not None or
                (wide_required is not None and wide_required()) or not self.stationary()):
            self.cancel()
            return False
        return True


def open_shift_roi(camera, callback, center, stationary):
    profile = getattr(camera, "soma_shift_roi_profile", None)
    capture = camera._soma_capture
    if not profile or capture is None or capture.mapping is None or camera._soma_callbacks != (callback,):
        return None
    geometry = RoiGeometry.around(center, capture.logical_shape, int(profile["side"]))
    if not geometry.contains_support(center):
        return None
    lease = ShiftRoiLease(camera, callback, geometry, stationary, profile)
    with camera._frame_pair_lock:
        if getattr(camera, "_shift_roi_lease", None) is not None or not lease.can_capture():
            return None
        camera._shift_roi_lease = lease
        return lease


def capture_private(camera, frame_id, retrieval_qpc):
    lease = getattr(camera, "_shift_roi_lease", None)
    capture = camera._soma_capture
    if capture is None:
        return False
    if lease is None or not lease.can_capture():
        if getattr(capture, "private_rect", None) is not None:
            capture.set_private_field(None)
        if lease is not None:
            with camera._frame_pair_lock:
                if camera._shift_roi_lease is lease:
                    camera._shift_roi_lease = None
        return False
    try:
        capture.set_private_field(lease.geometry.rect, lease.exposure_ms)
        if not lease.can_capture():
            capture.set_private_field(None)
            return False
        gray, timing = capture.snap(private=True)
        lease.count += 1
        lease.exposures.append(dict(frame_id=frame_id, acquired_qpc=timing["acquired_qpc"],
            recorder_ready_qpc=timing["recorder_ready_qpc"], sensor_counter=timing["source_frame_number"],
            sdk_roi=timing["sdk_roi"], sdk_binning=timing["sdk_binning"], sdk_exposure_s=timing["sdk_exposure_s"]))
        # An in-flight read can finish after a new full-field request. Discard it.
        if lease.capture_paused.is_set() and lease.eligible():
            return True  # the in-flight private exposure cannot replace the already reserved one
        if lease.eligible() and lease.stationary():
            wide_required = getattr(camera, "_soma_wide_recording", None)
            if camera._soma_callbacks == (lease.callback,) and not (wide_required and wide_required()):
                timing = dict(timing, field_kind="stationary_shift_roi", roi_lease=lease,
                    native_xyxy=lease.geometry.rect, wide_shape=lease.geometry.wide_shape,
                    clock="perf_counter", acquired_at=timing["acquired_qpc"],
                    available_at=time.perf_counter(), retrieval_started_at=retrieval_qpc)
                lease.callback(frame_id, gray, timing)
            else:
                lease.cancel()
        else:
            lease.cancel()
        return True
    except Exception:
        lease.cancel()
        logging.exception("Private Shift field unavailable; restoring the full optical field")
        capture.set_private_field(None)
        return False
