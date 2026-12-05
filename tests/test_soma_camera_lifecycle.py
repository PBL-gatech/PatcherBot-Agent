"""Mock the PCO recorder and compare actual soma-mode normalization byte for byte."""
from copy import deepcopy
from types import SimpleNamespace as NS
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

# Match application startup order for the controller/device registration imports.
import patcherbot.controller
from patcherbot.devices.camera import soma_capture


@pytest.mark.parametrize("lo,hi", [(0, 0), (0, 255), (120, 125), (65280, 65535),
                                    (65535, 65535), (10, 266), (201, 14000), (0, 65535),
                                    (10.25, 178.65), (75.75, 190.4)])
def test_fixed_display_bounds_match_floating_reference_for_all_16_bit_values(lo, hi):
    capture = soma_capture.PcoSomaCapture.__new__(soma_capture.PcoSomaCapture)
    capture.mapping = None
    capture.set_bounds(lo, hi)
    original = capture.mapping
    capture.set_bounds(lo, hi)
    assert capture.mapping is original
    values = np.arange(65536, dtype=np.uint16).reshape(256, 256)
    expected = np.uint8(np.clip((values.astype(np.float32) - lo) / max(1., hi - lo) * 255, 0, 255))
    np.testing.assert_array_equal(capture.normalize(values), expected)
    np.testing.assert_array_equal(capture.normalize(values[::2, 1::2]), expected[::2, 1::2])


class Recorder:
    def __init__(self):
        self.recorder_handle = NS(value=1)
        self.count = 0
        self.started = self.deleted = 0

    def delete(self):
        assert self.recorder_handle.value
        self.recorder_handle.value = 0
        self.deleted += 1

    def create(self, mode):
        assert mode == "memory" and self.recorder_handle.value == 0
        self.recorder_handle.value = 1
        self.count = 0

    def init(self, size, mode):
        assert size == 8 and mode == "ring buffer"

    def start_record(self):
        assert self.recorder_handle.value
        self.started += 1


class Camera:
    def __init__(self):
        self.saved = dict(roi=(1, 1, 12, 12), binning=(1, 1), trigger="auto sequence",
                          **{"exposure time": .020, "metadata": "on"})
        self.rec = Recorder()
        self.recording = True
        self.sdk = NS(get_recording_state=lambda: {"recording state": "on" if self.recording else "off"},
                      set_recording_state=self.recording_state, set_binning=self.set_binning,
                      force_trigger=self.trigger)
        self.wait_for_first_image = Mock()

    @property
    def configuration(self):
        return deepcopy(self.saved)

    @configuration.setter
    def configuration(self, change):
        self.saved.update(change)

    def recording_state(self, state):
        self.recording = state == "on"

    def set_binning(self, x, y):
        self.saved["binning"] = x, y

    def trigger(self):
        assert self.saved["trigger"] == "software trigger"
        self.rec.count += 1
        return {"triggered": "successful"}

    def stop(self):
        self.recording = False

    def record(self, *, number_of_images, mode):
        assert number_of_images == 10 and mode == "ring buffer" and not self.rec.recorder_handle.value
        self.rec.recorder_handle.value = 1
        self.recording = True


class Buffer:
    def __init__(self, recorder, shape):
        self.rec = recorder
        self.source = np.arange(np.prod(shape), dtype=np.uint16).reshape(shape)

    def ready_count(self):
        return self.rec.count

    def read_latest(self):
        return self.rec.count, self.source + np.uint16(100 * self.rec.count)


@pytest.mark.parametrize("edit_during", ["none", "before_next_frame", "before_restore"])
def test_two_capture_cycles_restore_profile_geometry_exposure_and_recorder(monkeypatch, edit_during):
    cam = Camera()
    owner = NS(cam=cam, auto_normalize=False)
    polls = []
    def poll():
        value = NS(wait=Mock(), close=Mock())
        polls.append(value)
        return value
    monkeypatch.setattr(soma_capture, "PcoFrameBuffer", Buffer)
    monkeypatch.setattr(soma_capture, "CameraPoll", poll)
    expected = cam.configuration
    for idx in range(2):
        capture = soma_capture.PcoSomaCapture(owner, 1, (1, 2))
        capture.start()
        assert cam.configuration["roi"] == (1, 1, 12, 6) and cam.configuration["binning"] == (1, 2)
        assert cam.configuration["trigger"] == "software trigger"
        assert cam.configuration["exposure time"] == pytest.approx(.001)
        raw, timing = capture.snap()
        assert raw.shape == (12, 12) and raw.dtype == np.uint8
        assert timing["source_frame_number"] == 1
        assert timing["acquired_qpc"] <= timing["recorder_ready_qpc"]
        first = capture.latest_native16()
        assert first.shape == raw.shape and first.dtype == np.uint16
        first[:] = 0
        assert np.min(capture.latest_native16()) == 100
        if idx == 0 and edit_during != "none":
            capture.request_exposure(7.5)
            expected["exposure time"] = .0075
            if edit_during == "before_next_frame":
                raw, timing = capture.snap()
                assert cam.configuration["exposure time"] == pytest.approx(.0075)
                assert timing["source_frame_number"] == 1
        capture.restore()
        assert capture.previous is None and cam.configuration == expected
        assert cam.recording and cam.rec.recorder_handle.value
        assert cam.wait_for_first_image.call_count == idx + 1
        polls[idx].close.assert_called_once()


def test_manual_and_auto_normalization_are_applied_to_new_frames(monkeypatch):
    cam = Camera()
    owner = NS(cam=cam, auto_normalize=False)
    monkeypatch.setattr(soma_capture, "PcoFrameBuffer", Buffer)
    monkeypatch.setattr(soma_capture, "CameraPoll", lambda: NS(wait=Mock(), close=Mock()))
    capture = soma_capture.PcoSomaCapture(owner, 1, (1, 2))
    capture.start()
    try:
        capture.set_bounds(0., 65535.)
        first, _ = capture.snap()
        expected = cv2.resize(np.uint8(np.arange(100, 172, dtype=np.float32).reshape(6, 12) / 65535 * 255),
                              (12, 12), interpolation=cv2.INTER_LINEAR)
        np.testing.assert_array_equal(first, expected)
        owner.auto_normalize = True
        second, _ = capture.snap()
        assert capture.mapping[:2] == (200., 271.)
        assert second.min() == 0 and second.max() == 255
    finally:
        capture.restore()


def test_partial_start_restores_previous_profile_and_releases_timer(monkeypatch):
    cam = Camera()
    owner = NS(cam=cam, auto_normalize=False)
    poll = NS(wait=Mock(), close=Mock())
    monkeypatch.setattr(soma_capture, "CameraPoll", lambda: poll)
    monkeypatch.setattr(soma_capture, "PcoFrameBuffer", Buffer)
    before = cam.configuration
    first = soma_capture.PcoSomaCapture(owner, 1, (1, 2))
    configure = first._configure
    def inconsistent_geometry(bins, config):
        configure(bins, config)
        if config["trigger"] == "software trigger":
            cam.saved["roi"] = (1, 1, 10, 6)
    first._configure = inconsistent_geometry
    with pytest.raises(RuntimeError, match="geometry"):
        first.start()
    assert cam.configuration == before and cam.recording and cam.rec.recorder_handle.value
    poll.close.assert_called_once()
    # A fresh Hunt can acquire and release the same post-rollback camera object.
    second = soma_capture.PcoSomaCapture(owner, 1, (1, 2))
    second.start()
    assert second.snap()[0].shape == (12, 12)
    second.restore()
    assert cam.configuration == before and poll.close.call_count == 2


@pytest.mark.parametrize("change", [{"binning": (2, 1)}, {"roi": (1, 2, 12, 12)}])
def test_invalid_starting_geometry_allocates_nothing_and_preserves_original_profile(monkeypatch, change):
    cam = Camera()
    cam.saved.update(change)
    before = cam.configuration
    poll = Mock()
    buffer = Mock()
    monkeypatch.setattr(soma_capture, "CameraPoll", poll)
    monkeypatch.setattr(soma_capture, "PcoFrameBuffer", buffer)
    capture = soma_capture.PcoSomaCapture(NS(cam=cam, auto_normalize=False), 1., (1, 2))
    with pytest.raises(ValueError, match="aligned"):
        capture.start()
    capture.restore()
    poll.assert_not_called()
    buffer.assert_not_called()
    assert capture.poll is None and cam.configuration == before
    assert cam.rec.deleted == cam.rec.started == 0 and cam.recording

def test_published_frames_reuse_only_after_all_references_or_views_are_gone():
    import weakref
    frames = soma_capture._PublishedFrames()
    shape = (32, 24)
    first = frames.take(shape, np.uint8)
    addr = first.ctypes.data
    first[:] = 41
    view = first[::-2, ::3]
    del first
    next_frame = frames.take(shape, np.uint8)
    assert next_frame.ctypes.data != addr
    next_frame[:] = 88
    assert np.all(view == 41)
    del next_frame, view
    reused = frames.take(shape, np.uint8)
    assert reused.ctypes.data == addr
    weak = weakref.ref(reused)
    del reused
    other = frames.take(shape, np.uint8)
    assert other.ctypes.data != addr
    assert np.all(weak() == 41)
    del other, weak
    retained = [frames.take(shape, np.uint8) for _ in range(14)]
    assert len({value.ctypes.data for value in retained}) == len(retained)
    assert len(frames._slots) == 4
    retained[0].shape = (24, 32)
    del retained
    assert frames.take(shape, np.uint8).shape == shape


@pytest.mark.parametrize("bins", [(1, 1), (1, 2)])
def test_slow_public_readers_keep_native_views_and_independent_annotated_display(monkeypatch, bins):
    import time
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from patcherbot.devices.camera.camera import Camera as BaseCamera
    from patcherbot.devices.camera.pcocamera import PcoCamera

    monkeypatch.setattr(soma_capture, "PcoFrameBuffer", Buffer)
    monkeypatch.setattr(soma_capture, "CameraPoll", lambda: NS(wait=Mock(), close=Mock()))
    camera = PcoCamera.__new__(PcoCamera)
    BaseCamera.__init__(camera)
    camera.cam = Camera()
    camera.soma_exposure_ms = 1.
    camera.soma_binning = bins
    camera.soma_direct_transfer = False
    camera._soma_capture = None
    camera.width = camera.height = 12
    camera.flipped = True
    camera._transient_circles = ([((3, 6), 2, 254, False)], time.time()+15.)
    subscriber_history = []
    camera.subscribe_soma_frames(lambda uid, raw, timing: subscriber_history.append(raw[1::2, ::-1]))
    def publish(number):
        raw, display, timing = camera.snap_soma_frame()
        assert not np.shares_memory(raw, display)
        camera._update_frame_pair((number, None, 0., display), (number, None, 0., raw),
                                  frame_timing=timing)
        return raw, display

    try:
        first, shown = publish(1)
        expected_display = cv2.circle(first.copy(), (3, 6), 2, 254, -1)[:, ::-1]
        np.testing.assert_array_equal(shown, expected_display)
        # Switch to fractional operator bounds while both earlier frames remain in use.
        camera._soma_capture.set_bounds(0.75, 4095.5)
        ready = [Event(), Event()]
        finish = Event()
        def reader(which):
            _, _, processed, raw = camera.last_frame_pair()
            kept = (processed[:, 1::2] if which else raw[::2, ::-3])
            native = camera.get_16bit_image()[1::2, ::-1]
            expected, expected_native = kept.copy(), native.copy()
            del processed, raw
            ready[which].set()
            assert finish.wait(5.)
            np.testing.assert_array_equal(kept, expected)
            np.testing.assert_array_equal(native, expected_native)
        with ThreadPoolExecutor(2) as workers:
            readers = [workers.submit(reader, i) for i in range(2)]
            try:
                assert all(event.wait(5.) for event in ready)
                saved = [(subscriber_history[0], subscriber_history[0].copy())]
                for n in range(2, 16):
                    raw, processed = publish(n)
                    native = camera.get_16bit_image()
                    h, w = native.shape[0]//bins[1], native.shape[1]//bins[0]
                    src = np.arange(h*w, dtype=np.uint16).reshape(h,w) + 100*n
                    expected = np.uint8(np.clip((src.astype(np.float32)-.75)/(4095.5-.75)*255, 0,255))
                    np.testing.assert_array_equal(raw, cv2.resize(expected, (12,12), interpolation=cv2.INTER_LINEAR))
                    saved.append((subscriber_history[-1], subscriber_history[-1].copy()))
                    processed[:] = 77
                    np.testing.assert_array_equal(subscriber_history[-1], saved[-1][1])
                for actual, expected in saved:
                    np.testing.assert_array_equal(actual, expected)
            finally:
                finish.set()
            for task in readers:
                task.result()
    finally:
        camera.end_soma_capture()


def test_panda_013_default_and_repeated_recording_skip_broken_descriptor(monkeypatch):
    import importlib
    from patcherbot.devices.camera import pco_panda
    vendor = importlib.import_module("pco.camera")
    sdk, rec = Mock(), Mock()
    sdk.open_camera_ex.return_value = {"error": 0}
    sdk.get_camera_name.return_value = {"camera name": "pco.panda 4.2"}
    sdk.get_recording_state.return_value = {"recording state": "on"}
    sdk.get_camera_type.return_value = {"serial number": 17}
    sdk.get_camera_description.side_effect = AssertionError("Unsafe pco 0.1.3 camera descriptor requested")
    sdk.get_roi.return_value = dict(x0=385, y0=385, x1=1664, y1=1664)
    sdk.get_sizes.return_value = dict(x=1280, y=1280)
    rec.recorder_handle.value = None
    rec.create.return_value = {"maximum available images": 40}
    monkeypatch.setattr(pco_panda, "version", lambda package:"0.1.3")
    monkeypatch.setattr(vendor, "sdk", lambda **kwargs:sdk)
    monkeypatch.setattr(vendor, "recorder", lambda *a, **k:rec)
    cam=pco_panda.PandaCamera(interface="USB 3.0")
    assert str(cam) == "pco.panda 4.2, serial: 17"
    sdk.set_metadata_mode.assert_called_once_with("on")
    for _ in range(2):
        cam.record(10,"ring buffer")
        assert cam._Camera__roi == sdk.get_roi.return_value
        assert cam._Camera__number_of_images == 10
        rec.recorder_handle.value = 1
    assert rec.init.call_count==rec.start_record.call_count==2
    assert rec.stop_record.call_count==rec.delete.call_count==1
    sdk.get_camera_description.assert_not_called()
    sdk.get_sizes.return_value = dict(x=640,y=320)
    with pytest.raises(RuntimeError,match="Armed Panda"):
        cam.record(10,"ring buffer")
    assert rec.create.call_count==2


def test_other_binding_version_uses_vendor_recorder(monkeypatch):
    import pco
    from patcherbot.devices.camera import pco_panda
    cam=pco_panda.PandaCamera.__new__(pco_panda.PandaCamera)
    monkeypatch.setattr(pco_panda,"version",lambda package:"2.1.2")
    vendor=Mock(return_value="vendor")
    monkeypatch.setattr(pco.Camera,"record",vendor)
    assert cam.record(10,"ring buffer")=="vendor"
    vendor.assert_called_once_with(10,"ring buffer")
