"""Exercise the direct full-field soma camera path without loading a vendor DLL or opening hardware."""
import ctypes as ct
from types import SimpleNamespace as NS
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

import patcherbot.controller
from patcherbot.deepLearning.soma_runtime import pco_event
from patcherbot.devices.camera import soma_capture
from test_soma_camera_lifecycle import Camera


class DirectTransfer:
    """The SDK owns one mutable transfer buffer and a wrapping hardware image counter."""
    def __init__(self, cam, shape):
        self.cam = cam
        self.image = np.empty(shape, np.uint16)
        self.closed = False

    def start(self):
        self.cam.recording_state('on')
        self.sensor_count = self.cam.sensor_count

    def snap(self):
        self.cam.sensor_count = (self.cam.sensor_count + self.cam.step) & 0xffffffff
        self.sensor_count = self.cam.sensor_count
        self.image[:] = np.arange(self.image.size, dtype=np.uint16).reshape(self.image.shape) + self.cam.level
        self.cam.level += 30
        return self.image, 1., 2., 3.

    def close(self):
        assert not self.closed
        self.closed = True
        self.cam.recording_state('off')


@pytest.fixture
def direct_camera(monkeypatch):
    camera = Camera()
    camera.sensor_count = 0xfffffffe
    camera.level, camera.step = 20, 1
    owner = NS(cam=camera, auto_normalize=False, soma_direct_transfer=True)
    transfers, priorities = [], []

    def new_buffer(cam, shape):
        transfer = DirectTransfer(cam, shape)
        transfers.append(transfer)
        return transfer

    def new_priority():
        priority = NS(close=Mock())
        priorities.append(priority)
        return priority

    monkeypatch.setattr(soma_capture, 'EventBuffer', new_buffer)
    monkeypatch.setattr(soma_capture, 'CapturePriority', new_priority)
    monkeypatch.setattr(soma_capture, 'CameraPoll', Mock(side_effect=AssertionError('Recorder polling used')))
    monkeypatch.setattr(soma_capture, 'PcoFrameBuffer', Mock(side_effect=AssertionError('Recorder transfer used')))
    return owner, transfers, priorities


@pytest.mark.parametrize('operator_edit', ['none', 'between_frames', 'before_restore'])
def test_two_direct_cycles_restore_all_optical_settings_and_keep_separate_frames(direct_camera, operator_edit):
    owner, transfers, priorities = direct_camera
    cam = owner.cam
    cam.saved['roi'] = (5, 5, 16, 16)
    for cycle in range(2):
        cam.saved['metadata'] = ['on', 'off'][cycle]
        expected = cam.configuration
        capture = soma_capture.PcoSomaCapture(owner, 1., (1, 2))
        capture.start()
        assert cam.saved == dict(expected, roi=(5, 3, 16, 8), binning=(1, 2),
                                 trigger='software trigger', metadata='off', **{'exposure time': .001})
        capture.set_bounds(0, 255)
        first, timing = capture.snap()
        initial_gray, initial_native = first.copy(), capture.latest_native16()
        assert timing['source_frame_number'] == cam.sensor_count
        assert timing['transfer_basis'] == 'PCO SDK image-ready event'
        np.testing.assert_array_equal(initial_native, cv2.resize(transfers[-1].image,(12, 12)))
        transfers[-1].image.fill(65535)
        np.testing.assert_array_equal(capture.latest_native16(), initial_native)
        if operator_edit == 'between_frames':
            capture.request_exposure(3.5)
            expected['exposure time'] = .0035
        _, timing2 = capture.snap()
        assert (timing2['source_frame_number'] - timing['source_frame_number']) & 0xffffffff == 1
        assert timing2['source_frame_number'] == cam.sensor_count
        np.testing.assert_array_equal(first, initial_gray)
        assert not np.array_equal(capture.latest_native16(), initial_native)
        if operator_edit == 'between_frames':
            assert cam.saved['exposure time'] == .0035
        if operator_edit == 'before_restore':
            capture.request_exposure(2.5)
            expected['exposure time'] = .0025
        capture.restore()
        capture.restore()
        assert cam.configuration == expected
        assert cam.recording and cam.rec.recorder_handle.value
        assert cam.wait_for_first_image.call_count == cycle + 1
        assert all(t.closed for t in transfers)
        priorities[-1].close.assert_called_once()


@pytest.mark.parametrize('jump', [0, 2])
def test_mismatched_counter_cannot_replace_last_verified_raw_image(direct_camera, jump):
    owner, _, _ = direct_camera
    capture = soma_capture.PcoSomaCapture(owner,1.,(1, 2))
    capture.start()
    capture.snap()
    before = capture.latest_native16()
    before_counter = capture.counter
    owner.cam.step = jump
    with pytest.raises(RuntimeError, match='frame number'):
        capture.snap()
    assert capture.counter == before_counter
    np.testing.assert_array_equal(capture.latest_native16(), before)
    capture.restore()


def test_failed_recorder_restart_still_releases_direct_transfer_and_scheduling(direct_camera):
    owner, transfers, priorities = direct_camera
    capture=soma_capture.PcoSomaCapture(owner,1.,(1, 2))
    expected=owner.cam.configuration
    capture.start()
    normal_record=owner.cam.record
    owner.cam.record=Mock(side_effect=RuntimeError('normal recorder unavailable'))
    with pytest.raises(RuntimeError,match='normal recorder'):
        capture.restore()
    assert owner.cam.configuration == expected
    assert transfers[-1].closed
    priorities[-1].close.assert_called_once()
    owner.cam.record=normal_record
    capture.restore()
    assert owner.cam.recording


class FakeSdk:
    def __init__(self):
        self.camera_handle = ct.c_void_p(23)
        self.armed, self.receiving = False, False
        self.sensor_count = 0xffffffff
        self.step = 1
        self.trigger_ok = True
        self.buffer = (ct.c_uint16 * 12)(*range(12))
        self.dll_status, self.driver_status = 0x8000, 0
        self.SC2_Cam = NS(PCO_SetImageParameters=Mock(return_value=0),
                            PCO_AddBufferEx=Mock(return_value=0), PCO_CancelImages=Mock(return_value=0),
                            PCO_FreeBuffer=Mock(return_value=0), PCO_GetBufferStatus=Mock(side_effect=self.get_status),
                            PCO_AllocateBuffer=Mock(side_effect=self.allocate))

    def allocate(self, handle, index, size, pixels, event):
        self.buffer = (ct.c_uint16 * (size//2))(*range(12))
        ct.cast(index,ct.POINTER(ct.c_int16))[0] = 4
        ct.cast(pixels,ct.POINTER(ct.POINTER(ct.c_uint16)))[0] = ct.cast(self.buffer,ct.POINTER(ct.c_uint16))
        ct.cast(event,ct.POINTER(ct.c_void_p))[0] = ct.c_void_p(17)
        return 0

    def get_status(self, handle, index, dll_status, driver_status):
        ct.cast(dll_status,ct.POINTER(ct.c_uint32))[0] = self.dll_status
        ct.cast(driver_status,ct.POINTER(ct.c_uint32))[0] = self.driver_status
        return 0

    def get_recording_state(self):
        return {'recording state':'on' if self.receiving else 'off'}

    def set_recording_state(self, state):
        self.receiving = state == 'on'

    def arm_camera(self):
        self.armed = True

    def get_sizes(self):
        return {"x":4,"y":3,"x max":8,"y max":8}

    def get_sensor_signal_status(self):
        return {'image count':self.sensor_count}

    def force_trigger(self):
        if self.trigger_ok:
            self.sensor_count = (self.sensor_count + self.step) & 0xffffffff
        return {'triggered':'successful' if self.trigger_ok else 'declined'}


@pytest.fixture
def sdk_buffer(monkeypatch):
    sdk=FakeSdk()
    kernel=NS(ResetEvent=Mock(return_value=1),WaitForSingleObject=Mock(return_value=0))
    def load(name, **kwargs):
        assert name == 'kernel32'
        return kernel
    monkeypatch.setattr(pco_event.ct,'WinDLL',load,raising=False)
    buffer=pco_event.EventBuffer(NS(sdk=sdk),(3,4))
    buffer.start()
    return buffer,sdk,kernel


def test_sdk_completed_event_counter_wrap_and_one_owned_allocation(sdk_buffer):
    buf,sdk,kernel=sdk_buffer
    assert sdk.armed and sdk.receiving
    raw,before,trigger,ready=buf.snap()
    assert before<=trigger<=ready and buf.sensor_count==0 and buf.count==1
    np.testing.assert_array_equal(raw,np.arange(12).reshape(3,4))
    kernel.ResetEvent.assert_called_once()
    kernel.WaitForSingleObject.assert_called_once()
    assert sdk.SC2_Cam.PCO_AddBufferEx.call_count==1
    assert sdk.SC2_Cam.PCO_GetBufferStatus.call_count==1
    buf.close()
    buf.close()
    assert not sdk.receiving
    sdk.SC2_Cam.PCO_CancelImages.assert_called_once()
    sdk.SC2_Cam.PCO_FreeBuffer.assert_called_once()


@pytest.mark.parametrize('fault,exception', [('trigger',RuntimeError),('timeout',TimeoutError),
      ('driver',RuntimeError),('missing-ready',RuntimeError),('counter-repeat',RuntimeError),('counter-skip',RuntimeError)])
def test_sdk_rejected_transfer_does_not_advance_verified_counter(sdk_buffer,fault,exception):
    buf,sdk,kernel=sdk_buffer
    if fault=='trigger':sdk.trigger_ok=False
    elif fault=='timeout':kernel.WaitForSingleObject.return_value=0x102
    elif fault=='driver':sdk.driver_status=7
    elif fault=='missing-ready':sdk.dll_status=0
    elif fault=='counter-repeat':sdk.step=0
    else:sdk.step=2
    with pytest.raises(exception):
        buf.snap()
    assert buf.count==0 and buf.sensor_count==0xffffffff
    buf.close()
    sdk.SC2_Cam.PCO_FreeBuffer.assert_called_once()


def test_sdk_failed_stop_still_cancels_and_frees_allocated_buffer(sdk_buffer):
    buf,sdk,_=sdk_buffer
    sdk.set_recording_state=Mock(side_effect=RuntimeError('recording stop failed'))
    with pytest.raises(RuntimeError,match='stop failed'):
        buf.close()
    sdk.SC2_Cam.PCO_CancelImages.assert_called_once()
    sdk.SC2_Cam.PCO_FreeBuffer.assert_called_once()
    assert buf.index.value==-1


def test_public_camera_publishes_verified_sensor_counter_and_aborts_failed_transfer(direct_camera):
    from patcherbot.devices.camera.pcocamera import PcoCamera

    owner, transfers, priorities = direct_camera
    # Bypass physical PcoCamera construction. Exercise the actual application methods.
    camera = PcoCamera.__new__(PcoCamera)
    camera.cam = owner.cam
    camera.auto_normalize = False
    camera.soma_exposure_ms = 1.
    camera.soma_binning = (1, 2)
    camera.soma_direct_transfer = True
    camera._soma_capture = None
    camera.frameno = None
    camera.preprocess = Mock(side_effect=lambda x: x)
    previous = owner.cam.configuration
    raw, processed, stamp = camera.snap_soma_frame()
    assert raw is processed
    assert camera.get_frame_no() == stamp['source_frame_number'] == 0xffffffff
    owner.cam.step = 2
    with pytest.raises(RuntimeError, match='frame number'):
        camera.snap_soma_frame()
    assert camera.get_frame_no() == 0xffffffff
    assert camera._soma_capture is None
    assert transfers[-1].closed
    assert owner.cam.configuration == previous and owner.cam.recording
    assert camera.preprocess.call_count == 1
    priorities[-1].close.assert_called_once()


def test_partial_direct_start_restores_recorder_and_allows_next_cycle(direct_camera, monkeypatch):
    owner, transfers, priorities = direct_camera
    expected = owner.cam.configuration
    original = DirectTransfer.start

    def fail_after_allocation(transfer):
        original(transfer)
        raise RuntimeError('cannot establish initial sensor counter')

    monkeypatch.setattr(DirectTransfer, 'start', fail_after_allocation)
    failed = soma_capture.PcoSomaCapture(owner, 1., (1, 2))
    with pytest.raises(RuntimeError, match='initial sensor counter'):
        failed.start()
    assert failed.latest_native16() is None
    assert transfers[-1].closed and owner.cam.configuration == expected
    assert owner.cam.recording and owner.cam.rec.recorder_handle.value
    priorities[-1].close.assert_called_once()

    monkeypatch.setattr(DirectTransfer, 'start', original)
    next_cycle = soma_capture.PcoSomaCapture(owner, 1., (1, 2))
    next_cycle.start()
    assert next_cycle.snap()[1]['source_frame_number'] == owner.cam.sensor_count
    next_cycle.restore()
    assert owner.cam.configuration == expected



def test_unexpected_dma_extent_is_rejected(sdk_buffer):
    buf, sdk, _ = sdk_buffer
    buf.guard[0] = 0
    with pytest.raises(RuntimeError, match="beyond"):
        buf.snap()
    assert buf.count == 0
    buf.close()


def test_failed_cancellation_retains_the_sdk_buffer_for_retry(sdk_buffer):
    buf, sdk, _ = sdk_buffer
    sdk.SC2_Cam.PCO_CancelImages.return_value = 1
    with pytest.raises(RuntimeError, match="PCO_CancelImages"):
        buf.close()
    assert buf.index.value == 4
    sdk.SC2_Cam.PCO_FreeBuffer.assert_not_called()
    sdk.SC2_Cam.PCO_CancelImages.return_value = 0
    buf.close()
    assert buf.index.value == -1
