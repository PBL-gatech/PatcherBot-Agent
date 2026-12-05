"""Exercise actual production ROI switching and tracking using an addressable synthetic PCO sensor."""
from threading import Event
from types import SimpleNamespace as NS
import time
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

import patcherbot.controller
from patcherbot.deepLearning.soma_runtime.live_soma_tracker import LiveSomaTracker
from patcherbot.deepLearning.soma_service import SomaTrackingSession
from patcherbot.devices.camera import soma_capture
from patcherbot.devices.camera.camera import Camera as BaseCamera
from patcherbot.devices.camera.pcocamera import PcoCamera
from test_soma_camera_lifecycle import Camera as MockSensor


def tissue_camera(monkeypatch, center, profile=None):
    owner = PcoCamera.__new__(PcoCamera)
    BaseCamera.__init__(owner)
    owner.cam = MockSensor()
    owner.cam.saved["roi"] = (385, 385, 1664, 1664)
    owner.soma_exposure_ms, owner.soma_binning = 1., (1,1)
    owner.soma_direct_transfer = False
    owner.soma_shift_roi_profile = profile
    owner._soma_capture = owner._shift_roi_lease = None
    owner.width = owner.height = 1280
    owner._soma_recording_event = Event()
    owner._soma_wide_recording = owner._soma_recording_event.is_set
    gray = np.random.default_rng(7291).integers(13, 105, (1280,1280), np.uint16)
    yy, xx = np.ogrid[:1280,:1280]
    gray[(xx-center[0])**2+(yy-center[1])**2 < 32**2] += 139
    class Buffer:
        def __init__(self, recorder, shape):
            self.rec, self.shape = recorder, shape
        def ready_count(self):
            return self.rec.count
        def read_latest(self):
            bx, by = owner.cam.saved["binning"]
            l,t,r,b = owner.cam.saved["roi"]
            raw = gray[(t-1)*by+1-385:b*by-384:by, (l-1)*bx+1-385:r*bx-384:bx]
            assert raw.shape == self.shape
            return self.rec.count, raw.copy()
    monkeypatch.setattr(soma_capture, "PcoFrameBuffer", Buffer)
    monkeypatch.setattr(soma_capture, "CameraPoll", lambda: NS(wait=Mock(), close=Mock()))
    def infer(image, box):
        l,t,r,b = box
        x = max(0,min(round((l+r-256)/2),image.shape[1]-256))
        y = max(0,min(round((t+b-256)/2),image.shape[0]-256))
        roi = np.uint8(image[y:y+256,x:x+256] > 150)
        if not roi.any():
            return roi,(x,y),None
        ys,xs = np.where(roi)
        return roi,(x,y),(int(round(x+xs.mean())),int(round(y+ys.mean())))
    session = SomaTrackingSession(LiveSomaTracker(infer))
    session._camera = owner
    session._callback = session.process_frame  # identical synchronous worker entry, deterministic ordering
    owner.subscribe_soma_frames(session._callback)
    first, processed, timing = owner.snap_soma_frame()
    owner._soma_capture.set_bounds(0,255)
    full, processed, timing = owner.snap_soma_frame()
    owner._update_frame_pair((1,None,0,processed),(1,None,0,full), frame_timing=timing,
                             retrieval_qpc=timing["acquired_qpc"])
    wide_time = time.perf_counter()
    fields = dict(clock="perf_counter",acquired_at=wide_time-.002,available_at=wide_time,
                  retrieval_started_at=wide_time-.001,timestamp_basis="mock PCO trigger")
    box = tuple(np.r_[np.array(center)-40,np.array(center)+40])
    assert session.seed(2, full, box, fields)["status"] == "target"
    return owner,session,gray,full,wide_time-.003


@pytest.mark.parametrize("center", [(640,640),(704,688),(512,576)])
def test_measured_private_frame_keeps_global_target_and_wide_archive(monkeypatch,center):
    camera,session,scene,old,settled = tissue_camera(monkeypatch,center,dict(side=512,exposure_ms=4.))
    try:
        wide_identity = session.tracker.bank[0].copy()
        nearest = session.tracker.xy.copy()
        shadow16 = camera._soma_capture.latest_native16()
        retained = old.copy()
        assert session.try_shift_roi(settled,lambda: True)
        lease = session._roi_lease
        assert camera.snap_private_soma_frame(3,time.perf_counter())
        result = session.decision(require_acquisition=True,require_optical=True)
        assert result["status"] == "target" and result["field_kind"] == "stationary_shift_roi"
        x,y,r,b=lease.geometry.rect
        assert camera.cam.configuration["roi"] == (385+x,385+y,384+r,384+b)
        assert camera.cam.configuration["binning"] == (1,1)
        assert camera.cam.configuration["exposure time"] == pytest.approx(.004)
        assert result["xy"] == center and result["optical_eligible_xy"] == center
        ox,oy=result["origin_xy"]
        expected=np.uint8(scene[oy:oy+256,ox:ox+256]>150)
        np.testing.assert_array_equal(result["mask"],expected)
        assert session.point_for_frame(3) is None
        np.testing.assert_array_equal(session.tracker.bank[0],wide_identity)
        np.testing.assert_array_equal(session.tracker.xy,nearest)
        public=camera.preview_last_frame_pair()
        assert public[0]==1 and public[-1] is old
        np.testing.assert_array_equal(public[-1],retained)
        np.testing.assert_array_equal(camera._soma_capture.latest_native16(),shadow16)
        moved=session.begin_stage_move(settled)
        assert session.reserved_decision(moved)["status"]=="target"
        assert lease.capture_paused.is_set()
        assert not camera.snap_private_soma_frame(4,time.perf_counter())
        assert camera.cam.saved["roi"]==(385,385,1664,1664)
        assert camera.cam.saved["exposure time"]==pytest.approx(.001)
        session.end_stage_move([2,3])
        np.testing.assert_array_equal(session._expected_xy,np.array(center)+[2,3])
        assert session.decision()["xy"] is None
    finally:
        session.close()
        camera.end_soma_capture()
    assert camera.cam.saved["trigger"]=="auto sequence" and camera.cam.saved["exposure time"]==pytest.approx(.020)


@pytest.mark.parametrize("reason",["recording active","recording starts","stationarity lost","new subscriber",
                                   "raw demand","loss","field corner","phase exit","SDK moved rectangle","opt out"])
def test_private_field_vetoes_and_restores_exact_wide_geometry(monkeypatch,reason):
    center=(40,40) if reason=="field corner" else (704,688)
    profile=None if reason=="opt out" else dict(side=512,exposure_ms=4.)
    camera,session,scene,wide,settled=tissue_camera(monkeypatch,center,profile)
    stationary=NS(ok=True)
    try:
        if reason=="recording active":camera._soma_recording_event.set()
        started=session.try_shift_roi(settled,lambda:stationary.ok)
        if reason in ("recording active","field corner","opt out"):
            assert not started and camera._shift_roi_lease is None
            return
        assert started
        if reason=="SDK moved rectangle":
            original=camera._soma_capture._configure
            def rounded(bins,config):
                original(bins,config)
                if config["roi"]!=(385,385,1664,1664):
                    camera.cam.saved["roi"]=(385,385,896,896)
            monkeypatch.setattr(camera._soma_capture,"_configure",rounded)
        if reason=="loss":scene.fill(7)
        captured=camera.snap_private_soma_frame(3,time.perf_counter())
        if reason=="SDK moved rectangle":
            assert not captured
        else:
            assert captured
        if reason=="recording starts":camera._soma_recording_event.set()
        if reason=="stationarity lost":stationary.ok=False
        if reason=="new subscriber":camera.subscribe_soma_frames(Mock())
        if reason=="raw demand":
            assert camera.last_raw_frame_data()[2] is wide
        if reason=="phase exit":session.cancel_shift_roi()
        assert not camera.snap_private_soma_frame(4,time.perf_counter())
        assert session.decision(require_acquisition=True,require_optical=True)["status"]=="hold"
        assert camera.cam.saved["roi"]==(385,385,1664,1664)
        assert camera.cam.saved["exposure time"]==pytest.approx(.001)
        after,display,_=camera.snap_soma_frame()
        assert after.shape==display.shape==(1280,1280)
    finally:
        session.close()
        camera.end_soma_capture()
