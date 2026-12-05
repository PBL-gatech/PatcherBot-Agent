"""Shutdown during a real private mailbox update followed by an ordinary camera frame and a new Hunt."""
from collections import deque
from threading import Event, Thread
import time

import numpy as np
import torch

import patcherbot.controller  # Match the GUI's controller/device registration order.
from patcherbot.deepLearning import soma_service
from patcherbot.deepLearning.soma_runtime.verified_contour import VerifiedContourTracker
from patcherbot.devices.camera.camera import AcquisitionThread
from test_soma_private_roi import tissue_camera


def fresh_timing():
    now = time.perf_counter()
    return dict(clock="perf_counter", acquired_at=now-.001, retrieval_started_at=now-.001,
                available_at=now, timestamp_basis="synthetic PCO trigger")


def test_selected_factory_closes_during_private_frame_and_restarts_on_wide(monkeypatch):
    center=(704,688)
    camera,setup,scene,wide,_ = tissue_camera(monkeypatch,center,dict(side=512,exposure_ms=4.))
    infer=setup.tracker.infer
    setup.close()
    camera.end_soma_capture()
    original_config=camera.cam.configuration
    entered,finish_inference,detached=Event(),Event(),Event()
    private_calls=[]
    # The normal factory may race two devices. Mock both model engines and place
    # the pending-frame barrier on the single private inference request above them.
    from patcherbot.deepLearning.soma_runtime import intel_service, watchdog_soma
    monkeypatch.setattr(watchdog_soma,"_runners",{})
    class ModelDouble:
        def __call__(self,image,box):
            return infer(image,box)
        def healthy(self):
            return True
    model=ModelDouble()
    monkeypatch.setattr(torch.cuda,"is_available",lambda:False)
    monkeypatch.setattr(torch.cuda,"current_device",lambda:0)
    monkeypatch.setattr(soma_service,"_load_inference",lambda device,path,digest:(model,"test_cpu"))
    monkeypatch.setattr(intel_service,"selected_runner",lambda *args:model)
    unsubscribe=camera.unsubscribe_soma_frames
    def observe_detached(callback):
        unsubscribe(callback)
        detached.set()
    monkeypatch.setattr(camera,"unsubscribe_soma_frames",observe_detached)
    first=soma_service.SomaTrackingSession(max_age_s=2.)
    second=None
    closer=None
    errors=[]
    def close_session():
        try:
            first.close()
        except BaseException as error:
            errors.append(error)
    box=(center[0]-40,center[1]-40,center[0]+40,center[1]+40)
    try:
        assert isinstance(first.tracker,VerifiedContourTracker)
        first.start(camera)
        camera.snap_soma_frame()
        camera._soma_capture.set_bounds(0,255)
        wide,_,_=camera.snap_soma_frame()
        stamp=fresh_timing()
        assert first.seed(2,wide,box,stamp)["status"]=="target"
        assert first.try_shift_roi(stamp["acquired_at"]-.01,lambda:True)
        lease=first._roi_lease
        private=first._roi_tracker.local
        selected_private_infer=private.infer
        def paused_private(image,box):
            private_calls.append(image.shape)
            entered.set()
            if not finish_inference.wait(10):
                raise TimeoutError("test did not release private inference")
            return selected_private_infer(image,box)
        monkeypatch.setattr(private,"infer",paused_private)
        assert camera.snap_private_soma_frame(3,time.perf_counter())
        assert entered.wait(2)
        assert camera.snap_private_soma_frame(4,time.perf_counter())
        assert first._pending[0]==4
        assert camera.preview_last_frame_pair()[-1].shape==(1280,1280)
        closer=Thread(target=close_session)
        closer.start()
        assert detached.wait(2)
        assert lease.cancelled.is_set() and not camera._soma_callbacks
        assert first.decision()["reason"]=="closed" and first._pending is None and not first.seeded
        assert first.point_for_frame(3) is None and first.point_for_frame(4) is None
        # Run the actual no-subscriber branch used by display and recorder while
        # the previous private computation is still in flight. The simulated SDK
        # permits a normal snap only after auto-trigger and full-FOV restoration.
        display,raw=deque(),deque()
        gui=AcquisitionThread(camera,[display],[raw])
        def normal_sensor_snap():
            gui.running=False
            assert camera.cam.configuration==original_config
            return scene.astype(np.uint8),scene.astype(np.uint8)
        monkeypatch.setattr(camera,"snap",normal_sensor_snap)
        gui.run()
        assert camera._shift_roi_lease is None and camera._soma_capture is None
        np.testing.assert_array_equal(camera.last_raw_frame_data()[2],scene)
        np.testing.assert_array_equal(raw[0][-1],scene)
        np.testing.assert_array_equal(display[0][-1],scene)
        assert first._worker.is_alive() and closer.is_alive()
        finish_inference.set()
        closer.join(2)
        assert not closer.is_alive() and not errors and not first._worker.is_alive()
        assert first.decision()["xy"] is None and private_calls==[(512,512)]
        second=soma_service.SomaTrackingSession(max_age_s=2.)
        assert isinstance(second.tracker,VerifiedContourTracker)
        assert second.tracker is not first.tracker and second.tracker.inference_runner is first.tracker.inference_runner
        assert second.tracker.anchor is None and not second.seeded
        assert second.point_for_frame(2) is None
        second.start(camera)
        camera.snap_soma_frame()
        camera._soma_capture.set_bounds(0,255)
        wide,_,_=camera.snap_soma_frame()
        assert wide.shape==(1280,1280) and camera.cam.configuration["roi"]==original_config["roi"]
        assert second.seed(10,wide,box,fresh_timing())["status"]=="target"
        second.offer_frame(11,wide,fresh_timing())
        second.wait_for_change(10,2.)
        result=second.decision()
        assert result["frame_id"]==11 and result["xy"]==center and "roi_lease" not in result
    finally:
        finish_inference.set()
        if closer is not None:
            closer.join(5)
        first.close()
        if second is not None:
            second.close()
        camera.end_soma_capture()
        watchdog_soma.shutdown_watchdogs()
