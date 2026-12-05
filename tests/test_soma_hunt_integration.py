"""The rig may dispatch cell XY only from a fresh, same-soma outline."""
import time
from threading import Event
from types import MethodType, SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

from patcherbot.controller.phases.hunt_cell import HuntCellPhase
from patcherbot.deepLearning.soma_service import SomaTrackingSession
from patcherbot.devices.manipulator.calibratedunit import CalibratedStage
from patcherbot.devices.manipulator.helpers.Searcher import Searcher
from patcherbot.devices.manipulator.helpers.Shifter import Shifter


class Tracker:
    def __init__(self):
        self.anchor = None
        self.updates = []
        self.closed = False
        self.point = (27, 31)
        self.entered = self.release = None

    def result(self):
        mask = np.zeros((80, 80), np.uint8)
        mask[25:40, 20:35] = 1
        return dict(status="target", reason="tracking", xy=self.point, mask=mask, origin_xy=(0, 0))

    def start(self, gray, box, *, frame_id):
        self.seed_args = gray, box, frame_id
        self.anchor = np.asarray(self.point)
        return self.result()

    def update(self, gray, *, frame_id, expected_xy=None):
        self.updates.append((frame_id, expected_xy))
        if self.entered:
            self.entered.set()
            assert self.release.wait(2)
        if gray is None:
            return dict(status="hold", reason="appearance unsupported", xy=None)
        return self.result()

    def reset(self):
        self.anchor = None

    def close(self):
        self.closed = True


IMAGE = np.full((80, 80), 40, dtype=np.uint8)
IMAGE[24:41, 19:36] = 180
BOX = (20, 20, 35, 40)


def timing(now):
    return dict(clock="perf_counter", acquired_at=now - .002, retrieval_started_at=now - .001,
                available_at=now, timestamp_basis="test exposure")


def build():
    clock = NS(now=100.)
    tracker = Tracker()
    session = SomaTrackingSession(tracker, clock=lambda: clock.now)
    return clock, tracker, session


def test_accepted_image_seed_holds_until_a_fresh_post_focus_frame():
    clock, tracker, session = build()
    image_timing = dict(acquired_at=300., retrieval_started_at=301., available_at=302.,
                        acquired_qpc=40., retrieval_qpc=40.001, available_qpc=40.002)
    winner = dict(cell_reference_frame=IMAGE, image=dict(frame_number=85, timing=image_timing),
                  cell={"cell_detections": [(27, 31, .9, BOX)]}, stage={"pixel_position": [2, 3]})
    phase = NS(soma_session=session, stage=NS(reference_position=lambda: [7, 10, 0]), controller=NS(info=Mock()))
    HuntCellPhase._seed_soma(phase, winner)
    assert tracker.seed_args[0] is IMAGE and tracker.seed_args[1:] == (BOX, 85)
    assert session.seeded and session.decision()["reason"] == "stale camera frame"
    result = session.process_frame(86, IMAGE, timing(clock.now))
    assert result["status"] == "target" and result["age_basis"] == "acquired_at"
    np.testing.assert_equal(tracker.updates[-1][1], [32, 38])
    assert session.decision(not_before=clock.now)["status"] == "hold"
    assert session.point_for_frame(86) == (27, 31)
    clock.now += .04
    assert session.decision()["reason"] == "stale camera frame"


def test_lost_stale_invalid_and_out_of_order_frames_do_not_move():
    clock, tracker, session = build()
    # Untagged legacy wall/uptime values cannot turn a seed into a motion decision.
    assert session.seed(3, IMAGE, BOX, {"available_at": 100, "retrieval_started_at": 100})["status"] == "hold"
    assert session.seeded
    session.process_frame(4, IMAGE, timing(clock.now))
    assert session.process_frame(5, None, timing(clock.now))["reason"] == "appearance unsupported"
    assert session.decision()["xy"] is None
    assert session.process_frame(4, IMAGE, timing(clock.now))["reason"] == "out-of-order frame"
    assert session.decision()["status"] == "hold"
    future = timing(clock.now + 1)
    assert session.process_frame(6, IMAGE, future)["reason"] == "invalid monotonic camera timing"
    assert session.process_frame(7, IMAGE, timing(clock.now - 1))["reason"] == "stale camera frame"
    tracker.point = (70, 60)
    assert session.process_frame(8, IMAGE, timing(clock.now))["reason"] == "target outside current soma outline"
    tracker.point = (27, 31)
    host_only = dict(timing(clock.now), acquired_at=None)
    assert session.process_frame(9, IMAGE, host_only)["age_basis"] == "retrieval_started_at"
    assert session.decision()["xy"] == (27, 31)
    assert session.begin_stage_move(0)["reason"] == "camera exposure age unbounded"


def test_camera_latest_only_mailbox_and_lifetime():
    clock, tracker, session = build()
    tracker.entered, tracker.release = Event(), Event()
    camera = NS(subscribe_soma_frames=Mock(), unsubscribe_soma_frames=Mock())
    session.start(camera)
    callback = camera.subscribe_soma_frames.call_args.args[0]
    try:
        session.seed(1, IMAGE, BOX, timing(clock.now))
        callback(2, IMAGE, timing(clock.now))
        assert tracker.entered.wait(1)
        for index in range(3, 53):
            callback(index, IMAGE, timing(clock.now))
        assert session.replaced == 49
        tracker.release.set()
        deadline = time.perf_counter() + 2
        while session.decision().get("frame_id") != 52 and time.perf_counter() < deadline:
            time.sleep(.001)
        assert [row[0] for row in tracker.updates] == [2, 52]
    finally:
        tracker.release.set()
        session.close()
        session.close()
    camera.unsubscribe_soma_frames.assert_called_once_with(callback)
    callback(53, IMAGE, timing(clock.now))
    assert tracker.closed and session.decision()["reason"] == "closed"


def test_later_search_requires_same_frame_identity_and_can_leave_original_radius():
    clock, tracker, session = build()
    session.seed(3, IMAGE, BOX, timing(clock.now))
    session.process_frame(4, IMAGE, timing(clock.now))
    selected = [np.zeros(3)]
    phase = NS(soma_session=session, cell=selected, config=NS(search_xy_radius_um=25, final_search_xy_radius_um=5),
               stage=NS(pixels_to_um_relative=np.asarray))
    old = NS(position=lambda obs, cell: np.array([0., 0.]), last_cell_reference_xy=(0, 0))
    searcher = Searcher(None, None, None, old)
    entries = [(1, 1, .99, (0, 0, 2, 2)), (27, 31, .6, (25, 29, 29, 33))]
    observation = dict(cell_reference_frame=IMAGE, image={"frame_number": 4}, stage={})
    assert searcher._step_cell(phase, observation, entries, None)["cell"]["cell_seed_points"] == [(27, 31)]
    assert searcher._step_cell(phase, observation, entries + [entries[1]], None) is None
    observation["image"]["frame_number"] = 5
    assert searcher._step_cell(phase, observation, entries, None) is None


@pytest.mark.parametrize("mode,commands", [("fresh", 1), ("resistance", 0), ("stale", 0), ("focus loss", 0),
                                          ("settled off plane", 0), ("drift before dispatch", 0)])
def test_shift_actual_calibrated_dispatch_and_holds(mode, commands, monkeypatch):
    clock, tracker, session = build()
    session.seed(5, IMAGE, BOX, timing(clock.now))
    stage = NS(camera=NS(width=80, height=80, raw_frame_queue=[(0, 0, 0, IMAGE)]),
               calibrated=True, must_be_recalibrated=False, Minv=np.eye(2),
               stop=Mock(), info=Mock(), warning=Mock(), debug=Mock(), wait_until_still=Mock(),
               abort_if_requested=Mock(), pixel_position=np.zeros(2), position=lambda: [0., 0.])
    stage.reference_position = lambda: stage.pixel_position.copy()
    stage.reference_relative_move = MethodType(CalibratedStage.reference_relative_move, stage)
    stage.center_on_cell = MethodType(CalibratedStage.center_on_cell, stage)
    from patcherbot.devices.manipulator import scientificaSerial as serial_driver
    from threading import Lock
    monkeypatch.setattr(serial_driver, "time", NS(perf_counter=lambda: clock.now))
    driver = serial_driver.ScientificaSerialNoEncoder.__new__(serial_driver.ScientificaSerialNoEncoder)
    driver._lock = Lock()
    driver._last_motion_qpc = float("-inf")
    driver._position_sample = (clock.now, (0., 0., 112. if mode == "drift before dispatch" else 100.))
    writes = []
    class Port:
        def write(self, payload):
            writes.append(payload)
            return len(payload)
        def read_until(self, delimiter):
            return b"A\r" if writes[-1].startswith(b"rel ") else b"100\t90\t1000\r"
        def close(self):
            pass
    driver.comPort = Port()
    stage.dev = driver
    stage.axes = [1, 2]
    stage.um_to_pixels_relative = np.asarray
    good = NS(value=True)
    def resistance():
        if mode in ("stale", "resistance"):
            good.value = False
        if mode == "stale":
            clock.now += .04
        return mode != "resistance"
    def provide_frame(frame_id, timeout_s):
        clock.now += .005
        session.process_frame(6, None if mode == "focus loss" else IMAGE, timing(clock.now))
        if mode == "focus loss":
            good.value = False
    session.wait_for_change = provide_frame
    phase = NS(soma_session=session, cell=(np.zeros(3), IMAGE, None), interrupted=False,
               controller=NS(calibrated_stage=stage, info=Mock()), config=NS(hunt_contact_plane_tolerance_um=2.),
               unit=NS(config=NS(microscope_units_per_um=5.), microscope=NS(dev=driver, axis=3,
                   position=lambda: 560. if mode == "drift before dispatch" else 500.)),
               cell_observation={"stage": {"raw_position": [0, 0, 100.]}},
               motion_checkpoint=lambda: good.value, action_gate=lambda: True,
               _check_resistance_before_motion=resistance, _cached_soma_resistance_deadline=lambda now: now+.23, observe=Mock(return_value={"stage": {
                   "raw_position": [0, 0, 112. if mode == "settled off plane" else 100.]}}))
    shifter = Shifter(segmentor=Mock(), matcher=Mock())
    result = shifter.shift_cell(phase, target_xy=None, max_error_px=10)
    motion_bytes = [payload for payload in writes if payload.startswith(b"rel ")]
    assert len(motion_bytes) == commands
    if commands:
        assert motion_bytes == [b"rel 100 90\r"]
        assert result is not None
        clock.now += .01
        next_frame = session.process_frame(7, IMAGE, timing(clock.now))
        np.testing.assert_equal(tracker.updates[-1][1], [37, 40])
        assert next_frame["status"] == "target"
    else:
        assert result is None
    stage.stop.assert_called_once()


def test_opt_out_keeps_original_calibration_gate():
    from patcherbot.configs.PatchConfig import PatchConfig
    assert PatchConfig().hunt_soma_tracking is False


def test_normal_hunt_search_shift_and_finish_own_camera_session(monkeypatch):
    """Exercise the real phase operation transitions with a present DAQ and simulated mechanics."""
    from patcherbot.controller.phases.approach_cell import ApproachCellPhase
    from patcherbot.controller.phases import hunt_cell
    from patcherbot.deepLearning import soma_service

    clock, tracker, session = build()
    captured = Mock(return_value=session)
    monkeypatch.setattr(soma_service, "SomaTrackingSession", captured)
    watcher = Mock()
    watcher.is_alive.return_value = False
    monkeypatch.setattr(hunt_cell, "Thread", Mock(return_value=watcher))
    camera = NS(width=80, height=80, subscribe_soma_frames=Mock(), unsubscribe_soma_frames=Mock())
    driver = NS(guarded_relative_move_xy=Mock())
    stage = NS(dev=driver, camera=camera, reference_position=lambda: [0, 0, 0], stop=Mock())
    unit = NS(position=lambda: np.zeros(3), config=NS(microscope_units_per_um=5.),
              microscope=NS(dev=driver, axis=3, position=lambda: 500.))
    config = NS(mode="Adaptive", hunt_soma_tracking=True, hunt_soma_max_age_ms=33,
                cell_R_increase=.3, hunt_resistance_band_percent=8., hunt_contact_distance=5.,
                hunt_contact_plane_tolerance_um=2., max_descent_speed=10., pressure_near=45.,
                hunt_timeout=200., max_distance=30., hunt_search_margin=5., search_speed=100.,
                approach_cell_max_shift=20)
    ctrl = NS(config=config, daq=NS(_daq_acq_thread=NS(_last_data_queue=[], interval=.01, recordingTime=.02)),
              pressure=NS(set_pressure=Mock()), sleep=Mock(), resistanceRamp=lambda: 4., info=Mock(),
              warning=Mock(), calibrated_stage=stage, calibrated_unit=unit)
    phase = HuntCellPhase.__new__(HuntCellPhase)
    phase.controller = ctrl
    searcher = Mock()
    def base_prepare(self, cell):
        self.mode, self.config, self.stage, self.unit = "Adaptive", config, stage, unit
        self.cell, self.cell_observation, self.pipette_observation = cell, None, None
        self.searcher, self.speared, self.interrupted, self.cell_focus_z = searcher, False, False, 100.
        self.shifter = Shifter(segmentor=Mock(), matcher=Mock())
    monkeypatch.setattr(ApproachCellPhase, "prepare", base_prepare)
    monkeypatch.setattr(ApproachCellPhase, "finish", Mock())
    phase.prepare((np.zeros(3), IMAGE, None))
    callback = camera.subscribe_soma_frames.call_args.args[0]
    try:
        assert phase.operation == phase.search and session is phase.soma_session
        captured.assert_called_once_with(max_age_s=.033)
        winner = dict(cell_reference_frame=IMAGE, image=dict(frame_number=10, timing=timing(clock.now)),
                      cell={"cell_detections": [(27, 31, .8, BOX)]}, stage={"pixel_position": [0, 0], "raw_position": [0, 0, 100.]})
        searcher.search_steps.side_effect = ["not_found", winner]
        phase.search()
        assert phase.operation == phase.search and not session.seeded and not phase.search_disabled
        phase.search()
        assert phase.operation == phase.shift and phase.cell_observation is winner
        assert session.seeded and tracker.seed_args[0] is IMAGE
        phase.motion_checkpoint = phase.action_gate = phase._check_resistance_before_motion = lambda: True
        phase.observe = Mock(return_value={"image": {"frame_number": 11}, "stage": {"raw_position": [0, 0, 100.]}})
        sent, rejected = [], []
        reserved_decision = session.reserved_decision
        def reserve(result):
            if not rejected:
                return {"status": "hold", "reason": "tracking state busy"}
            return reserved_decision(result)
        monkeypatch.setattr(session, "reserved_decision", reserve)
        phase._cached_soma_resistance_deadline = lambda now: now+.23
        def center(cell, *, detected_px, max_error_px, guarded_write):
            allowed, reason, _ = guarded_write['authorize_write']((clock.now, (0., 0., 100.)))
            if not allowed:
                assert reason == "tracking state busy"
                rejected.append(reason)
                return dict(written=False, reason=reason)
            sent.append(detected_px)
            return dict(written=True, image_delta_xy=[0, 0], write_started_qpc=clock.now,
                        write_returned_qpc=clock.now, ack_received_qpc=clock.now, settled_qpc=clock.now,
                        focus_sample_qpc=clock.now)
        stage.center_on_cell = center
        frame_number = 10
        def release_frame(last_id, timeout_s):
            nonlocal frame_number
            frame_number += 1
            clock.now += .01
            session.process_frame(frame_number, IMAGE, timing(clock.now))
        session.wait_for_change = release_frame
        phase.shift()
        assert rejected and frame_number >= 12
        assert phase.operation == phase.scan and sent == [(27, 31)]
    finally:
        phase.finish()
    assert phase.soma_session is None and tracker.closed
    camera.unsubscribe_soma_frames.assert_called_once_with(callback)
    watcher.join.assert_called_once()


@pytest.mark.parametrize("base", [0, 150])
def test_deployed_tracker_holds_featureless_field_even_with_positive_mask(base):
    from patcherbot.deepLearning.soma_runtime.live_soma_tracker import LiveSomaTracker

    gray = np.full((320, 320), base, np.uint8)
    gray[::2, ::2] += 1
    textured = np.random.default_rng(41).integers(0, 255, gray.shape, dtype=np.uint8)
    def positive_mask(image, box):
        mask = np.zeros((200, 200), np.uint8)
        mask[70:130, 70:130] = 1
        return mask, box[:2], (box[0] + 100, box[1] + 100)
    session = SomaTrackingSession(LiveSomaTracker(positive_mask), clock=lambda: 100.)
    try:
        box = (110, 110, 210, 210)
        empty = session.seed(1, gray, box, timing(100.))
        assert empty["status"] == "hold" and not session.seeded
        blocked = session.process_frame(2, gray, timing(100.))
        assert blocked["status"] == "hold" and blocked["frame_id"] == 2 and blocked["age_s"] >= 0
        assert session.seed(2, textured, box, timing(100.))["status"] == "target"
        assert session.process_frame(3, gray, timing(100.))["status"] == "hold"
        assert session.begin_stage_move(0)["xy"] is None
    finally:
        session.close()


def test_two_recorded_hunts_reuse_encoder_and_release_independent_workers():
    """Optional integration check against the Moscow recording on the rig workstation."""
    from pathlib import Path
    import cv2
    import torch

    folder = Path(__file__).resolve().parents[1] / "experiments/Data/rig_recorder_data/2026_12_04-15_38/camera_frames"
    seed_file = next(folder.glob("5746_*.webp"), None)
    next_file = next(folder.glob("5748_*.webp"), None)
    if seed_file is None or next_file is None or not torch.cuda.is_available():
        pytest.skip("Moscow recording and CUDA are required for the two-Hunt integration check")
    seed = cv2.imread(str(seed_file), cv2.IMREAD_GRAYSCALE)
    frame = cv2.imread(str(next_file), cv2.IMREAD_GRAYSCALE)
    box = (595.473388671875, 591.97998046875, 701.014404296875, 696.2696533203125)
    previous = None
    for _ in range(2):
        camera = NS(subscribe_soma_frames=Mock(), unsubscribe_soma_frames=Mock())
        # Functional replay gets a generous bound so host load is independent of correctness.
        session = SomaTrackingSession(max_age_s=2.)
        assert not session.seeded
        if previous is not None:
            assert session.tracker is not previous
            assert session.tracker.inference_runner is previous.inference_runner
        session.start(camera)
        callback = camera.subscribe_soma_frames.call_args.args[0]
        try:
            assert session.seed(5746, seed, box, timing(time.perf_counter()))["status"] == "target"
            callback(5748, frame, timing(time.perf_counter()))
            session.wait_for_change(5746, 2.)
            answer = session.decision()
            assert answer["frame_id"] == 5748 and answer["status"] == "target"
        finally:
            session.close()
        camera.unsubscribe_soma_frames.assert_called_once_with(callback)
        assert not session._worker.is_alive() and session.decision()["reason"] == "closed"
        if hasattr(session.tracker, "_job"):
            assert session.tracker._closed and session.tracker._job is None
        previous = session.tracker


def test_optical_veto_preserves_raw_xy_and_requires_independent_reference():
    clock, tracker, session = build()
    first = session.seed(10, IMAGE, BOX, timing(clock.now))
    assert first["optical_eligible_xy"] == tracker.point
    reverse = np.full_like(IMAGE, 180)
    reverse[24:41, 19:36] = 40
    raw = session.process_frame(11, reverse, timing(clock.now))
    assert raw["status"] == "target" and raw["xy"] == tracker.point
    assert raw["optical_eligible_xy"] is None and raw["contrast_ratio"] < 0
    blocked = session.begin_stage_move(0)
    assert blocked["status"] == "hold" and blocked["visual_xy"] == tracker.point
    assert not session.confirm_search(12) and not session.confirm_search(10)
    assert session.confirm_search(11)
    assert session.begin_stage_move(0)["status"] == "hold"
    next_result = session.process_frame(12, reverse, timing(clock.now))
    assert next_result["optical_eligible_xy"] == tracker.point and next_result["contrast_ratio"] == pytest.approx(1.)
    assert session.begin_stage_move(0)["status"] == "target"
    session.end_stage_move((0, 0))
    clock.now += .01
    session.process_frame(13, np.full_like(IMAGE, 90), timing(clock.now))
    assert not session.confirm_search(13)  # A flat confirmation cannot replace the trusted reference.
    assert session.process_frame(14, reverse, timing(clock.now))["optical_eligible_xy"] == tracker.point


def test_serial_mutex_held_past_camera_deadline_writes_zero_bytes():
    from threading import Lock, Thread
    from patcherbot.devices.manipulator.scientificaSerial import ScientificaSerialNoEncoder
    drive = ScientificaSerialNoEncoder.__new__(ScientificaSerialNoEncoder)
    drive.comPort = Mock()
    drive._lock = Lock()
    drive._last_motion_qpc = float("-inf")
    port_taken, release = Event(), Event()
    def poll_on_same_port():
        with drive._lock:
            port_taken.set()
            release.wait(1.)
    thread = Thread(target=poll_on_same_port)
    thread.start()
    try:
        assert port_taken.wait(1.)
        exposure = time.perf_counter()
        drive._position_sample = (exposure, (0., 0., 100.))
        authorize = Mock(return_value=(True, "tracking", exposure+.050))
        receipt = drive.guarded_relative_move_xy([.1, .2], [1, 2], evidence_at=exposure,
                                                 expires_at=exposure+.033, authorize_write=authorize)
        assert time.perf_counter() >= exposure+.033
        assert not receipt['written'] and 'serial lock' in receipt['reason']
        authorize.assert_not_called()
        drive.comPort.write.assert_not_called()
        drive.comPort.read_until.assert_not_called()
    finally:
        release.set()
        thread.join(1.)


@pytest.mark.parametrize("failure", ["delayed authorization", "new stage command", "invalid focus sample",
                                     "rejected packet", "short write", "negative ACK", "incomplete ACK"])
def test_guarded_serial_write_is_single_use_and_checks_deadline_after_authorization(monkeypatch, failure):
    from threading import Lock
    from patcherbot.devices.manipulator import scientificaSerial as driver
    now = NS(value=100.)
    monkeypatch.setattr(driver, 'time', NS(perf_counter=lambda: now.value))
    drive = driver.ScientificaSerialNoEncoder.__new__(driver.ScientificaSerialNoEncoder)
    drive.comPort, drive._lock = Mock(), Lock()
    drive._last_motion_qpc = 99.999 if failure == "new stage command" else -1.
    drive._position_sample = None if failure == "invalid focus sample" else (99.983, (1., 2., 100.))
    drive.comPort.write.side_effect = lambda packet: len(packet) - (failure == "short write")
    drive.comPort.read_until.return_value = {"negative ACK": b"E,1\r", "incomplete ACK": b"A"}.get(failure,b"A\r")
    def authorize(sample):
        assert drive._lock.locked()
        assert sample[1] == (1., 2., 100.)
        if failure == "delayed authorization":
            now.value += .050
        return failure != "rejected packet", "Hunt state", 100.05
    call = lambda: drive.guarded_relative_move_xy([.2,.4], [2,1], evidence_at=99.99,
                               expires_at=100.023, authorize_write=authorize)
    if failure in ("short write", "negative ACK", "incomplete ACK"):
        with pytest.raises(IOError, match="outcome unknown"):
            call()
        drive.comPort.write.assert_called_once_with(b"rel 4 2\r")
    else:
        assert not call()["written"]
        drive.comPort.write.assert_not_called()
    assert not drive._lock.locked()


@pytest.mark.parametrize("state", ["valid", "unseen newest", "missing timestamp", "stale", "future",
                                   "tripped", "abort", "busy watchdog", "Hunt expired", "depth reached"])
def test_nonblocking_final_resistance_requires_fresh_already_assessed_packet(state):
    from threading import Lock
    packet = {"read_started_qpc": {"stale":99.0, "future":101.0}.get(state, 99.9)}
    if state == "missing timestamp":
        packet.clear()
    phase = HuntCellPhase.__new__(HuntCellPhase)
    phase.resistance_lock, phase.resistance_stop = Lock(), Event()
    phase.resistance_error = None
    phase.interrupted = phase.checking_contact = phase.finished = phase.awaiting_operator = False
    phase.resistance_tripped = state == "tripped"
    phase.last_packet = {} if state == "unseen newest" else packet
    phase.packet_max_age = .25
    phase.config = NS(hunt_timeout=5., max_distance=20.)
    phase.started_at = time.monotonic() - (6. if state == "Hunt expired" else 1.)
    phase.start_position = [0, 0, 100.]
    phase.unit = NS(axes=[1,2,3], dev=NS(cached_position_sample=lambda: (99.99,
                       (0., 0., 120. if state == "depth reached" else 100.))))
    phase.controller = NS(daq=NS(_daq_acq_thread=NS(_last_data_queue=[packet])),
                          abort_requested=state == "abort", success_requested=False)
    if state == "busy watchdog":
        phase.resistance_lock.acquire()
    try:
        result = phase._cached_soma_resistance_deadline(100.)
        assert (result == 100.15) if state == "valid" else (result is None)
    finally:
        if state == "busy watchdog":
            phase.resistance_lock.release()


def test_anchored_policy_publishes_deep_native_target_and_preserves_optical_veto():
    mask = np.zeros((80,80),np.uint8)
    mask[15:46,10:51]=1
    mask[55:76,55:76]=1
    raw=dict(status="target",reason="tracking",xy=(113,124),origin_xy=(100,100),box_xyxy=(40,40,240,240),
             mask=mask,optical_eligible_xy=None,contour_evidence={"kind":"neural"})
    t=Tracker()
    t.target_policy="anchored_interior_v1"
    session=SomaTrackingSession(t)
    session._publish(raw,{"frame_id":18})
    exposed=session._latest
    assert exposed["xy"] == (130,130)
    assert exposed["association_xy"]==raw["xy"]==(113,124) and not exposed["optical_eligible_xy"]
    assert exposed["mask"] is raw["mask"]
    session._publish(dict(raw,optical_eligible_xy=raw["xy"]),{"frame_id":19})
    assert session._latest["xy"]==session._latest["optical_eligible_xy"]==(130,130)
    raw["mask"]=np.zeros((80,80),np.uint8)
    session._publish(raw,{"frame_id":20})
    assert session._latest["status"]=="hold" and session._latest["xy"] is None
    assert session._interior.point is None
    session.close()
    plain=SomaTrackingSession(Tracker())
    assert plain._interior is None
    plain.close()


def test_anchored_target_reacquisition_geometry_and_movement_reset_state():
    from patcherbot.deepLearning.soma_runtime.anchored_target import AnchoredInteriorTarget
    target=AnchoredInteriorTarget()
    mask=np.zeros((100,100),np.uint8)
    mask[10:91,10:91]=1
    raw=dict(status="target",reason="tracking",xy=(45,50),mask=mask,origin_xy=(0,0),
             box_xyxy=(0,0,200,200),optical_eligible_xy=(45,50),contour_evidence={"kind":"neural"})
    assert target.apply(raw)["xy"]==(50,50)
    target.point=np.array([40,50])
    assert target.apply(dict(raw,contour_evidence={"kind":"propagated"}))["xy"]==(40,50)
    assert target.apply(raw)["xy"]==(42,50)
    assert target.apply(raw,object())["xy"]==(50,50)
    target.point=np.array([40,50])
    assert target.apply(dict(raw,reacquired=True))["xy"]==(50,50)
    t=Tracker()
    t.target_policy="anchored_interior_v1"
    s=SomaTrackingSession(t)
    s._interior.apply(raw)
    s.end_stage_move((0.,0.))
    assert s._interior.point is None
    s.close()
