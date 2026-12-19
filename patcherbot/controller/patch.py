import time
import csv
import json
from pathlib import Path
import numpy as np
from patcherbot.devices.amplifier.amplifier import Amplifier
from patcherbot.devices.amplifier.DAQ import DAQ
from patcherbot.devices.manipulator.calibratedunit import CalibratedUnit, CalibratedStage
from patcherbot.devices.manipulator.microscope import Microscope
from patcherbot.devices.pressurecontroller import PressureController
from patcherbot.devices.lamp import Lamp
from patcherbot.devices.manipulator.helpers.AgentHelper import AgentHelper
from patcherbot.devices.manipulator.helpers.Observer import Observer
from patcherbot.utils.StateMachineLogger import StateMachineLogger, record_state
from patcherbot.utils.multipipette_helper import pipette_index
import logging
from datetime import datetime
from uuid import uuid4
from patcherbot.configs.PatchConfig import PatchConfig
from patcherbot.configs.ProtocolConfig import ProtocolConfig

from .base import TaskController, RequestedSuccessException, RequestedAbortException
from .phases.find_pipette import FindPipettePhase
from .errors import AutopatchError
from .phases.approach_cell import ApproachCellPhase
from .phases.hunt_cell import HuntCellPhase
from .phases.gigaseal import GigasealPhase
from .phases.break_in import BreakInPhase
import threading
# import locking package




class AutoPatcher(TaskController):
    # region Initialization and readiness
    def __init__(
        self,
        amplifier: Amplifier,
        daq: DAQ,
        pressure: PressureController,
        calibrated_unit: CalibratedUnit,
        microscope: Microscope,
        calibrated_stage: CalibratedStage,
        lamp: Lamp,
        laser=None,
        config: PatchConfig | None = None,
        protocol_config: ProtocolConfig | None = None,
        pipette_key: str = "pipette_0",
        collision_guard=None,
    ):
        # Which pipette this controller drives. Secondary pipettes log under
        # "<logger>.pipette_<n>" and record their attempts under
        # "<session>/pipette_<n>/", so tools that read pipette_0's logs and
        # attempts (rig replay, dataset builders) can tell them apart.
        self.pipette_key = pipette_key
        self.is_secondary_pipette = pipette_index(pipette_key) not in (None, 0)
        if self.is_secondary_pipette:
            self.log_name_suffix = pipette_key
        super().__init__()
        # Collision guard (WorkspaceGuard) checking cells before phases start; None = no check.
        self.collision_guard = collision_guard
        self.config = config if config is not None else PatchConfig(name="Patch")
        self.protocol_config = protocol_config if protocol_config is not None else ProtocolConfig(name="Protocols")
        self.amplifier = amplifier
        self.daq = daq
        self.pressure = pressure
        self.calibrated_unit = calibrated_unit
        self.calibrated_stage = calibrated_stage
        self.microscope = microscope
        self.lamp = lamp
        self.laser = laser
        self.safe_position = None
        self.safe_stage_position = None
        self.home_position = None
        self.home_stage_position = None
        self.cleaning_bath_position = None
        self.rinsing_bath_position = None
        self.contact_position = None
        self.initial_resistance = None
        self.vholding = None
        self.iholding = None
        self.rig_ready = False
        self.first_res = None
        self.atm = False
        self.attempt_counter = 0
        self._state_recorder = None
        self._in_patch       = False
        self.agenthelper = AgentHelper(
            use_ai_features=bool(self.calibrated_stage.config.use_ai_features)
        )
        self.current_protocol_graph = None
        self.goal_needed = True
        self.goal_random = True
        self.ninput = None
        self.done = False
        self.find_pipette_velocity_speed_um_s = 1000.0
        # Agent find_pipette toggle:
        # False -> interpret model output as displacement (xy px, z um) and use relative moves.
        # True  -> interpret model output as velocity (xy px/s, z um/s) and stream velocity commands.
        self.velocity_prediction = False
        self.observer = Observer(self)
        self.alignment_phase = None
        # (amplifier mode, DAQ cell mode) saved by enter_passive and put back
        # by leave_passive; None while this pipette is not passive.
        self._state_before_passive = None
        # Callable returning the other pipettes' AutoPatchers (set by
        # MultiPipettePatcher). They go to I=0 and are recorded passively
        # while this pipette runs a protocol on its own.
        self.passive_peers = None

        # Phases share this controller's hardware, configuration, and request state.
        self.find_pipette_phase = FindPipettePhase(self)
        self.approach_cell_phase = ApproachCellPhase(self)
        self.hunt_cell_phase = HuntCellPhase(self)
        self.gigaseal_phase = GigasealPhase(self)
        self.break_in_phase = BreakInPhase(self)

    def _origin_position(self):
        xy = np.asarray(self.calibrated_stage.position(), dtype=float).reshape(-1)
        scale = float(self.calibrated_unit.config.microscope_units_per_um)
        z = float(self.microscope.position()) / scale
        position = np.array([xy[0], xy[1], z])
        if not np.isfinite(position).all():
            raise ValueError("Stage position is unavailable.")
        return position

    def save_origin(self, request):
        """Validate and save a stationary microscope frame using the snapshot recorder."""
        position = self._origin_position()
        stable_since = time.monotonic()
        while time.monotonic() - stable_since < 0.5:
            self.sleep(0.05)
            if request["movement_busy"]():
                raise ValueError("Wait for the current movement/task to finish.")
            if not np.allclose(position, self._origin_position(), rtol=0, atol=0.1):
                raise ValueError("Wait for the stage to stop before saving.")
        camera_interface = request["camera_interface"]
        try:
            number, captured_at, _, raw = camera_interface.camera.raw_frame_queue[0]
        except (AttributeError, IndexError, TypeError, ValueError) as exc:
            raise ValueError("A fresh microscope frame is required.") from exc
        now = datetime.now().astimezone()
        if number is None or raw is None or captured_at is None:
            raise ValueError("A fresh microscope frame is required.")
        age = now.timestamp() - captured_at.timestamp()
        if not 0 <= age <= 1.0:
            raise ValueError("A fresh microscope frame is required.")
        if age > time.monotonic() - stable_since:
            raise ValueError("Wait for a microscope frame after the stage stops.")
        frame = np.asarray(raw).copy()
        if (not frame.size or request["movement_busy"]()
                or not np.allclose(position, self._origin_position(), rtol=0, atol=0.1)):
            raise ValueError("Stage moved during capture; try again when stationary.")
        self.abort_if_requested()
        axis = request["axis"]
        origins = dict(request["origins_um"])
        origins[axis] = float(position[0 if axis == "x" else 1])
        snapshot = camera_interface.save_snapshot(number, captured_at, frame, wait=True)
        record = dict(
            origin_id=uuid4().hex, axis=axis, stage_xyz_um=position.tolist(),
            origins_um=origins, saved_at=now.isoformat(),
            captured_at=captured_at.isoformat(), frame_number=int(number),
            camera_role="main", experiment=dict(request["experiment"]),
            session_id=str(request["logger"].session_dir),
            image_path=snapshot["image_path"])
        record = request["logger"].write_origin(record)
        request["completed"](record, frame)

    def check_cell_allowed(self, cell):
        """Raise CollisionError if ``cell`` is in another pipette's workspace right now."""
        if self.collision_guard is None or cell is None:
            return
        position = cell[0] if isinstance(cell, (tuple, list)) else cell
        self.collision_guard.check_cell(self.pipette_key, position)

    def _get_state_recorder(self) -> StateMachineLogger:
        if self._state_recorder is None:
            self.attempt_counter += 1
            self.observer = Observer(self, attempt_id=self.attempt_counter)
            self._state_recorder = StateMachineLogger(
                base_path="experiments/Data/state_recorder_data/",
                attempt_id=self.attempt_counter,
                subfolder=self.pipette_key if self.is_secondary_pipette else None,
            )
        return self._state_recorder

    def isrigready(self):
        try:
            if not self.calibrated_unit.calibrated:
                # # testing scenario
                # self.calibrated_unit.calibrated = True
                # print("Pipette calibrated for testing")
                raise AutopatchError("Pipette not calibrated")
            if not self.calibrated_stage.calibrated:
                raise AutopatchError("Stage not calibrated")
            if self.safe_position is None:
                raise ValueError('Safe position has not been set')
            if self.home_position is None:
                raise ValueError('Home position has not been set')
            if self.cleaning_bath_position is None:
                raise ValueError('Cleaning bath position has not been set')
            if self.microscope.floor_Z is None:
                raise AutopatchError("Cell Plane not set")
            self.rig_ready = True
        except (AutopatchError, ValueError) as e:
            self.rig_ready = False
            raise e
    # endregion

    # region Patch workflows
    @record_state("patch")
    def patch(self, cell=None):
        """Runs the automatic patch-clamp algorithm, including manipulator movements."""
        # Before the try: a refused cell must not trigger the escape cleanup.
        self.check_cell_allowed(cell)
        self._in_patch = True
        self._get_state_recorder()

        def _run_phase(phase_callable, *phase_args, sleep_after=None):
            """
            Execute a patching phase while ignoring manual success interrupts so
            the full sequence can continue. Any other exception still bubbles up.
            """
            try:
                phase_callable(*phase_args)
            except RequestedSuccessException:
                return
            finally:
                # Reset the flag so follow-up phases do not see a stale request.
                self.success_requested = False
            if sleep_after:
                self.sleep(sleep_after)

        cleanup_performed = False

        try:
            # ------ rig preparation -------------------------------#
            self.isrigready()
            if self.rig_ready is False:
                raise AutopatchError("Rig not ready for patching")

            if cell is None:
                raise AutopatchError("No cell given to patch!")

            self.info("Starting patching process")

            #! Phase 0: locate cell
            _run_phase(self.locate_cell, cell)
            _run_phase(self.approach_cell, cell, sleep_after=5)

            #! Phase 1: hunt for cell
            _run_phase(self.hunt_cell, cell, sleep_after=3)

            #! Phase 2: attempt to form a gigaseal
            _run_phase(self.gigaseal, sleep_after=3)

            #! Phase 3: break into cell
            _run_phase(self.break_in)
            self.info("Whole-cell achieved, resting for 5 seconds")
            self.sleep(5)
            
            if not self.protocol_config.custom_cclamp_protocol:
                    #! Phase 4: run protocols
                    self.info(f"Running protocol")
                    _run_phase(self.run_protocols)


                    #! Phase 5: clean pipette
                    self.info("Data collection complete, cleaning pipette")
                    if self.config.auto_clean_pipette:
                        _run_phase(self.escape)
                        cleanup_performed = True

            self.success_requested = True

        finally:
            if not cleanup_performed:
                try:
                    self.info("Patch attempt interrupted, running escape cleanup")
                    if self.config.auto_clean_pipette:
                        self.escape()
                except RequestedSuccessException:
                    # Escape may also set success; clear it so teardown can finish.
                    self.success_requested = False
                except Exception as cleanup_error:
                    self.warning(f"Cleanup escape failed: {cleanup_error}")
            # ---- teardown so the next call starts a fresh attempt ----
            self._state_recorder = None
            self._in_patch = False

    @record_state("whole_cell")
    def whole_cell(self, cell=None):
        """ method similar to patch, but starts from gigaseal stage
        """
        # Before the try: a refused cell must not trigger the escape cleanup.
        self.check_cell_allowed(cell)
        self._in_patch = True
        self._get_state_recorder()

        def _run_phase(phase_callable, *phase_args, sleep_after=None):
            """
            Execute a patching phase while ignoring manual success interrupts so
            the full sequence can continue. Any other exception still bubbles up.
            """
            try:
                phase_callable(*phase_args)
            except RequestedSuccessException:
                return
            finally:
                # Reset the flag so follow-up phases do not see a stale request.
                self.success_requested = False
            if sleep_after:
                self.sleep(sleep_after)

        cleanup_performed = False

        try:
            # ------ rig preparation -------------------------------#
            self.isrigready()
            if self.rig_ready is False:
                raise AutopatchError("Rig not ready for patching")

            if cell is None:
                raise AutopatchError("No cell given to patch!")

            self.info("Starting patching process")

            #! Phase 2: attempt to form a gigaseal
            _run_phase(self.gigaseal, sleep_after=3)

            #! Phase 3: break into cell
            _run_phase(self.break_in)
            self.info("Whole-cell achieved, resting for 5 seconds")
            self.sleep(5)

            if not self.protocol_config.custom_cclamp_protocol:
                    #! Phase 4: run protocols
                    self.info(f"Running protocol")
                    _run_phase(self.run_protocols)

            self.success_requested = True
            cleanup_performed = True

        finally:
            if not cleanup_performed:
                try:
                    self.info("Patch attempt interrupted, running escape cleanup")
                    if self.config.auto_clean_pipette:
                        self.escape()
                except RequestedSuccessException:
                    # Escape may also set success; clear it so teardown can finish.
                    self.success_requested = False
                except Exception as cleanup_error:
                    self.warning(f"Cleanup escape failed: {cleanup_error}")
            # ---- teardown so the next call starts a fresh attempt ----
            self._state_recorder = None
            self._in_patch = False
    # endregion

    # region Phase entry points
    @record_state("find_pipette")
    def find_pipette(self):
        return self.find_pipette_phase.run()

    @record_state("approach_cell")
    def approach_cell(self, cell):
        """Approach the cell from the common localization distance."""
        self.check_cell_allowed(cell)
        return self.approach_cell_phase.run(cell)

    @record_state("hunt_cell")
    def hunt_cell(self, cell=None):
        """Move the pipette toward the cell plane and detect contact by resistance."""
        self.check_cell_allowed(cell)
        return self.hunt_cell_phase.run(cell)

    @record_state("gigaseal")
    def gigaseal(self):
        """requires **three consecutive**
        averaged-resistance windows ≥ target to declare success, reducing
        false positives from transient spikes.
        """
        return self.gigaseal_phase.run()
   
    @record_state("break_in")
    def break_in(self):
        """
        Attempts whole-cell break-in.

        NEW LOGIC
        ---------
        * Measure access resistance first each loop.
        * On every sub-threshold reading, **pause** all pressure/zap activity and
        skip the slow resistance & capacitance ramps.
        * Require three consecutive good readings to confirm success.
        * The moment a reading is above threshold, reset the streak and fall back
        to the full pressure/zap/ramp cycle.
        """
        return self.break_in_phase.run()

    # endregion
    
    # region Phase helpers
    def fine_calibrate_pipette(self, record=None):
        '''
        Fine calibrates the pipette using microscope imaging
        '''
        self.info("Fine calibrating pipette using imaging")
        for _ in range(3):
            for kind, action in (("center", self.calibrated_unit.center_pipette),
                                 ("focus", self.calibrated_unit.autofocus_pipette)):
                before = record("before", kind, None) if record else None
                result = action()
                self.calibrated_unit.wait_until_still()
                if record:
                    if result is False:
                        raise RuntimeError("Fine calibration failed during Z collection")
                    record("after", kind, before)

    def test_pipette_planar_drift(self, output_dir=None):
        """Collect 360 random-amplitude pairs before report-only continuous analysis."""
        pair_count = 360
        fit_pairs, validation_pairs = 252, 72
        random_seed = uuid4().int & ((1 << 64) - 1)
        rng = np.random.default_rng(random_seed)
        pair_distances_um = rng.uniform(10.0, 600.0, size=pair_count).tolist()
        total_movements = 2 * pair_count
        locate_speed = float(self.config.max_locate_speed)
        if not np.isfinite(locate_speed) or locate_speed < 1:
            raise ValueError("Planar drift test requires a positive locate-cell speed")
        requested_speed = int(locate_speed)  # Same integer command used by Scientifica.
        unit = self.calibrated_unit
        if not unit.calibrated:
            raise RuntimeError("Complete XY calibration before Z calibration")
        jxy = np.asarray(unit.M, dtype=float)[:2, :2].copy()
        if jxy.shape != (2, 2) or not np.isfinite(jxy).all() or np.linalg.cond(jxy) > 1e8:
            raise ValueError("Z calibration requires a valid XY matrix")
        origin = np.asarray(unit.position(), dtype=float).copy()
        stage_origin = np.asarray(self.calibrated_stage.position(), dtype=float)[:2].copy()
        scope_origin = float(self.microscope.position())
        scale = float(unit.config.microscope_units_per_um)
        if (not np.isfinite(np.r_[origin, stage_origin, scope_origin, scale]).all()
                or scale <= 0):
            raise ValueError("Z calibration requires finite positions and microscope scale")
        target = np.array([unit.camera.width / 2., unit.camera.height / 2.])
        helper = unit.pipetteCalHelper
        stem = "z_calibration_" + datetime.now().strftime("%Y%m%d_%H%M%S_") + uuid4().hex[:8]
        output_dir = output_dir or "experiments/Data/calibration_data"
        report = dict(version=4, run_id=stem, status="collecting", reason=None,
            model_kind="group_z_continuous_characterization", sampling_mode="continuous_uniform",
            random_seed=random_seed, random_generator=type(rng.bit_generator).__name__,
            distribution=dict(kind="uniform", low_um=10.0, high_um=600.0, high_exclusive=True),
            pair_distances_um=pair_distances_um, pair_count=pair_count, pair_endpoints=[],
            planned_pair_counts=dict(fit=fit_pairs, validation=validation_pairs,
                                     reserved=pair_count - fit_pairs - validation_pairs),
            total_movements=total_movements, speed_profile="locate_cell",
            configured_locate_speed=locate_speed, test_speed_limits=[],
            timestamp=datetime.now().astimezone().isoformat(),
            timestamp_basis="camera_retrieval_not_sensor_exposure", jxy=jxy.tolist(),
            origin_xyz=origin.tolist(), microscope_origin=scope_origin,
            stage_origin=stage_origin.tolist(), samples=[], rejected_samples=[],
            counts={name: {"accepted": 0, "rejected": 0} for name in ("fit", "validation", "reserved")})
        unit.z_calibration_report = report
        observation_id = 0
        active = None
        speed_devices = (("pipette", unit), ("microscope_controller", self.microscope.dev))
        previous_speeds = []

        def observe():
            nonlocal observation_id
            self.abort_if_requested()
            value = helper.observe_z_calibration(self.abort_if_requested)
            if not np.allclose(value["stage_xy"], stage_origin, atol=0.1, rtol=0):
                raise RuntimeError("Stage moved during pipette Z calibration")
            value["id"] = observation_id
            observation_id += 1
            return value

        def record_into(events):
            def record(when, kind, before):
                after = observe()
                if when == "after":
                    events.append(dict(kind=kind, before=before, after=after))
                return after
            return record

        try:
            for name, device in speed_devices:
                previous_speed = float(device.get_max_speed())
                if not np.isfinite(previous_speed) or previous_speed <= 0:
                    raise ValueError("Cannot preserve the current device speed for the drift test")
                previous_speeds.append((device, previous_speed))
                device.set_max_speed(requested_speed)
                readback = device.get_max_speed()
                applied = None if readback is None else float(readback)
                report['test_speed_limits'].append(dict(device=name, previous=previous_speed,
                    requested=requested_speed,
                    applied=applied if applied is not None and np.isfinite(applied) else None))
                if applied is None or not np.isfinite(applied) or applied != requested_speed:
                    raise RuntimeError(f"{name} speed readback {applied} does not match "
                                       f"requested locate-cell speed {requested_speed}")
                self.info(f"Planar drift test {name} speed limit: previous={previous_speed:g}, "
                          f"requested={requested_speed}, applied={applied:g} (controller units)")
            schedule_path = Path(output_dir) / (stem + ".json")
            schedule_path.parent.mkdir(parents=True, exist_ok=True)
            schedule_path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
            self.info(f"Test Pipette Planar Drift: {pair_count} up/down pairs with independent "
                      f"uniform magnitudes in [10, 600) um; {total_movements} movements; locate-cell speed "
                      f"limit {requested_speed}; original fine calibration; fit after all collection")
            self.fine_calibrate_pipette(record=record_into([]))
            for pair_id, distance in enumerate(pair_distances_um):
                split = ("fit" if pair_id < fit_pairs else
                         "validation" if pair_id < fit_pairs + validation_pairs else "reserved")
                for direction, move in (("up", self.move_group_up),
                                        ("down", self.move_group_down)):
                    active = dict(id=len(report["samples"]), pair_id=pair_id,
                                  split=split, direction=direction, requested_step_um=distance,
                                  correction_events=[])
                    active["before"] = observe()
                    self.abort_if_requested()
                    motion_started = time.monotonic()
                    move(distance)
                    active["group_motion_elapsed_s"] = float(time.monotonic() - motion_started)
                    events = active["correction_events"]
                    self.fine_calibrate_pipette(record=record_into(events))
                    after, final = events[0]["before"], observe()
                    delta = np.asarray(after["pipette_xyz"]) - active["before"]["pipette_xyz"]
                    expected = -distance if direction == "up" else distance
                    if not np.isclose(delta[2], expected, atol=0.5, rtol=0.02):
                        raise RuntimeError("Group Z command did not reach its requested displacement")
                    corrections = [np.asarray(e["after"]["pipette_xyz"])[:2]
                                   - np.asarray(e["before"]["pipette_xyz"])[:2]
                                   for e in events if e["kind"] == "center"]
                    active.update(after=after, final=final, dz_um=float(delta[2]),
                        actual_correction_um=np.sum(corrections, axis=0).tolist(),
                        correction_distance_um=float(sum(np.linalg.norm(c) for c in corrections)),
                        final_error_um=np.linalg.solve(jxy, np.asarray(final["tip_xy"]) - target).tolist())
                    for event in events:
                        event["group_id"] = active["id"]
                    report["samples"].append(active)
                    report["counts"][split]["accepted"] += 1
                    active = None
                report["pair_endpoints"].append(dict(pair_id=pair_id, split=split,
                    requested_step_um=distance, final_observation_id=final["id"],
                    pipette_xyz_offset_um=(np.asarray(final["pipette_xyz"]) - origin).tolist(),
                    microscope_z_offset_um=float((final["microscope_z"] - scope_origin) / scale)))
                self.info(f"Planar drift test: {distance:g} um pair {pair_id + 1}/{pair_count} "
                          f"({split}); {len(report['samples'])}/{total_movements} movements")
            self.info(f"All {total_movements} movements collected; comparing continuous-distance predictors; "
                      "reserved observations remain unevaluated")
            try:
                model = helper.fit_z_calibration(report["samples"], jxy, continuous=True)
            except RequestedAbortException:
                raise
            except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as error:
                model = dict(version=4, model_kind="group_z_continuous_characterization",
                    report_only=True, status="unsupported", accepted=False, validation={}, models={},
                    reason=f"Collection completed; continuous analysis failed: {error}")
            report.update(status=model["status"], model=model,
                          validation=model.get("validation", {}), reason=model.get("reason"))
            self.abort_if_requested()
            self.microscope.absolute_move(scope_origin / scale)
            self.microscope.wait_until_still()
            self.abort_if_requested()
            unit.absolute_move(origin.tolist())
            unit.wait_until_still()
            return_events = []
            self.fine_calibrate_pipette(record=record_into(return_events))
            report.update(return_events=return_events, final=observe())
            model["report_path"] = str(Path(output_dir) / (stem + ".json"))
            self._write_z_calibration_report(report, output_dir, stem)
        except BaseException as error:
            report.update(status="aborted" if isinstance(error, RequestedAbortException) else "failed",
                          reason=str(error) or type(error).__name__)
            if active is not None:
                active["rejection_reason"] = report["reason"]
                report["rejected_samples"].append(active)
                report["counts"][active["split"]]["rejected"] += 1
            for device in (unit, self.microscope):
                try:
                    device.stop()
                except Exception:
                    logging.exception("Could not stop device after Z calibration failure")
            try:
                self._write_z_calibration_report(report, output_dir, stem)
            except Exception:
                logging.exception("Could not save partial Z calibration report; original failure retained")
                self.info(self._format_z_calibration_report(report))
            raise
        finally:
            for device, previous_speed in reversed(previous_speeds):
                try:
                    device.set_max_speed(previous_speed)
                except Exception:
                    logging.exception("Could not restore device speed after planar drift test")

    def test_z_stage_movement(self, options=None):
        """Cycle the microscope Z between the cell plane and the calibration height, then
        reach the cell plane from both directions to show backlash.

        Moves only by encoder (absolute targets, no autofocus) and saves a frame
        plus the encoder readback at every stop, so Z drift shows up as focus
        change in the images while the encoder still reads the same position.

        Phase 1 (``cycles``): cell plane <-> calibration height (lift_um), so the cell
        plane is always reached from above.
        Phase 2 (``bidirectional_cycles``): cell plane (from above) -> below the cell
        plane (drop_um) -> cell plane (from below) -> calibration height. A sharpness
        difference between the two cell-plane stops at the same encoder reading is
        backlash/hysteresis.

        options: dict with output_dir, lift_um (-1000) and drop_um (+1000): signed moves
        from the cell plane in microscope controller units, same sign as move_microscope
        (negative = up), cycles (10), bidirectional_cycles (10), settle_s (1.0).
        """
        import cv2

        options = dict(options or {})
        output_dir = options.get("output_dir") or "experiments/Data/calibration_data"
        lift_um = float(options.get("lift_um", -1000.0))
        drop_um = float(options.get("drop_um", 1000.0))
        cycles = int(options.get("cycles", 10))
        bidirectional_cycles = int(options.get("bidirectional_cycles", 10))
        settle_s = float(options.get("settle_s", 1.0))

        microscope = self.microscope
        dev, axis = microscope.dev, microscope.axis
        floor_z = microscope.floor_Z
        if floor_z is None or not np.isfinite(float(floor_z)):
            raise RuntimeError("Set the cell plane first (Calibrate Stage or Set floor)")
        floor_z = float(floor_z)
        scope_up = self.SCOPE_UP_DIRECTION
        # lift goes up (focal plane above the cells), drop goes down (into the glass;
        # on the inverted scope that moves the objective away from the coverslip).
        if not (np.isfinite(lift_um) and lift_um * scope_up > 0):
            raise ValueError(f"Invalid calibration-height lift: {lift_um} (must be up, i.e. negative)")
        if not (np.isfinite(drop_um) and drop_um * scope_up < 0):
            raise ValueError(f"Invalid drop below the cell plane: {drop_um} (must be down, i.e. positive)")
        if cycles < 0 or bidirectional_cycles < 0 or cycles + bidirectional_cycles < 1:
            raise ValueError(f"Invalid cycles: {cycles} + {bidirectional_cycles}")
        camera = self.calibrated_unit.camera
        # Same frame as Microscope.move_to_floor: floor_Z and these targets are
        # device positions on the microscope axis.
        schedule = self._z_test_schedule(cycles, bidirectional_cycles, dict(
            focus_from_above=("cell_plane_from_above", floor_z),
            focus_from_below=("cell_plane_from_below", floor_z),
            away=("calibration_height", floor_z + lift_um),
            past=("below_cell_plane", floor_z + drop_um)))

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = Path(output_dir) / f"z_stage_test_{stamp}"
        image_dir = run_dir / "images"
        image_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "run_info.json").write_text(json.dumps(dict(
            test="z_stage_test", version=2, started=datetime.now().astimezone().isoformat(),
            floor_z=floor_z, lift_um=lift_um, drop_um=drop_um, cycles=cycles,
            bidirectional_cycles=bidirectional_cycles, settle_s=settle_s, scope_up_direction=scope_up,
            targets={plane: target for _, _, plane, target in schedule},
            schedule=[dict(phase=p, cycle=c, plane=pl, target=t) for p, c, pl, t in schedule]),
            indent=2), encoding="utf-8")

        self.info(f"Test Z-Stage Movement: {cycles} cycles cell plane {floor_z:.2f} <-> calibration height "
                  f"{floor_z + lift_um:.2f} (lift {lift_um:g}), then {bidirectional_cycles} cycles reaching the "
                  f"cell plane from both directions (down to {floor_z + drop_um:.2f}, drop {drop_um:+g}); "
                  f"saving to {run_dir}")
        fields = ["cycle", "plane", "target", "encoder_before", "encoder_after", "encoder_error",
                  "sharpness", "frame_no", "elapsed_s", "time", "image", "phase", "approach"]
        start = time.monotonic()
        try:
            with open(run_dir / "z_stage_test.csv", "w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                for stop, (phase, cycle, label, target) in enumerate(schedule):
                    self.abort_if_requested()
                    approach = self._z_test_approach(float(dev.position(axis)), target, scope_up, 1.0)
                    dev.absolute_move(target, axis)
                    microscope.wait_until_still()
                    self.sleep(settle_s)
                    encoder_before = float(dev.position(axis))
                    frame_no, image = self._z_test_frame(camera, time.monotonic())
                    encoder_after = float(dev.position(axis))
                    name = f"cycle{cycle:03d}_{label}.png"
                    if not cv2.imwrite(str(image_dir / name), image):
                        raise RuntimeError(f"Could not save {name}")
                    score = self._z_test_sharpness(image)
                    writer.writerow(dict(cycle=cycle, plane=label, target=target,
                        encoder_before=encoder_before, encoder_after=encoder_after,
                        encoder_error=encoder_after - target, sharpness=score,
                        frame_no=frame_no, elapsed_s=round(time.monotonic() - start, 3),
                        time=datetime.now().isoformat(timespec="milliseconds"),
                        image=f"images/{name}", phase=phase, approach=approach))
                    handle.flush()
                    self.info(f"Z test {stop + 1}/{len(schedule)} (phase {phase}, cycle {cycle + 1}) {label}: "
                              f"target={target:.2f}, encoder={encoder_after:.2f} "
                              f"(err {encoder_after - target:+.2f}), {approach}, sharpness={score:.1f}")
            self.info(f"Test Z-Stage Movement finished: {run_dir}")
        finally:
            try:
                dev.absolute_move(floor_z, axis)
                dev.wait_until_still([axis])
            except Exception:
                logging.exception("Could not return microscope to the cell plane after Z test")

    @staticmethod
    def _z_test_schedule(cycles, bidirectional_cycles, planes):
        """Stops for a two-phase drift/backlash test, as (phase, cycle, plane, target).

        planes maps focus_from_above / focus_from_below / away / past to (label, target):
        "away" is on the far side of focus from the cells (up), "past" is on the near side.
        Phase 1: focus (from above) <-> away. Phase 2: focus (from above) -> past ->
        focus (from below) -> away. Phase 1 ends at "away", so the first phase-2 focus
        stop is really reached from above.
        """
        p = planes
        one_way = (p["focus_from_above"], p["away"])
        both_ways = (p["focus_from_above"], p["past"], p["focus_from_below"], p["away"])
        stops = []
        for cycle in range(cycles + bidirectional_cycles):
            phase = 1 if cycle < cycles else 2
            for label, target in (one_way if phase == 1 else both_ways):
                stops.append((phase, cycle, label, float(target)))
        return stops

    @staticmethod
    def _z_test_approach(before, target, up_direction, tolerance):
        """Which side a move comes from: 'from_above', 'from_below' or 'none' (did not move)."""
        up_from_target = (before - target) * up_direction
        if up_from_target > tolerance:
            return "from_above"
        if up_from_target < -tolerance:
            return "from_below"
        return "none"

    def test_z_backlash(self, options=None):
        """Sweep the microscope Z up from the cell plane, then down through it, imaging
        every step, to measure backlash as the shift between the two scans.

        Positions are TRUE um from the cell plane, negative = up (same sign as Move
        microscope). Pre-approach (not imaged): +step_um, then 0, so the first image
        is reached moving up. Up scan: 0, -step, ..., -range. Down scan: -range+step,
        ..., 0, ..., +range. If the stage has backlash, the down scan's sharpness
        curve is shifted from the up scan's; ZStageDriftViewer lets you align them.

        options: dict with output_dir, step_um (10), range_um (100), settle_s (1.0).
        Only the microscope moves; it returns to the cell plane at the end.
        """
        import cv2

        options = dict(options or {})
        output_dir = options.get("output_dir") or "experiments/Data/calibration_data"
        step_um = float(options.get("step_um", 10.0))
        range_um = float(options.get("range_um", 100.0))
        settle_s = float(options.get("settle_s", 1.0))
        if not (np.isfinite([step_um, range_um]).all() and 0 < step_um <= range_um <= 400):
            raise ValueError(f"Invalid Z backlash options: step_um={step_um}, range_um={range_um} "
                             f"(need 0 < step <= range <= 400 um)")

        microscope = self.microscope
        dev, axis = microscope.dev, microscope.axis
        floor_z = microscope.floor_Z
        if floor_z is None or not np.isfinite(float(floor_z)):
            raise RuntimeError("Set the cell plane first (Calibrate Stage or Set floor)")
        floor_z = float(floor_z)
        scale = float(self.calibrated_unit.config.microscope_units_per_um)
        if not np.isfinite(scale) or scale <= 0:
            raise RuntimeError(f"Invalid microscope_units_per_um: {scale}")
        scope_up = self.SCOPE_UP_DIRECTION
        camera = self.calibrated_unit.camera

        def target_for(position_um):
            # position_um is negative = up; scope_up converts "up" to controller units.
            return floor_z + (-position_um) * scale * scope_up

        n = int(round(range_um / step_um))
        up_positions = [-i * step_um for i in range(n + 1)]
        down_positions = [-range_um + i * step_um for i in range(1, 2 * n + 1)]
        schedule = [("up", p) for p in up_positions] + [("down", p) for p in down_positions]
        scope_tol = 5.0 * scale  # 5 um, in microscope units

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = Path(output_dir) / f"z_backlash_{stamp}"
        image_dir = run_dir / "images"
        image_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "run_info.json").write_text(json.dumps(dict(
            test="z_backlash", version=1, started=datetime.now().astimezone().isoformat(),
            floor_z=floor_z, scope_units_per_um=scale, scope_up_direction=scope_up,
            step_um=step_um, range_um=range_um, settle_s=settle_s,
            schedule=[dict(scan=s, position_um=p, target=target_for(p)) for s, p in schedule]),
            indent=2), encoding="utf-8")

        self.info(f"Test Z-Backlash: cell plane up to {-range_um:g} um, then down to {range_um:+g} um in "
                  f"{step_um:g} um steps ({len(schedule)} images, {scale:g} units/um); saving to {run_dir}")
        fields = ["index", "scan", "position_um", "target", "encoder_before", "encoder_after",
                  "encoder_error_um", "sharpness", "frame_no", "elapsed_s", "time", "image"]
        start = time.monotonic()
        try:
            # Pre-approach so the 0 um image is also reached moving up.
            for position in (step_um, 0.0):
                self.abort_if_requested()
                dev.absolute_move(target_for(position), axis)
                microscope.wait_until_still()
            with open(run_dir / "z_backlash.csv", "w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                for index, (scan, position) in enumerate(schedule):
                    self.abort_if_requested()
                    target = target_for(position)
                    dev.absolute_move(target, axis)
                    microscope.wait_until_still()
                    self.sleep(settle_s)
                    encoder_before = float(dev.position(axis))
                    self._z_test_check("Microscope", encoder_before, target, scope_tol)
                    frame_no, image = self._z_test_frame(camera, time.monotonic())
                    encoder_after = float(dev.position(axis))
                    name = f"{index:03d}_{scan}_{position:+.0f}um.png"
                    if not cv2.imwrite(str(image_dir / name), image):
                        raise RuntimeError(f"Could not save {name}")
                    score = self._z_test_sharpness(image)
                    error_um = (encoder_after - target) / scale
                    writer.writerow(dict(index=index, scan=scan, position_um=position, target=target,
                        encoder_before=encoder_before, encoder_after=encoder_after,
                        encoder_error_um=error_um, sharpness=score, frame_no=frame_no,
                        elapsed_s=round(time.monotonic() - start, 3),
                        time=datetime.now().isoformat(timespec="milliseconds"), image=f"images/{name}"))
                    handle.flush()
                    self.info(f"Z backlash {index + 1}/{len(schedule)} ({scan}) {position:+.0f} um: "
                              f"target={target:.2f}, encoder={encoder_after:.2f} (err {error_um:+.2f} um), "
                              f"sharpness={score:.1f}")
            self.info(f"Test Z-Backlash finished: {run_dir}")
        finally:
            try:
                dev.absolute_move(floor_z, axis)
                dev.wait_until_still([axis])
            except Exception:
                logging.exception("Could not return microscope to the cell plane after Z backlash test")

    # ---- Z follow / drift tests -------------------------------------------------
    # Units: the microscope moves in controller units (microscope_units_per_um per
    # um), NEGATIVE = up (focal plane rising above the cell plane), the same
    # convention as Move microscope and Test Z-Stage Movement. microscope.up_direction
    # is not used: the rig loader sets it to +1 on every rig, which is wrong here.
    # The pipette manipulator moves in um, with +Z up or down per
    # pipettes.<key>.pipette_z_up_direction. Everything the tests plan and record is
    # converted to TRUE um, "up" positive.
    SCOPE_UP_DIRECTION = -1.0

    def _z_test_setup(self, start_min_um, start_max_um):
        """Read and check everything a Z follow/drift test needs before it moves."""
        microscope, unit = self.microscope, self.calibrated_unit
        dev, axis = microscope.dev, microscope.axis
        floor_z = microscope.floor_Z
        if floor_z is None or not np.isfinite(float(floor_z)):
            raise RuntimeError("Set the cell plane first (Calibrate Stage or Set floor)")
        scale = float(unit.config.microscope_units_per_um)
        if not np.isfinite(scale) or scale <= 0:
            raise RuntimeError(f"Invalid microscope_units_per_um: {scale}")
        scope_up = self.SCOPE_UP_DIRECTION
        pipette_up = getattr(unit.config, "pipette_z_up_direction", None)
        key = getattr(self, "pipette_key", "pipette_0")
        if pipette_up is None or float(pipette_up) not in (-1.0, 1.0):
            raise RuntimeError(
                f"Set pipettes.{key}.pipette_z_up_direction in the calibration file (+1 if moving "
                f"the pipette +Z raises the tip, -1 if it lowers it); got {pipette_up!r}")
        scope0 = float(dev.position(axis))
        pipette0 = float(unit.position(2))
        if not np.isfinite([scope0, pipette0]).all():
            raise RuntimeError("Microscope or pipette Z position is unavailable")
        units_above = (scope0 - float(floor_z)) * scope_up
        height0 = units_above / scale
        if height0 <= 0:
            raise RuntimeError(
                f"Focal plane is at or below the cell plane (microscope {scope0:.1f}, cell plane "
                f"{float(floor_z):.1f}); raise it so the pipette tip is in focus above the cells")
        if not start_min_um <= height0 <= start_max_um:
            raise RuntimeError(
                f"Focal plane is {height0:.0f} um ({units_above:.0f} microscope units at "
                f"{scale:g}/um) above the cell plane; this test needs {start_min_um:g}-{start_max_um:g} um, "
                f"with the pipette tip in focus")
        return dict(microscope=microscope, unit=unit, dev=dev, axis=axis, floor_z=float(floor_z),
                    scale=scale, scope_up=scope_up, pipette_up=float(pipette_up), scope0=scope0,
                    pipette0=pipette0, height0=height0, camera=unit.camera, key=key)

    def _z_test_frame(self, camera, after, timeout_s=5.0):
        """First camera frame retrieved after ``after`` (time.monotonic())."""
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            self.abort_if_requested()
            data = camera.last_raw_frame_data(include_timing=True)
            if data is not None:
                frame_no, _, image, timing = data
                retrieved = timing.get("retrieval_started_at")
                if image is not None and retrieved is not None and retrieved >= after:
                    return frame_no, np.asarray(image).copy()
            time.sleep(0.01)
        raise RuntimeError(f"No new camera frame within {timeout_s:g} s")

    @staticmethod
    def _z_test_sharpness(image):
        import cv2
        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return float(cv2.Laplacian(gray.astype(np.float64), cv2.CV_64F).var())

    def _z_test_check(self, name, readback, target, tolerance):
        """Warn (never stop) when a device ends away from its target; the CSV keeps the values."""
        if not np.isfinite(readback) or abs(readback - target) > tolerance:
            self.warning(f"{name} at {readback:.2f}, expected {target:.2f} "
                         f"(off by {readback - target:+.2f}); continuing")

    def _z_test_wait_pipette(self, unit, target, speed, timeout_extra_s=5.0):
        """Wait until the pipette Z has really arrived, or has stopped moving.

        The Sensapex wrapper's wait_until_still can return while a slow move is
        still under way, so this polls the position itself: done when within
        0.5 um of the target, or when it has not changed by more than 0.2 um for
        0.5 s, or after the expected travel time (distance / speed) plus a margin.
        """
        unit.wait_until_still(2)
        position = float(unit.position(2))
        deadline = time.monotonic() + abs(target - position) / max(speed, 1.0) + timeout_extra_s
        still_since, last = time.monotonic(), position
        while time.monotonic() < deadline:
            self.abort_if_requested()
            position = float(unit.position(2))
            if abs(position - target) <= 0.5:
                return position
            if abs(position - last) > 0.2:
                still_since, last = time.monotonic(), position
            elif time.monotonic() - still_since >= 0.5:
                return position
            time.sleep(0.05)
        return position

    def test_follow_stage_z(self, options=None):
        """Z version of Follow Stage, with small moves around the start.

        ``moves`` times: pick a random focal-plane offset within +-range_um (TRUE um,
        always measured from the start, so it never wanders), move the microscope
        there, then move the pipette by the same distance, wait, and save one image.
        Then return to the start (also imaged). If the pipette follows the focal
        plane, the tip stays in focus.

        options: dict with output_dir, moves (20), range_um (100), settle_s (1.0), pipette_speed_um_s (200),
        start_min_um / start_max_um (150 / 300: focal plane above the cell plane at
        the start, tip in focus), min_tip_um (50: lowest the tip may be planned to go
        above the cell plane), max_focal_um (400: highest the focal plane may go; on
        an inverted scope the objective approaches the coverslip), seed.
        """
        import csv
        import cv2

        options = dict(options or {})
        output_dir = options.get("output_dir") or "experiments/Data/calibration_data"
        moves = int(options.get("moves", 20))
        range_um = float(options.get("range_um", 100.0))
        settle_s = float(options.get("settle_s", 1.0))
        min_tip_um = float(options.get("min_tip_um", 50.0))
        max_focal_um = float(options.get("max_focal_um", 400.0))
        pipette_speed = float(options.get("pipette_speed_um_s", 200.0))
        seed = int(options.get("seed", np.random.SeedSequence().entropy % (2 ** 32)))
        if moves < 1 or not 0 < range_um <= 200:
            raise ValueError(f"Invalid Follow Stage Z options: moves={moves}, range_um={range_um}")
        z = self._z_test_setup(float(options.get("start_min_um", 150.0)),
                               float(options.get("start_max_um", 300.0)))
        dev, axis, unit, microscope = z["dev"], z["axis"], z["unit"], z["microscope"]
        scale, scope_up, pipette_up = z["scale"], z["scope_up"], z["pipette_up"]
        scope0, pipette0, height0 = z["scope0"], z["pipette0"], z["height0"]
        if height0 - range_um < min_tip_um:
            raise RuntimeError(f"Start {height0:.0f} um - {range_um:g} um would take the tip below "
                               f"{min_tip_um:g} um above the cell plane")
        if height0 + range_um > max_focal_um:
            raise RuntimeError(f"Start {height0:.0f} um + {range_um:g} um would take the focal plane above "
                               f"{max_focal_um:g} um (objective toward the coverslip)")

        rng = np.random.default_rng(seed)
        # (label, focal-plane offset up from the start in um)
        schedule = ([("start", 0.0)] + [("random", float(v)) for v in rng.uniform(-range_um, range_um, moves)]
                    + [("return", 0.0)])
        # Safety limits, not accuracy limits: the actual errors are recorded in the CSV.
        # Sensapex moves can end a few um off after a long or fast move.
        scope_tol = 5.0 * scale   # 5 um, in microscope units
        pipette_tol = 10.0        # um

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = Path(output_dir) / f"follow_stage_z_{stamp}"
        image_dir = run_dir / "images"
        image_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "run_info.json").write_text(json.dumps(dict(
            test="follow_stage_z", version=2, started=datetime.now().astimezone().isoformat(),
            pipette=z["key"], floor_z=z["floor_z"], scope_units_per_um=scale, scope_up_direction=scope_up,
            pipette_z_up_direction=pipette_up, scope_start=scope0, pipette_start_z=pipette0,
            start_height_um=height0, moves=moves, range_um=range_um, settle_s=settle_s, seed=seed,
            pipette_speed_um_s=pipette_speed,
            schedule=[dict(label=label, offset_um=offset) for label, offset in schedule]),
            indent=2), encoding="utf-8")

        self.info(f"Follow Stage Z: {moves} random moves within +-{range_um:g} um of the start "
                  f"({height0:.0f} um above the cell plane); microscope {scale:g} units/um; saving to {run_dir}")
        fields = ["step", "label", "offset_target_um", "focal_height_um", "scope_target", "scope_encoder",
                  "scope_up_um", "pipette_target_z", "pipette_encoder_z", "pipette_up_um", "sharpness",
                  "frame_no", "elapsed_s", "time", "image"]
        start = time.monotonic()
        try:
            with open(run_dir / "follow_stage_z.csv", "w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                for step, (label, offset) in enumerate(schedule):
                    self.abort_if_requested()
                    scope_target = scope0 + offset * scale * scope_up
                    pipette_target = pipette0 + offset * pipette_up
                    # Microscope first, then the pipette by the same distance (as XY Follow Stage).
                    dev.absolute_move(scope_target, axis)
                    microscope.wait_until_still()
                    self._z_test_check("Microscope", float(dev.position(axis)), scope_target, scope_tol)
                    self.abort_if_requested()
                    unit.absolute_move(pipette_target, axis=2, speed=pipette_speed)
                    self._z_test_wait_pipette(unit, pipette_target, pipette_speed)
                    self.sleep(settle_s)
                    self._z_test_check("Pipette Z", float(unit.position(2)), pipette_target, pipette_tol)
                    scope_enc = float(dev.position(axis))
                    pipette_enc = float(unit.position(2))
                    frame_no, image = self._z_test_frame(z["camera"], time.monotonic())
                    name = f"step{step:03d}_{label}_{offset:+.0f}um.png"
                    if not cv2.imwrite(str(image_dir / name), image):
                        raise RuntimeError(f"Could not save {name}")
                    score = self._z_test_sharpness(image)
                    scope_up_um = (scope_enc - scope0) * scope_up / scale
                    pipette_up_um = (pipette_enc - pipette0) * pipette_up
                    writer.writerow(dict(step=step, label=label, offset_target_um=offset,
                        focal_height_um=height0 + scope_up_um, scope_target=scope_target,
                        scope_encoder=scope_enc, scope_up_um=scope_up_um, pipette_target_z=pipette_target,
                        pipette_encoder_z=pipette_enc, pipette_up_um=pipette_up_um, sharpness=score,
                        frame_no=frame_no, elapsed_s=round(time.monotonic() - start, 3),
                        time=datetime.now().isoformat(timespec="milliseconds"), image=f"images/{name}"))
                    handle.flush()
                    self.info(f"Follow Stage Z {step + 1}/{len(schedule)} ({label}): offset {offset:+.1f} um; "
                              f"microscope {scope_up_um:+.1f} um, pipette {pipette_up_um:+.1f} um; "
                              f"sharpness={score:.1f}")
            self.info(f"Follow Stage Z finished: {run_dir}")
        finally:
            try:
                dev.absolute_move(scope0, axis)
                microscope.wait_until_still()
                unit.absolute_move(pipette0, axis=2, speed=pipette_speed)
                unit.wait_until_still(2)
            except Exception:
                logging.exception("Could not return microscope and pipette to the start after Follow Stage Z")

    def test_pipette_z_drift(self, options=None):
        """Pipette counterpart of Test Z-Stage Movement: the microscope stays put.

        Start with the focal plane above the cell plane and the pipette tip in focus.
        By encoder only, one image per stop:
        Phase 1 (``cycles``): focus <-> lift_um (TRUE um) up, so focus is always reached
        from above. Phase 2 (``bidirectional_cycles``): focus (from above) -> dip_um down
        toward the dish -> focus (from below) -> lifted. Drift shows up as the tip's
        focus changing at the focus position; a difference between the from-above and
        from-below focus stops is backlash.

        options: dict with output_dir, cycles (10), bidirectional_cycles (10),
        pipette_speed_um_s (200), lift_um (250, up = away from the dish), dip_um (100,
        toward the dish), settle_s (1.0), min_tip_um (50: the dip may not plan the tip
        closer than this to the cell plane), start_max_um (1000). The microscope does
        not move.
        """
        import cv2

        options = dict(options or {})
        output_dir = options.get("output_dir") or "experiments/Data/calibration_data"
        cycles = int(options.get("cycles", 10))
        bidirectional_cycles = int(options.get("bidirectional_cycles", 10))
        lift_um = float(options.get("lift_um", 250.0))
        dip_um = float(options.get("dip_um", 100.0))
        min_tip_um = float(options.get("min_tip_um", 50.0))
        pipette_speed = float(options.get("pipette_speed_um_s", 200.0))
        settle_s = float(options.get("settle_s", 1.0))
        if (cycles < 0 or bidirectional_cycles < 0 or cycles + bidirectional_cycles < 1
                or not 0 < lift_um <= 3000 or not 0 < dip_um <= 500):
            raise ValueError(f"Invalid pipette Z drift options: cycles={cycles}+{bidirectional_cycles}, "
                             f"lift_um={lift_um}, dip_um={dip_um}")
        # The tip starts in focus, so it starts at the focal height; the phase-2 dip is
        # the only stop below that. Only enforced when phase 2 runs.
        start_min_um = (dip_um if bidirectional_cycles else 0.0) + min_tip_um
        z = self._z_test_setup(start_min_um, float(options.get("start_max_um", 1000.0)))
        dev, axis, unit = z["dev"], z["axis"], z["unit"]
        scale, pipette_up = z["scale"], z["pipette_up"]
        scope0, pipette0, height0 = z["scope0"], z["pipette0"], z["height0"]
        # Up/down are by pipette_up: lifted is always away from the dish.
        schedule = self._z_test_schedule(cycles, bidirectional_cycles, dict(
            focus_from_above=("pipette_focus_from_above", pipette0),
            focus_from_below=("pipette_focus_from_below", pipette0),
            away=("pipette_lifted", pipette0 + lift_um * pipette_up),
            past=("pipette_lowered", pipette0 - dip_um * pipette_up)))
        # Warning thresholds only: the actual errors are recorded in the CSV.
        pipette_tol = 10.0        # um
        scope_tol = 5.0 * scale   # 5 um, in microscope units

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = Path(output_dir) / f"pipette_z_drift_{stamp}"
        image_dir = run_dir / "images"
        image_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "run_info.json").write_text(json.dumps(dict(
            test="pipette_z_drift", version=2, started=datetime.now().astimezone().isoformat(),
            pipette=z["key"], floor_z=z["floor_z"], scope_units_per_um=scale, scope_up_direction=z["scope_up"],
            pipette_z_up_direction=pipette_up, scope_start=scope0, pipette_start_z=pipette0,
            start_height_um=height0, lift_um=lift_um, dip_um=dip_um, min_tip_um=min_tip_um,
            cycles=cycles, bidirectional_cycles=bidirectional_cycles, settle_s=settle_s,
            pipette_speed_um_s=pipette_speed,
            targets={plane: target for _, _, plane, target in schedule},
            schedule=[dict(phase=p, cycle=c, plane=pl, target=t) for p, c, pl, t in schedule]),
            indent=2), encoding="utf-8")

        self.info(f"Test Pipette Z Drift: {cycles} cycles focus <-> {lift_um:g} um up, then "
                  f"{bidirectional_cycles} cycles reaching focus from both directions ({dip_um:g} um down); "
                  f"focal plane fixed {height0:.0f} um above the cell plane; saving to {run_dir}")
        fields = ["cycle", "plane", "target", "encoder_before", "encoder_after", "encoder_error",
                  "pipette_up_um", "scope_encoder", "sharpness", "frame_no", "elapsed_s", "time", "image",
                  "phase", "approach"]
        start = time.monotonic()
        try:
            with open(run_dir / "pipette_z_drift.csv", "w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                for stop, (phase, cycle, label, target) in enumerate(schedule):
                    self.abort_if_requested()
                    approach = self._z_test_approach(float(unit.position(2)), target, pipette_up, 0.5)
                    unit.absolute_move(target, axis=2, speed=pipette_speed)
                    self._z_test_wait_pipette(unit, target, pipette_speed)
                    self.sleep(settle_s)
                    self._z_test_check("Pipette Z", float(unit.position(2)), target, pipette_tol)
                    scope_enc = float(dev.position(axis))
                    self._z_test_check("Microscope (should not move)", scope_enc, scope0, scope_tol)
                    encoder_before = float(unit.position(2))
                    frame_no, image = self._z_test_frame(z["camera"], time.monotonic())
                    encoder_after = float(unit.position(2))
                    name = f"cycle{cycle:03d}_{label}.png"
                    if not cv2.imwrite(str(image_dir / name), image):
                        raise RuntimeError(f"Could not save {name}")
                    score = self._z_test_sharpness(image)
                    writer.writerow(dict(cycle=cycle, plane=label, target=target,
                        encoder_before=encoder_before, encoder_after=encoder_after,
                        encoder_error=encoder_after - target,
                        pipette_up_um=(encoder_after - pipette0) * pipette_up, scope_encoder=scope_enc,
                        sharpness=score, frame_no=frame_no, elapsed_s=round(time.monotonic() - start, 3),
                        time=datetime.now().isoformat(timespec="milliseconds"), image=f"images/{name}",
                        phase=phase, approach=approach))
                    handle.flush()
                    self.info(f"Pipette Z drift {stop + 1}/{len(schedule)} (phase {phase}, cycle {cycle + 1}) "
                              f"{label}: target={target:.2f}, encoder={encoder_after:.2f}, {approach}, "
                              f"sharpness={score:.1f}")
            self.info(f"Test Pipette Z Drift finished: {run_dir}")
        finally:
            try:
                unit.absolute_move(pipette0, axis=2, speed=pipette_speed)
                unit.wait_until_still(2)
            except Exception:
                logging.exception("Could not return the pipette to the start after the pipette Z drift test")


   

    # endregion

    @staticmethod
    def _format_z_calibration_report(report):
        lines = ["TEST PIPETTE PLANAR DRIFT", f"Status: {report['status']}",
                 f"Reason: {report.get('reason') or 'not available'}",
                 "Mode: group Z; model corrections were NOT applied."]
        if report.get("speed_profile"):
            lines.append(f"Speed profile: {report['speed_profile']}; controller limits, not measured velocity")
        for speed in report.get("test_speed_limits", []):
            lines.append(f"{speed.get('device', 'device')} speed limit: previous={speed['previous']}; "
                         f"requested={speed['requested']}; applied={speed.get('applied', 'not recorded')}")
        for split in report["counts"]:
            counts = report["counts"][split]
            lines.append(f"{split}: accepted={counts['accepted']}, rejected={counts['rejected']}")
        model = report.get("model") or {}
        if (report.get("sampling_mode") == "continuous_uniform"
                or model.get("model_kind") == "group_z_continuous_characterization"):
            lines.append(f"Uniform random distances: 10-600 um; pairs={report.get('pair_count')}; "
                         f"planned movements={report.get('total_movements')}; seed={report.get('random_seed')}")
            lines.append("Reserved observations are saved but not fitted, scored or assimilated.")
            lines.append("Coefficient basis uses d=abs(measured dz_um)/100; vector outputs are XY error in um.")
            samples = report.get("samples", [])
            for direction in ("up", "down"):
                steps = [s["dz_um"] for s in samples if s["direction"] == direction]
                if steps:
                    lines.append(f"{direction} measured Z steps (um): {min(steps):.3f} to {max(steps):.3f}")
            elapsed = [s["group_motion_elapsed_s"] for s in samples if "group_motion_elapsed_s" in s]
            if elapsed:
                lines.append(f"Group command + wait time (s): mean={np.mean(elapsed):.3f}; "
                             f"min={min(elapsed):.3f}; max={max(elapsed):.3f}")
            for name, candidate in model.get("models", {}).items():
                lines.append(f"{name}: {candidate.get('status')}; {candidate.get('reason', '')}")
                if candidate.get("coefficients_um") is not None:
                    lines.append(f"  basis={candidate.get('basis')}; coefficients_um="
                                 + json.dumps(candidate["coefficients_um"]))
                for direction, metrics in candidate.get("validation", {}).items():
                    lines.append(f"  {direction}: n={metrics['count']}; planar RMSE (um)={metrics['rmse_um']}; "
                                 f"XY RMSE (um)={metrics['rmse_xy_um']}; bias (um)={metrics['bias_um']}")
                if "innovations" in candidate:
                    lines.append("  SSM: detector-assisted one-step predictions; frozen fitted parameters.")
                    for key in ("rho", "gain", "innovation_covariance_px2", "optimizer_message"):
                        lines.append(f"  {key}={candidate['innovations'].get(key)}")
                    lines.append(f"  RMSE improvement over affine (um)={candidate.get('improvement_um')}")
            lines.append(f"Lowest validation RMS distance-dependent model: {model.get('best_static_model', 'not available')}")
            lines.append("Innovation covariance is predictive uncertainty, not separately identified physical Q/R.")
            lines.append("Actual detector correction distance (um): "
                         + str(sum(s.get("correction_distance_um", 0.) for s in samples)))
            lines.append("Reports: " + json.dumps(report.get("artifacts", {}), sort_keys=True))
            return "\n".join(lines)
        for direction in ("up", "down", "all"):
            metrics = report.get("validation", {}).get(direction, {})
            lines.append(
                f"{direction} held-out RMSE (um): mean={metrics.get('mean_rmse_um', 'not available')}; "
                f"SSM={metrics.get('ssm_rmse_um', 'not available')}")
        model = report.get("model") or {}
        samples = report.get("samples", [])
        for distance in sorted({s['requested_step_um'] for s in samples if 'requested_step_um' in s}):
            elapsed = [s['group_motion_elapsed_s'] for s in samples
                       if s.get('requested_step_um') == distance and 'group_motion_elapsed_s' in s]
            if elapsed:
                lines.append(f"{distance:g} um group command + wait time (s): "
                             f"mean={np.mean(elapsed):.3f}; min={min(elapsed):.3f}; max={max(elapsed):.3f}")
        if "models_by_distance" in model:
            lines.append("Results by requested group-Z distance:")
            for distance, child in model["models_by_distance"].items():
                child_samples = [s for s in report.get("samples", [])
                                 if float(s["requested_step_um"]) == float(distance)]
                child_report = dict(report, model=child, validation=child["validation"],
                    status=child["status"], reason=child.get("reason"), samples=child_samples,
                    counts={split: dict(accepted=sum(s["split"] == split for s in child_samples),
                                        rejected=0) for split in ("fit", "validation")})
                lines.append(f"--- {distance} um ---")
                lines.append(AutoPatcher._format_z_calibration_report(child_report))
            return "\n".join(lines)
        samples = report.get("samples", [])
        for index, direction in enumerate(("up", "down")):
            steps = [s["dz_um"] for s in samples if s["direction"] == direction]
            if steps:
                lines.append(f"{direction} measured Z steps (um): {min(steps):.3f} to {max(steps):.3f}")
            if "means_px" in model:
                proposed = -np.linalg.solve(np.asarray(report["jxy"]), model["means_px"][index])
                lines.append(f"{direction} mean proposed XY correction (um), unapplied: {proposed.tolist()}")
        interval = report.get("validation", {}).get("paired_mse_benefit_interval_um2")
        if interval is not None:
            lines.append(f"Paired mean-squared prediction benefit interval (um^2): {interval}")
        for key in ("means_px", "rho", "gain", "innovation_covariance_px2",
                    "optimizer_message", "training_negative_log_likelihood"):
            lines.append(f"{key}: {model.get(key, 'not available')}")
        lines.append("Innovation covariance is predictive uncertainty, not separately identified physical Q/R.")
        lines.append("Actual detector correction distance (um): " +
                     str(sum(s["correction_distance_um"] for s in report.get("samples", []))))
        lines.append("Reports: " + json.dumps(report.get("artifacts", {}), sort_keys=True))
        return "\n".join(lines)

    def _write_z_calibration_report(self, report, output_dir, stem):
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg

        folder = Path(output_dir)
        folder.mkdir(parents=True, exist_ok=True)
        paths = {ext: folder / f"{stem}.{ext}" for ext in ("txt", "json", "csv", "png")}
        report["artifacts"] = {key: str(path) for key, path in paths.items()}
        summary = self._format_z_calibration_report(report)
        temporary = {key: path.with_suffix(path.suffix + ".tmp") for key, path in paths.items()}
        temporary["txt"].write_text(summary + "\n", encoding="utf-8")
        columns = ["id", "pair_id", "split", "direction", "requested_step_um", "dz_um", "group_motion_elapsed_s",
                   "group_error_px", "predicted_error_px", "actual_correction_um",
                   "predicted_correction_um", "correction_distance_um", "final_error_um"]
        continuous = (report.get("sampling_mode") == "continuous_uniform"
                      or (report.get("model") or {}).get("model_kind") == "group_z_continuous_characterization")
        if continuous:
            columns += ["group_error_um", "predictions_um", "proposed_corrections_um"]
        with temporary["csv"].open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            for row in report.get("samples", []):
                writer.writerow({key: json.dumps(row.get(key)) if isinstance(row.get(key), (list, dict))
                                 else row.get(key) for key in columns})
        figure = Figure(figsize=(11, 10) if continuous else (10, 7))
        FigureCanvasAgg(figure)
        axes = figure.subplots(4 if continuous else 3, 1)
        rows = [s for s in report.get("samples", []) if "predicted_error_px" in s] if report.get("model") else []
        if continuous:
            model = report.get("model") or {}
            validation_ids = model.get("validation_sample_ids", [])
            samples_by_id = {s["id"]: s for s in report.get("samples", [])}
            rows = [samples_by_id[i] for i in validation_ids]
            if rows:
                actual = np.asarray([s["group_error_um"] for s in rows])
                steps = np.asarray([s["dz_um"] for s in rows])
                directions = np.asarray([s["direction"] for s in rows])
                for coord, axis in enumerate(axes[:2]):
                    axis.scatter(steps, actual[:, coord], s=12, color="black", alpha=.5, label="validation observations")
                    for name, candidate in model.get("models", {}).items():
                        if name in ("zero", "directional_mean") or "validation_predictions_um" not in candidate:
                            continue
                        predicted = np.asarray(candidate["validation_predictions_um"])
                        if name == "affine_ssm":
                            axis.scatter(steps, predicted[:, coord], s=9, marker="x", label=name)
                        else:
                            for direction in ("up", "down"):
                                order = np.where(directions == direction)[0]
                                order = order[np.argsort(steps[order])]
                                axis.plot(steps[order], predicted[order, coord], linewidth=1,
                                          label=name if direction == "up" else None)
                    axis.set_ylabel(("X", "Y")[coord] + " error (um)")
                    axis.set_xlabel("Measured signed Z displacement (um)")
                    axis.legend(fontsize=7, ncol=3)
                for name in dict.fromkeys(("affine", model.get("best_static_model"), "affine_ssm")):
                    candidate = model.get("models", {}).get(name, {})
                    if "validation_predictions_um" not in candidate:
                        continue
                    residual = actual - np.asarray(candidate["validation_predictions_um"])
                    for coord, axis in enumerate(axes[2:]):
                        axis.plot(validation_ids, residual[:, coord], linewidth=.8, label=name)
                        axis.set_ylabel(("X", "Y")[coord] + " residual (um)")
                        axis.set_xlabel("Acquisition movement index (validation only)")
                        axis.legend(fontsize=8)
                axes[0].set_title("Random continuous distances; reserved observations excluded")
            else:
                axes[0].text(.05, .5, "Collection report; no validation fits available", transform=axes[0].transAxes)
        elif rows:
            actual = np.asarray([s["group_error_px"] for s in rows])
            predicted = np.asarray([s["predicted_error_px"] for s in rows])
            for index, axis in enumerate(axes[:2]):
                axis.plot(actual[:, index], label="measured")
                axis.plot(predicted[:, index], label="causal prediction")
                axis.set_ylabel(("X", "Y")[index] + " (px)")
                axis.legend()
            residual = np.linalg.solve(np.asarray(report["jxy"]), (actual - predicted).T).T
            model = report["model"]
            if "models_by_distance" in model:
                baseline_by_id = {sample_id: prediction
                    for child in model["models_by_distance"].values()
                    for sample_id, prediction in zip(child["validation_sample_ids"],
                                                     child["baseline_predictions_px"])}
                baseline = np.asarray([baseline_by_id[s["id"]] for s in rows])
                for i in range(1, len(rows)):
                    if rows[i]["requested_step_um"] != rows[i-1]["requested_step_um"]:
                        for axis in axes:
                            axis.axvline(i - .5, color="gray", linestyle=":")
                distances = " / ".join(model["models_by_distance"])
                axes[0].set_title(f"{distances} um blocks; separate SSMs")
            else:
                baseline = np.asarray(model["baseline_predictions_px"])
            baseline_error = np.linalg.solve(np.asarray(report["jxy"]), (actual - baseline).T).T
            axes[2].plot(np.linalg.norm(baseline_error, axis=1), label="Mean-only prediction error")
            axes[2].plot(np.linalg.norm(residual, axis=1), label="SSM prediction error")
            axes[2].set_ylabel("Planar error (um)")
            axes[2].legend()
        else:
            axes[0].text(0.05, 0.5, "No held-out predictions available", transform=axes[0].transAxes)
        if not continuous:
            axes[2].set_xlabel("Held-out movement index")
        figure.tight_layout()
        figure.savefig(temporary["png"], format="png")
        temporary["json"].write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        for key in ("txt", "csv", "png"):
            temporary[key].replace(paths[key])
        temporary["json"].replace(paths["json"])  # Manifest last.
        self.info(summary)
        return report["artifacts"]

    # region Escape and cleaning

    @record_state("escape")
    def escape(self):
            self.amplifier.stop_patch()
            self.calibrated_unit.stop()
            self.microscope.stop()
            for phase in (getattr(self, 'approach_cell_phase', None),
                          getattr(self, 'hunt_cell_phase', None)):
                if phase is not None:
                    phase.focus_reference = phase.focus_threshold = None
            self.calibrated_unit.set_max_speed(100000)
            self.pressure.set_pressure(50)
            self.pressure.set_ATM(atm=False)
            self.daq.setCellMode(False)
            self.sleep(1)
            self.pressure.set_pressure(100)
            self.sleep(1)
            self.move_group_up(20)
            self.sleep(1)
            self.pressure.set_pressure(200)
            self.sleep(1)
            self.move_to_home_space()
            self.clean_pipette()
            self.sleep(1)
            self.move_to_safe_space()
            self.sleep(5)
            self.microscope.move_to_floor()
            self.success_requested = True
            self.success_if_requested()

    def clean_pipette(self):
        if self.cleaning_bath_position is None:
            raise ValueError('Cleaning bath position has not been set')

        if self.safe_position is None:
            raise ValueError('Safe position has not been set')
        # TODO: implement an abort mechanism
        try:
            start_x, start_y, start_z = self.calibrated_unit.position()
            safe_x, safe_y, safe_z = self.safe_position
            clean_move_order = list(self.calibrated_unit.config.clean_move_order)
            if len(clean_move_order) != 3 or set(clean_move_order) != {"x", "y", "z"}:
                self.warning(f"Invalid clean_move_order={clean_move_order}; falling back to ['y', 'x', 'z']")
                clean_move_order = ["y", "x", "z"]
            # Step 1: Move to the safe space
            self.move_to_safe_space()
            clean_x, clean_y, clean_z = self.cleaning_bath_position
            # Step 2 + 3: Move the pipette above and then down into the cleaning bath
            clean_position = {"x": clean_x, "y": clean_y, "z": clean_z}
            axis_map = {"x": 0, "y": 1, "z": 2}
            for axis_name in clean_move_order:
                axis = axis_map[axis_name]
                self.calibrated_unit.absolute_move(clean_position[axis_name], axis=axis)
                self.calibrated_unit.wait_until_still(axis)

            # Step 4: Cleaning
            # Fill up with the Alconox
            self.pressure.set_ATM(atm=False)
            self.pressure.set_pressure(-600)
            self.sleep(1)
            # 5 cycles of tip cleaning
            for i in range(1, 5):
                self.pressure.set_pressure(-600)
                self.sleep(0.75)
                self.pressure.set_pressure(1000)
                self.sleep(0.75)

            # Step 5: Drying
            # move pipette back to safe space in reverse configured axis order
            safe_target = {"x": safe_x, "y": safe_y, "z": safe_z}
            for axis_name in reversed(clean_move_order):
                axis = axis_map[axis_name]
                self.calibrated_unit.absolute_move(safe_target[axis_name], axis=axis)
                self.calibrated_unit.wait_until_still(axis)

            self.pressure.set_pressure(-600)
            self.sleep(1)
            # 5 cycles of tip cleaning
            for i in range(1, 5):
                self.pressure.set_pressure(-600)
                self.sleep(0.75)
                self.pressure.set_pressure(1000)
                self.sleep(0.75)
            self.pressure.set_pressure(50)
  
            # Step 6: Move back to start from safespace
            self.calibrated_unit.absolute_move_group([start_x,safe_y,start_z], [0,1,2])
            self.calibrated_unit.wait_until_still()
            self.calibrated_unit.absolute_move(start_y, axis=1)
            self.calibrated_unit.wait_until_still() # Ensure movement completes
        finally:
            pass

    def clean_pipette_no_move(self):
        '''
        Cleans the pipette without moving to cleaning bath position
        '''
        try:
            # Cleaning
            # Fill up with the Alconox
            self.pressure.set_ATM(atm=False)
            self.pressure.set_pressure(-600)
            self.sleep(1)
            # 5 cycles of tip cleaning
            for i in range(1, 5):
                self.pressure.set_pressure(-600)
                self.sleep(0.75)
                self.pressure.set_pressure(1000)
                self.sleep(0.75)

            self.pressure.set_pressure(50)
  
        finally:
            pass
    # endregion

    # region Recording protocols
    @property
    def amplifier_group(self):
        """Object identifying this pipette's amplifier channel.

        Pipettes with the same group share a channel and must be set up one
        after the other; different groups (headstages) can run in parallel.
        """
        return self.amplifier

    @record_state("run_protocols")
    def run_protocols(self):
        # Each prepare_*/finish_* sets the cell mode its protocol needs.
        holding = self.getHolding()
        if self.protocol_config.voltage_protocol:
            self.run_voltage_protocol()
            self.sleep(0.25)
        if self.protocol_config.current_protocol:
            self.iholding = holding
            self.run_current_protocol()
            self.sleep(0.25)
        if self.protocol_config.voltage_sweep_protocol:
            self.run_voltage_sweep_protocol()
            self.sleep(0.25)
        if self.protocol_config.holding_protocol:
            self.run_holding_protocol()
            self.sleep(0.25)
        if self.protocol_config.opto_random_wavelength_protocol or self.protocol_config.opto_random_power_protocol:
            self.run_optogenetic_protocol()
            self.sleep(0.25)
        self.success_requested = True
        self.success_if_requested()


    # ---- passive (I=0) while other pipettes run a protocol ----
    # The MultiClamp keeps a separate holding value and holding-enable flag
    # for each mode, and switching mode brings back that mode's own setting.
    # So entering I=0 and later switching back to the saved mode restores the
    # holding exactly as it was, without writing any holding value here.

    def enter_passive(self):
        """No holding: I=0 mode. No current is injected (the command input is
        disconnected) and the primary output reports membrane potential.
        Saves the amplifier mode and cell mode for leave_passive."""
        if self._state_before_passive is None:
            self._state_before_passive = (self.amplifier.get_mode(), self.daq.getCellMode())
        self.amplifier.null_current()
        self.daq.setCellMode(False)

    def leave_passive(self):
        """Put the amplifier back in the mode it had before enter_passive
        (V-clamp if that mode is unknown) and restore the cell mode, so the
        live test pulse and resistance display behave as before."""
        if self._state_before_passive is None:
            return
        mode, cell_mode = self._state_before_passive
        if mode == "current clamp":
            self.amplifier.current_clamp()
        elif mode != "I=0":
            self.amplifier.voltage_clamp()
        self.daq.setCellMode(cell_mode)
        self._state_before_passive = None

    def pop_passive_data(self):
        """Take (and clear) this pipette's passive (I=0) traces recorded while
        other pipettes ran a protocol."""
        return self.daq.pop_passive_data()

    def getHolding(self):
        """Get the holding current as measured by the DAQ."""
        if self.protocol_config.custom_cclamp_protocol:
            holding_current = self.protocol_config.cclamp_hold
            return holding_current
        else:
            holding_current = self.protocol_config.cclamp_hold
            # self.amplifier.voltage_clamp()
            # self.sleep(1)
            # self.amplifier.switch_holding(False) 
            # self.sleep(1)
            # base1a = self.daq.holding_current
            # self.sleep(1)
            # base1b = self.daq.holding_current
            # if base1a and base1b is not None:
            #     base1 = float((base1a + base1b) / 2)
            #     if abs(base1) > 200:
            #         self.info(f'resting membrane current is too high:{base1} pA, setting to default value of 0 pA')
            #         base1 = 0
            # else: 
            #     base1 = None
            # self.amplifier.switch_holding(True)
            # self.sleep(1)
            # base2a = self.daq.holding_current
            # self.sleep(1)
            # base2b = self.daq.holding_current
            # # average base2a and base2b
            # if base2a and base2b is not None:
            #     base2 = float((base2a + base2b) / 2)
            # else:
            #     base2 = None
            # if base1 is None or base2 is None:
            #     self.info("Holding current not set, using default value")
            #     return -50
            # else:
            #     holding_current = (base2 - base1) 
            #     # self.info(f"Base1: {base1}, Base2: {base2}")
            #     self.info(f"Holding current: {holding_current} pA")
            #     if abs(holding_current) > 150:
            #         self.info("Holding current is too high, setting to default value of -50 pA")
            #         holding_current = -50
            return holding_current

    # Each protocol is split into three parts so several pipettes can share
    # one synchronous DAQ acquisition:
    #   prepare_<name>()  amplifier setup; returns the DAQ steps as a list of
    #                     (daq_method_name, kwargs)
    #   DAQ steps         run once for every selected pipette by MultiPipettePatcher
    #                     (or for this pipette alone by run_<name>)
    #   finish_<name>()   amplifier cleanup
    # run_<name>() runs all three for this pipette alone.

    def _own_daq_key(self):
        return getattr(self.daq, "pipette_key", None) or self.daq.primary_pipette_key

    def _enter_peers_passive(self):
        """Put every other pipette in I=0 (no holding) for a protocol this
        pipette runs alone. Returns (the peers switched, their DAQ keys to
        record)."""
        peers = self.passive_peers() if callable(self.passive_peers) else []
        own_key = self._own_daq_key()
        switched, keys = [], []
        for peer in peers:
            if peer is self:
                continue
            try:
                peer.enter_passive()
            except Exception as exc:
                self.warning(f"{peer.pipette_key}: could not switch to I=0 ({exc}); not recorded")
                continue
            switched.append(peer)
            key = getattr(peer.daq, "pipette_key", None)
            if key is not None and key != own_key and key not in keys:
                keys.append(key)
        return switched, keys

    def _leave_peers_passive(self, peers):
        """Put peers switched by _enter_peers_passive back in their own mode."""
        for peer in peers:
            try:
                peer.leave_passive()
            except Exception as exc:
                self.error(f"{peer.pipette_key}: could not restore its amplifier mode after "
                           f"the protocol ({exc}); check it in MultiClamp Commander")

    def _run_daq_steps(self, steps, passive=()):
        """Run DAQ steps for this pipette; returns this pipette's results.
        ``passive`` pipettes (already in I=0) are recorded in the same reads."""
        pipette_key = self._own_daq_key()
        extra = {"passive": list(passive)} if passive else {}
        results = []
        for index, (method_name, kwargs) in enumerate(steps):
            if index:
                self.sleep(0.25)
            results.append(getattr(self.daq, method_name)(**kwargs, **extra)[pipette_key])
        return results

    def _run_split_protocol(self, prepare, finish, *args):
        peers, passive = self._enter_peers_passive()
        try:
            if passive:
                name = getattr(prepare, "__name__", "protocol").replace("prepare_", "")
                self.info(f"{', '.join(passive)} passive (I=0), recording Vm during {name}")
            steps = prepare(*args)
            try:
                return self._run_daq_steps(steps, passive)
            finally:
                finish()
        finally:
            self._leave_peers_passive(peers)

    def run_voltage_protocol(self):
        self._run_split_protocol(self.prepare_voltage_protocol, self.finish_voltage_protocol)

    def prepare_voltage_protocol(self):
        self.daq.setCellMode(True)
        self.info('Running voltage protocol (membrane test)')
        self.amplifier.voltage_clamp()
        self.sleep(0.25)
        self.amplifier.auto_fast_compensation()
        self.sleep(0.25)
        self.amplifier.auto_slow_compensation()
        self.sleep(0.25)
        self.info('auto capacitance compensation')
        holding = self.amplifier.get_holding()
        if holding is None:
            holding = -0.070
        self.amplifier.set_holding(holding)
        self.info(f'holding at {holding} mV')
        membrane_hold = float(self.protocol_config.vclamp_hold)
        self.amplifier.set_holding(membrane_hold)
        self.info(f'holding at {membrane_hold * 1e3:.1f} mV for membrane test')
        self.sleep(0.25)
        self.amplifier.switch_holding(True)
        self.info('enabled holding')
        self.sleep(0.25)
        self.info("Getting data from voltage membrane test")
        return [("getDataFromVoltageProtocol", {"membrane_hold": membrane_hold})]

    def finish_voltage_protocol(self):
        self.sleep(0.25)
        membrane_hold = float(self.protocol_config.vclamp_hold)
        self.amplifier.set_holding(membrane_hold)
        self.amplifier.switch_holding(True)
        self.sleep(0.25)
        self.info(f'holding reset to {membrane_hold * 1e3:.1f} mV after voltage protocol')
        self.info('finished running voltage membrane test')

    def run_voltage_sweep_protocol(self):
        self._run_split_protocol(self.prepare_voltage_sweep_protocol, self.finish_voltage_sweep_protocol)

    def prepare_voltage_sweep_protocol(self):
        self.daq.setCellMode(True)
        self.info('Running voltage sweep protocol')
        self.amplifier.voltage_clamp()
        self.sleep(0.25)
        sweep_hold = float(self.protocol_config.vclamp_sweep_hold)
        sweep_step = float(self.protocol_config.vclamp_step)
        sweep_start = float(self.protocol_config.vclamp_start)
        sweep_end = float(self.protocol_config.vclamp_end)
        self.amplifier.set_holding(sweep_hold)
        self.info(f'holding at {sweep_hold * 1e3:.1f} mV for voltage sweep')
        self.sleep(0.25)
        self.amplifier.switch_holding(True)
        self.info('holding enabled for voltage sweep')
        self.sleep(0.25)
        self.info("Executing P/4 leak subtraction series, then voltage clamp sweep")
        sweep = {
            "start_voltage": sweep_start,
            "step_voltage": sweep_step,
            "end_voltage": sweep_end,
            "holding_voltage": sweep_hold,
        }
        return [("getLeakSubtraction", dict(sweep)), ("getVoltageClampSweep", dict(sweep))]

    def finish_voltage_sweep_protocol(self):
        self.sleep(0.25)
        self.amplifier.set_holding(self.protocol_config.vclamp_hold)
        self.info('finished running voltage sweep protocol')

    def run_current_protocol(self):
        self._run_split_protocol(self.prepare_current_protocol, self.finish_current_protocol)

    def prepare_current_protocol(self):
        self.daq.setCellMode(False)
        self.info('Running current protocol (current clamp)')
        self.amplifier.voltage_clamp()
        self.sleep(0.1)
        self.amplifier.auto_fast_compensation()
        self.sleep(0.25)
        self.amplifier.auto_slow_compensation()
        self.sleep(0.25)
        self.info('auto capacitance compensation')
        cap_c_double = self.amplifier.get_fast_compensation_capacitance()
        cap = float(cap_c_double.value) * 1e12 - 0.5
        cap = cap*1e-12
        self.info(f'fast compensation capacitance: {cap} pF' )
        self.sleep(0.1)
        self.amplifier.current_clamp()
        self.sleep(0.1)
        if self.protocol_config.enable_neutralization_capacitance:
            self.amplifier.set_neutralization_capacitance(cap)
            self.info('set neutralization capacitance')
            self.amplifier.set_neutralization_enable(True)
            self.info('enabled neutralization')
            self.sleep(0.1)
        else:
            self.info('neutralization capacitance disabled')
        if self.protocol_config.enable_bridge_balance:
            self.amplifier.set_bridge_balance(True)
            self.info('auto bridge balance')
            self.amplifier.auto_bridge_balance()
            self.sleep(0.1)
        else:
            self.info('bridge balance disabled')
        if self.iholding is None:
            current = self.protocol_config.cclamp_hold

        else:
            current = (self.iholding)

        current = current * 1e-12
        self.amplifier.set_holding(current)
        self.info(f'holding at {current} pA')
        self.sleep(0.1)
        self.amplifier.switch_holding(True)
        self.info('enabled holding')
        self.sleep(0.1)
        if self.protocol_config.custom_cclamp_protocol:
            self.debug('running custom current protocol')
            kwargs = {
                "custom": self.protocol_config.custom_cclamp_protocol,
                "factor": 1,
                "startCurrentPicoAmp": self.protocol_config.cclamp_start,
                "endCurrentPicoAmp": self.protocol_config.cclamp_end,
                "stepCurrentPicoAmp": self.protocol_config.cclamp_step,
                "recordingTimeMs": self.protocol_config.cclamp_recording_time_ms,
                "dutyCycle": self.protocol_config.cclamp_duty_cycle,
            }
        else:
            self.debug('running default current protocol')
            kwargs = {
                "custom": self.protocol_config.custom_cclamp_protocol,
                "factor": 1,
                "startCurrentPicoAmp": None,
                "endCurrentPicoAmp": None,
                "stepCurrentPicoAmp": 10,
                "recordingTimeMs": self.protocol_config.cclamp_recording_time_ms,
                "dutyCycle": self.protocol_config.cclamp_duty_cycle,
            }
        return [("getDataFromCurrentProtocol", kwargs)]

    def finish_current_protocol(self):
        self.sleep(0.1)
        self.amplifier.switch_holding(False)
        self.info('disabled holding')
        self.sleep(0.1)
        self.amplifier.voltage_clamp()
        self.info('finished running current protocol(current clamp)')
        self.daq.setCellMode(True)

    def run_holding_protocol(self):
        self._run_split_protocol(self.prepare_holding_protocol, self.finish_holding_protocol)

    def prepare_holding_protocol(self):
        self.daq.setCellMode(True)
        self.info('Running holding protocol (E/I PSC test)')
        self.amplifier.voltage_clamp()
        self.sleep(0.25)
        holding = float(self.protocol_config.vclamp_hold)
        self.amplifier.set_holding(holding)
        self.info(f'holding at {holding} mV')
        self.sleep(0.25)
        return [("getDataFromHoldingProtocol", {"duration_s": self.protocol_config.hclamp_duration})]

    def finish_holding_protocol(self):
        self.sleep(0.25)
        # self.amplifier.set_holding(0)
        self.sleep(0.25)
        self.amplifier.voltage_clamp()
        self.info('finished running holding protocol (E/I PSC test)')

    def run_fluor_connection_protocol(self):
        self._run_split_protocol(self.prepare_fluor_connection_protocol, self.finish_fluor_connection_protocol)

    def prepare_fluor_connection_protocol(self):
        """Holding protocol (voltage clamp at vclamp_hold) for the length of
        the fluorescence recording. The movie is recorded around the DAQ read
        by MultiPipettePatcher.daq_hooks (patcherbot.fluorescence.protocol)."""
        self.daq.setCellMode(True)
        self.info('Running fluorescence connection detection (holding + movie)')
        self.amplifier.voltage_clamp()
        self.sleep(0.25)
        holding = float(self.protocol_config.vclamp_hold)
        self.amplifier.set_holding(holding)
        self.info(f'holding at {holding} mV')
        self.sleep(0.25)
        # Own tag: the data goes to the fluorescence results, not the Holding
        # Protocol window (which would only repeat it).
        return [("getDataFromHoldingProtocol", {"duration_s": float(self.protocol_config.fluor_duration),
                                                "rate_hz": int(self.protocol_config.fluor_rate),
                                                "protocol_tag": "fluor_connection"})]

    def finish_fluor_connection_protocol(self):
        self.finish_holding_protocol()

    def run_optogenetic_protocol(self, protocol_params: dict | None = None):
        """
        Run optogenetic protocols based on configuration or explicit parameters.
        """
        if self.laser is None:
            self.warning("No laser configured; skipping optogenetic protocol.")
            return None
        results = self._run_split_protocol(
            self.prepare_optogenetic_protocol, self.finish_optogenetic_protocol, protocol_params)
        if len(results) == 1:
            return results[0]
        return results

    def prepare_optogenetic_protocol(self, protocol_params: dict | None = None):
        """Amplifier setup plus the laser sequence(s) to run.

        The laser is shared, so when several pipettes run together the
        interface uses the first pipette's sequence for all of them: one
        stimulus run, recorded on every pipette.
        """
        if self.laser is None:
            self.warning("No laser configured; skipping optogenetic protocol.")
            return []
        if not hasattr(self.daq, "getDataFromOptogeneticProtocol"):
            self.warning("DAQ does not support optogenetic protocol capture.")
            return []

        self.info("Running optogenetic protocol")
        self.amplifier.voltage_clamp()
        self.sleep(0.25)
        holding = float(self.protocol_config.vclamp_hold)
        self.amplifier.set_holding(holding)
        self.info(f'holding at {holding} mV')
        self.sleep(0.25)

        steps = []

        color_cycle = ["red", "green", "cyan", "uv", "blue", "infrared"]

        def _coerce_wavelength(value):
            if isinstance(value, str):
                return value.strip().lower()
            try:
                idx = int(value)
            except (TypeError, ValueError):
                return value
            if idx == 7:
                return "off"
            if idx <= 0:
                idx = 1
            return color_cycle[(idx - 1) % len(color_cycle)]

        def _add_run(laser_steps, rate_hz):
            steps.append(("getDataFromOptogeneticProtocol", {
                "laser": self.laser,
                "protocol_steps": laser_steps,
                "rate_hz": rate_hz,
            }))

        if protocol_params is not None:
            randomize_target = protocol_params.get("randomize_target", protocol_params.get("mode", "wavelength"))
            raw_wavelengths = list(protocol_params.get("wavelengths", ["green"]))
            wavelengths = [_coerce_wavelength(value) for value in raw_wavelengths]
            laser_steps = self.laser.build_optogenetic_protocol(
                wavelengths=wavelengths,
                powers=list(protocol_params.get("powers", [50])),
                randomize_target=randomize_target,
                stabilize_time=float(protocol_params.get("stabilize_time", 1.0)),
                off_time=float(protocol_params.get("off_time", 0.1)),
                on_time=float(protocol_params.get("on_time", 0.01)),
                replicates=int(protocol_params.get("replicates", 1)),
                randomize=bool(protocol_params.get("randomize", True)),
                power_divisor=float(protocol_params.get("power_divisor", 1.0)),
            )
            _add_run(laser_steps, int(protocol_params.get("rate_hz", 50_000)))
        else:
            cfg = self.protocol_config
            stabilize_time = float(cfg.opto_stabilize_time)
            off_time = float(cfg.opto_off_time)
            on_time = float(cfg.opto_on_time)
            replicates = int(cfg.opto_replicates)
            rate_hz = 50_000

            if cfg.opto_random_wavelength_protocol:
                wavelengths = ["red", "green", "cyan", "uv", "blue", "infrared"]
                powers = [float(cfg.opto_wavelength_power)]
                laser_steps = self.laser.build_optogenetic_protocol(
                    wavelengths=wavelengths,
                    powers=powers,
                    randomize_target="wavelength",
                    stabilize_time=stabilize_time,
                    off_time=off_time,
                    on_time=on_time,
                    replicates=replicates,
                    randomize=True,
                )
                _add_run(laser_steps, rate_hz)

            if cfg.opto_random_power_protocol:
                wavelengths = [_coerce_wavelength(cfg.opto_power_wavelength)]
                powers = list(range(0, 101, 20))
                laser_steps = self.laser.build_optogenetic_protocol(
                    wavelengths=wavelengths,
                    powers=powers,
                    randomize_target="power",
                    stabilize_time=stabilize_time,
                    off_time=off_time,
                    on_time=on_time,
                    replicates=replicates,
                    randomize=True,
                )
                _add_run(laser_steps, rate_hz)

        if not steps:
            self.warning("No optogenetic protocol flags enabled")
        return steps

    def finish_optogenetic_protocol(self):
        self.sleep(0.25)
        self.amplifier.voltage_clamp()
        self.info("finished running optogenetic protocol")
    # endregion

    # region Observations and measurements
    def observe(self, **options):
        """Collect requested measurements through the shared observation pipeline."""
        return self.observer.observe(**options)



    def resistanceRamp(self, num_measurements=5, interval=0.200):
        return self._safe_average(
            self.daq.resistance, num_measurements, interval
        )

    def accessRamp(self, num_measurements=5, interval=0.200):
        return self._safe_average(
            self.daq.accessResistance, num_measurements, interval
        )

    def capacitanceRamp(self, num_measurements=5, interval=0.200):
        return self._safe_average(
            self.daq.capacitance, num_measurements, interval
        )

    def _safe_average(self, read_fn, num_measurements: int = 5, interval: float = 0.200):
        """Return the mean of *valid* samples from *read_fn*.

        * Skips any reading that is ``None``, ``NaN``, or negative.
        * If **every** reading in a window is invalid, run ``_adjustTrace``
          **once per window** and retry.
        * Retries *max_windows* times (default = 3).  After that, raises.
        """
        max_windows = 3
        for attempt in range(max_windows):
            readings = []
            for _ in range(num_measurements):
                val = read_fn()
                # Guard against NaN/None without raising TypeError on None
                if val is None or (isinstance(val, (float, np.floating)) and np.isnan(val)):
                    # Keep log format identical - use debug so existing info/print lines stay untouched
                    self.debug("_safe_average: invalid reading skipped (NaN/None)")
                elif isinstance(val, (int, float, np.integer, np.floating)) and val < 0:
                    self.debug("_safe_average: invalid reading skipped (negative)")
                else:
                    readings.append(val)
                self.sleep(interval)

            if readings:
                return sum(readings) / len(readings)

            # No usable sample → adjust & retry
            self.info("All readings invalid – running _adjustTrace and retrying (_safe_average)")
            self._adjustTrace()

        # Exhausted retries
        raise RuntimeError(f"All measurements from {read_fn.__name__} returned None/NaN after {max_windows} retries")
    
    def _adjustTrace(self):
        '''
        run capacitance compensation if fitting is failing.

        '''
        self.daq.setCellMode(False)
        self.amplifier.auto_fast_compensation()
        self.sleep(0.5)
        self.amplifier.auto_slow_compensation()
        self.sleep(0.5)
        self.daq.setCellMode(True)
        
    # endregion

    # region Rig movement and scanning
    @record_state("locate_cell")
    def locate_cell(self, cell):
        """Localize the pipette at slice_start_distance above the cell."""
        self.check_cell_allowed(cell)
        # move stage and pipette to safe space
        self.info("Moving to safe space")
        self.move_to_safe_space()
        self.info("Setting pressure to 100 mbar")
        self.pressure.set_pressure(100)
        # move to home space
        self.info("Moving to home space")
        self.move_to_home_space()
        # center pipette on cell xy 
        self.info("Centering pipette")
        self.fine_calibrate_pipette()
        
        # Use the same starting distance for every cell type.
        cell_pos, cell_img, pos = cell
        cell_distance = self.config.slice_start_distance

        self.info(f" Moving to Cell position: {cell_pos}") 
        # moving stage to xy position of cell
        # home position
        cell_pos_planar = np.array([cell_pos[0], cell_pos[1], 0])
        self.calibrated_stage.safe_move(np.array(cell_pos_planar))
        self.calibrated_stage.wait_until_still()
        # move pipette to xy position of cell
        stage_pos = self.calibrated_stage.pixels_to_um(self.calibrated_stage.reference_position())
        # print(f"Stage position: {stage_pos}")
        disp = np.zeros(3)
        disp[0] = stage_pos[0] - self.home_stage_position[0]
        disp[1] = stage_pos[1] - self.home_stage_position[1]
        disp[2] = 0
        # print(f"Disp: {disp}")
        # center pipette on cell xy 
        pipette_disp = self.calibrated_unit.rotate(disp,2)
        self.calibrated_unit.relative_move(pipette_disp)
        self.calibrated_unit.wait_until_still() 

       
        # Reduce speed near the cell.
        self.calibrated_stage.set_max_speed(self.config.max_locate_speed)
        self.calibrated_unit.set_max_speed(self.config.max_locate_speed)

        self.fine_calibrate_pipette()
        zdist_cell = self.home_stage_position[2] - cell_pos[2]
        self.move_group_down(-zdist_cell/2)# on real rig
        self.sleep(0.1)
        self.fine_calibrate_pipette()
        second = zdist_cell/2 + cell_distance
        self.move_group_down(-second)
        self.sleep(0.1)
        self.fine_calibrate_pipette()

        self.calibrated_stage.set_max_speed(10000)
        self.calibrated_unit.set_max_speed(100000)
        if self.alignment_phase is None:
            unit = self.calibrated_unit
            anchor = (getattr(unit, '_trusted_tip_reference', None)
                      or (np.array([unit.camera.width / 2., unit.camera.height / 2.]), self.home_position, np.asarray(self.home_stage_position)[:2]))
            evidence = self.observer.infer_frame(["pipette_image_xy"], frame_context={
                "pipette_expected_xy": lambda: unit.reference_position(anchor=anchor)[:2],
                "pipette_xyz": unit.position, "stage_xy": self.calibrated_stage.position},
                confirmation={"confidence_threshold": lambda: 0.5},
                pipette_prefer_anchor=self.config.mode == "Adaptive")
            if evidence.get("confirmed_tip_xy") is not None:
                source = evidence["source_positions"]
                unit.set_tip_reference(evidence["confirmed_tip_xy"], source["pipette_xyz"], source["stage_xy"])
        self.info("Located Cell")
        self.success_requested = True
        self.success_if_requested()

    @record_state("scan_area")
    def scan_area(self, speed=None):
        '''
        Scan the currently selected plate area using stored corners.
        '''
        self.calibrated_stage.scan_area(speed=speed)
        self.success_requested = True
        self.success_if_requested()

    def move_stage_to_cell(self, cell):
        '''
        Moves the stage to the XY position of the target cell.
        '''
        if cell is None:
            raise AutopatchError("No cell given to move stage to")
        if not self.calibrated_stage.calibrated:
            raise AutopatchError("Stage not calibrated")

        cell_pos = None
        cell_array = np.asarray(cell)
        if cell_array.shape == (3,) and np.issubdtype(cell_array.dtype, np.number):
            cell_pos = cell_array
        elif isinstance(cell, (tuple, list)) and len(cell) > 0:
            cell_pos = np.asarray(cell[0])

        if cell_pos is None or cell_pos.size < 2:
            raise AutopatchError("Cell position missing XY coordinates")

        self.info(f" Moving to Cell position: {cell_pos}")
        cell_pos_planar = np.array([cell_pos[0], cell_pos[1], 0])
        self.calibrated_stage.safe_move(np.array(cell_pos_planar))
        self.calibrated_stage.wait_until_still()

    def move_to_safe_space(self):
        '''
        Moves the pipette to the safe space.
        '''
        if self.safe_position is None:
            raise ValueError('Safe position has not been set')


        try:
            # Extract individual coordinates from the safe position
            safe_x, safe_y, safe_z = self.safe_position
            safe_stage_x, safe_stage_y, safe_microscope_z = self.safe_stage_position
            self.info(f"Moving to safe space: {safe_x}, {safe_y}, {safe_z}")

            # Step 0: Move the microscope to the safe position
            logging.debug(f'Moving microscope to safe position value: Z={safe_microscope_z}')
            self.microscope.absolute_move(safe_microscope_z)
            self.microscope.wait_until_still()  # Ensure movement completes
            # Step 1: Move the stage to the safe position
            self.calibrated_stage.absolute_move([safe_stage_x,safe_stage_y])
            self.calibrated_stage.wait_until_still()
            # # step 1.5: move pipette up if at cleaning position:
            # if self.cleaning_bath_position is not None and self.calibrated_unit.position()[2] == self.cleaning_bath_position[2]:
            #     self.calibrated_unit.relative_move(-500, axis=2)
            # Step 2: Move Y axis first to align with the safe position value
            logging.debug(f'Moving Y axis to safe position value: {safe_y}')
            self.calibrated_unit.absolute_move(safe_y, axis=1)
            self.calibrated_unit.wait_until_still()  # Ensure movement completes

            # Step 3: Simultaneously move X and Z axes to reach the safe position
            logging.debug(f'Moving X and Z axes to safe position values: X={safe_x}, Z={safe_z}')
            self.calibrated_unit.absolute_move_group([safe_x,safe_y,safe_z], [0,1,2])
            self.calibrated_unit.wait_until_still()  # Ensure movement completes

        finally:
            pass
        
    def move_to_home_space(self):
        '''
        Moves the pipette and stage to the home space.
        '''
        if self.home_position is None:
            raise ValueError('Home position has not been set')

        try:
            # # Extract individual coordinates from the home position
            home_x, home_y, home_z = self.home_position
            stage_home_x, stage_home_y, microscope_home_z = self.home_stage_position
            # step 0: move the microscope to the home position
            logging.debug(f'Moving microscope to home position value: Z={microscope_home_z}')
            self.microscope.absolute_move(microscope_home_z)
            self.microscope.wait_until_still()
            # self.sleep(0.5)
            # Step 1: Move the stage to the home position
            logging.debug(f'Moving stage to home position values: X={stage_home_x}, Y={stage_home_y}')
            self.calibrated_stage.absolute_move([stage_home_x,stage_home_y])
            self.calibrated_stage.wait_until_still()
            # # step 1.5: move pipette up if at cleaning position:
            # if self.cleaning_bath_position is not None and self.calibrated_unit.position()[2] == self.cleaning_bath_position[2]:
            #     self.calibrated_unit.relative_move(-500, axis=2)
            # Step 2: Move Y axis first to align with the home position value
            logging.debug(f'Moving Y axis to home position value: {home_y}')
            self.calibrated_unit.absolute_move(home_y, axis=1)
            self.calibrated_unit.wait_until_still()  # Ensure movement completes

            # Step 3: Simultaneously move X and Z axes to reach the home position
            logging.debug(f'Moving X and Z axes to home position values: X={home_x}, Z={home_z}')
            self.calibrated_unit.absolute_move_group([home_x,home_y,home_z], [0,1,2])
            self.calibrated_unit.wait_until_still()  # Ensure movement completes

        finally:
            pass

    def move_group_down(self,dist = 100):
        '''
        Moves the microsope and manipulator down by input distance in the z axis
        '''

        self.info('MOVING GROUP DOWN')

        try:
            # dist is TRUE um for both: the microscope converts to controller units.
            self.microscope.relative_move_um(dist)
            self.microscope.wait_until_still()
            self.calibrated_unit.relative_move(dist, axis=2)
            self.calibrated_unit.wait_until_still(2)
        finally:
            pass
    
    def move_group_up(self,dist = 100):
        '''
        Moves the microscope and manipulator up by input distance in the z axis
        '''
        self.info('MOVING GROUP UP')
    
        try:
            # dist is TRUE um for both: the microscope converts to controller units.
            self.microscope.relative_move_um(-dist)
            self.microscope.wait_until_still()
            self.calibrated_unit.relative_move(-dist, axis=2)
            self.calibrated_unit.wait_until_still(2)
        finally:
            pass

    def move_group_in_x(self,dist = 25):
        '''
        Moves the pipette and stage in x axis by input distance
        '''

        try:
            self.calibrated_unit.relative_move(dist, axis=0)
            self.calibrated_unit.wait_until_still(0)
            self.calibrated_stage.relative_move(dist, axis=0)
            self.calibrated_stage.wait_until_still(0)
        finally:
            pass

    def move_group_in_y(self,dist = 500):
        '''
        Moves the pipette and stage in y axis by input distance
        '''

        try:
            self.calibrated_unit.relative_move(dist, axis=1)
            self.calibrated_unit.wait_until_still(1)
            #rotate for pipette motion in around z
            self.calibrated_stage.relative_move(dist, axis=1)
            self.calibrated_stage.wait_until_still(1)
        finally:
            pass
    
    def move_pipette_up(self, dist = 5000):
        '''
        Moves the pipette up by input distance in the z axis
        '''
        try:
            self.calibrated_unit.relative_move(-dist, axis=2)
            self.calibrated_unit.wait_until_still(2)
        finally:
            pass
    # endregion

    # region Movement playback
    def test_movement(self, path: str, target_frequency: int = 12):
        """
        Moves the pipette and stage based on parsed data, updating positions every
        ``1/target_frequency`` seconds — all without relying on *pandas*.

        The file must be semicolon‑delimited with a header row::

            timestamp;st_x;st_y;st_z;pi_x;pi_y;pi_z
        """
        # --- Step 1 — Rapid parse with csv.DictReader -------------------------
        data = {h: [] for h in (
            'timestamp', 'st_x', 'st_y', 'st_z', 'pi_x', 'pi_y', 'pi_z'
        )}
        with open(path, newline='') as f:
            reader = csv.DictReader(f, delimiter=';')
            for row in reader:
                for key in data:
                    data[key].append(float(row[key]))

        # --- Step 2 — Down‑sample --------------------------------------------
        filtered = self._downsample_data(data, target_frequency)

        # --- Step 3 — Move to the initial position ---------------------------
        self.calibrated_stage.absolute_move([
            filtered['st_x'][0], filtered['st_y'][0], filtered['st_z'][0]
        ])
        self.calibrated_unit.absolute_move_group(
            [filtered['pi_x'][0], filtered['pi_y'][0], filtered['pi_z'][0]], [0, 1, 2]
        )

        self.stop_event = threading.Event()
        self.movement_thread = threading.Thread(
            target=self._movement_loop, args=(filtered,)
        )
        self.info('Movement Test started')
        self.movement_thread.start()

    def stop_movement(self):
        """Requests the movement loop to halt and waits for the thread to finish."""
        if getattr(self, 'stop_event', None):
            self.stop_event.set()
        if getattr(self, 'movement_thread', None):
            self.movement_thread.join()

    def _downsample_data(self, data: dict, target_frequency: int = 12) -> dict:
        """Return a *new* dict containing rows sampled at ``target_frequency`` Hz."""
        timestamps = data['timestamp']
        t0 = timestamps[0]
        # Normalise to start at 0 seconds
        rel_time = [t - t0 for t in timestamps]

        interval = 1.0 / target_frequency
        max_time = rel_time[-1]
        target_times = [i * interval for i in range(int(max_time // interval) + 1)]

        filtered = {k: [] for k in data}
        idx = 0
        n = len(rel_time)

        for t in target_times:
            # Advance until the first record >= target time ("forward" merge rule)
            while idx < n and rel_time[idx] < t:
                idx += 1
            if idx == n:
                break
            for key in data:
                filtered[key].append(data[key][idx])

        # Replace timestamp column with zero‑based times
        filtered['timestamp'] = [ts - t0 for ts in filtered['timestamp']]
        self.info(f"Filtered data to {len(filtered['timestamp'])} rows")
        return filtered

    def _movement_loop(self, data: dict):
        """Executes calibrated moves at each timestamp in *data*."""
        start = time.perf_counter()
        count = len(data['timestamp'])

        for i in range(count):
            if self.stop_event.is_set():
                self.info('Movement Test stopped')
                break

            # Uncomment if stage moves also needed
            # self.calibrated_stage.absolute_move([
            #     data['st_x'][i], data['st_y'][i], data['st_z'][i]
            # ])
            self.calibrated_unit.absolute_move_group(
                [data['pi_x'][i], data['pi_y'][i], data['pi_z'][i]], [0, 1, 2]
            )

            target_time = data['timestamp'][i]
            while time.perf_counter() < start + target_time:
                if self.stop_event.is_set():
                    break

        self.info('Movement Test completed')
    # endregion

    # region Illumination and laser controls
    def toggle_shutter(self):
        # Toggle the Lamp shutter on or off.
        try:
            current_state = self.lamp.get_shutter_state()
            if current_state == 'open':
                self.lamp.close_shutter()
                self.info("Lamp shutter closed.")
            elif current_state == 'closed':
                self.lamp.open_shutter()
                self.info("Lamp shutter opened.")
            else:
                # If state is None or unexpected, default to opening
                self.warning(f"Unknown shutter state '{current_state}', defaulting to open.")
                self.lamp.open_shutter()
        except Exception as e:
            self.error(f"Error toggling shutter: {e}")

    def toggle_fluorescence(self):
        """
        Toggle a default fluorescence filter cube on or off.
        """
        current = self.lamp.get_filter()
        fluo = int(self.config.lamp)

        # Initialise one-time history store
        if not hasattr(self, "_prev_filter_slot"):
            self._prev_filter_slot = 1          # sensible default

        if current == fluo:
            # On fluorescence → return to previously stored slot
            target = self._prev_filter_slot or 1
        else:
            # Store current (if valid) and move to slot fluo
            if current is not None and current != fluo:
                self._prev_filter_slot = current
            target = fluo

        self.lamp.set_filter(target)

    def move_cube_left(self):
        current = self.lamp.get_filter()

        if current is None:
            current = 1
        new_slot = max(1, current - 1)
        self.lamp.set_filter(new_slot)

    def move_cube_right(self):

        current = self.lamp.get_filter()
        if current is None:
            current = 1
        new_slot = current + 1
        self.lamp.set_filter(new_slot)

    def toggle_laser_output(self):
        if self.laser is None:
            self.warning("No laser configured; skipping output toggle.")
            return
        try:
            self.laser.excite()
        except Exception as exc:
            self.error(f"Error toggling laser output: {exc}")

    def wavelength_down(self):
        self._step_laser_wavelength(-1)

    def wavelength_up(self):
        self._step_laser_wavelength(1)

    def _step_laser_wavelength(self, step: int):
        if self.laser is None:
            self.warning("No laser configured; skipping wavelength change.")
            return
        current = self.laser.get_wavelength()
        if current is None:
            target = 1
        elif isinstance(current, int):
            target = max(1, current + step)
        else:
            try:
                from enum import Enum
                if isinstance(current, Enum):
                    channels = [c for c in type(current) if getattr(c, "name", "") != "OFF"]
                    if not channels:
                        self.warning("Laser wavelength enum has no selectable channels.")
                        return
                    try:
                        idx = channels.index(current)
                    except ValueError:
                        idx = 0
                    target = channels[max(0, min(len(channels) - 1, idx + step))]
                else:
                    self.warning(f"Unsupported laser wavelength type: {type(current)}")
                    return
            except Exception as exc:
                self.error(f"Unable to step laser wavelength: {exc}")
                return

        self.laser.set_wavelength(target)
    # endregion

