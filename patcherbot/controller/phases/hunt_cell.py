"""Cell hunting with a resistance stop and stationary contact verification."""
from collections import deque
from copy import deepcopy
from threading import Event, RLock, Thread
import time

import numpy as np

from ..base import RequestedSuccessException
from ..errors import AutopatchError
from .approach_cell import ApproachCellPhase


class HuntCellPhase(ApproachCellPhase):
    phase_name = "Hunt"
    RESISTANCE_STABILITY_SPAN_MOHM = 0.400

    def run(self, cell=None):
        with self.controller.calibrated_unit.pipetteCalHelper.brain_slice_detector():
            try:
                self.prepare(cell)
                while True:
                    self.failure_gate()
                    self.success_gate()
                    if self.finished or self.awaiting_operator:
                        self.controller.sleep(0.04)
                        continue
                    if self.interrupted:
                        self.check_contact()
                        continue
                    self.observe()
                    self.calculate()
                    self.decide()
                    self.act()
            except RequestedSuccessException:
                if self.mode == "Adaptive" and not self.contact_confirmed:
                    raise AutopatchError("Adaptive Hunt ended without confirmed cell contact")
                raise
            finally:
                self.finish()

    def prepare(self, cell=None):
        self.finished = self.contact_confirmed = self.checking_contact = False
        self.readings = deque(maxlen=5)
        self.last_packet = self.resistance_error = self.started_at = None
        self.last_checked_rise = 0.0
        self.resistance_lock, self.resistance_stop = RLock(), Event()
        self.resistance_worker = None
        self.soma_session = None
        self.resistance_tripped = False
        self.interrupted_sweep = None
        self.at_depth_limit = False
        self.search_disabled = False
        self.classic_moving = False
        self.descent_origin = self.search_bounds = self.spear_cell_reference = None
        self.progress_reference_gap, self.progress_cycles = None, 0
        if self.controller.config.mode == "Agent":
            raise AutopatchError("Hunt Agent mode is not implemented")
        if cell is None:
            raise AutopatchError("Hunt requires a selected cell")
        super().prepare(cell)
        if self.mode != "Adaptive":
            self.build_helpers()
        for name in ("cell_R_increase", "hunt_resistance_band_percent", "hunt_contact_distance",
                     "hunt_contact_plane_tolerance_um", "max_descent_speed", "pressure_near",
                     "hunt_timeout", "max_distance", "hunt_search_margin"):
            setattr(self.config, name, getattr(self.controller.config, name))
        self.config.hunt_limit_target_radius = getattr(self.controller.config, "hunt_limit_target_radius", True)
        self.config.hunt_target_radius = getattr(self.controller.config, "hunt_target_radius", 50.0)
        self.config.hunt_progress_cycles = getattr(self.controller.config, 'hunt_progress_cycles', 4)
        self.config.hunt_min_progress_percent = getattr(self.controller.config, 'hunt_min_progress_percent', 25.0)
        self.config.max_clearing_speed = self.config.max_descent_speed
        approach = getattr(self.controller, "approach_cell_phase", None)
        if (approach is not None and approach.completed_successfully and approach.cell is not None
                and approach.cell[0] is cell[0]):
            self.cell_observation = deepcopy(approach.cell_observation)
            self.pipette_observation = deepcopy(approach.pipette_observation)
            self.calibration_observation = deepcopy(getattr(approach, 'calibration_observation', None)
                or getattr(approach, 'initial_observation', None))
            self.cell_search_motor_z = getattr(approach, 'cell_search_motor_z', None)
            source_searcher = getattr(approach, 'searcher', None)
            if source_searcher is not None:
                self.searcher.tracker.copy_state_from(source_searcher.tracker)
        if self.mode == "Adaptive" and getattr(self.controller.config, "hunt_soma_tracking", False):
            from patcherbot.deepLearning.soma_service import SomaTrackingSession

            self.soma_session = SomaTrackingSession(
                max_age_s=self.controller.config.hunt_soma_max_age_ms / 1000.0)
            self.soma_session.start(self.stage.camera)
            if self.cell_observation is not None:
                self._seed_soma(self.cell_observation)
        self.controller.pressure.set_pressure(self.config.pressure_near)
        self.controller.sleep(3)
        self.baseline = float(self.controller.resistanceRamp())
        if not np.isfinite(self.baseline):
            raise AutopatchError("Hunt needs a finite resistance baseline")
        self.controller.first_res = self.baseline
        self.start_position = np.asarray(self.unit.position()).copy()
        self.initialized = True
        self.operation = self.manual_step
        if self.mode == "Adaptive":
            need_search = self.cell_observation is None or (self.soma_session is not None and not self.soma_session.seeded)
            self.operation = self.search if need_search else self.spear
        worker = getattr(self.controller.daq, "_daq_acq_thread", None)
        packets = getattr(worker, "_last_data_queue", ())
        self.last_packet = packets[-1] if packets else None
        self.last_packet_at = None
        self.last_seen_packet = self.last_packet
        self.last_seen_at = None
        period = max(getattr(worker, "interval", 0.) or 0., getattr(worker, "recordingTime", 0.) or 0.)
        self.packet_max_age = max(0.25, 4 * period)
        self.started_at = time.monotonic()
        self.resistance_worker = Thread(target=self.watch_resistance, name="HuntResistance", daemon=True)
        self.resistance_worker.start()

    def observe(self, **kwargs):
        options = dict(cell_inference=True, pipette_inference=True, cell_masks=True, raw_resistance=True)
        options.update(kwargs)
        if self.interrupted or self.awaiting_operator:
            options.update(cell_inference=False, pipette_inference=False, cell_masks=False)
        elif (getattr(self, "soma_session", None) is not None and self.operation == self.shift and self.shift_cell):
            options.update(cell_inference=False, cell_masks=False, pipette_inference=False)
        elif self.search_disabled:
            options.update(cell_inference=False, cell_masks=False)
        observation = super().observe(**options)
        if self.mode != "Adaptive":
            self.searcher.tracker.set_reference_mask(observation)
        return observation

    def calculate_geometry(self):
        super().calculate_geometry()
        self.pipette_z = self._hunt_tip_z(self.observation["pipette"]["raw_position"][2])
        self.goal_distance = 0.0
        self.hover_z = self.cell_focus_z

    def calculate_progress(self):
        return max(0.0, self.cell_focus_z - self.pipette_z)

    def shift(self):
        self.speared = False
        if self.shift_cell:
            super().shift()
        else:
            # The following Spear verifies and centers the calibrated tip using
            # only XY axes. A second visual centering move could also command Z.
            self.operation = self.spear

    def _calibrated_xy(self, position):
        stage_xy = np.asarray(self.stage.reference_position())[:2]
        cell_xy = stage_xy - np.asarray(self.cell[0])[:2]
        tip_xy = self.project_pipette_tip(self.pipette_anchor, position)
        error = cell_xy - tip_xy
        distance = np.linalg.norm(self.stage.pixels_to_um_relative(np.r_[error, 0.0])[:2])
        if not np.isfinite(distance):
            raise AutopatchError("Hunt requires finite calibrated cell and tip positions")
        return error, float(distance)

    def _check_resistance_before_motion(self):
        with self.resistance_lock:
            while not self.interrupted and not self.resistance_tripped:
                self.sample_resistance()
                if self.interrupted or self.resistance_tripped:
                    return False
                now = time.monotonic()
                if self.last_packet_at is not None and now - self.last_packet_at <= self.packet_max_age:
                    return True
                since = self.started_at if self.last_packet_at is None else self.last_packet_at
                if now - since >= self.packet_max_age:
                    raise AutopatchError("Hunt has no fresh resistance packet for motion")
                if self.resistance_stop.wait(0.005):
                    return False
        return False

    def _cached_soma_resistance_deadline(self, now_qpc):
        """Return the cached packet's QPC expiry without waiting or issuing hardware commands."""
        if not self.resistance_lock.acquire(blocking=False):
            return None
        try:
            worker = getattr(self.controller.daq, "_daq_acq_thread", None)
            queue = getattr(worker, "_last_data_queue", ())
            packet = queue[-1] if queue else None
            if (packet is None or packet is not self.last_packet or self.resistance_error is not None
                    or self.interrupted or self.resistance_tripped or self.checking_contact or self.finished
                    or self.awaiting_operator or self.resistance_stop.is_set() or self.controller.abort_requested
                    or self.controller.success_requested):
                return None
            started = packet.get("read_started_qpc")
            if started is None or not np.isfinite(started) or not 0 <= now_qpc - started <= self.packet_max_age:
                return None
            # Recheck Hunt's time and descent limits using published pose only; the watchdog
            # may hold its resistance lock while stopping this same serial device.
            remaining = self.config.hunt_timeout - (time.monotonic() - self.started_at)
            get_pose = getattr(self.unit.dev, "cached_position_sample", None)
            pose = get_pose() if get_pose is not None else None
            if remaining <= 0 or pose is None:
                return None
            pipette_z = pose[1][self.unit.axes[2] - 1]
            if not np.isfinite(pipette_z) or abs(pipette_z - self.start_position[2]) >= self.config.max_distance:
                return None
            return min(started + self.packet_max_age, now_qpc + remaining)
        finally:
            self.resistance_lock.release()

    def _align_before_descent(self):
        """Make one calibrated, XY-only correction, then verify motor readback."""
        tolerance = min(2.0, self.config.hunt_contact_distance)
        with self.resistance_lock:
            if not self._check_resistance_before_motion():
                return False
            pose = np.asarray(self.unit.position(), dtype=float)
            error, distance = self._calibrated_xy(pose)
            if distance <= tolerance:
                return True
            # Invert only the planar axes so a lateral correction cannot command Z.
            delta = np.linalg.solve(np.asarray(self.unit.M)[:2, :2], error)
            if not np.isfinite(delta).all():
                raise AutopatchError("Hunt could not calculate a finite planar correction")
            self.unit.set_max_speed(self.config.approach_pipette_speed)
            if not self._check_resistance_before_motion():
                return False
            self.unit.absolute_move_group(pose[:2] + delta, [0, 1])
        deadline = time.monotonic() + max(2.0, 2 * np.linalg.norm(delta) / self.config.approach_pipette_speed)
        try:
            while self.motion_checkpoint():
                if self._calibrated_xy(self.unit.position())[1] <= tolerance:
                    break
                if time.monotonic() >= deadline:
                    raise AutopatchError("Hunt calibrated XY did not align after one correction")
                self.controller.sleep(0.01)
        finally:
            self.unit.stop()
        return not self.interrupted

    def authorize_descent(self, target_z):
        """Recheck the live resistance, calibrated XY and depth at command dispatch."""
        if not self._check_resistance_before_motion():
            return False
        pose = np.asarray(self.unit.position(), dtype=float)
        distance, tip_z = self.live_contact_geometry(pose)
        if distance > min(2.0, self.config.hunt_contact_distance) or not np.isfinite(distance):
            raise AutopatchError("Hunt lost calibrated XY alignment before descent")
        if not np.isfinite(tip_z) or target_z > pose[2] + self.cell_focus_z - tip_z + 1e-6:
            raise AutopatchError("Hunt descent would pass the last accepted cell plane")
        return True

    def spear(self):
        if self.descent_origin is None and not self.check_cycle_progress():
            return
        if self.calculate_progress() <= self.depth_tolerance_um:
            self.stop_motions()
            self.at_depth_limit = self.interrupted = True
            return
        if not self._align_before_descent():
            return
        self.descent_origin = self.unit.position()[2]
        super().spear()
        if self.operation == self.search:
            # Check for contact at the endpoint before allowing any new search.
            self.calculate_geometry()
            _, tip_z = self.live_contact_geometry()
            if self.cell_focus_z - tip_z <= self.depth_tolerance_um:
                self.stop_motions()
                self.at_depth_limit = self.interrupted = True
            else:
                self.search_bounds = (self.cell_focus_z, self.cell_focus_z + 20.0)

    def check_cycle_progress(self):
        """Stop repeated adaptive cycles that do not close the estimated Z gap."""
        self.calculate_geometry()
        gap = max(0.0, self.cell_focus_z - self.pipette_z)
        if self.progress_reference_gap is None:
            self.progress_reference_gap = gap
            return True
        self.progress_cycles += 1
        if self.progress_cycles < max(1, int(self.config.hunt_progress_cycles)):
            return True
        previous = self.progress_reference_gap
        required = previous * (1.0 - self.config.hunt_min_progress_percent / 100.0)
        if (previous <= 1e-12 and gap <= 1e-12) or gap > required + 1e-12:
            self.stop_motions()
            raise AutopatchError(f'Hunt stopped repeating: Z gap changed from {previous:.3f} to {gap:.3f} um '
                                    f'over {self.progress_cycles} cycles without sufficient progress')
        self.progress_reference_gap, self.progress_cycles = gap, 0
        return True

    def _has_calibrated_cell(self):
        try:
            point = self.cell[0]
            return len(point) >= 3 and all(np.isfinite(value) for value in point[:3])
        except (AttributeError, IndexError, TypeError, ValueError):
            return False

    def _seed_soma(self, winner):
        """Only the accepted frame and its own PIDNet box establish this Hunt's soma identity."""
        session = self.soma_session
        frame = winner.get("cell_reference_frame")
        metadata = winner.get("image", {})
        rows = winner.get("cell", {}).get("cell_detections")
        if (frame is None or metadata.get("frame_number") is None or rows is None or
                len(rows) != 1 or len(rows[0]) < 4 or rows[0][3] is None):
            return
        if session.seeded:
            if session.confirm_search(metadata["frame_number"]):
                self.controller.info(f"Soma contrast confirmed on Search frame={metadata['frame_number']}")
            return
        delta = np.asarray(self.stage.reference_position())[:2] - winner["stage"]["pixel_position"]
        decision = session.seed(metadata["frame_number"], frame, rows[0][3], metadata.get("timing"),
                                image_delta_xy=delta)
        self.controller.info(f"Soma Search seed frame={metadata['frame_number']} box={rows[0][3]} "
                             f"initialized={session.seeded} decision={decision['reason']}")

    def search(self):
        previous = self.cell_observation
        if self.search_disabled:
            if previous is None and not self._has_calibrated_cell():
                self.stop_motions()
                raise AutopatchError("Hunt has no reliable cell position")
            self.shift_cell, self.operation = True, self.shift
            self.descent_origin = self.search_bounds = None
            return
        result = super().search(bounds=self.search_bounds)
        if self.operation == self.shift:
            session = getattr(self, "soma_session", None)
            if session is not None:
                if isinstance(result, dict):
                    self._seed_soma(result)
                if not session.seeded:
                    self.cell_observation = previous
                    self.operation = self.search
                    self.controller.warning("Hunt has no supported soma seed; holding XY and repeating Search")
                elif result == 'not_found':
                    self.cell_observation = previous
                    self.controller.info("Hunt Search missed the tracked soma; requiring fresh image support in Shift")
                self.descent_origin = self.search_bounds = None
                self.speared = False
                return
            if result == 'not_found' or self.cell_observation is None:
                self.stop_motions()
                self.search_disabled = True
                self.cell_observation = previous
                self.searcher.tracker.using_fallback = True
                if previous is None and not self._has_calibrated_cell():
                    raise AutopatchError("Hunt has no reliable cell position")
                self.controller.warning("Hunt sweep could not identify the cell; retaining prior evidence and disabling mask retries")
            self.descent_origin = self.search_bounds = None
        self.speared = False

    def on_resistance_packet(self, packet):
        """Stop on a threshold crossing anywhere, before checking alignment."""
        value = packet.get('totalResistance')
        if value is None or not np.isfinite(value):
            return
        with self.resistance_lock:
            if (self.checking_contact or self.resistance_tripped
                    or float(value) < self.baseline + self.config.cell_R_increase):
                return
            self.resistance_tripped = self.interrupted = True
            operation = self.operation
            self.interrupted_sweep = operation if operation in (self.search, self.scan) else None
        self.stop_motions()
        self.controller.warning(
            f'Hunt resistance stop: baseline={self.baseline:.6f} MOhm, '
            f'sample={float(value):.6f} MOhm; checking contact while stopped')

    def _latest_resistance_packet(self):
        """Date each publication once, even while contact setup suspends sampling."""
        worker = getattr(self.controller.daq, "_daq_acq_thread", None)
        queue = getattr(worker, "_last_data_queue", ())
        packet = queue[-1] if queue else None
        if packet is not None and packet is not self.last_seen_packet:
            now = time.monotonic()
            stamp = packet.get("acquisition_started_at")
            acquired = now if stamp is None else float(stamp)
            if not np.isfinite(acquired) or acquired > now:
                raise AutopatchError("Hunt resistance sample timestamp is invalid")
            self.last_seen_packet = packet
            self.last_seen_at = acquired
        return packet

    def sample_resistance(self, *, acquired_after=None):
        """Read each observed DAQ publication once. All confirmation state belongs to Hunt."""
        packet = self._latest_resistance_packet()
        if packet is None or packet is self.last_packet:
            return
        acquired = self.last_seen_at
        self.last_packet = packet
        if self.started_at is not None:
            if acquired < self.started_at:
                return
            if time.monotonic() - acquired > self.packet_max_age:
                raise AutopatchError("Hunt resistance acquisition is stale")
        self.last_packet_at = acquired
        if acquired_after is not None:
            if acquired < acquired_after:
                return
            if packet.get("acquisition_started_at") is None and self.discard_settling_packet:
                # This pulse could already have been in flight at the cutoff.
                # The acquisition worker reads and publishes pulses sequentially.
                self.discard_settling_packet = False
                return
        value = packet["totalResistance"]
        if value is None or not np.isfinite(value):
            raise AutopatchError("Hunt resistance sample is invalid")
        self.on_resistance_packet(packet)
        self.readings.append(float(value))

    def resistance_rise(self):
        if len(self.readings) != 5 or np.ptp(self.readings) > self.RESISTANCE_STABILITY_SPAN_MOHM + 1e-12:
            return None
        return float(np.mean(self.readings)) - self.baseline

    def watch_resistance(self):
        try:
            while not self.resistance_stop.wait(0.005):
                self.check_limits()
                with self.resistance_lock:
                    if self.checking_contact:
                        continue
                    self.sample_resistance()
                    if self.interrupted:
                        self.stop_motions()
        except Exception as error:
            self.resistance_error = error
            self.interrupted = True
            self.stop_motions()

    def live_contact_geometry(self, position=None):
        """Trusted motor projection to the selected cell point and last accepted focal plane."""
        if self.observation is None or self.pipette_anchor is None:
            return float('inf'), float('nan')
        if position is None:
            position = np.asarray(self.unit.position(), dtype=float)
        _, distance = self._calibrated_xy(position)
        return distance, self._hunt_tip_z(position[2])

    def _hunt_tip_z(self, motor_z):
        # A visual tip estimate may shorten the available descent, never extend
        # it beyond the limit implied by the paired calibrated home positions.
        reference = self.observation['reference']
        calibrated = reference['home_stage_position'][2] + motor_z - reference['home_position'][2]
        depths = [calibrated]
        if self.pipette_observation is not None:
            saved = self.pipette_observation
            depths.append(saved['stage']['raw_position'][2] + motor_z - saved['pipette']['raw_position'][2])
        if not np.isfinite(depths).all():
            raise AutopatchError("Hunt has no finite trusted tip depth")
        return max(depths)

    def contact_close(self):
        """Use the current cell-depth estimate, falling back to selected calibration."""
        distance, tip_z = self.live_contact_geometry()
        cell_z = (self.cell_observation['stage']['raw_position'][2]
                  if self.cell_observation is not None else
                  self.observation['reference']['cell_position'][2] if self.observation is not None else None)
        return bool(cell_z is not None and np.isfinite(cell_z) and np.isfinite(tip_z)
            and np.isfinite(distance) and distance <= min(2.0, self.config.hunt_contact_distance)
            and abs(cell_z - tip_z) <= self.config.hunt_contact_plane_tolerance_um)

    def failure_gate(self, *, validate_cell=False):
        super().failure_gate(validate_cell=validate_cell)
        if self.resistance_error is not None:
            raise AutopatchError(f"Hunt resistance monitoring failed: {self.resistance_error}")
        if self.started_at is None or self.finished:
            return
        self.check_limits()
    def check_limits(self):
        if self.started_at is None or self.finished:
            return
        with self.resistance_lock:
            self._latest_resistance_packet()
            since = self.started_at if self.last_seen_at is None else max(self.started_at, self.last_seen_at)
            if time.monotonic() - since > self.packet_max_age:
                raise AutopatchError("Hunt resistance acquisition is stale")
        if self.mode == "Adaptive" and time.monotonic() - self.started_at >= self.config.hunt_timeout:
            raise AutopatchError("Adaptive Hunt exceeded hunt_timeout")
        if self.mode in ("Manual", "Classic", "Adaptive"):
            if abs(self.unit.position()[2] - self.start_position[2]) >= self.config.max_distance:
                raise AutopatchError("Hunt reached max_distance without confirmed contact")

    def decide(self):
        self.next_action = None if self.finished or self.awaiting_operator else self.operation

    def act(self):
        if self.interrupted:
            self.check_contact()
        elif self.next_action is not None and self.action_gate():
            self.next_action()

    def check_contact(self):
        with self.resistance_lock:
            self.checking_contact = True
            self.stop_motions()
            self.classic_moving = False
        try:
            adaptive = self.mode == "Adaptive"
            worker = getattr(self.controller.daq, "_daq_acq_thread", None)
            if adaptive:
                self.unit.wait_until_still()
                self.stage.wait_until_still()
                self.unit.microscope.wait_until_still()
                # Continuous DAQ reads can include the preceding waveform window.
                acquired_after = time.monotonic() + float(getattr(worker, "recordingTime", 0.0))
                self.discard_settling_packet = True
            self.observe(cell_inference=False, pipette_inference=False, cell_masks=False)
            self.calculate_geometry()
            with self.resistance_lock:
                self.readings.clear()
                self.last_packet = self._latest_resistance_packet()
            while len(self.readings) < 5:
                self.failure_gate()
                self.controller.success_if_requested()
                with self.resistance_lock:
                    if adaptive:
                        self.sample_resistance(acquired_after=acquired_after)
                        if (not self.resistance_tripped and self.readings and
                                self.readings[-1] >= self.baseline + self.config.cell_R_increase):
                            # The depth limit can stop us before the first rise.
                            # Only subsequent stationary readings can confirm it.
                            self.resistance_tripped = True
                            self.readings.clear()
                    else:
                        self.sample_resistance()
                self.controller.sleep(0.04)
            if adaptive:
                if not self.resistance_tripped:
                    raise AutopatchError("Hunt reached the cell depth without a resistance rise")
                if not all(value > self.baseline for value in self.readings):
                    raise AutopatchError("Hunt ended: resistance did not stay above baseline")
                if not self.contact_close():
                    raise AutopatchError("Hunt ended without aligned contact")
                self.contact_confirmed = True
                return
            rise = self.resistance_rise()
            sustained = rise is not None and all(
                value >= self.baseline + self.config.cell_R_increase for value in self.readings)
            self.contact_confirmed = bool(sustained and self.contact_close())
            with self.resistance_lock:
                if rise is not None:
                    self.last_checked_rise = max(self.last_checked_rise, rise)
                released = rise is not None and all(value < self.baseline + self.config.cell_R_increase for value in self.readings)
                self.readings.clear()
                self.resistance_tripped = not self.contact_confirmed and not released
                self.interrupted = self.resistance_tripped
                if not self.contact_confirmed and (self.at_depth_limit or sustained):
                    raise AutopatchError("Hunt ended at the depth limit or sustained resistance without aligned contact")
                if self.resistance_tripped:
                    self.controller.warning("Resistance remains elevated or noisy; keeping Hunt motion stopped")
                elif not self.contact_confirmed and self.interrupted_sweep:
                    self.interrupted = self.awaiting_operator = True
                    self.controller.warning("Contact unconfirmed during a sweep; waiting for the operator")
                elif not self.contact_confirmed:
                    self.controller.warning("Five fresh readings below the resistance threshold; resuming Hunt after the false alarm")
                if not self.resistance_tripped:
                    self.interrupted_sweep = None
        finally:
            self.checking_contact = False

    def manual_step(self):
        if self.mode == "Classic" and not self.classic_moving:
            self.unit.absolute_move_group_velocity([0, 0, self.config.max_descent_speed])
            self.classic_moving = True
        self.controller.sleep(0.04)

    def action_gate(self):
        self.failure_gate()
        self.success_gate()
        return not self.finished and not self.awaiting_operator and not self.interrupted

    def success_gate(self, goal=None):
        if goal is not None:
            return super().success_gate(goal and self.contact_confirmed)
        self.controller.success_if_requested()
        if self.contact_confirmed and not self.finished:
            self.finish(success=True)
        return self.contact_confirmed

    def finish(self, *, success=False):
        self.resistance_stop.set()
        try:
            if self.resistance_worker is not None:
                self.resistance_worker.join(timeout=1.0)
                if self.resistance_worker.is_alive():
                    success = False
                    raise AutopatchError("Hunt resistance watcher did not stop")
        finally:
            try:
                super().finish(success=success)
            finally:
                session = getattr(self, "soma_session", None)
                if session is not None:
                    self.soma_session = None
                    session.close()
