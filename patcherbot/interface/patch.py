# coding=utf-8
'''
Control of automatic patch clamp algorithm
'''
import numpy as np

from patcherbot.interface import TaskInterface, command, blocking_command
from patcherbot.controller import MultiPipettePatcher, CollisionError
from patcherbot.utils import EPhysLogger, RecordingStateManager
from patcherbot.utils.multipipette_helper import pipette_key_for
from patcherbot.devices.pressurecontroller.BasePressureController import PressureController
from patcherbot.devices.amplifier.amplifier import Amplifier
from patcherbot.interface.pipettes import PipetteInterface
from patcherbot.devices.amplifier.DAQ import DAQ
from patcherbot.devices.lamp import Lamp
from patcherbot.configs.PatchConfig import PatchConfig
from patcherbot.configs.ExperimentBookConfig import ExperimentBookConfig
from patcherbot.configs.ProtocolConfig import ProtocolConfig
from patcherbot.fluorescence.protocol import FluorConnectionRun
from PyQt5 import QtCore
from pathlib import Path
import time

__all__ = ['AutoPatchInterface']

class AutoPatchInterface(TaskInterface):
    '''
    A class to run automatic patch-clamp
    '''
    state_press_tally_changed = QtCore.pyqtSignal(object)
    origin_saved = QtCore.pyqtSignal(object, object)
    # (pipette_key, state): Locate cell / Break in / Escape cell was pressed
    # for that pipette (state is one of PATCH_BUTTON_STATES).
    patch_button_changed = QtCore.pyqtSignal(str, str)
    # (Analysis, FluorConnectionSession): a Fluor Connection Detection run has
    # been analysed (emitted from the analysis thread; the GUI opens the viewer)
    fluor_connection_ready = QtCore.pyqtSignal(object, object)

    def __init__(
        self,
        amplifier: Amplifier,
        daq: DAQ,
        pressure: PressureController,
        pipette_interface: PipetteInterface,
        recording_state_manager: RecordingStateManager,
        lamp: Lamp,
        laser=None,
        config_data=None,
        protocol_data=None,
    ):
        super().__init__()
        self.config = PatchConfig(name='Patch')
        if config_data:
            cleaned = {k: v for k, v in config_data.items() if v is not None}
            self.config.from_dict(cleaned)
        self.protocol_config = ProtocolConfig(name='Protocols')
        if protocol_data:
            cleaned = {k: v for k, v in protocol_data.items() if v is not None}
            self.protocol_config.from_dict(cleaned)
        self.experiment_book_config = ExperimentBookConfig(name='Experiment Book')
        # Per-pipette devices are keyed pipette_<n>; a single device serves pipette_0.
        amplifiers = amplifier if isinstance(amplifier, dict) else {pipette_key_for(0): amplifier}
        pressures = pressure if isinstance(pressure, dict) else {pipette_key_for(0): pressure}
        self.amplifier = next(iter(amplifiers.values()))
        self.daq = daq
        self.pressure = next(iter(pressures.values()))
        self.pipette_controller = pipette_interface
        self.recording_state_manager = recording_state_manager
        self.lamp = lamp
        self.laser = laser
        self.ephys_logger = EPhysLogger(recording_state_manager=self.recording_state_manager, ephys_filename="CellMetadata")
        # The controller pairs each pipette with its devices (one AutoPatcher
        # per pipette, each with a view onto the one DAQ) and runs the
        # multi-pipette protocol matrix.
        self.multi_patcher = MultiPipettePatcher.from_devices(
            daq,
            amplifiers,
            pressures,
            self.pipette_controller.calibrated_units,
            self.pipette_controller.calibrated_stage,
            lamp=self.lamp,
            laser=self.laser,
            config=self.config,
            protocol_config=self.protocol_config,
            collision_guard=self.pipette_controller.collision_guard,
        )
        self.autopatchers = self.multi_patcher.autopatchers
        # Fluor Connection Detection records the camera around its holding read.
        self.fluor_connection = FluorConnectionRun(
            camera=self.pipette_controller.calibrated_stage.camera,
            protocol_config=self.protocol_config,
            output_dir=self._fluor_connection_dir,
            tip_positions=self._pipette_tip_pixels,
            on_result=self.fluor_connection_ready.emit,
        )
        self.multi_patcher.daq_hooks["fluor_connection_protocol"] = self.fluor_connection
        # Commands act on the pipette selected in the PipetteInterface; don't
        # let it switch pipettes while a patch task is running.
        self.pipette_controller.busy_checks.append(lambda: self._current_controller is not None)
        self.protocol_selections = {
            pipette_key: {
                protocol_name: bool(getattr(self.protocol_config, protocol_name))
                for protocol_name in MultiPipettePatcher.PROTOCOL_NAMES
            }
            for pipette_key in self.autopatchers
        }

        # Most recent of locate_cell / break_in / escape pressed per pipette.
        self.last_patch_button = {pipette_key: None for pipette_key in self.autopatchers}

        self.is_selecting_cells = False
        self.is_selecting_corners = False
        # One cell list shared by every pipette. A pipette claims the cell it
        # starts on (locate/approach/hunt/patch/whole-cell); its later phases
        # keep that cell and other pipettes take the first unclaimed one.
        self.cell_queue = []
        self.cell_claims = {pipette_key: None for pipette_key in self.autopatchers}
        self.origins = {"x": None, "y": None}
        self.movement_file_path = ''

    @property
    def active_pipette(self):
        return self.pipette_controller.active_pipette

    def _fluor_connection_dir(self):
        """patch_clamp_data/<session>/FluorConnection/FluorConnection_<sample>[_n]/,
        next to the CellMetadata and HoldingProtocol folders of the session."""
        base = Path(self.ephys_logger.folder_path).parent / "FluorConnection"
        name = f"FluorConnection_{self.recording_state_manager.sample_number}"
        folder, n = base / name, 2
        while folder.exists():
            folder, n = base / f"{name}_{n}", n + 1
        return folder

    def _pipette_tip_pixels(self, pipette_keys):
        """{pipette_key: (x, y)} tip positions in camera (sensor) pixels; an
        uncalibrated pipette is left out."""
        tips = {}
        for key in pipette_keys:
            try:
                x, y = self.autopatchers[key].calibrated_unit.reference_position()[:2]
                tips[key] = (float(x), float(y))
            except Exception:
                continue
        return tips

    @property
    def current_autopatcher(self):
        """The active pipette's AutoPatcher."""
        return self.autopatchers[self.active_pipette]

    @property
    def rig_autopatcher(self):
        """pipette_0's AutoPatcher, for rig-wide actions (scan, origins, lamp,
        laser, movement playback). Their state records stay in pipette_0's
        attempt folders, where the scan stitcher and dataset builders look."""
        return self.autopatchers[self.pipette_controller.primary_pipette]

    @property
    def cells_to_patch(self):
        """The cell list shared by every pipette."""
        return self.cell_queue

    @cells_to_patch.setter
    def cells_to_patch(self, cells):
        self.cell_queue = list(cells)
        for key in self.cell_claims:
            self._claim_of(key)

    def _in_queue(self, entry):
        return any(cell is entry for cell in self.cell_queue)

    def _claim_of(self, key):
        """The cell ``key`` claims, or None (a claim on a removed cell is dropped)."""
        entry = self.cell_claims.get(key)
        if entry is not None and not self._in_queue(entry):
            self.cell_claims[key] = entry = None
        return entry

    def _claimed_by_other(self, entry, key):
        return any(other is not None and other is entry
                   for other_key, other in self.cell_claims.items() if other_key != key)

    def cell_owner(self, entry):
        """The pipette key that claims ``entry``, or None."""
        for key in self.cell_claims:
            if self._claim_of(key) is entry:
                return key
        return None

    def next_cell(self, key=None):
        """The cell pipette ``key`` (default: active) works on: its claim,
        else the first cell no other pipette claims. None if there is none."""
        key = self.active_pipette if key is None else key
        claimed = self._claim_of(key)
        if claimed is not None:
            return claimed
        for entry in self.cell_queue:
            if not self._claimed_by_other(entry, key):
                return entry
        return None

    def _current_cell(self, claim=False):
        """The active pipette's cell; with ``claim``, record it as the active
        pipette's. Warns and returns None if no cell is available."""
        entry = self.next_cell()
        if entry is None:
            if self.cell_queue:
                self.warning(f"Every queued cell is claimed by another pipette; "
                             f"select a new cell for {self.active_pipette}")
            else:
                self.warning("No cells queued; select a cell first")
            return None
        if claim:
            self.cell_claims[self.active_pipette] = entry
        return entry

    def _require_cell(self, claim=False):
        """`_current_cell` for a blocking command: with no cell, end the task
        (so the GUI stops showing it as running) and return None."""
        entry = self._current_cell(claim=claim)
        if entry is None:
            self.task_finished.emit(1, None)
        return entry

    def _find_cell(self, cell_id):
        for entry in self.cell_queue:
            if id(entry) == cell_id:
                return entry
        return None

    def _remove_entry(self, entry):
        """Remove ``entry`` from the list, drop any claim on it and invalidate
        it in every pipette's phases."""
        self._invalidate_cell_reference(entry[0])
        self.cell_queue = [cell for cell in self.cell_queue if cell is not entry]
        for key, claimed in self.cell_claims.items():
            if claimed is entry:
                self.cell_claims[key] = None
        self.update_camera_cell_list()

    def set_protocol_selection(self, pipette_key, protocol_name, selected):
        self.protocol_selections[pipette_key][protocol_name] = bool(selected)

    @blocking_command(category='Calibration', description='Save X origin',
                      task_description='Saving X origin and microscope image')
    def save_x_origin(self, request):
        self._save_origin("x", request)

    @blocking_command(category='Calibration', description='Save Y origin',
                      task_description='Saving Y origin and microscope image')
    def save_y_origin(self, request):
        self._save_origin("y", request)

    def _save_origin(self, axis, request):
        if (self._current_controller is not None
                or self.pipette_controller._current_controller is not None):
            raise ValueError("Wait for the current movement/task to finish.")
        capture = dict(request)
        capture.update(
            axis=axis, origins_um=dict(self.origins),
            movement_busy=lambda: self.pipette_controller._current_controller is not None,
            completed=self.origin_saved.emit)
        self.execute(self.rig_autopatcher.save_origin, argument=capture)

    def accept_origin(self, record):
        """Commit a successful save after the GUI confirms its experiment."""
        self.origins = dict(record["origins_um"])

    # Buttons whose most recent press per pipette is shown as the colour of
    # that pipette's column in the Run Protocols grid (display only).
    PATCH_BUTTON_STATES = ("locate_cell", "break_in", "escape")

    def _record_state_press(self, state):
        counts = self.recording_state_manager.increment_state_press(state)
        self.state_press_tally_changed.emit(counts)
        if state in self.PATCH_BUTTON_STATES:
            # The button acts on the active pipette.
            self.last_patch_button[self.active_pipette] = state
            self.patch_button_changed.emit(self.active_pipette, state)
        return counts

    def _protocol_holding_parameters(self):
        protocol_config = self.current_autopatcher.protocol_config
        voltage_hold = float("nan")
        current_hold = float("nan")

        voltage_selected = any(
            selection.get("voltage_protocol", False)
            for selection in self.protocol_selections.values()
        )
        current_selected = any(
            selection.get("current_protocol", False)
            for selection in self.protocol_selections.values()
        )

        if voltage_selected:
            try:
                voltage_hold = float(protocol_config.vclamp_hold) * 1e3
            except (TypeError, ValueError):
                voltage_hold = float("nan")

        if current_selected:
            try:
                current_hold = float(protocol_config.cclamp_hold)
            except (TypeError, ValueError):
                current_hold = float("nan")

        return voltage_hold, current_hold

    def _wait_for_filter_slot(self, target_slot, timeout_s=2.0, poll_interval_s=0.05):
        if target_slot is None:
            return
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            current_slot = self.rig_autopatcher.lamp.get_filter()
            if current_slot == target_slot:
                return
            time.sleep(poll_interval_s)
        self.warning(f"Timed out waiting for lamp filter to reach slot {target_slot}")

    def _unpack_cell_entry(self, cell_entry):
        if cell_entry is None:
            return None, None, None, None
        if len(cell_entry) >= 4:
            return cell_entry[0], cell_entry[1], cell_entry[2], cell_entry[3]
        if len(cell_entry) == 3:
            return cell_entry[0], cell_entry[1], cell_entry[2], None
        return None, None, None, None

    
    @blocking_command(category='Patch', description='Break into the cell',
                      task_description='Breaking into the cell')
    
    def break_in(self):
        self._record_state_press("break_in")
        self.recording_state_manager.increment_sample_number()
        self.execute(self.current_autopatcher.break_in)

    @blocking_command(category='Patch', description='GigaSeal the cell',
                      task_description='GigaSealing the cell')
    def gigaseal(self):
        self._record_state_press("gigaseal")
        self.recording_state_manager.increment_sample_number()
        self.execute(self.current_autopatcher.gigaseal)

    def start_selecting_cells(self):
        self.is_selecting_cells = True

    @blocking_command(category='Patch',
                      description='Detect cells',
                      task_description='Detecting cells')
    def detect_cells(self):
        self.execute(self.pipette_controller.calibrated_stage.detect_cells)

    def start_selecting_corners(self):
        self.is_selecting_corners = True
        self.pipette_controller.calibrated_stage.start_selecting_scan_corners()

    @blocking_command(category='Stage',
                      description='Scan the stored corner coordinates',
                      task_description='Scanning plate area')
    def start_scan(self):
        self.execute(self.rig_autopatcher.scan_area)

    @blocking_command(category='Stage',
                      description='Move stage to the stored scan start coordinate',
                      task_description='Moving to scan start')
    def move_to_scan_start(self):
        self.execute(self.pipette_controller.calibrated_stage.move_to_scan_start)


    @blocking_command(category='Microscope',
                      description='Switch objective',
                      task_description='Switching objective')
    def toggle_objective(self):
        self.execute(self.pipette_controller.microscope.toggle_objective)

    @command(category='Patch',
             description='Select a corner on right-click while Store Corners is active')
    def handle_corner_right_click(self, position):
        if self.is_selecting_corners:
            corners_complete = self.pipette_controller.calibrated_stage.store_scan_corner(position)
            if corners_complete:
                self.is_selecting_corners = False
            return
        self.execute(self.pipette_controller.move_stage, argument=position)

    def _invalidate_cell_reference(self, cell):
        # The list is shared, so any pipette's phases may hold this cell.
        for autopatcher in self.autopatchers.values():
            for phase in (autopatcher.approach_cell_phase, autopatcher.hunt_cell_phase):
                phase.invalidate_cell_reference(cell)

    def remove_last_cell(self):
        if self.cells_to_patch:
            last_cell = self.cells_to_patch[-1]
            self.info(f"Removing last cell (stage px {last_cell[0]})")
            self._remove_entry(last_cell)
        else:
            self.info("remove_last_cell called but there are no cells to remove")

    def _remove_current_cell(self) -> None:
        """Remove the active pipette's cell after escape or automatic cleanup."""
        entry = self.next_cell()
        if entry is not None:
            self.info(f"Removing {self.active_pipette}'s cell (stage px {entry[0]})")
            self._remove_entry(entry)
        else:
            self.info("No cell to remove for the active pipette")

    @command(category='Patch', description='Remove a cell from the selected-cell list')
    def remove_cell(self, cell_id):
        entry = self._find_cell(cell_id)
        if entry is None:
            self.warning("That cell is no longer in the list")
            return
        owner = self.cell_owner(entry)
        self.info(f"Removing cell (stage px {entry[0]})"
                  + (f", claimed by {owner}" if owner else ""))
        self._remove_entry(entry)

    @command(category='Patch', description='Move a cell up or down in the selected-cell list')
    def move_cell(self, request):
        cell_id, delta = request
        entry = self._find_cell(cell_id)
        if entry is None:
            self.warning("That cell is no longer in the list")
            return
        queue = list(self.cell_queue)
        index = next(i for i, cell in enumerate(queue) if cell is entry)
        target = index + int(delta)
        if not 0 <= target < len(queue):
            return
        queue[index], queue[target] = queue[target], queue[index]
        self.cell_queue = queue

    @blocking_command(category='Cell Sorter',
            description='Move the cell sorter to a cell',
            task_description='Move the cell sorter to a cell')
    def move_cellsorter_to_cell(self):
        entry = self._require_cell()
        if entry is None:
            return
        cellx = entry[0][0]
        celly = entry[0][1]
        cellz = self.pipette_controller.calibrated_unit.microscope.floor_Z

        #move cell sorter to cell
        self.execute(self.pipette_controller.calibrated_cellsorter.center_cellsorter_on_point, argument=[cellx, celly, cellz])

    @command(category='Cell Sorter',
            description='Turn cell sorter LED on')
    def cell_sorter_led_on(self):
        self.pipette_controller.calibrated_cellsorter.set_led_status(True, ring=1)

    @command(category='Cell Sorter',
            description='Turn cell sorter LED off')
    def cell_sorter_led_off(self):
        self.pipette_controller.calibrated_cellsorter.set_led_status(False, ring=1)

    @blocking_command(category='DAQ',
            description='Run Protocols on the Cell',
            task_description='Run Protocols on the Cell')
    def run_protocols(self):
        self.recording_state_manager.increment_sample_number()
        index = self.recording_state_manager.sample_number
        entry = self.next_cell()
        if entry is not None:
            stage_coords, img, stage_coords_um, img_fluo = entry
            voltage_hold, current_hold = self._protocol_holding_parameters()
            self.ephys_logger.save_cell_metadata(
                index,
                stage_coords_um,
                img,
                image_fluo=img_fluo,
                voltage_hold=voltage_hold,
                current_hold=current_hold,
            )
        selections = {key: dict(chosen) for key, chosen in self.protocol_selections.items()}
        self.execute(self.multi_patcher.run_protocol_matrix, argument=selections)

    @blocking_command(category='DAQ',
            description='Run Optogenetic Protocol',
            task_description='Running Optogenetic Protocol')
    def run_optogenetic_protocol(self, protocol_params=None):
        self.recording_state_manager.increment_sample_number()
        self.execute(self.current_autopatcher.run_optogenetic_protocol, argument=protocol_params)
    

    @command(category='Patch', description='Add a mouse position to the list of cells to patch')
    def add_cell(self, position):
        #add half the size of the camera image to the position to get the center of the cell
        position = np.array(position)

        position[0] += self.current_autopatcher.calibrated_unit.camera.width / 2
        position[1] += self.current_autopatcher.calibrated_unit.camera.height / 2
        # add the z position of the microscope
        z_scale = self.current_autopatcher.calibrated_unit.config.microscope_units_per_um
        z_pos = self.current_autopatcher.calibrated_unit.microscope.position() / z_scale
        self.info(f'z position of the microscope: {z_pos}')
        print(f'adding cell... {self.is_selecting_cells}')
        if self.is_selecting_cells:
            print('Adding cell at', position, 'to list of cells to patch in pixels')
            stage_pos_pixels = self.current_autopatcher.calibrated_stage.reference_position()
            stage_pos_pixels[0:2] -= position
            # display stage position
            # add the z_pos to the stage position as a third dimension in the np array

            stage_pos_pixels = np.array([stage_pos_pixels[0], stage_pos_pixels[1], z_pos])
            # The list is shared: queue the cell if any pipette may take it
            # (each phase checks again when it starts).
            blocked = {}
            for key, autopatcher in self.autopatchers.items():
                try:
                    autopatcher.check_cell_allowed(stage_pos_pixels)
                except CollisionError as error:
                    blocked[key] = error
            if len(blocked) == len(self.autopatchers):
                self.is_selecting_cells = False
                self.error(f'Cell not queued, no pipette may take it: '
                           f'{blocked.get(self.active_pipette, next(iter(blocked.values())))}')
                return
            if self.active_pipette in blocked:
                self.warning(f'Cell queued, but {self.active_pipette} may not take it right now: '
                             f'{blocked[self.active_pipette]}')
            # get raw currnent stage position in pixels
            stage_pos_plane = self.current_autopatcher.calibrated_stage.position()
            stage_pos_um = np.array([stage_pos_plane[0], stage_pos_plane[1], z_pos])
            print(f'Stage position in pixels: {stage_pos_pixels}')
            print(f'Stage position in um: {stage_pos_um}')



            # print(f'Stage position dimensions: {np.size(stage_pos_pixels)}')
            # print(f'Stage um position: {stage_pos_pixels}')
            #take a 512x512 image centered on the cell
            img = self.current_autopatcher.calibrated_unit.camera.get_16bit_image()
            img = img[int(position[1]-256):int(position[1]+256), int(position[0]-256):int(position[0]+256)]
            if img is None or img.shape != (512, 512):
                raise RuntimeError('Cell too Close to edge!')
            
            img_fluo = None
            if self.config.auto_capture_fluo:
                fluo_slot = int(self.config.lamp)
                current_slot = self.rig_autopatcher.lamp.get_filter()
                did_toggle = current_slot != fluo_slot
                if did_toggle:
                    self.rig_autopatcher.toggle_fluorescence()
                    self._wait_for_filter_slot(fluo_slot)
                try:
                    img_fluo = self.current_autopatcher.calibrated_unit.camera.get_16bit_image()
                    img_fluo = img_fluo[int(position[1]-256):int(position[1]+256), int(position[0]-256):int(position[0]+256)]
                    if img_fluo is None or img_fluo.shape != (512, 512):
                        raise RuntimeError('Cell too Close to edge!')
                finally:
                    if did_toggle:
                        self.rig_autopatcher.toggle_fluorescence()
                        if current_slot is not None:
                            self._wait_for_filter_slot(current_slot)

            self.cells_to_patch.append((np.array(stage_pos_pixels), img, stage_pos_um, img_fluo))
            self.is_selecting_cells = False

    def update_camera_cell_list(self):
        """Choose display evidence and project its saved anchors into camera pixels.

        Read one completed phase snapshot. Model, calibrated, tracked, and
        confirmed tip coordinates remain distinct until presentation selection.
        """
        self.pipette_controller.display_positions = None
        controller = self.current_autopatcher
        warning = self.warning
        unit, stage = controller.calibrated_unit, controller.calibrated_stage
        unit.camera.cell_list = []
        if not stage.calibrated or getattr(stage, 'must_be_recalibrated', False):
            return None
        try:
            stage_pixels = np.asarray(stage.reference_position(), dtype=float)
            if not np.isfinite(stage_pixels).all():
                return None
            owner = controller.alignment_phase
            snapshot = None if owner is None else owner.alignment_snapshot
            snapshot = snapshot or {}
            reference = snapshot.get('cell_reference')
            source = snapshot.get('source_positions', {})
            stage_anchor = source.get('stage_xy')
            if stage_anchor is None and snapshot.get('stage_position') is not None:
                stage_anchor = np.asarray(snapshot['stage_position'])[:2]
            pipette_anchor = source.get('pipette_xyz')
            if pipette_anchor is None:
                pipette_anchor = snapshot.get('manipulator_position')
            evidence = {}
            if snapshot.get('accepted_cell') is not None:
                evidence['cell'] = snapshot['accepted_cell']
            cell = snapshot.get('cell_detection')
            if cell is not None and not snapshot.get('stale', True):
                evidence['cell'] = dict(xy=np.asarray(cell)[:2], stage_xy=stage_anchor)
            # Scan prefers confirmation, then its saved best sample, then calibration.
            # Descent can use a tracked trajectory; other frames use detection.
            tip = None
            if owner is not None and snapshot.get('operation') == owner.scan:
                tip = snapshot.get('confirmed_tip_xy')
                saved_tip = snapshot.get('saved_tip_evidence')
                if tip is None and saved_tip is not None:
                    tip = saved_tip['xy']
                    stage_anchor = saved_tip['stage_xy']
                    pipette_anchor = saved_tip['pipette_xyz']
                if tip is None:
                    tip = snapshot.get('calibrated_tip_xy')
            elif (owner is not None and snapshot.get('operation') == owner.spear
                  and snapshot.get('spear_start_z') is not None):
                tip = snapshot.get('tracked_tip_xy')
                if tip is None:
                    tip = snapshot.get('calibrated_tip_xy')
            if tip is None and not snapshot.get('stale', True):
                tip = snapshot.get('detected_tip_xy')
            if tip is not None:
                evidence['pipette'] = dict(xy=tip, stage_xy=stage_anchor, pipette_xyz=pipette_anchor)
            if getattr(self, '_display_owner', None) is not owner:
                self._display_owner, self._display_errors = owner, set()
            if not hasattr(self, '_display_errors'):
                self._display_errors = set()
            captured_at, markers, pipette_shown = time.monotonic(), [], False
            selected = [(cell, (stage_pixels - cell)[:2].copy()) for cell, _, _, _ in tuple(self.cells_to_patch)]
            for key in ('cell', 'pipette', 'fallback'):
                name, marker = ('pipette' if key == 'fallback' else key), evidence.get(key)
                if ((marker is None and key != 'fallback') or (name == 'pipette' and pipette_shown)
                        or (name == 'cell' and not any(cell is reference for cell, _ in selected))):
                    continue
                try:
                    if marker is None:
                        if not unit.calibrated:
                            continue
                        needs_offset_refresh = getattr(unit, 'must_be_recalibrated', False)
                        trusted_anchor = getattr(unit, '_trusted_tip_reference', None)
                        if needs_offset_refresh and trusted_anchor is None:
                            continue
                        homes = np.asarray([controller.home_position, controller.home_stage_position], dtype=float)
                        if homes.shape != (2, 3) or not np.isfinite(homes).all():
                            continue
                        anchor = trusted_anchor if needs_offset_refresh else (getattr(unit, '_tip_reference', None)
                                  or getattr(unit, '_trusted_tip_reference', None)
                                  or (np.array([unit.camera.width / 2., unit.camera.height / 2.]), homes[0], homes[1][:2]))
                        point = unit.reference_position(anchor=anchor)[:2]
                        point = np.asarray(point, dtype=float).copy()
                    else:
                        point, anchor = np.asarray(marker['xy'], dtype=float).copy(), np.asarray(marker['stage_xy'], dtype=float)
                        if (point.shape != (2,) or anchor.shape != (2,)
                                or not np.isfinite(point).all() or not np.isfinite(anchor).all()):
                            raise ValueError('Marker needs finite image and stage XY coordinates')
                        point += stage.um_to_pixels_relative(stage.position() - anchor)[:2]
                        if name == 'pipette':
                            anchor = np.asarray(marker['pipette_xyz'], dtype=float)
                            if anchor.shape != (3,) or not np.isfinite(anchor).all():
                                raise ValueError('Pipette marker needs finite XYZ coordinates')
                            point += unit.um_to_pixels_relative(unit.position() - anchor)[:2]
                    if point is None:
                        continue
                    direction = None
                    if name == 'pipette':
                        direction = np.asarray(unit.M, dtype=float)[:2, 0].copy()
                        length = np.linalg.norm(direction)
                        if direction.shape != (2,) or not np.isfinite(direction).all() or length == 0:
                            raise ValueError('Pipette marker needs a calibrated direction')
                        if not np.isfinite(length):
                            if point.shape != (2,) or not np.isfinite(point).all():
                                raise ValueError('Marker position is unavailable')
                            pipette_shown = True
                            continue
                        direction /= length
                    if point.shape != (2,) or not np.isfinite(point).all():
                        raise ValueError('Marker position is unavailable')
                    markers.append((name, point, direction))
                    pipette_shown = name == 'pipette'
                except Exception as error:
                    if marker is None:
                        if not isinstance(error, (RuntimeError, ValueError, TypeError, OSError)):
                            raise
                        continue
                    message = f'Could not display {name} detection marker: {error}. Patching continues.'
                    if message not in self._display_errors:
                        self._display_errors.add(message)
                        try:
                            warning(message, extra={'detection_overlay': True})
                        except Exception:
                            pass
            markers = [('selected', point, None) for _, point in selected
                       if point.shape == (2,) and np.isfinite(point).all()] + [
                marker for marker in markers if marker[0] != 'cell'
                or any(cell is reference for cell, _ in selected)]
            self.pipette_controller.display_positions = dict(alignment_active=owner is not None, at=captured_at,
                        image_shape=(unit.camera.height, unit.camera.width), markers=tuple(markers))
        except (RuntimeError, ValueError, TypeError, OSError):
            return None

    @command(category='Test', 
             description='Send movement file to the autopatcher', 
             success_message='Path sent')
    def send_movement_file(self, path):
        self.rig_autopatcher.test_movement(path)
            # Append a tuple of (coordinates, image)
        self.info(f'Movement file path set to {path}')

    @command(category='Patch',
                description='emit the states to logger that are being attempted in manual mode',
                success_message='state emitted')
    def state_emitter(self,state):
        self.execute(self.current_autopatcher.state_emitter, argument=(state))
                
    @blocking_command(category='Patch', description='Move to cell and patch it',
                      task_description='Moving to cell and patching it')
    def patch(self) -> None:
        self._record_state_press("patch")
        entry = self._require_cell(claim=True)
        if entry is None:
            return

        stage_coords, img, stage_coords_um, img_fluo = entry

        # Allocate a fresh sample index and persist metadata before protocols run
        self.recording_state_manager.increment_sample_number()
        index = self.recording_state_manager.sample_number
        voltage_hold, current_hold = self._protocol_holding_parameters()
        self.ephys_logger.save_cell_metadata(
            index,
            stage_coords_um,
            img,
            image_fluo=img_fluo,
            voltage_hold=voltage_hold,
            current_hold=current_hold,
        )

        success = self.execute(
            self.current_autopatcher.patch,
            argument=(stage_coords, img, stage_coords_um)
        )
        time.sleep(2)
        if success and not self.current_autopatcher.config.auto_clean_pipette:
            # Remove the cell from the list after patching if using the default protocol
            self.info("Patch command completed successfully, but auto escape not enabled; leaving cell in of queue for manual follow-up.")
        elif not success and self.current_autopatcher.config.auto_clean_pipette:
            self.error("Patch command did not complete successfully; cleaning pipette and escaping cell")
            self._remove_current_cell()
        elif not success and not self.current_autopatcher.config.auto_clean_pipette:
             self.error("Patch command did not complete and auto escape not enabled; leaving cell in queue for manual follow-up.")
        else:
            self.info("Patch command completed successfully; escaping cell and cleaning pipette")
            self._remove_current_cell()

    @blocking_command(
        category='Patch',
        description='Attempt gigaseal, break in, and run protocols (optional escape)',
        task_description='Attempting gigaseal, breaking in, running protocols, and optional escape'
    )
    def whole_cell(self) -> None:
        entry = self._require_cell(claim=True)
        if entry is None:
            return

        stage_coords, img, stage_coords_um, img_fluo = entry

        # Allocate a fresh sample index and persist metadata before protocols run
        self.recording_state_manager.increment_sample_number()
        index = self.recording_state_manager.sample_number
        voltage_hold, current_hold = self._protocol_holding_parameters()
        self.ephys_logger.save_cell_metadata(
            index,
            stage_coords_um,
            img,
            image_fluo=img_fluo,
            voltage_hold=voltage_hold,
            current_hold=current_hold,
        )

        success = self.execute(
            self.current_autopatcher.whole_cell,
            argument=(stage_coords, img, stage_coords_um)
        )
        time.sleep(2)
        if success and not self.current_autopatcher.config.auto_clean_pipette:
            self.info("Whole-cell command completed successfully, but auto escape not enabled; leaving cell in queue for manual follow-up.")
        elif not success and self.current_autopatcher.config.auto_clean_pipette:
            self.error("Whole-cell command did not complete successfully; cleaning pipette and escaping cell")
            self._remove_current_cell()
        elif not success and not self.current_autopatcher.config.auto_clean_pipette:
            self.error("Whole-cell command did not complete and auto escape not enabled; leaving cell in queue for manual follow-up.")
        else:
            self.info("Whole-cell command completed successfully; escaping cell and cleaning pipette")
            self._remove_current_cell()

    @blocking_command(category='Patch',
                        description='Locate the cell',
                        task_description='Moving to the cell')
    def locate_cell(self, cell_id=None):
        """Locate the active pipette's cell, or with ``cell_id`` (from the
        Selected Cells window) that cell, which the active pipette then claims."""
        self._record_state_press("locate_cell")
        if cell_id is None:
            entry = self._require_cell(claim=True)
            if entry is None:
                return
        else:
            entry = self._find_cell(cell_id)
            owner = None if entry is None else self.cell_owner(entry)
            if entry is None or owner not in (None, self.active_pipette):
                self.warning("That cell is no longer in the list" if entry is None
                             else f"That cell is claimed by {owner}; remove it or use {owner}")
                self.task_finished.emit(1, None)
                return
            self.cell_claims[self.active_pipette] = entry
        cell, img, pos, img_fluo = entry
        self.recording_state_manager.increment_sample_number()
        self.execute(self.current_autopatcher.locate_cell,
                      argument = (cell, img,pos))
        time.sleep(2)
 
    @blocking_command(category='Patch',
                      description='Approach the cell',
                      task_description='Approaching the cell')
    def approach_cell(self):
        self._record_state_press("approach_cell")
        entry = self._require_cell(claim=True)
        if entry is None:
            return
        cell, img, pos, img_fluo = entry
        self.recording_state_manager.increment_sample_number()
        self.execute(self.current_autopatcher.approach_cell,
                     argument=(cell, img, pos))
        time.sleep(2)

    @blocking_command(category='Stage',
                     description = 'Center the stage on cell',
                      task_description='Centering the stage on cell')
    def center_on_cell(self):
        entry = self._require_cell()
        if entry is None:
            return
        cell, img, pos, img_fluo = entry
        # print( f"patch.py: centering on cell {cell} with image {img.shape}")
        self.execute(self.current_autopatcher.calibrated_stage.center_on_cell,
                      argument = (cell, img,pos))

    @blocking_command(category='Stage',
                     description='Move stage to cell',
                      task_description='Moving stage to cell')
    def move_stage_to_cell(self):
        entry = self._require_cell()
        if entry is None:
            return
        cell, img, pos, img_fluo = entry
        self.execute(self.current_autopatcher.move_stage_to_cell, argument=cell)

    @blocking_command(category='Patch',
                        description='Hunt the cell',
                        task_description='Moving to the cell and detecting it ')
    def hunt_cell(self):
        self._record_state_press("hunt_cell")
        entry = self._require_cell(claim=True)
        if entry is None:
            return
        cell, img, pos, img_fluo = entry
        self.recording_state_manager.increment_sample_number()
        self.execute(self.current_autopatcher.hunt_cell,
                      argument = (cell, img,pos))
        time.sleep(2)

    @blocking_command(category='Patch',
                        description='escape the cell',
                        task_description='Moving away from the cell, cleaning pipette and moving to home space')
    def escape_cell(self):
        self._record_state_press("escape")
        self.execute(self.current_autopatcher.escape)
        time.sleep(2)
        self._remove_current_cell()

    @blocking_command(category='Patch',
                        description='find the pipette',
                        task_description='locating pipette')
    def find_pipette(self):
        self.execute(self.current_autopatcher.find_pipette)
        time.sleep(2)


    @command(category='Patch',
             description='Store the position of the washing bath',
             success_message='Cleaning path position stored')
    def store_cleaning_position(self) -> None:
        self.current_autopatcher.cleaning_bath_position = self.pipette_controller.calibrated_unit.position()
        self.current_autopatcher.calibrated_unit.config.bath_position = tuple(self.current_autopatcher.cleaning_bath_position)
        self.pipette_controller.cleaning_bath_position = self.current_autopatcher.cleaning_bath_position.copy()
        # save calibration to file
        self.pipette_controller.write_calibration()

    @command(category='Patch',
                description='Store the position of the safe space',
                success_message='Safe space position stored')
    def store_safe_position(self) -> None:
        self.current_autopatcher.safe_position = self.pipette_controller.calibrated_unit.position()
        self.current_autopatcher.calibrated_unit.config.safe_position = tuple(self.current_autopatcher.safe_position)
        x,y = self.pipette_controller.calibrated_stage.position()
        z_scale = self.pipette_controller.calibrated_unit.config.microscope_units_per_um
        z = float(self.pipette_controller.calibrated_unit.microscope.position() / z_scale)
        self.current_autopatcher.safe_stage_position = [x,y,z]
        self.current_autopatcher.calibrated_unit.config.safe_position_stage = tuple(self.current_autopatcher.safe_stage_position)
        self._share_positions_with_pipette_interface()
        self.info(f'safe space position stored: {self.current_autopatcher.safe_position} and {self.current_autopatcher.safe_stage_position}')

    @command(category='Patch',
                description='Store the position of the home space',
                success_message='Home position stored')
    def store_home_position(self) -> None:
        # modifying to store the safe position of the and stage as well.
        self.current_autopatcher.home_position = self.pipette_controller.calibrated_unit.position()
        self.current_autopatcher.calibrated_unit.config.home_position = tuple(self.current_autopatcher.home_position)
        x,y = self.pipette_controller.calibrated_stage.position()
        z_scale = self.pipette_controller.calibrated_unit.config.microscope_units_per_um
        z = float(self.pipette_controller.calibrated_unit.microscope.position() / z_scale)
        self.current_autopatcher.home_stage_position = [x,y,z]
        self.current_autopatcher.calibrated_unit.config.home_position_stage = tuple(self.current_autopatcher.home_stage_position)
        self._share_positions_with_pipette_interface()
        self.info(f'safe home position stored: {self.current_autopatcher.home_position} and {self.current_autopatcher.home_stage_position}')

    _POSITION_NAMES = {  # AutoPatcher attribute -> PipetteInterface saved-position name
        "home_position": "home", "home_stage_position": "home_stage",
        "safe_position": "safe", "safe_stage_position": "safe_stage",
        "cleaning_bath_position": "bath", "rinsing_bath_position": "rinse",
    }

    def _share_positions_with_pipette_interface(self):
        """Copy the active AutoPatcher's saved positions to the PipetteInterface
        (which writes them to the calibration file)."""
        for attribute in self._POSITION_NAMES:
            setattr(self.pipette_controller, attribute, getattr(self.current_autopatcher, attribute))

    @command(category='Patch',
                description='Store the position of the home and safe spaces',
                success_message='Home position stored')
    def store_calibration_positions(self) -> None:
        # modifying to store the safe position of the and stage as well.
        self.current_autopatcher.home_position = self.pipette_controller.calibrated_unit.position()
        angle = np.deg2rad(self.current_autopatcher.calibrated_unit.config.pipette_y_rotation)
        delta = float(self.current_autopatcher.calibrated_unit.config.safe_position_delta_um)
        x_pip, y_pip,z_pip  = self.current_autopatcher.home_position
        self.current_autopatcher.safe_position = np.array(
            [x_pip + delta * np.cos(angle), y_pip, z_pip + delta * np.sin(angle)]
        )
        x,y = self.pipette_controller.calibrated_stage.position()
        z_scale = self.pipette_controller.calibrated_unit.config.microscope_units_per_um
        z = float(self.pipette_controller.calibrated_unit.microscope.position() / z_scale)
        self.current_autopatcher.home_stage_position = [x,y,z]
        self.current_autopatcher.safe_stage_position = self.current_autopatcher.home_stage_position
        # save all positions to the config
        self.current_autopatcher.calibrated_unit.config.home_position = tuple(self.current_autopatcher.home_position)
        self.current_autopatcher.calibrated_unit.config.safe_position = tuple(self.current_autopatcher.safe_position)
        self.current_autopatcher.calibrated_unit.config.home_position_stage = tuple(self.current_autopatcher.home_stage_position)
        self.current_autopatcher.calibrated_unit.config.safe_position_stage = tuple(self.current_autopatcher.safe_stage_position)
        self.info(f'safe home position stored: {self.current_autopatcher.home_position} and {self.current_autopatcher.home_stage_position}')
        self.info(f'safe space position stored: {self.current_autopatcher.safe_position} and {self.current_autopatcher.safe_stage_position}')
        # send all positions to the pipette controller
        self.pipette_controller.home_position = self.current_autopatcher.home_position
        self.pipette_controller.safe_position = self.current_autopatcher.safe_position
        self.pipette_controller.home_stage_position = self.current_autopatcher.home_stage_position
        self.pipette_controller.safe_stage_position = self.current_autopatcher.safe_stage_position
        self.pipette_controller.cleaning_bath_position = self.current_autopatcher.cleaning_bath_position
        self.pipette_controller.write_calibration()
    

    @command(category='Patch',
             description='Read calibration and saved positions from file',
             success_message='Calibration and saved positions loaded')
    def read_calibration(self, config_filename='calibration.pickle') -> None:
        loaded = self.pipette_controller.read_calibration(config_filename)
        # Every pipette in the file gets its own positions.
        for pipette_key in loaded:
            autopatcher = self.autopatchers[pipette_key]
            positions = self.pipette_controller.saved_positions(pipette_key)
            for attribute, name in self._POSITION_NAMES.items():
                value = positions[name]
                setattr(autopatcher, attribute, None if value is None else np.array(value, dtype=float))
            config = autopatcher.calibrated_unit.config  # this pipette's view
            config.home_position = tuple(autopatcher.home_position)
            config.safe_position = tuple(autopatcher.safe_position)
            config.home_position_stage = tuple(autopatcher.home_stage_position)
            config.safe_position_stage = tuple(autopatcher.safe_stage_position)
            config.bath_position = (tuple(autopatcher.cleaning_bath_position)
                                    if autopatcher.cleaning_bath_position is not None
                                    else (0.0, 0.0, 0.0))
            self.info(f'{pipette_key} calibration values read from file: home {autopatcher.home_position}, '
                      f'safe {autopatcher.safe_position}, home stage {autopatcher.home_stage_position}, '
                      f'safe stage {autopatcher.safe_stage_position}, bath {autopatcher.cleaning_bath_position}')


    @command(category='Patch',
             description='Store the position of the rinsing bath',
             success_message='Rinsing bath position stored')
    def store_rinsing_position(self) -> None:
        self.current_autopatcher.rinsing_bath_position = self.pipette_controller.calibrated_unit.position()
        self._share_positions_with_pipette_interface()

    @command(category='Patch',
             description='clear all stored positions',
                success_message='All positions cleared')
    def clear_positions(self) -> None:
        self.current_autopatcher.cleaning_bath_position = None
        self.current_autopatcher.rinsing_bath_position = None
        self.current_autopatcher.home_position = None
        self.current_autopatcher.safe_position = None
        self.current_autopatcher.home_stage_position = None
        self.current_autopatcher.safe_stage_position = None
        # set tuple to None in the config
        self.current_autopatcher.calibrated_unit.config.home_position = (0., 0., 0.)
        self.current_autopatcher.calibrated_unit.config.safe_position = (0., 0., 0.)
        self.current_autopatcher.calibrated_unit.config.home_position_stage = (0., 0., 0.)
        self.current_autopatcher.calibrated_unit.config.safe_position_stage = (0., 0., 0.)
        self.current_autopatcher.calibrated_unit.config.bath_position = (0., 0., 0.)
        # self.current_autopatcher.calibrated_unit.config.rinsing_bath_position = None    
        self._share_positions_with_pipette_interface()
        self.info(f'All positions cleared for {self.active_pipette}')


    @blocking_command(category='Patch',
                      description='Clean the pipette (wash and rinse)',
                      task_description='Cleaning the pipette')
    def clean_pipette(self):
        self.execute(self.current_autopatcher.clean_pipette)

    @blocking_command(category='Patch',
                      description= 'Move to safe space',
                      task_description='Moving to safe space')
    def move_to_safe_space(self):
        self.execute(self.current_autopatcher.move_to_safe_space)

    @blocking_command(category='Patch',
                        description='Move to home position',
                        task_description='Moving to home position')
    def move_to_home_space(self):
        self.execute(self.current_autopatcher.move_to_home_space)

    @blocking_command(category='Testing',
                      description='Test Pipette Planar Drift',
                      task_description='Testing pipette planar drift during Z movement')
    def test_pipette_planar_drift(self):
        self.execute(self.current_autopatcher.test_pipette_planar_drift,
                     argument=self.pipette_controller.folder_path)

    @blocking_command(category='Testing',
                      description='Test Z-Stage Movement',
                      task_description='Cycling microscope Z: cell plane <-> calibration height, then reaching the cell plane from both directions')
    def test_z_stage_movement(self):
        # Same lift Calibrate Stage does after calibrating (calibration_lift_um), in
        # controller units: up to the calibration height and the same distance below.
        lift_units = self.pipette_controller.calibration_lift_units()
        self.execute(self.current_autopatcher.test_z_stage_movement,
                     argument=dict(output_dir=self.pipette_controller.folder_path,
                                   lift_um=-lift_units, drop_um=lift_units))

    @blocking_command(category='Testing',
                      description='Follow Stage Z',
                      task_description='Random small microscope Z moves with the pipette following')
    def test_follow_stage_z(self):
        # Start 150-300 um (true) above the cell plane with the pipette tip in focus.
        self.execute(self.current_autopatcher.test_follow_stage_z,
                     argument=dict(output_dir=self.pipette_controller.folder_path))

    @blocking_command(category='Testing',
                      description='Test Pipette Z Drift',
                      task_description='Cycling the pipette Z: focus <-> 250 um up, then reaching focus from both directions (100 um down)')
    def test_pipette_z_drift(self):
        # Start 50-1000 um (true) above the cell plane with the pipette tip in focus; it only moves up.
        self.execute(self.current_autopatcher.test_pipette_z_drift,
                     argument=dict(output_dir=self.pipette_controller.folder_path))

    @blocking_command(category='Testing',
                      description='Test Z-Backlash',
                      task_description='Microscope Z: cell plane up to -100 um then down to +100 um in 10 um steps')
    def test_z_backlash(self):
        # True um, negative = up; only the microscope moves.
        self.execute(self.current_autopatcher.test_z_backlash,
                     argument=dict(output_dir=self.pipette_controller.folder_path))

    @blocking_command(category='Patch',
                        description='Move the group down',
                        task_description='Moving the group down')
    def move_group_down(self):
        self.execute(self.current_autopatcher.move_group_down)

    @blocking_command(category='Patch',
                        description='Move the group up',
                        task_description='Moving the group up')
    def move_group_up(self):
        self.execute(self.current_autopatcher.move_group_up)

    @blocking_command(category='Patch',
                      description='Move the group in x direction',
                      task_description='Moving the group in x direction')
    def move_group_in_x(self):
        self.execute(self.current_autopatcher.move_group_in_x)

    @blocking_command(category='Patch',
                      description='Move the group in y direction',
                        task_description='Moving the group in y direction')
    def move_group_in_y(self):
        self.execute(self.current_autopatcher.move_group_in_y)

    @blocking_command(category='Patch',
                      description='Move the pipette up',
                      task_description='Moving the pipette up')
    def move_pipette_up(self):
        self.execute(self.current_autopatcher.move_pipette_up)

    @blocking_command(category='Patch',
                      description='Sequential patching and cleaning for multiple cells',
                      task_description='Sequential patch clamping')
    def sequential_patching(self):
        self.execute(self.current_autopatcher.sequential_patching)

    @blocking_command(category='Patch',
                      description='Moving down the calibrated manipulator to detect the contact point with the coverslip',
                      task_description='Contact detection')
    def contact_detection(self):
        # TODO: Figure out what this should link to
        self.execute(self.current_autopatcher.contact_detection)

    def set_pressure_near(self) -> None:
        '''puts the pipette under positive pressure to prevent blockages
        '''
        self.current_autopatcher.pressure.set_pressure(self.config.pressure_near)

    @blocking_command(category='Lamp', 
             description='Open or close the shutter',
             task_description='Toggling the shutter')
    def toggle_shutter(self):
        self.execute(self.rig_autopatcher.toggle_shutter)

    @blocking_command(category='Lamp', description='Toggle between fluorescence and filterless',
             task_description='Toggling fluorescence')
    def toggle_fluorescence(self):
        self.execute(self.rig_autopatcher.toggle_fluorescence)
    @blocking_command(category='Lamp', 
             description='Move filter cube one slot left',
             task_description='Moving filter cube left')
    def move_cube_left(self):
        self.execute(self.rig_autopatcher.move_cube_left)

    @blocking_command(category='Lamp', description='Move filter cube one slot right',
             task_description='Moving filter cube right')
    def move_cube_right(self):
       self.execute(self.rig_autopatcher.move_cube_right)

    @blocking_command(category='Laser',
                      description='Toggle laser output',
                      task_description='Toggling laser output')
    def toggle_laser_output(self):
        self.execute(self.rig_autopatcher.toggle_laser_output)

    @blocking_command(category='Laser',
                      description='Step wavelength down',
                      task_description='Stepping wavelength down')
    def wavelength_down(self):
        self.execute(self.rig_autopatcher.wavelength_down)

    @blocking_command(category='Laser',
                      description='Step wavelength up',
                      task_description='Stepping wavelength up')
    def wavelength_up(self):
        self.execute(self.rig_autopatcher.wavelength_up)
