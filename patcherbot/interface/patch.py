# coding=utf-8
'''
Control of automatic patch clamp algorithm
'''
import numpy as np
from concurrent.futures import ThreadPoolExecutor

from patcherbot.interface import TaskInterface, command, blocking_command
from patcherbot.controller import AutoPatcher
from patcherbot.utils import EPhysLogger, RecordingStateManager
from patcherbot.utils.pipette_keys import pipette_key_for
from patcherbot.devices.pressurecontroller.BasePressureController import PressureController
from patcherbot.devices.amplifier.amplifier import Amplifier
from patcherbot.interface.pipettes import PipetteInterface
from patcherbot.devices.amplifier.DAQ import DAQ, PipetteDAQView
from patcherbot.devices.lamp import Lamp
from patcherbot.configs.PatchConfig import PatchConfig
from patcherbot.configs.ExperimentBookConfig import ExperimentBookConfig
from patcherbot.configs.ProtocolConfig import ProtocolConfig
from PyQt5 import QtCore
import time

__all__ = ['AutoPatchInterface']

class AutoPatchInterface(TaskInterface):
    '''
    A class to run automatic patch-clamp
    '''
    state_press_tally_changed = QtCore.pyqtSignal(object)
    origin_saved = QtCore.pyqtSignal(object, object)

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
        self.amplifiers = amplifier if isinstance(amplifier, dict) else {pipette_key_for(0): amplifier}
        self.amplifier = next(iter(self.amplifiers.values()))
        self.daq = daq
        self.pressures = pressure if isinstance(pressure, dict) else {pipette_key_for(0): pressure}
        self.pressure = next(iter(self.pressures.values()))
        self.pipette_controller = pipette_interface
        self.recording_state_manager = recording_state_manager
        self.lamp = lamp
        self.laser = laser
        self.ephys_logger = EPhysLogger(recording_state_manager=self.recording_state_manager, ephys_filename="CellMetadata")
        # One DAQ for the whole rig; each pipette gets a view onto it (no copies).
        self.protocol_daQs = {}
        self.autopatchers = {}
        for key, calibrated_unit in self.pipette_controller.calibrated_units.items():
            pipette_amplifier = self._device_for_pipette(self.amplifiers, key)
            pipette_pressure = self._device_for_pipette(self.pressures, key)
            protocol_daq = PipetteDAQView(daq, self._daq_key_for_pipette(daq, key))
            self.protocol_daQs[key] = protocol_daq
            self.autopatchers[key] = AutoPatcher(
                pipette_amplifier,
                protocol_daq,
                pipette_pressure,
                calibrated_unit,
                calibrated_unit.microscope,
                calibrated_stage=self.pipette_controller.calibrated_stage,
                lamp=self.lamp,
                laser=self.laser,
                config=self.config,
                protocol_config=self.protocol_config,
            )
        self.current_autopatcher = next(iter(self.autopatchers.values()))
        self.protocol_selections = {
            pipette_key: {
                protocol_name: bool(getattr(self.protocol_config, protocol_name))
                for protocol_name in self._PROTOCOL_RUNNERS
            }
            for pipette_key in self.autopatchers
        }

        self.is_selecting_cells = False
        self.is_selecting_corners = False
        self.cells_to_patch = []
        self.origins = {"x": None, "y": None}
        self.movement_file_path = ''

    # Protocol selection names, in run order -> AutoPatcher prepare_/finish_ suffix
    _PROTOCOL_RUNNERS = {
        "voltage_protocol": "voltage_protocol",
        "current_protocol": "current_protocol",
        "voltage_sweep_protocol": "voltage_sweep_protocol",
        "holding_protocol": "holding_protocol",
        "opto_random_wavelength_protocol": "optogenetic_protocol",
        "opto_random_power_protocol": "optogenetic_protocol",
    }

    def _daq_key_for_pipette(self, daq, pipette_key):
        """Match a pipette to its DAQ channel set.

        The rig builder gives the DAQ the same pipette keys, so this is
        normally ``pipette_key``. A DAQ wired for fewer pipettes than were
        selected shares its first channel set.
        """
        if pipette_key in daq.channel_map:
            return pipette_key
        shared = daq.primary_pipette_key
        self.warning(f"DAQ has no channels for {pipette_key}; it will share {shared}'s channels")
        return shared

    @staticmethod
    def _device_for_pipette(devices, key):
        """The device for pipette ``key``; a single device serves every pipette.

        A device that serves several pipettes through separate parts (e.g. a
        MultiClampAmplifier with one channel per headstage) provides
        ``for_pipette(key)``, which returns this pipette's part.
        """
        if key in devices:
            device = devices[key]
        elif len(devices) == 1:
            device = next(iter(devices.values()))
        else:
            raise KeyError(f"No device configured for {key}; available: {list(devices)}")
        for_pipette = getattr(device, "for_pipette", None)
        return for_pipette(key) if callable(for_pipette) else device

    def set_protocol_selection(self, pipette_key, protocol_name, selected):
        self.protocol_selections[pipette_key][protocol_name] = bool(selected)

    @staticmethod
    def _opto_params(protocol_name, config):
        if protocol_name == "opto_random_wavelength_protocol":
            opto_params = {
                "randomize_target": "wavelength",
                "wavelengths": ["red", "green", "cyan", "uv", "blue", "infrared"],
                "powers": [float(config.opto_wavelength_power)],
            }
        else:
            opto_params = {
                "randomize_target": "power",
                "wavelengths": [config.opto_power_wavelength],
                "powers": list(range(0, 101, 20)),
            }
        opto_params.update({
            "stabilize_time": float(config.opto_stabilize_time),
            "off_time": float(config.opto_off_time),
            "on_time": float(config.opto_on_time),
            "replicates": int(config.opto_replicates),
            "randomize": True,
        })
        return opto_params

    def _prepare_protocol(self, pipette_key, protocol_name):
        """Amplifier setup for one pipette; returns its DAQ steps."""
        autopatcher = self.autopatchers[pipette_key]
        runner = self._PROTOCOL_RUNNERS[protocol_name]
        if protocol_name == "current_protocol":
            autopatcher.iholding = autopatcher.getHolding()
        if runner == "optogenetic_protocol":
            return autopatcher.prepare_optogenetic_protocol(
                self._opto_params(protocol_name, autopatcher.protocol_config))
        return getattr(autopatcher, f"prepare_{runner}")()

    def _finish_protocol(self, pipette_key, protocol_name):
        runner = self._PROTOCOL_RUNNERS[protocol_name]
        getattr(self.autopatchers[pipette_key], f"finish_{runner}")()

    def _merge_protocol_steps(self, protocol_name, steps_by_pipette):
        """One list of DAQ steps for all pipettes.

        Settings come from the shared protocol config, so the pipettes should
        agree; if not, the first pipette's settings are used. Opto sequences
        are randomized per pipette, but the laser is shared, so the first
        pipette's sequence drives one stimulus run recorded on every pipette.
        """
        reference_key, reference = next(iter(steps_by_pipette.items()))
        methods = [method for method, _ in reference]
        for pipette_key, steps in steps_by_pipette.items():
            if [method for method, _ in steps] != methods:
                raise ValueError(
                    f"{protocol_name}: {pipette_key} needs different DAQ steps than {reference_key}"
                )
            if self._PROTOCOL_RUNNERS[protocol_name] != "optogenetic_protocol" and steps != reference:
                self.warning(f"{protocol_name}: {pipette_key} settings differ from {reference_key}; "
                             f"using {reference_key}'s for the shared acquisition")
        return reference

    def _run_amplifier_workers(self, selected, operation):
        """Run separate headstages in parallel, sharing a channel sequentially.

        MultiClamp's existing DLL lock protects each channel-selection/call;
        settling waits for different headstages can overlap.

        Returns ``({key: result}, {key: exception})`` for the pipettes that
        succeeded / failed; one failure doesn't stop the others.
        """
        groups = {}
        for key in selected:
            amplifier = self.autopatchers[key].amplifier
            groups.setdefault(id(amplifier), []).append(key)
        if not groups:
            return {}, {}

        def run_group(keys):
            outcome = {}
            for key in keys:
                try:
                    outcome[key] = (True, operation(key))
                except Exception as exc:
                    outcome[key] = (False, exc)
            return outcome

        outcomes = {}
        with ThreadPoolExecutor(max_workers=len(groups)) as executor:
            for group_outcome in executor.map(run_group, groups.values()):
                outcomes.update(group_outcome)
        results = {key: outcomes[key][1] for key in selected if outcomes[key][0]}
        errors = {key: outcomes[key][1] for key in selected if not outcomes[key][0]}
        return results, errors

    def _run_protocol_matrix(self, task_controller):
        """Run each selected protocol for all its pipettes at once:
        prepare their amplifiers, ONE DAQ acquisition per step covering
        all of them, then finish without overlapping shared amplifier calls."""
        for protocol_name in self._PROTOCOL_RUNNERS:
            task_controller.abort_if_requested()
            task_controller.success_if_requested()
            selected = [
                pipette_key for pipette_key, selections in self.protocol_selections.items()
                if selections.get(protocol_name, False)
            ]
            if not selected:
                continue

            prepared, prepare_errors = self._run_amplifier_workers(
                selected, lambda key: self._prepare_protocol(key, protocol_name))
            try:
                if prepare_errors:
                    key, error = next(iter(prepare_errors.items()))
                    raise RuntimeError(f"{protocol_name}: amplifier setup failed for {key}") from error
                steps = self._merge_protocol_steps(protocol_name, prepared)
                daq_keys = list(dict.fromkeys(
                    self.protocol_daQs[key].pipette_key for key in selected))
                for index, (method_name, kwargs) in enumerate(steps):
                    if index:
                        time.sleep(0.25)
                    getattr(self.daq, method_name)(pipettes=daq_keys, **kwargs)
            finally:
                # Every selected pipette is cleaned up, including one whose
                # setup failed partway (it may already be in the protocol's mode).
                _, finish_errors = self._run_amplifier_workers(
                    selected, lambda key: self._finish_protocol(key, protocol_name))
                for key, error in finish_errors.items():
                    self.error(f"{protocol_name}: amplifier cleanup failed for {key}: {error}")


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
        self.execute(self.current_autopatcher.save_origin, argument=capture)

    def accept_origin(self, record):
        """Commit a successful save after the GUI confirms its experiment."""
        self.origins = dict(record["origins_um"])

    def _record_state_press(self, state):
        counts = self.recording_state_manager.increment_state_press(state)
        self.state_press_tally_changed.emit(counts)
        return counts

    def _microscope_z_um(self) -> float:
        """
        Retrieve the current microscope Z position in micrometers.

        Returns:
            float: Current Z position.
        """
        return float(self.pipette_controller.calibrated_unit.microscope.position())

    def _protocol_holding_parameters(self):
        """
        Extract holding voltage and current parameters from protocol configuration.

        Returns:
            tuple: (voltage_hold, current_hold) values.
        """
        protocol_config = self.autopatcher.protocol_config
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
        """
        Wait until the lamp filter reaches a target slot or timeout occurs.

        Args:
            target_slot (object): Desired filter slot.
            timeout_s (float, optional): Maximum wait time in seconds.
            poll_interval_s (float, optional): Polling interval in seconds.
        """
        if target_slot is None:
            return
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            current_slot = self.autopatcher.lamp.get_filter()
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
        self.execute(self.autopatcher.break_in)

    @blocking_command(category='Patch', description='GigaSeal the cell',
                      task_description='GigaSealing the cell')
    def gigaseal(self):
        self._record_state_press("gigaseal")
        self.recording_state_manager.increment_sample_number()
        self.execute(self.autopatcher.gigaseal)

    def start_selecting_cells(self):
        """Enable cell selection mode for adding cells to the patch queue."""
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
        self.execute(self.autopatcher.scan_area)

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
        for phase in (self.current_autopatcher.approach_cell_phase,
                      self.current_autopatcher.hunt_cell_phase):
            phase.invalidate_cell_reference(cell)

    def remove_last_cell(self):
        """Remove the most recently added cell from the patch queue."""
        if self.cells_to_patch:
            last_cell = self.cells_to_patch[-1]
            self._invalidate_cell_reference(last_cell[0])
            self.info(
                f"removing last cell {last_cell}... {self.is_selecting_cells}, at {self.cells_to_patch}"
            )
            self.cells_to_patch = self.cells_to_patch[:-1]
            self.update_camera_cell_list()
        else:
            self.info("remove_last_cell called but there are no cells to remove")


    def _remove_first_cell(self) -> None:
        """Remove the first queued cell after escape or automatic cleanup."""
        if self.cells_to_patch:
            first_cell = self.cells_to_patch[0]
            self._invalidate_cell_reference(first_cell[0])
            self.info(f"Removing first queued cell {first_cell}")
            self.cells_to_patch = self.cells_to_patch[1:]
            self.update_camera_cell_list()
        else:
            self.info("_remove_first_cell called but there are no cells to remove")

    @blocking_command(category='Cell Sorter',
            description='Move the cell sorter to a cell',
            task_description='Move the cell sorter to a cell')
    def move_cellsorter_to_cell(self):
        """Move the cell sorter to the first cell in the queue."""
        #grab cell from list
        cellx = self.cells_to_patch[0][0][0]
        celly = self.cells_to_patch[0][0][1]
        cellz = self.pipette_controller.calibrated_unit.microscope.floor_Z

        #move cell sorter to cell
        self.execute(self.pipette_controller.calibrated_cellsorter.center_cellsorter_on_point, argument=[cellx, celly, cellz])

    @command(category='Cell Sorter',
            description='Turn cell sorter LED on')
    def cell_sorter_led_on(self):
        """Turn on the cell sorter LED."""
        self.pipette_controller.calibrated_cellsorter.set_led_status(True, ring=1)

    @command(category='Cell Sorter',
            description='Turn cell sorter LED off')
    def cell_sorter_led_off(self):
        """Turn off the cell sorter LED."""
        self.pipette_controller.calibrated_cellsorter.set_led_status(False, ring=1)

    @blocking_command(category='DAQ',
            description='Run Protocols on the Cell',
            task_description='Run Protocols on the Cell')
    def run_protocols(self):
        """Execute electrophysiology protocols on the selected cell and log metadata."""
        self.recording_state_manager.increment_sample_number()
        index = self.recording_state_manager.sample_number
        if self.cells_to_patch:
            stage_coords, img, stage_coords_um, img_fluo = self.cells_to_patch[0]
            voltage_hold, current_hold = self._protocol_holding_parameters()
            self.ephys_logger.save_cell_metadata(
                index,
                stage_coords_um,
                img,
                image_fluo=img_fluo,
                voltage_hold=voltage_hold,
                current_hold=current_hold,
            )
        self.execute(
            self.current_autopatcher.run_protocol_matrix,
            argument=self._run_protocol_matrix,
        )

    @blocking_command(category='DAQ',
            description='Run Optogenetic Protocol',
            task_description='Running Optogenetic Protocol')
    def run_optogenetic_protocol(self, protocol_params=None):
        """
        Execute an optogenetic stimulation protocol.

        Args:
            protocol_params (object, optional): Parameters for the protocol.
        """
        self.recording_state_manager.increment_sample_number()
        self.execute(self.autopatcher.run_optogenetic_protocol, argument=protocol_params)
    

    @command(category='Patch', description='Add a mouse position to the list of cells to patch')
    def add_cell(self, position):
        """
        Add a selected cell position and associated image data to the patch queue.

        Args:
            position (array-like): Mouse click position in image coordinates.

        Raises:
            RuntimeError: If the extracted image is invalid or near image boundaries.
        """
        #add half the size of the camera image to the position to get the center of the cell
        position = np.array(position)

        position[0] += self.autopatcher.calibrated_unit.camera.width / 2
        position[1] += self.autopatcher.calibrated_unit.camera.height / 2
        # add the z position of the microscope
        z_scale = self.autopatcher.calibrated_unit.config.microscope_units_per_um
        z_pos = self.autopatcher.calibrated_unit.microscope.position() / z_scale
        self.info(f'z position of the microscope: {z_pos}')
        print(f'adding cell... {self.is_selecting_cells}')
        if self.is_selecting_cells:
            self.info(f'Adding cell at {position} to list of cells to patch in pixels')
            stage_pos_pixels = self.autopatcher.calibrated_stage.reference_position()
            stage_pos_pixels[0:2] -= position
            # display stage position
            # add the z_pos to the stage position as a third dimension in the np array

            stage_pos_pixels = np.array([stage_pos_pixels[0], stage_pos_pixels[1], z_pos])
            # get raw currnent stage position in pixels
            stage_pos_plane = self.autopatcher.calibrated_stage.position()
            stage_pos_um = np.array([stage_pos_plane[0], stage_pos_plane[1], z_pos])
            print(f'Stage position in pixels: {stage_pos_pixels}')
            print(f'Stage position in um: {stage_pos_um}')



            # print(f'Stage position dimensions: {np.size(stage_pos_pixels)}')
            # print(f'Stage um position: {stage_pos_pixels}')
            #take a 512x512 image centered on the cell
            img = self.autopatcher.calibrated_unit.camera.get_16bit_image()
            img = img[int(position[1]-256):int(position[1]+256), int(position[0]-256):int(position[0]+256)]
            if img is None or img.shape != (512, 512):
                raise RuntimeError('Cell too Close to edge!')
            
            img_fluo = None
            if self.config.auto_capture_fluo:
                fluo_slot = int(self.config.lamp)
                current_slot = self.autopatcher.lamp.get_filter()
                did_toggle = current_slot != fluo_slot
                if did_toggle:
                    self.autopatcher.toggle_fluorescence()
                    self._wait_for_filter_slot(fluo_slot)
                try:
                    img_fluo = self.autopatcher.calibrated_unit.camera.get_16bit_image()
                    img_fluo = img_fluo[int(position[1]-256):int(position[1]+256), int(position[0]-256):int(position[0]+256)]
                    if img_fluo is None or img_fluo.shape != (512, 512):
                        raise RuntimeError('Cell too Close to edge!')
                finally:
                    if did_toggle:
                        self.autopatcher.toggle_fluorescence()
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
        """
        Send a movement file to the autopatcher for execution.

        Args:
            path (str): Path to the movement file.
        """
        self.autopatcher.test_movement(path)
            # Append a tuple of (coordinates, image)
        self.info(f'Movement file path set to {path}')

    @command(category='Patch',
                description='emit the states to logger that are being attempted in manual mode',
                success_message='state emitted')
    def state_emitter(self,state):
        """
        Emit a patching state for logging in manual mode.

        Args:
            state (object): State identifier or data.
        """
        self.execute(self.autopatcher.state_emitter, argument=(state))
                
    @blocking_command(category='Patch', description='Move to cell and patch it',
                      task_description='Moving to cell and patching it')
    def patch(self) -> None:
        self._record_state_press("patch")
        if not self.cells_to_patch:
            self.warning("No cells queued for patching; skipping patch command")
            return

        stage_coords, img, stage_coords_um, img_fluo = self.cells_to_patch[0]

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
            self.autopatcher.patch,
            argument=(stage_coords, img, stage_coords_um)
        )
        time.sleep(2)
        if success and not self.autopatcher.config.auto_clean_pipette:
            # Remove the cell from the list after patching if using the default protocol
            self.info("Patch command completed successfully, but auto escape not enabled; leaving cell in of queue for manual follow-up.")
        elif not success and self.autopatcher.config.auto_clean_pipette:
            self.error("Patch command did not complete successfully; cleaning pipette and escaping cell")
            self._remove_first_cell()
        elif not success and not self.current_autopatcher.config.auto_clean_pipette:
             self.error("Patch command did not complete and auto escape not enabled; leaving cell in queue for manual follow-up.")
        else:
            self.info("Patch command completed successfully; escaping cell and cleaning pipette")
            self._remove_first_cell()

    @blocking_command(
        category='Patch',
        description='Attempt gigaseal, break in, and run protocols (optional escape)',
        task_description='Attempting gigaseal, breaking in, running protocols, and optional escape'
    )
    def whole_cell(self) -> None:
        """Perform a full whole-cell patch workflow including sealing and protocols."""
        if not self.cells_to_patch:
            self.warning("No cells queued for patching; skipping whole-cell command")
            return

        stage_coords, img, stage_coords_um, img_fluo = self.cells_to_patch[0]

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
            self.autopatcher.whole_cell,
            argument=(stage_coords, img, stage_coords_um)
        )
        time.sleep(2)
        if success and not self.autopatcher.config.auto_clean_pipette:
            self.info("Whole-cell command completed successfully, but auto escape not enabled; leaving cell in queue for manual follow-up.")
        elif not success and self.autopatcher.config.auto_clean_pipette:
            self.error("Whole-cell command did not complete successfully; cleaning pipette and escaping cell")
            self._remove_first_cell()
        elif not success and not self.current_autopatcher.config.auto_clean_pipette:
            self.error("Whole-cell command did not complete and auto escape not enabled; leaving cell in queue for manual follow-up.")
        else:
            self.info("Whole-cell command completed successfully; escaping cell and cleaning pipette")
            self._remove_first_cell()

    @blocking_command(category='Patch',
                        description='Locate the cell',
                        task_description='Moving to the cell')
    def locate_cell(self):
        self._record_state_press("locate_cell")
        cell, img, pos, img_fluo = self.cells_to_patch[0]
        self.recording_state_manager.increment_sample_number()
        self.execute(self.autopatcher.locate_cell,
                      argument = (cell, img, pos))
        time.sleep(2)
 
    @blocking_command(category='Patch',
                      description='Approach the cell',
                      task_description='Approaching the cell')
    def approach_cell(self):
        self._record_state_press("approach_cell")
        cell, img, pos, img_fluo = self.cells_to_patch[0]
        self.recording_state_manager.increment_sample_number()
        self.execute(self.current_autopatcher.approach_cell,
                     argument=(cell, img, pos))
        time.sleep(2)

    @blocking_command(category='Stage',
                     description = 'Center the stage on cell',
                      task_description='Centering the stage on cell')
    def center_on_cell(self):
        """Center the stage on the selected cell."""
        cell, img, pos, img_fluo = self.cells_to_patch[0]
        # print( f"patch.py: centering on cell {cell} with image {img.shape}")
        self.execute(self.autopatcher.calibrated_stage.center_on_cell,
                      argument = (cell, img, pos))

    @blocking_command(category='Stage',
                     description='Move stage to cell',
                      task_description='Moving stage to cell')

    def move_stage_to_cell(self):
        """Move the stage to the selected cell position."""
        if not self.cells_to_patch:
            self.warning("No cells queued for stage move; skipping command")
            return
        cell, img, pos, img_fluo = self.cells_to_patch[0]
        self.execute(self.autopatcher.move_stage_to_cell, argument=cell)

    @blocking_command(category='Stage',
                     description='Move stage to cell',
                      task_description='Moving stage to cell')
    def move_stage_to_cell(self):
        if not self.cells_to_patch:
            self.warning("No cells queued for stage move; skipping command")
            return
        cell, img, pos, img_fluo = self.cells_to_patch[0]
        self.execute(self.autopatcher.move_stage_to_cell, argument=cell)

    @blocking_command(category='Patch',
                        description='Hunt the cell',
                        task_description='Moving to the cell and detecting it ')
    def hunt_cell(self):
        self._record_state_press("hunt_cell")
        cell, img, pos, img_fluo = self.cells_to_patch[0]
        self.recording_state_manager.increment_sample_number()
        self.execute(self.autopatcher.hunt_cell,
                      argument = (cell, img, pos))
        time.sleep(2)
        # self.cells_to_patch = self.cells_to_patch[1:]

    @blocking_command(category='Patch',
                        description='escape the cell',
                        task_description='Moving away from the cell, cleaning pipette and moving to home space')
    def escape_cell(self):
        self._record_state_press("escape")
        self.execute(self.current_autopatcher.escape)
        time.sleep(2)
        self._remove_first_cell()

    @blocking_command(category='Patch',
                        description='find the pipette',
                        task_description='locating pipette')
    def find_pipette(self):
        """Locate the pipette in the system."""
        self.execute(self.autopatcher.find_pipette)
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
        """Store the current position as the safe position."""
        self.autopatcher.safe_position = self.pipette_controller.calibrated_unit.position()
        self.autopatcher.calibrated_unit.config.safe_position = tuple(self.autopatcher.safe_position)
        x,y = self.pipette_controller.calibrated_stage.position()
        z_scale = self.pipette_controller.calibrated_unit.config.microscope_units_per_um
        z = float(self.pipette_controller.calibrated_unit.microscope.position() / z_scale)
        self.autopatcher.safe_stage_position = [x,y,z]
        self.autopatcher.calibrated_stage.config.safe_position_stage = tuple(self.autopatcher.safe_stage_position)
        self.info(f'safe space position stored: {self.autopatcher.safe_position} and {self.autopatcher.safe_stage_position}')

    @command(category='Patch',
                description='Store the position of the home space',
                success_message='Home position stored')
    def store_home_position(self) -> None:
        """Store the current position as the home position."""
        # modifying to store the safe position of the and stage as well.
        self.autopatcher.home_position = self.pipette_controller.calibrated_unit.position()
        self.autopatcher.calibrated_unit.config.home_position = tuple(self.autopatcher.home_position)
        x,y = self.pipette_controller.calibrated_stage.position()
        z_scale = self.pipette_controller.calibrated_unit.config.microscope_units_per_um
        z = float(self.pipette_controller.calibrated_unit.microscope.position() / z_scale)
        self.autopatcher.home_stage_position = [x,y,z]
        self.autopatcher.calibrated_stage.config.home_position_stage = tuple(self.autopatcher.home_stage_position)
        self.info(f'safe home position stored: {self.autopatcher.home_position} and {self.autopatcher.home_stage_position}')


    @command(category='Patch',
                description='Store the position of the home and safe spaces',
                success_message='Home position stored')
    def store_calibration_positions(self) -> None:
        """Compute and store both home and safe positions for calibration."""
        # modifying to store the safe position of the and stage as well.
        self.autopatcher.home_position = self.pipette_controller.calibrated_unit.position()
        angle = np.deg2rad(self.autopatcher.calibrated_unit.config.pipette_y_rotation)
        delta = float(self.autopatcher.calibrated_unit.config.safe_position_delta_um)
        x_pip, y_pip,z_pip  = self.autopatcher.home_position
        self.autopatcher.safe_position = np.array(
            [x_pip + delta * np.cos(angle), y_pip, z_pip + delta * np.sin(angle)]
        )
        x,y = self.pipette_controller.calibrated_stage.position()
        z_scale = self.pipette_controller.calibrated_unit.config.microscope_units_per_um
        z = float(self.pipette_controller.calibrated_unit.microscope.position() / z_scale)
        self.autopatcher.home_stage_position = [x,y,z]
        self.autopatcher.safe_stage_position = self.autopatcher.home_stage_position
        # save all positions to the config
        self.autopatcher.calibrated_unit.config.home_position = tuple(self.autopatcher.home_position)
        self.autopatcher.calibrated_unit.config.safe_position = tuple(self.autopatcher.safe_position)
        self.autopatcher.calibrated_stage.config.home_position_stage = tuple(self.autopatcher.home_stage_position)
        self.autopatcher.calibrated_stage.config.safe_position_stage = tuple(self.autopatcher.safe_stage_position)
        self.info(f'safe home position stored: {self.autopatcher.home_position} and {self.autopatcher.home_stage_position}')
        self.info(f'safe space position stored: {self.autopatcher.safe_position} and {self.autopatcher.safe_stage_position}')
        # send all positions to the pipette controller
        self.pipette_controller.home_position = self.autopatcher.home_position
        self.pipette_controller.safe_position = self.autopatcher.safe_position
        self.pipette_controller.home_stage_position = self.autopatcher.home_stage_position
        self.pipette_controller.safe_stage_position = self.autopatcher.safe_stage_position
        self.pipette_controller.cleaning_bath_position = self.autopatcher.cleaning_bath_position
        self.pipette_controller.write_calibration()
    

    @command(category='Patch',
             description='Read calibration and saved positions from file',
             success_message='Calibration and saved positions loaded')
    def read_calibration(self, config_filename='calibration.pickle') -> None:
        self.pipette_controller.read_calibration(config_filename)
        self.current_autopatcher.home_position = self.pipette_controller.home_position.copy()
        self.current_autopatcher.safe_position = self.pipette_controller.safe_position.copy()
        self.current_autopatcher.home_stage_position = self.pipette_controller.home_stage_position.copy()
        self.current_autopatcher.safe_stage_position = self.pipette_controller.safe_stage_position.copy()
        self.current_autopatcher.cleaning_bath_position = self.pipette_controller.cleaning_bath_position
        self.current_autopatcher.rinsing_bath_position = self.pipette_controller.rinsing_bath_position
        config = self.pipette_controller.calibration_config
        config.home_position = tuple(self.current_autopatcher.home_position)
        config.safe_position = tuple(self.current_autopatcher.safe_position)
        config.home_position_stage = tuple(self.current_autopatcher.home_stage_position)
        config.safe_position_stage = tuple(self.current_autopatcher.safe_stage_position)
        config.bath_position = (tuple(self.current_autopatcher.cleaning_bath_position)
                                if self.current_autopatcher.cleaning_bath_position is not None
                                else (0.0, 0.0, 0.0))
        self.info(f'Calibration values read from file: {self.current_autopatcher.home_position}, {self.current_autopatcher.safe_position}, {self.current_autopatcher.home_stage_position}, {self.current_autopatcher.safe_stage_position}, {self.current_autopatcher.cleaning_bath_position}, {self.current_autopatcher.rinsing_bath_position}')


    @command(category='Patch',
             description='Store the position of the rinsing bath',
             success_message='Rinsing bath position stored')
    def store_rinsing_position(self) -> None:
        """Store the current position as the rinsing bath location."""
        self.autopatcher.rinsing_bath_position = self.pipette_controller.calibrated_unit.position()

    @command(category='Patch',
             description='clear all stored positions',
                success_message='All positions cleared')
    def clear_positions(self) -> None:
        """Clear all stored calibration and position data."""
        self.autopatcher.cleaning_bath_position = None
        self.autopatcher.rinsing_bath_position = None
        self.autopatcher.home_position = None
        self.autopatcher.safe_position = None
        self.autopatcher.home_stage_position = None
        self.autopatcher.safe_stage_position = None
        # set tuple to None in the config
        self.current_autopatcher.calibrated_unit.config.home_position = (0., 0., 0.)
        self.current_autopatcher.calibrated_unit.config.safe_position = (0., 0., 0.)
        self.current_autopatcher.calibrated_stage.config.home_position_stage = (0., 0., 0.)
        self.current_autopatcher.calibrated_stage.config.safe_position_stage = (0., 0., 0.)
        self.current_autopatcher.calibrated_unit.config.bath_position = (0., 0., 0.)
        # self.current_autopatcher.calibrated_unit.config.rinsing_bath_position = None    
        self.info('All positions cleared')


    @blocking_command(category='Patch',
                      description='Clean the pipette (wash and rinse)',
                      task_description='Cleaning the pipette')
    def clean_pipette(self):
        """Perform automated pipette cleaning."""
        self.execute(self.autopatcher.clean_pipette)

    @blocking_command(category='Patch',
                      description= 'Move to safe space',
                      task_description='Moving to safe space')
    def move_to_safe_space(self):
        """Move the system to the predefined safe position."""
        self.execute(self.autopatcher.move_to_safe_space)

    @blocking_command(category='Patch',
                        description='Move to home position',
                        task_description='Moving to home position')
    def move_to_home_space(self):
        """Move the system to the predefined home position."""
        self.execute(self.autopatcher.move_to_home_space)

    @blocking_command(category='Testing',
                      description='Test Pipette Planar Drift',
                      task_description='Testing pipette planar drift during Z movement')
    def test_pipette_planar_drift(self):
        self.execute(self.current_autopatcher.test_pipette_planar_drift,
                     argument=self.pipette_controller.folder_path)

    @blocking_command(category='Patch',
                        description='Move the group down',
                        task_description='Moving the group down')
    def move_group_down(self):
        """Move the manipulator group downward."""
        self.execute(self.autopatcher.move_group_down)

    @blocking_command(category='Patch',
                        description='Move the group up',
                        task_description='Moving the group up')
    def move_group_up(self):
        self.execute(self.autopatcher.move_group_up)

    @blocking_command(category='Patch',
                      description='Move the group in x direction',
                      task_description='Moving the group in x direction')
    def move_group_in_x(self):
        """Move the manipulator group upward."""
        self.execute(self.autopatcher.move_group_in_x)

    @blocking_command(category='Patch',
                      description='Move the group in y direction',
                        task_description='Moving the group in y direction')
    def move_group_in_y(self):
        """Move the manipulator group along the y-axis."""
        self.execute(self.autopatcher.move_group_in_y)

    @blocking_command(category='Patch',
                      description='Move the pipette up',
                      task_description='Moving the pipette up')
    def move_pipette_up(self):
        """Move the pipette upward."""
        self.execute(self.autopatcher.move_pipette_up)

    @blocking_command(category='Patch',
                      description='Sequential patching and cleaning for multiple cells',
                      task_description='Sequential patch clamping')
    def sequential_patching(self):
        """Perform sequential patching and cleaning for multiple cells."""
        self.execute(self.autopatcher.sequential_patching)

    @blocking_command(category='Patch',
                      description='Moving down the calibrated manipulator to detect the contact point with the coverslip',
                      task_description='Contact detection')
    def contact_detection(self):
        """Detect the contact point between the pipette and coverslip."""
        # TODO: Figure out what this should link to
        self.execute(self.autopatcher.contact_detection)

    def set_pressure_near(self) -> None:
        '''Puts the pipette under positive pressure to prevent blockages'''
        self.pressure.set_pressure(self.config.pressure_near)

    @blocking_command(category='Lamp', 
             description='Open or close the shutter',
             task_description='Toggling the shutter')
    def toggle_shutter(self):
        """Toggle the lamp shutter state."""
        self.execute(self.autopatcher.toggle_shutter)

    @blocking_command(category='Lamp', description='Toggle between fluorescence and filterless',
             task_description='Toggling fluorescence')
    def toggle_fluorescence(self):
        """Toggle fluorescence mode on the lamp."""
        self.execute(self.autopatcher.toggle_fluorescence)
    @blocking_command(category='Lamp', 
             description='Move filter cube one slot left',
             task_description='Moving filter cube left')
    def move_cube_left(self):
        """Move the filter cube one position to the left."""
        self.execute(self.autopatcher.move_cube_left)

    @blocking_command(category='Lamp', description='Move filter cube one slot right',
             task_description='Moving filter cube right')
    def move_cube_right(self):
       """Move the filter cube one position to the right."""
       self.execute(self.autopatcher.move_cube_right)

    @blocking_command(category='Laser',
                      description='Toggle laser output',
                      task_description='Toggling laser output')
    def toggle_laser_output(self):
        """Toggle the laser output state."""
        self.execute(self.autopatcher.toggle_laser_output)

    @blocking_command(category='Laser',
                      description='Step wavelength down',
                      task_description='Stepping wavelength down')
    def wavelength_down(self):
        """Decrease the laser wavelength."""
        self.execute(self.autopatcher.wavelength_down)

    @blocking_command(category='Laser',
                      description='Step wavelength up',
                      task_description='Stepping wavelength up')
    def wavelength_up(self):
        """Increase the laser wavelength."""
        self.execute(self.autopatcher.wavelength_up)

    def info(self, msg, *args, **kwargs):
            """Intercept info logs to update the GUI status."""
            self._last_status_msg = str(msg)
            self._last_error_msg = None
            self.last_log_time = time.time()

            super().info(msg, *args, **kwargs)
        
    def error(self, msg, *args, **kwargs):
        """Intercept error logs to update the GUI status."""
        self._last_error_msg = str(msg)
        self._last_log_time = time.time()
        
        super().error(msg, *args, **kwargs)

    def warning(self, msg, *args, **kwargs):
        """Intercept warning logs to update the GUI status."""
        self._last_warning_msg = str(msg)
        self.last_log_time = time.time()

        super().warning(msg, *args, **kwargs)

    @property
    def last_status_msg(self):
        """Returns the newest status message between Interface and Controller."""
        # Get the controller's timestamp safely (defaults to 0 if it doesn't exist)
        ctrl_time = getattr(self.autopatcher, 'last_log_time', 0)
        
        # If the controller logged more recently, return its message
        if ctrl_time > self.last_log_time:
            return getattr(self.autopatcher, '_last_status_msg', "")
            
        # Otherwise, return the interface's message
        return self._last_status_msg

    @property
    def last_error_msg(self):
        """Returns the newest error message between Interface and Controller."""
        ctrl_time = getattr(self.autopatcher, 'last_log_time', 0)
        
        if ctrl_time > self.last_log_time:
            return getattr(self.autopatcher, '_last_error_msg', None)
            
        return self._last_error_msg

    @property
    def last_warning_msg(self):
        """Returns the newest warning message between Interface and Controller."""
        ctrl_time = getattr(self.autopatcher, 'last_log_time', 0)
        
        if ctrl_time > self.last_log_time:
            return getattr(self.autopatcher, '_last_warning_msg', None)
            
        return self._last_error_msg

    @property
    def latest_log_time(self):
        """Returns the newest log time between Interface and Controller."""
        ctrl_time = getattr(self.autopatcher, 'last_log_time', 0)
        
        if ctrl_time > self.last_log_time:
            return getattr(self.autopatcher, 'last_log_time', None)
            
        return self.last_log_time