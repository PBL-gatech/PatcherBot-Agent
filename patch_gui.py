# patch_gui.py
import faulthandler

from patcherbot.utils import FileLogger
faulthandler.enable()
# faulthandler.dump_traceback_later(5)

import sys
import atexit
from PyQt5.QtWidgets import QApplication, QMessageBox
import traceback
from patcherbot.utils.exception_handler import set_global_exception_hook

# Set the global exception hook
set_global_exception_hook()


from patcherbot.utils.log_utils import setup_logging
from patcherbot.utils.RecordingStateManager import RecordingStateManager
from patcherbot.utils.pipette_keys import pipette_label
from patcherbot.interface import AutoPatchInterface
from patcherbot.interface.pipettes import PipetteInterface
from patcherbot.interface.graph import GraphInterface
from patcherbot.gui.graph import EPhysGUI, EPhysGraph, CurrentProtocolGraph, VoltageProtocolGraph, LeakSubtractionGraph, HoldingProtocolGraph, OptogeneticStimProtocolGraph, OptogeneticWavelengthProtocolGraph
from patcherbot.gui.patch import PatchGui
from rig_setup.rig_config import RigConfigError, RigConfigManager
from rig_setup.rig_selector import RigSelectorDialog
from patcherbot.devices.camera.FakeCalCamera import FakeCalCamera
from patcherbot.utils.CameraRecordingSession import CameraRecordingSession
from patcherbot.utils.GraphRecorder import GraphRecorder

setup_logging()  # Log to the standard console as well

def create_protocol_graphs(graph_interface, recording_state_manager):
    return {
        "current": CurrentProtocolGraph(
            graph_interface,
            recording_state_manager,
        ),
        "voltage": VoltageProtocolGraph(
            graph_interface,
            recording_state_manager,
        ),
        "leak_subtraction": LeakSubtractionGraph(
            graph_interface,
            recording_state_manager,
        ),
        "holding": HoldingProtocolGraph(
            graph_interface,
            recording_state_manager,
        ),
        "optogenetic_stim": OptogeneticStimProtocolGraph(
            graph_interface,
            recording_state_manager,
        ),
        "optogenetic_wavelength": OptogeneticWavelengthProtocolGraph(
            graph_interface,
            recording_state_manager,
        ),
    }

def main():
    """Own rig resources through startup failures, GUI shutdown, and exceptions."""
    manager = RigConfigManager()
    try:
        _run_gui(manager)
    finally:
        manager.close_devices()


def _run_gui(manager):
    """
    Starts the Patch GUI application and prepares the rig for use.

    This function creates the graphical applications, prompts the user to select a rig configuration, 
    builds all required hardware device objects (stage, microscope, amplifier, etc.), and connects them to
    the appropriate controller and interface classes.

    It then creates the main window and signal graph displays, links all components together, and starts the Qt
    event loop so the program can respond to user input.

    If any configuration or hardware initialization step fails, the error is displayed and the program exists
    safely.

    Raises:
        RigConfigError: If the selected rig configuration is invalid or incomplete.
        Exception: If any other error occurs during initialization.
    """
    app = QApplication(sys.argv)
    # Stop acquisition before releasing shared ports on normal Qt shutdown.
    # main() also cleans up if startup or the event loop raises unexpectedly.
    app.aboutToQuit.connect(manager.close_devices)
    manager.ensure_default_config()

    selector = RigSelectorDialog(manager)
    if selector.exec_() != selector.Accepted:
        return

    config_path = selector.selected_path or manager.default_config_path()
    active_pipette_count = selector.selected_pipette_count

    try:
        config_data = manager.load_config(config_path)
        rig_devices = manager.build_devices(
            config_data,
            active_pipette_count=selector.selected_pipette_count,
        )
    except RigConfigError as exc:
        QMessageBox.critical(None, "Rig configuration error", str(exc))
        return
    except Exception:
        QMessageBox.critical(None, "Rig initialization failed", traceback.format_exc())
        return

    stage = rig_devices["stage"]
    microscope = rig_devices["microscope"]
    camera = rig_devices["camera"]

    def primary_device(device_or_devices):
        """Return the first selected device for legacy single-device GUI APIs."""
        if isinstance(device_or_devices, dict):
            return next(iter(device_or_devices.values()))
        return device_or_devices

    # Ensure camera has refs if it needs them
    if isinstance(camera, FakeCalCamera):
        camera.stageManip = rig_devices["stage_controller"]
        camera.set_pipette_manipulators(rig_devices["pipette_controller"])
        camera.cellSorterManip = rig_devices["cell_sorter_manipulator"]
    pipette_camera = primary_device(rig_devices["pipette_camera"])
    unit = rig_devices["pipette_unit"]
    cellSorterManip = rig_devices["cell_sorter_manipulator"]
    cellSorterController = rig_devices["cell_sorter_controller"]
    amplifiers = rig_devices["amplifier"]
    daq = rig_devices["daq"]
    pressures = rig_devices["pressure"]
    lamp = rig_devices["lamp"]
    laser = rig_devices["laser"]

    recording_state_manager = RecordingStateManager()

    pipette_controller = PipetteInterface(
        stage,
        microscope,
        camera,
        unit,
        cellSorterManip,
        cellSorterController,
        calibration_data=calibration_data,
    )
    patch_controller = AutoPatchInterface(
        amplifiers,
        daq,
        pressures,
        pipette_controller,
        recording_state_manager,
        folder_path="experiments/Data/rig_recorder_data/",
        recorder_filename="rig_recording",
    )
    # One GraphInterface per pipette: that pipette's DAQ view, amplifier and
    # pressure controller (as already paired up by AutoPatchInterface).
    pipette_graph_interfaces = {
        pipette_label(pipette_key): GraphInterface(
            autopatcher.amplifier,
            patch_controller.protocol_daQs[pipette_key],
            autopatcher.pressure,
            recording_state_manager,
            laser=laser,
        )
        for pipette_key, autopatcher in patch_controller.autopatchers.items()
    }
    gui = PatchGui(camera, pipette_camera, pipette_controller, patch_controller, recording_state_manager)
    # The Electrophysiology window shows every pipette side by side.
    graphs = EPhysGraph(pipette_graph_interfaces, recording_state_manager)
    # graphs.location_on_the_screen()
    graphs.show()

    # One window per protocol showing every pipette (pipette 0 blue,
    # pipette 1 orange); data files are still written per pipette.
    combined_graph_types = (
        CurrentProtocolGraph,
        VoltageProtocolGraph,
        LeakSubtractionGraph,
        HoldingProtocolGraph,
    )
    protocol_graphs = [
        graph_type(pipette_graph_interfaces, recording_state_manager)
        for graph_type in combined_graph_types
    ]
    # Optogenetic windows stay one per pipette.
    protocol_graphs += [
        graph_type(graph_interface, recording_state_manager, pipette_name=pipette_name)
        for pipette_name, graph_interface in pipette_graph_interfaces.items()
        for graph_type in (OptogeneticStimProtocolGraph, OptogeneticWavelengthProtocolGraph)
    ]


    gui.initialize()
    gui.show()
    try:
        ret = app.exec_()
    finally:
        graph_recorder.close()
    sys.exit(ret)

if __name__ == "__main__":
    main()
