# patch_gui.py
import faulthandler
faulthandler.enable()
# faulthandler.dump_traceback_later(5)

import sys
from PyQt5.QtWidgets import QApplication, QMessageBox
import traceback
from patcherbot.utils.exception_handler import set_global_exception_hook

# Set the global exception hook
set_global_exception_hook()


from patcherbot.utils.log_utils import setup_logging
from patcherbot.utils.RecordingStateManager import RecordingStateManager
from patcherbot.utils.FileLogger import FileLogger
from patcherbot.utils.rig_sampling import GraphRecorder
from patcherbot.utils.multipipette_helper import pipette_label
from patcherbot.interface import AutoPatchInterface
from patcherbot.interface.pipettes import PipetteInterface
from patcherbot.interface.graph import GraphInterface
from patcherbot.gui.graph import EPhysGraph, CurrentProtocolGraph, VoltageProtocolGraph, LeakSubtractionGraph, HoldingProtocolGraph, PassiveRouter, OptogeneticStimProtocolGraph, OptogeneticWavelengthProtocolGraph
from patcherbot.gui.patch import PatchGui
from rig_setup.rig_config import RigConfigError, RigConfigManager
from rig_setup.rig_selector import RigSelectorDialog
from patcherbot.devices.camera.FakeCalCamera import FakeCalCamera

setup_logging()  # Log to the standard console as well

def main():
    manager = RigConfigManager()
    try:
        _run_gui(manager)
    finally:
        manager.close_devices()


def _run_gui(manager):
    app = QApplication(sys.argv)
    app.aboutToQuit.connect(manager.close_devices)
    manager.ensure_default_config()

    selector = RigSelectorDialog(manager)
    if selector.exec_() != selector.Accepted:
        return
    config_path = selector.selected_path or manager.default_config_path()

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

    # Ensure camera has refs if it needs them
    if isinstance(camera, FakeCalCamera):
        camera.stageManip = rig_devices["stage_controller"]
        camera.set_pipette_manipulators(rig_devices["pipette_controller"])
        camera.cellSorterManip = rig_devices["cell_sorter_manipulator"]
    pipette_camera = rig_devices["pipette_camera"]
    unit = rig_devices["pipette_unit"]
    cellSorterManip = rig_devices["cell_sorter_manipulator"]
    cellSorterController = rig_devices["cell_sorter_controller"]
    amplifiers = rig_devices["amplifier"]
    daq = rig_devices["daq"]
    pressures = rig_devices["pressure"]
    lamp = rig_devices["lamp"]
    laser = rig_devices["laser"]

    recording_state_manager = RecordingStateManager()
    calibration_data = None
    patch_data = None
    protocol_data = None
    if isinstance(config_data, dict):
        calibration_data = config_data.get("_resolved_calibration", config_data.get("calibration"))
        patch_data = config_data.get("_resolved_patch", config_data.get("patch"))
        protocol_data = config_data.get("_resolved_protocol", config_data.get("protocol"))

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
        lamp,
        laser=laser,
        config_data=patch_data,
        protocol_data=protocol_data,
    )
    # One GraphInterface per pipette: that pipette's DAQ view, amplifier and
    # pressure controller (as already paired up by MultiPipettePatcher).
    pipette_graph_interfaces = {
        pipette_label(pipette_key): GraphInterface(
            autopatcher.amplifier,
            autopatcher.daq,
            autopatcher.pressure,
            recording_state_manager,
            laser=laser,
            controller=autopatcher,
        )
        for pipette_key, autopatcher in patch_controller.autopatchers.items()
    }
    gui = PatchGui(camera, pipette_camera, pipette_controller, patch_controller, recording_state_manager)
    # The Electrophysiology window shows every pipette side by side.
    graphs = EPhysGraph(pipette_graph_interfaces, recording_state_manager)
    graph_writers = FileLogger.for_pipettes(
        recording_state_manager, "graph_recording", patch_controller.autopatchers)
    graph_recorder = GraphRecorder(
        recording_state_manager, daq,
        {key: patcher.pressure for key, patcher in patch_controller.autopatchers.items()},
        graph_writers,
    )
    app.aboutToQuit.connect(graph_recorder.close)
    graph_recorder.start()
    # graphs.location_on_the_screen()
    graphs.show()
    # The live window follows the active pipette (chosen in the main window's
    # Increment/Decrement Pipette Index buttons): its bottom bar controls
    # that pipette, whose column is framed in its colour.
    pipette_controller.active_pipette_changed.connect(graphs.select_pipette_key)
    graphs.select_pipette_key(pipette_controller.active_pipette)

    # One window per protocol with a panel per pipette, side by side
    # (pipette 0 blue, pipette 1 orange); data files are still written per
    # pipette. A pipette that sat the protocol out shows its passive (I=0)
    # Vm in its panel, routed there by the PassiveRouter.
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
    passive_router = PassiveRouter(pipette_graph_interfaces, recording_state_manager,
                                   windows=protocol_graphs)
    # Optogenetic windows stay one per pipette.
    protocol_graphs += [
        graph_type(graph_interface, recording_state_manager, pipette_name=pipette_name)
        for pipette_name, graph_interface in pipette_graph_interfaces.items()
        for graph_type in (OptogeneticStimProtocolGraph, OptogeneticWavelengthProtocolGraph)
    ]


    gui.initialize()
    gui.show()
    ret = app.exec_()
    sys.exit(ret)

if __name__ == "__main__":
    main()
