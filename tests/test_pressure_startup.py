"""Check the MultiNIDaq launcher wiring and shared-port ownership without hardware."""
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import DEFAULT, Mock, patch

import patch_gui


class PressureStartupTests(unittest.TestCase):
    def test_main_closes_resources_when_gui_startup_raises(self):
        manager = Mock()
        with patch.object(patch_gui, "RigConfigManager", return_value=manager), \
                patch.object(patch_gui, "_run_gui", side_effect=RuntimeError("GUI failed")):
            with self.assertRaisesRegex(RuntimeError, "GUI failed"):
                patch_gui.main()
        manager.close_devices.assert_called_once_with()

    def test_launcher_retains_multinidaq_interfaces_and_cleans_up(self):
        constructors = (
            "QApplication", "RigSelectorDialog", "RecordingStateManager",
            "PipetteInterface", "AutoPatchInterface", "GraphInterface", "PatchGui",
            "EPhysGraph", "CurrentProtocolGraph", "VoltageProtocolGraph",
            "LeakSubtractionGraph", "HoldingProtocolGraph",
            "OptogeneticStimProtocolGraph", "OptogeneticWavelengthProtocolGraph",
        )
        manager = Mock()
        config = {
            "_resolved_calibration": {"microscope_units_per_um": 1},
            "_resolved_patch": {"pressure_near": 25},
            "_resolved_protocol": {"voltage_protocol": True},
        }
        manager.load_config.return_value = config
        devices = {slot: object() for slot in (
            "stage", "microscope", "camera", "pipette_camera", "pipette_unit",
            "cell_sorter_manipulator", "cell_sorter_controller", "amplifier",
            "daq", "pressure", "lamp", "laser",
        )}
        manager.build_devices.return_value = devices
        with patch.object(patch_gui, "RigConfigManager", return_value=manager), \
                patch.multiple(patch_gui, **{name: DEFAULT for name in constructors}) as mocks:
            app = mocks["QApplication"].return_value
            app.exec_.return_value = 0
            selector = mocks["RigSelectorDialog"].return_value
            selector.Accepted = 1
            selector.exec_.return_value = 1
            selector.selected_path = Path("Norwich_multiple_rig.json")
            selector.selected_pipette_count = 2
            patch_controller = mocks["AutoPatchInterface"].return_value
            keys = ("pipette_0", "pipette_1")
            patch_controller.autopatchers = {
                key: SimpleNamespace(amplifier=object(), pressure=object()) for key in keys
            }
            patch_controller.protocol_daQs = {key: object() for key in keys}

            with self.assertRaises(SystemExit) as result:
                patch_gui.main()
            self.assertEqual(result.exception.code, 0)
            manager.build_devices.assert_called_once_with(config, active_pipette_count=2)
            app.aboutToQuit.connect.assert_called_once_with(manager.close_devices)
            manager.close_devices.assert_called_once_with()
            self.assertIs(mocks["PipetteInterface"].call_args.kwargs["calibration_data"],
                          config["_resolved_calibration"])
            controller_call = mocks["AutoPatchInterface"].call_args
            self.assertIs(controller_call.args[5], devices["lamp"])
            self.assertIs(controller_call.kwargs["laser"], devices["laser"])
            self.assertIs(controller_call.kwargs["config_data"], config["_resolved_patch"])
            self.assertIs(controller_call.kwargs["protocol_data"], config["_resolved_protocol"])
            self.assertEqual(mocks["GraphInterface"].call_count, 2)
            for graph in ("CurrentProtocolGraph", "VoltageProtocolGraph",
                          "LeakSubtractionGraph", "HoldingProtocolGraph"):
                self.assertEqual(len(mocks[graph].call_args.args[0]), 2)
            mocks["PatchGui"].return_value.initialize.assert_called_once_with()

    def test_cancelled_rig_selection_releases_manager(self):
        manager = Mock()
        with patch.object(patch_gui, "RigConfigManager", return_value=manager), \
                patch.object(patch_gui, "QApplication"), \
                patch.object(patch_gui, "RigSelectorDialog") as selector_class:
            selector = selector_class.return_value
            selector.Accepted = 1
            selector.exec_.return_value = 0
            patch_gui.main()
        manager.build_devices.assert_not_called()
        manager.close_devices.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
