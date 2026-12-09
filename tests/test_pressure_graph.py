"""Pressure presentation uses actual measurements without inventing zero values."""
from collections import deque
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

import patcherbot.interface  # Initialize interface/device imports in application order.
from patcherbot.gui.graph import EPhysGraph, PipetteEphysPanel


class PressureGraphTests(unittest.TestCase):
    def panel(self, pressure):
        interface = Mock()
        interface.get_last_pressure.return_value = pressure
        interface.get_last_data.return_value = {}
        state = Mock()
        state.is_recording_enabled.return_value = True
        return SimpleNamespace(
            graph_interface=interface,
            recording_state_manager=state,
            pressureData=deque(maxlen=100),
            update_dt_ms=42,
            pressurePlot=Mock(),
            lastReadData=None,
            lastrespData=None,
            _update_title=Mock(),
            recorder=Mock(),
            label="Pipette 0",
        )

    def bar(self, pressure, setpoint=0, simulated=False):
        interface = Mock()
        interface.get_pressure.return_value = setpoint
        interface.pressure_is_simulated.return_value = simulated
        slider = Mock()
        slider.isSliderDown.return_value = False
        return SimpleNamespace(
            selected_panel=SimpleNamespace(last_pressure=pressure, last_packet=None),
            graph_interface=interface,
            pressureCommandSlider=slider,
            pressureCommandBox=Mock(),
            pressureLabel=Mock(),
            updatePressureATM=Mock(),
        )

    def test_missing_and_invalid_measurements_plot_gaps_and_record_missing(self):
        for value in (None, np.nan, np.inf, -np.inf):
            with self.subTest(value=value):
                panel = self.panel(value)
                PipetteEphysPanel.refresh(panel)
                self.assertIsNone(panel.last_pressure)
                self.assertTrue(np.isnan(panel.pressureData[-1]))
                self.assertTrue(np.isnan(panel.pressurePlot.plot.call_args.args[1][-1]))
                self.assertIsNone(panel.recorder.write_graph_data.call_args.args[1])

    def test_real_zero_and_fractional_measurements_are_preserved(self):
        for value in (0, -12.75, 1.25):
            with self.subTest(value=value):
                panel = self.panel(value)
                PipetteEphysPanel.refresh(panel)
                self.assertEqual(panel.last_pressure, value)
                self.assertEqual(panel.pressureData[-1], value)
                self.assertEqual(panel.recorder.write_graph_data.call_args.args[1], value)

    def test_lost_sensor_replaces_previous_readout_without_moving_slider(self):
        bar = self.bar(None, setpoint=25)
        EPhysGraph._update_bar(bar)
        bar.pressureLabel.setText.assert_called_once_with("Pressure: N/A")
        bar.pressureCommandSlider.setValue.assert_not_called()
        bar.pressureCommandBox.setPlaceholderText.assert_called_once_with("Set to: 25 mbar")

    def test_unknown_setpoint_does_not_hide_a_valid_measurement(self):
        bar = self.bar(-12.75, setpoint=None)
        EPhysGraph._update_bar(bar)
        bar.pressureLabel.setText.assert_called_once_with("Pressure: -12.75 mbar")
        bar.pressureCommandBox.setPlaceholderText.assert_called_once_with("Set to: N/A")
        bar.pressureCommandSlider.setValue.assert_called_once_with(-12)
        self.assertIsInstance(bar.pressureCommandSlider.setValue.call_args.args[0], int)

    def test_simulated_output_label_is_preserved_when_sensor_is_missing(self):
        bar = self.bar(None, simulated=True)
        EPhysGraph._update_bar(bar)
        bar.pressureLabel.setText.assert_called_once_with("Pressure (simulated): N/A")


if __name__ == "__main__":
    unittest.main()
