"""Multi-pressure transport and rig ownership, without opening hardware ports."""
from collections import deque
import importlib
import math
from pathlib import Path
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import patcherbot.interface  # Initialize the existing package import order.
import serial

from patcherbot.devices.pressurecontroller.BasePressureController import (
    FakePressureController,
    PressureAcquisitionThread,
)
from patcherbot.devices.pressurecontroller.SerialPressureController import SerialPressureController
from patcherbot.devices.pressurecontroller.IBBPressureController import IBBPressureController
from patcherbot.devices.pressurecontroller.MoscowPressureController import MoscowPressureController
from patcherbot.devices.amplifier.DAQ import build_channel_map
from rig_setup.rig_config import DEVICE_SLOTS, RigConfigError, RigConfigManager


pressure_base = importlib.import_module(
    "patcherbot.devices.pressurecontroller.BasePressureController"
)
rig_config = importlib.import_module("rig_setup.rig_config")


class MemorySerial:
    """Request/reply port which records writes and supports fragmented reads."""

    def __init__(self, port="COM13", frames=None, pin_reply=None, read_chunk=4096, **settings):
        self.port = port
        self.settings = settings
        self.timeout = settings.get("timeout", 0)
        self.write_timeout = settings.get("write_timeout")
        self.is_open = True
        self.frames = deque(frames if frames is not None else [b"S0:520.5,1:540.5E"])
        self.pin_reply = pin_reply
        self.read_chunk = read_chunk
        self.writes = []
        self.buffer = bytearray()
        self.close_count = 0
        self.short_writes = False

    @property
    def in_waiting(self):
        return len(self.buffer)

    def reset_input_buffer(self):
        self.buffer.clear()

    def write(self, payload):
        self.writes.append(bytes(payload))
        if self.short_writes:
            return len(payload) - 1
        if payload == b"R" and self.frames:
            self.buffer.extend(self.frames.popleft())
        elif payload.startswith(b"C"):
            reply = self.pin_reply
            if reply is None:
                reply = b"K" + payload[1:].rstrip(b"\n") + b"\r\n"
            self.buffer.extend(reply)
        return len(payload)

    def read(self, size=1):
        size = min(size, self.read_chunk)
        result = bytes(self.buffer[:size])
        del self.buffer[:size]
        return result

    def flush(self):
        pass

    def close(self):
        self.close_count += 1
        self.is_open = False


class PressureTransportTests(unittest.TestCase):
    def setUp(self):
        # Keep real acquisition objects/APIs, but run no background threads.
        for patcher in (
            patch.object(PressureAcquisitionThread, "start"),
            patch.object(PressureAcquisitionThread, "join"),
            patch.object(pressure_base.time, "sleep"),
        ):
            mocked = patcher.start()
            self.addCleanup(patcher.stop)
            if patcher.attribute == "sleep":
                self.boot_sleep = mocked

    def controller(self, reader=None, output=None, channel=1, sensor_channel=0, **kwargs):
        params = {
            "channel": channel,
            "controllerSerial": output if output is not None else MemorySerial("COM4"),
            "readerSerial": reader,
            "sensor_channel": sensor_channel,
            "sensor_offset": 500,
            "sensor_scale": 2,
            "serial_cmd_timeout": .005,
        }
        params.update(kwargs)
        result = SerialPressureController(**params)
        self.addCleanup(result.stop_acquisition)
        return result

    def test_shared_frame_keeps_each_sensor_calibration_and_output_independent(self):
        reader = MemorySerial(read_chunk=3)
        output = MemorySerial("COM4")
        first = self.controller(reader, output, channel=1)
        second = self.controller(reader, output, channel=2, sensor_channel=1,
                                 sensor_offset=510, sensor_scale=4)
        with patch.object(pressure_base.time, "monotonic", return_value=100.0):
            self.assertAlmostEqual(first.measure(), 10.25)
            self.assertAlmostEqual(second.measure(), 7.625)
        self.assertIs(first._sensor_connection, second._sensor_connection)
        self.assertEqual(reader.writes, [b"R"])

        first.set_pressure(100)
        second.set_pressure(-100)
        self.assertTrue(output.writes[-2].startswith(b"set 1 "))
        self.assertTrue(output.writes[-1].startswith(b"set 2 "))
        self.assertAlmostEqual(first.get_pressure(), first.nativeToMbar(first.setpoint_raw))
        self.assertAlmostEqual(second.get_pressure(), second.nativeToMbar(second.setpoint_raw))

    def test_concurrent_controllers_share_one_serial_transaction(self):
        reader = MemorySerial(read_chunk=2)
        first = self.controller(reader)
        second = self.controller(reader, channel=2, sensor_channel=1)
        ready = threading.Barrier(2)
        results = {}
        errors = []

        def measure(index, controller):
            try:
                ready.wait(timeout=1)
                results[index] = controller.measure()
            except BaseException as exc:
                errors.append(exc)

        with patch.object(pressure_base.time, "monotonic", return_value=100.0):
            workers = [threading.Thread(target=measure, args=(i, controller))
                       for i, controller in enumerate((first, second))]
            for worker in workers:
                worker.start()
            for worker in workers:
                worker.join(timeout=2)
                self.assertFalse(worker.is_alive())
        self.assertEqual(errors, [])
        self.assertEqual(results, {0: 10.25, 1: 20.25})
        self.assertEqual(reader.writes, [b"R"])

    def test_legacy_frames_supply_only_sensor_zero(self):
        reader = MemorySerial(frames=[b"S520.5E"])
        first = self.controller(reader)
        missing = self.controller(reader, channel=2, sensor_channel=1)
        self.assertAlmostEqual(first.measure(), 10.25)
        with self.assertRaisesRegex(ValueError, "channel 1 missing"):
            missing.measure()
        self.assertEqual(missing.get_last_acquisition_sample(), (None, None))
        self.assertIsNone(missing.get_last_acquisition())
        self.assertAlmostEqual(first.get_last_acquisition(), 10.25)
        self.assertEqual(reader.writes, [b"R"])

    def test_configurable_pins_require_acknowledgement_and_are_sent_once(self):
        reader = MemorySerial(read_chunk=1)
        self.controller(reader, sensor_pin="a0")
        self.controller(reader, channel=2, sensor_pin="A0")
        self.assertEqual(reader.writes, [b"C0:A0\n"])
        with self.assertRaisesRegex(ValueError, "conflicting sensor_pin"):
            self.controller(reader, sensor_pin="A1")

    def test_firmware_pin_rejection_is_not_silently_accepted(self):
        reader = MemorySerial(pin_reply=b"F:RANGE\r\n", read_chunk=2)
        with self.assertRaisesRegex(ValueError, "firmware rejected"):
            self.controller(reader, sensor_pin="A15")
        self.assertEqual(reader.writes, [b"C0:A15\n"])

    def test_missing_pin_acknowledgement_faults_the_connection(self):
        reader = MemorySerial(pin_reply=b"")
        with self.assertRaises(TimeoutError):
            self.controller(reader, sensor_pin="A0")
        with self.assertRaisesRegex(RuntimeError, "faulted"):
            self.controller(reader, sensor_pin="A0")
        self.assertEqual(reader.writes, [b"C0:A0\n"])

    def test_atomic_measurement_api_uses_sensor_receive_time_and_rejects_stale_queue(self):
        reader = MemorySerial()
        controller = self.controller(reader)
        self.assertEqual(controller.get_last_acquisition_sample(), (None, None))
        controller._pressure_acq_thread._last_data_queue.append((999, 0.0))
        controller.measure()
        value, sampled_at = controller.get_last_acquisition_sample()
        self.assertAlmostEqual(value, 10.25)
        self.assertEqual(sampled_at, controller._sensor_connection._received_at)
        self.assertAlmostEqual(controller.get_last_acquisition(), value)
        controller._sensor_connection._received_at -= 1
        self.assertEqual(controller.get_last_acquisition_sample(), (None, None))
        self.assertIsNone(controller.get_last_acquisition())

    def test_bad_frame_faults_transport_and_never_exposes_the_old_sample(self):
        reader = MemorySerial(frames=[b"S0:520.5,1:540.5E", b"S0:badE"])
        controller = self.controller(reader)
        controller.measure()
        controller._pressure_acq_thread._last_data_queue.append((777, time.monotonic()))
        controller._sensor_connection._received_at -= 1
        with self.assertRaises(TimeoutError):
            controller.measure()
        self.assertIsNone(controller.lastVal)
        self.assertEqual(controller.get_last_acquisition_sample(), (None, None))
        self.assertIsNone(controller.get_last_acquisition())
        with self.assertRaisesRegex(RuntimeError, "faulted"):
            controller.measure()
        self.assertEqual(reader.writes, [b"R", b"R"])

    def test_frame_parser_rejects_ambiguous_or_nonfinite_samples(self):
        for frame in (b"S0:520,0:530E", b"S0:nanE", b"S0:infE", b"S0:520,badE"):
            with self.subTest(frame=frame), self.assertRaises(ValueError):
                pressure_base._PressureSensorConnection._parse_frame(frame)

    def test_output_only_controller_does_not_invent_a_sensor_reading(self):
        controller = self.controller()
        self.assertIsNone(controller._pressure_acq_thread)
        self.assertEqual(controller.get_last_acquisition_sample(), (None, None))
        self.assertIsNone(controller.get_last_acquisition())
        with self.assertRaisesRegex(RuntimeError, "sensor"):
            controller.measure()
        controller.set_pressure(50)
        self.assertAlmostEqual(controller.get_pressure(), controller.nativeToMbar(controller.setpoint_raw))

    def test_simulated_outputs_can_read_real_sensors_without_changing_measurements(self):
        reader = MemorySerial()
        controller = FakePressureController(readerSerial=reader, sensor_channel=1,
                                            sensor_offset=500, sensor_scale=2,
                                            serial_cmd_timeout=.005)
        self.addCleanup(controller.stop_acquisition)
        self.assertTrue(controller.simulated)
        controller.set_pressure(999)
        self.assertAlmostEqual(controller.measure(), 20.25)
        self.assertEqual(reader.writes, [b"R"])
        self.assertAlmostEqual(controller.get_last_acquisition_sample()[0], 20.25)

    def test_fully_simulated_controller_retains_measurement_sample_contract(self):
        controller = FakePressureController()
        self.addCleanup(controller.stop_acquisition)
        controller.set_pressure(12.5)
        self.assertEqual(controller.measure(), 12.5)
        stamp = time.monotonic()
        controller._pressure_acq_thread._last_data_queue.append((12.5, stamp))
        self.assertEqual(controller.get_last_acquisition_sample(), (12.5, stamp))

    def test_incomplete_output_write_does_not_commit_a_new_setpoint(self):
        output = MemorySerial("COM4")
        controller = self.controller(output=output)
        original = controller.setpoint_raw
        output.short_writes = True
        with self.assertRaises(OSError):
            controller.set_pressure(100)
        self.assertEqual(controller.setpoint_raw, original)

    def test_moscow_keeps_calibration_aliases_on_the_shared_sensor_protocol(self):
        reader = MemorySerial()
        output = MemorySerial("COM4")
        controller = MoscowPressureController(
            7, controllerSerial=output, readerSerial=reader, sensor_channel=1,
            readerOffset=500, readerScale=2, nativeZero=2000, nativePerMbar=3,
            serialCmdTimeout=.005, initialize_output=False,
        )
        self.addCleanup(controller.stop_acquisition)
        self.assertEqual(output.writes, [])
        self.assertAlmostEqual(controller.measure(), 20.25)
        controller.set_pressure(100)
        self.assertEqual(output.writes, [b"set 7 2300\n"])

    def test_ibb_preserves_output_calibration_and_can_optionally_read_a_sensor(self):
        output = MemorySerial("COM4")
        controller = IBBPressureController(3, arduinoSerial=output)
        self.addCleanup(controller.stop_acquisition)
        self.assertIs(controller.serial, output)
        self.assertEqual(output.writes, [b"switchP 3\n", b"set 3 2063\n"])
        self.assertEqual(controller.get_setpoint(), 20)
        self.assertEqual(controller.get_setpoint_raw(), 2063)
        self.assertEqual(controller.mbarToNative(10000), 4095)
        self.assertEqual(controller.mbarToNative(-10000), 0)
        with self.assertRaises(RuntimeError):
            controller.measure()
        controller.set_ATM(True)
        self.assertTrue(controller.isATM)

        sensing = IBBPressureController(
            4, arduinoSerial=output, readerSerial=MemorySerial(), sensor_channel=1,
            sensor_offset=500, sensor_scale=2, initialize_output=False,
        )
        self.addCleanup(sensing.stop_acquisition)
        self.assertAlmostEqual(sensing.measure(), 20.25)

    def test_ibb_direct_constructor_waits_once_for_a_shared_output_board(self):
        output = MemorySerial("COM4")
        first = IBBPressureController(1, arduinoSerial=output)
        second = IBBPressureController(2, arduinoSerial=output)
        self.addCleanup(first.stop_acquisition)
        self.addCleanup(second.stop_acquisition)
        self.boot_sleep.assert_called_once_with(2.0)
        self.assertEqual(output._patcherbot_boot_delay, 2.0)

    def test_ibb_does_not_repeat_the_loader_completed_two_second_wait(self):
        resources = {"serial": {}, "devices": []}
        manager = RigConfigManager()
        with patch.object(serial, "Serial", side_effect=lambda **params: MemorySerial(**params)):
            output = manager._resolve_serial(
                {"port": "COM4", "baudrate": 9600, "timeout": 0, "boot_delay": 2}, resources)
        self.addCleanup(manager._close_resources, resources)
        controller = IBBPressureController(1, arduinoSerial=output)
        self.addCleanup(controller.stop_acquisition)
        self.boot_sleep.assert_called_once_with(2.0)

    def test_ibb_tops_up_a_short_loader_wait_once(self):
        resources = {"serial": {}, "devices": []}
        manager = RigConfigManager()
        with patch.object(serial, "Serial", side_effect=lambda **params: MemorySerial(**params)):
            output = manager._resolve_serial(
                {"port": "COM4", "baudrate": 9600, "timeout": 0, "boot_delay": .5}, resources)
        self.addCleanup(manager._close_resources, resources)
        first = IBBPressureController(1, arduinoSerial=output)
        second = IBBPressureController(2, arduinoSerial=output)
        self.addCleanup(first.stop_acquisition)
        self.addCleanup(second.stop_acquisition)
        self.assertEqual([call.args[0] for call in self.boot_sleep.call_args_list], [.5, 1.5])
        self.assertEqual(output._patcherbot_boot_delay, 2.0)

    def test_acquisition_retains_fractional_samples_and_invalidates_after_measurement_error(self):
        controller = FakePressureController()
        self.addCleanup(controller.stop_acquisition)
        controller.set_pressure(12.5)
        acquisition = controller._pressure_acq_thread
        acquisition.callback = lambda value: acquisition.stop()
        with patch.object(pressure_base.time, "sleep"):
            acquisition.run()
        value, stamp = controller.get_last_acquisition_sample()
        self.assertEqual(value, 12.5)
        self.assertTrue(math.isfinite(stamp))

        acquisition.running = True
        with patch.object(controller, "measure", return_value=math.nan), \
                patch.object(controller, "error", side_effect=lambda message: acquisition.stop()), \
                patch.object(pressure_base.time, "sleep"):
            acquisition.run()
        self.assertEqual(controller.get_last_acquisition_sample(), (None, None))
        self.assertIsNone(controller.get_last_acquisition())


class RigPressureResourceTests(unittest.TestCase):
    def setUp(self):
        self.opened = []

        def open_serial(**settings):
            connection = MemorySerial(**settings)
            self.opened.append(connection)
            return connection

        for patcher in (
            patch.object(serial, "Serial", side_effect=open_serial),
            patch.object(PressureAcquisitionThread, "start"),
            patch.object(PressureAcquisitionThread, "join"),
            patch.object(rig_config.time, "sleep"),
        ):
            mocked = patcher.start()
            self.addCleanup(patcher.stop)
            if patcher.attribute == "sleep":
                self.boot_sleep = mocked
        self.manager = RigConfigManager()
        self.addCleanup(self.manager.close_devices)

    def rig_config(self):
        def pressure(output_channel, sensor_channel):
            return {
                "class": "patcherbot.devices.pressurecontroller.SerialPressureController.SerialPressureController",
                "params": {
                    "channel": output_channel,
                    "controllerSerial": {"port": "COM4", "baudrate": 9600, "timeout": 0, "boot_delay": 2},
                    "readerSerial": {"port": "COM13", "baudrate": 9600, "timeout": 0, "boot_delay": 2},
                    "sensor_channel": sensor_channel,
                    "sensor_offset": 500,
                    "sensor_scale": 2,
                    "serial_cmd_timeout": .005,
                },
            }

        config = {"schema_version": 2, "pipette_count": 2,
                  "devices": {slot: {} for slot in DEVICE_SLOTS}}
        config["devices"].update({
            "pipette_controller": [{}, {}], "pipette_camera": [{}, {}],
            "pressure": [pressure(1, 0), pressure(2, 1)],
        })
        return config

    def build(self, config, active_pipette_count=None, daq_calls=None):
        original = self.manager._instantiate_slot

        def instantiate(slot, spec, instances, default_kwargs=None):
            if slot.startswith("pressure"):
                return original(slot, spec, instances, default_kwargs=default_kwargs)
            if slot == "daq" and daq_calls is not None:
                keys = default_kwargs["pipette_keys"]
                daq_calls.append(keys)
                return SimpleNamespace(channel_map=build_channel_map(
                    pipette_keys=keys, channels=spec["params"]["channels"],
                ))
            return SimpleNamespace()

        with patch.object(self.manager, "_instantiate_slot", side_effect=instantiate):
            return self.manager.build_devices(config, active_pipette_count=active_pipette_count)

    def test_norwich_config_builds_selected_pressure_readers_with_one_shared_daq(self):
        config_path = Path(__file__).resolve().parents[1] / "rig_setup" / "rig_configs" / "Norwich_multiple_rig.json"
        for count in (1, 2):
            with self.subTest(active_pipettes=count):
                self.opened.clear()
                config = self.manager.load_config(config_path)
                daq_calls = []
                devices = self.build(config, active_pipette_count=count, daq_calls=daq_calls)
                keys = [f"pipette_{index}" for index in range(count)]
                self.assertEqual(daq_calls, [keys])
                self.assertEqual(list(devices["daq"].channel_map), keys)
                self.assertEqual(list(devices["pipette_unit"]), keys)
                self.assertEqual(list(devices["pressure"]), keys)
                first = devices["pressure"][keys[0]]
                self.assertEqual(len(self.opened), 2)
                with patch.object(pressure_base.time, "monotonic", return_value=100.0):
                    for index, key in enumerate(keys):
                        controller = devices["pressure"][key]
                        self.assertIs(controller.readerSerial, first.readerSerial)
                        self.assertIs(controller.controllerSerial, first.controllerSerial)
                        self.assertEqual(controller.channel, index + 1)
                        self.assertEqual(controller.sensor_channel, index)
                        expected = ((520.5 + 20 * index) - controller.readerOffset) / controller.readerScale
                        self.assertAlmostEqual(controller.measure(), expected)
                self.assertEqual(first.readerSerial.writes.count(b"R"), 1)
                self.manager.close_devices()
                self.assertEqual([port.close_count for port in self.opened], [1, 1])

    def test_real_controllers_share_ports_and_cleanup_closes_each_connection_once(self):
        devices = self.build(self.rig_config())
        first, second = devices["pressure"].values()
        self.assertIs(first.readerSerial, second.readerSerial)
        self.assertIs(first.controllerSerial, second.controllerSerial)
        self.assertEqual({port.port for port in self.opened}, {"COM4", "COM13"})
        self.assertEqual(len(self.opened), 2)
        self.assertEqual(self.boot_sleep.call_count, 2)
        self.assertEqual([call.args[0] for call in self.boot_sleep.call_args_list], [2, 2])
        with patch.object(pressure_base.time, "monotonic", return_value=100.0):
            self.assertEqual([first.measure(), second.measure()], [10.25, 20.25])
        self.assertEqual(first.readerSerial.writes, [b"R"])
        self.assertNotIn("_rig_resources", devices)
        self.manager.close_devices()
        self.manager.close_devices()
        self.assertIsNone(first._pressure_acq_thread)
        self.assertIsNone(second._pressure_acq_thread)
        self.assertEqual([port.close_count for port in self.opened], [1, 1])

    def test_failed_second_controller_cleans_up_first_controller_and_both_ports(self):
        config = self.rig_config()
        config["devices"]["pressure"][1]["params"]["sensor_scale"] = 0
        with self.assertRaisesRegex(RigConfigError, "sensor calibration"):
            self.build(config)
        self.assertEqual(len(self.opened), 2)
        self.assertEqual([port.close_count for port in self.opened], [1, 1])
        self.assertEqual(self.manager._build_resources, [])

    def test_serial_cache_normalizes_port_aliases_and_ignores_runtime_timeout_mutation(self):
        resources = {"serial": {}, "devices": []}
        first = self.manager._resolve_serial(
            {"port": "com13", "baudrate": 9600, "timeout": 0, "boot_delay": 2}, resources)
        first.timeout = 123
        second = self.manager._resolve_serial(
            {"port": "\\\\.\\COM13", "baud": 9600, "timeout": 0, "boot_delay": 2}, resources)
        self.assertIs(first, second)
        self.assertEqual(len(self.opened), 1)
        self.boot_sleep.assert_called_once_with(2)
        self.manager._close_resources(resources)
        self.assertEqual(first.close_count, 1)

    def test_conflicting_settings_do_not_open_a_second_port(self):
        for override in ({"baudrate": 115200}, {"timeout": .5}, {"boot_delay": 3}):
            with self.subTest(override=override):
                resources = {"serial": {}, "devices": []}
                config = {"port": "COM13", "baudrate": 9600, "timeout": 0, "boot_delay": 2}
                first = self.manager._resolve_serial(config, resources)
                conflicting = dict(config, **override)
                opened_before = len(self.opened)
                with self.assertRaisesRegex(RigConfigError, "Conflicting serial settings"):
                    self.manager._resolve_serial(conflicting, resources)
                self.assertEqual(len(self.opened), opened_before)
                self.manager._close_resources(resources)
                self.assertEqual(first.close_count, 1)


if __name__ == "__main__":
    unittest.main()
