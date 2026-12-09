"""
Rig configuration schema and loader utilities.

Schema (schema_version=2):
{
  "name": "<friendly name>",
  "schema_version": 2,
  "calibration_file": "<calibration config file>",
  "patch_file": "<patch config file>",
  "protocol_file": "<protocol config file>",
  "devices": {
    "<slot>": {
      "class": "module.ClassName",
      "params": { ... }   # simple kwargs; extra keys are applied as attributes
    }
  }
}

Special value helpers allowed in args/kwargs/post_init:
- "$ref:<slot_name>" or {"__ref__": "<slot_name>"} : injects another device instance.
- Lists of numbers auto-convert to numpy arrays when numpy is available.
- {"__type__": "serial", ...} : creates serial.Serial(**params) (optional, only needed for serial ports).
"""
from __future__ import annotations

import importlib
import json
import logging
import re
from pathlib import Path
import inspect
import math
import time
from typing import Any, Dict, List, Tuple
import yaml

from patcherbot.utils.multipipette_helper import pipette_key_for, validate_pipette_geometry

LOGGER = logging.getLogger(__name__)

SCHEMA_VERSION = 2
CONFIG_DIR = Path(__file__).parent / "rig_configs"
CAL_CONFIG_DIR = Path(__file__).parent / "cal_configs"
PATCH_CONFIG_DIR = Path(__file__).parent / "patch_configs"
PROTOCOL_CONFIG_DIR = Path(__file__).parent / "protocol_configs"
DEFAULT_CONFIG_NAME = "fake_rig.json"

# Core device slots only; derived pieces (stage, pipette_unit, microscope) are built automatically.
SHARED_DEVICE_SLOTS: List[str] = [
    "stage_controller",
    "camera",
    # One auxiliary camera viewing the pipettes (not one per pipette).
    "pipette_camera",
    "cell_sorter_controller",
    "cell_sorter_manipulator",
    "lamp",
    "laser",
    # One DAQ serves every pipette; pipettes map to its channels. It is built
    # after the pipette slots so it can be given the selected pipette keys.
    "daq",
]

PIPETTE_DEVICE_SLOTS: List[str] = [
    "pipette_controller",
    "pressure",
    "amplifier",
]

DEVICE_SLOTS: List[str] = [
    *PIPETTE_DEVICE_SLOTS,
    *SHARED_DEVICE_SLOTS,
]


class RigConfigError(Exception):
    """Raised when a configuration cannot be loaded or instantiated."""


def _slugify(text: str) -> str:
    """
    Convert text into a filesystem-safe slug.

    Args:
        text (str): Input string.

    Returns:
        str: Slugified string.
    """
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", text).strip("_")
    return slug or "rig_config"


def _default_devices() -> Dict[str, Dict[str, Any]]:
    """
    Default fake rig mirrors rig_setup/setup_fake_rig.py.
    
    Returns:
        Dict[str, Dict[str, Any]]: Default device configuration mapping.
    """
    return {
        "stage_controller": {
            "class": "patcherbot.devices.manipulator.fakemanipulator.FakeManipulator",
            "params": {"min": [-240000, 50000, 280000], "max": [-230000, 60000, 290000], "x": [-235000, 55000, 285000]},
        },
        "pipette_controller": {
            "class": "patcherbot.devices.manipulator.fakemanipulator.FakeManipulator",
            "params": {"min": [0, 0, 0], "max": [4000, 20000, 20000], "x": [200, 300, 400]},
        },
        "cell_sorter_controller": {
            "class": "patcherbot.devices.cellsorter.CellSorter.FakeCellSorterController",
        },
        "cell_sorter_manipulator": {
            "class": "patcherbot.devices.cellsorter.CellSorter.FakeCellSorterManip",
        },
        "camera": {
            "class": "patcherbot.devices.camera.FakeCalCamera.FakeCalCamera",
            "params": {"image_z": 100},
        },
        "pipette_camera": {
            "class": "patcherbot.devices.camera.camera.FakeCamera",
            "params": {},
        },
        "daq": {
            "class": "patcherbot.devices.amplifier.DAQ.FakeDAQ",
            "params": {},
        },
        "amplifier": {
            "class": "patcherbot.devices.amplifier.amplifier.FakeAmplifier",
            "params": {},
        },
        "pressure": {
            "class": "patcherbot.devices.pressurecontroller.BasePressureController.FakePressureController",
            "params": {},
        },
        "lamp": {
            "class": "patcherbot.devices.lamp.lamp.FakeLamp",
            "params": {},
        },
        "laser": {
            "class": "patcherbot.devices.laser.laser.FakeLaser",
            "params": {},
        },
    }


def _empty_calibration() -> Dict[str, Any]:
    """
    Create an empty calibration configuration.

    Returns:
        Dict[str, Any]: Empty calibration dictionary.
    """
    return {
        "pipette_detector_model": None,
        "pipette_focuser_model": None,
        "use_ai_features": False,
    }

def _default_ai_features() -> Dict[str, Any]:
    """
    Create an empty calibration configuration.

    Returns:
        Dict[str, Any]: Empty calibration dictionary.
    """
    return {
        "enabled": True,
    }


# Shared pressure field definitions keep the Moscow, generic serial, and hybrid
# fake templates aligned with their constructor parameters. These describe the
# editor only; ports are opened later by build_devices(), never by the dialog.
_PRESSURE_SENSOR_FIELDS = [
    {"key": "readerSerial.port", "label": "Sensor reader port", "type": "str"},
    {"key": "readerSerial.baudrate", "label": "Sensor reader baud", "type": "int"},
    {"key": "readerSerial.timeout", "label": "Reader timeout (s)", "type": "float", "optional": True},
    {"key": "readerSerial.boot_delay", "label": "Reader boot delay (s)", "type": "float", "optional": True},
    {"key": "sensor_channel", "label": "Sensor channel ID", "type": "int", "optional": True},
    {"key": "sensor_pin", "label": "Analog pin (e.g. A2; blank: firmware default)", "type": "str", "optional": True, "empty_value": None},
    {"key": "sensor_offset", "label": "Sensor zero offset (ADC counts)", "type": "float", "optional": True},
    {"key": "sensor_scale", "label": "Sensor scale (ADC counts/mbar)", "type": "float", "optional": True},
    {"key": "serial_cmd_timeout", "label": "Command timeout (s)", "type": "float", "optional": True},
]
_PRESSURE_OUTPUT_FIELDS = [
    {"key": "channel", "label": "Pressure output channel", "type": "int"},
    {"key": "controllerSerial.port", "label": "Controller port", "type": "str"},
    {"key": "controllerSerial.baudrate", "label": "Controller baud", "type": "int"},
    {"key": "controllerSerial.timeout", "label": "Controller timeout (s)", "type": "float", "optional": True},
    {"key": "controllerSerial.boot_delay", "label": "Controller boot delay (s)", "type": "float", "optional": True},
]
_GENERIC_PRESSURE_FIELDS = [
    {"key": "native_zero", "label": "Output zero (DAC units)", "type": "float", "optional": True},
    {"key": "native_per_mbar", "label": "Output scale (DAC units/mbar)", "type": "float", "optional": True},
    {"key": "native_min", "label": "Minimum DAC value", "type": "int", "optional": True},
    {"key": "native_max", "label": "Maximum DAC value (default: twice zero)", "type": "int", "optional": True},
    {"key": "startup_pressure", "label": "Startup setpoint (mbar)", "type": "float", "optional": True},
    {"key": "startup_atm", "label": "Startup atmosphere mode (true/false)", "type": "bool", "optional": True},
    {"key": "initialize_output", "label": "Send startup commands (true/false)", "type": "bool", "optional": True},
]


# Available device options (used by the builder UI).
DEVICE_OPTIONS: Dict[str, List[Dict[str, Any]]] = {
    "stage_controller": [
        {
            "label": "FakeManipulator (stage)",
            "class": "patcherbot.devices.manipulator.fakemanipulator.FakeManipulator",
            "params": {"min": [-240000, 50000, 280000], "max": [-230000, 60000, 290000], "x": [-235000, 55000, 285000]},
            "fields": [],
        },
        {
            "label": "ScientificaSerialNoEncoder",
            "class": "patcherbot.devices.manipulator.scientificaSerial.ScientificaSerialNoEncoder",
            "params": {
                "serial": {"port": "COM6", "baudrate": 9600},
                "max_speed": 100000,
                "max_accel": 1000,
                "polling_freq": 100,
            },
            "fields": [
                {"key": "serial.port", "label": "Port", "type": "str"},
                {"key": "serial.baudrate", "label": "Baudrate", "type": "int"},
                {"key": "serial.timeout", "label": "Timeout", "type": "float", "optional": True},
                {"key": "max_speed", "label": "Max Speed", "type": "int", "optional": True},
                {"key": "max_accel", "label": "Max Accel", "type": "int", "optional": True},
                {"key": "polling_freq", "label": "Polling Hz", "type": "int", "optional": True},
            ],
        },
    ],
    "pipette_controller": [
        {
            "label": "FakeManipulator (pipette)",
            "class": "patcherbot.devices.manipulator.fakemanipulator.FakeManipulator",
            "params": {"min": [0, 0, 0], "max": [4000, 20000, 20000], "x": [200, 300, 400]},
            "fields": [],
        },
        {
            "label": "ScientificaSerialNoEncoder",
            "class": "patcherbot.devices.manipulator.scientificaSerial.ScientificaSerialNoEncoder",
            "params": {
                "serial": {"port": "COM3", "baudrate": 9600},
                "max_speed": 100000,
                "max_accel": 1000,
                "polling_freq": 100,
            },
            "fields": [
                {"key": "serial.port", "label": "Port", "type": "str"},
                {"key": "serial.baudrate", "label": "Baudrate", "type": "int"},
                {"key": "serial.timeout", "label": "Timeout", "type": "float", "optional": True},
                {"key": "max_speed", "label": "Max Speed", "type": "int", "optional": True},
                {"key": "max_accel", "label": "Max Accel", "type": "int", "optional": True},
                {"key": "polling_freq", "label": "Polling Hz", "type": "int", "optional": True},
            ],
        },
        {
            "label": "SensapexManip",
            "class": "patcherbot.devices.manipulator.sensapexWrapper.SensapexManip",
            "params": {"deviceID": None, "max_speed": 5000, "max_acceleration": 1, "tilt_angle_deg": 25.0},
            "fields": [
                {"key": "deviceID", "label": "Device ID", "type": "int", "optional": True},
                {"key": "max_speed", "label": "Max Speed", "type": "int", "optional": True},
                {"key": "max_acceleration", "label": "Max Accel", "type": "float", "optional": True},
                {"key": "tilt_angle_deg", "label": "Tilt Angle (deg)", "type": "float", "optional": True},
            ],
        },
    ],
    "cell_sorter_controller": [
        {
            "label": "FakeCellSorterController",
            "class": "patcherbot.devices.cellsorter.CellSorter.FakeCellSorterController",
            "params": {},
            "fields": [],
        },
        {
            "label": "CellSorterController (serial)",
            "class": "patcherbot.devices.cellsorter.CellSorter.CellSorterController",
            "params": {"comPort": {"port": "COM12", "baudrate": 115200, "timeout": 2, "write_timeout": 1}},
            "fields": [
                {"key": "comPort.port", "label": "Port", "type": "str"},
                {"key": "comPort.baudrate", "label": "Baudrate", "type": "int"},
                {"key": "comPort.timeout", "label": "Timeout", "type": "float"},
                {"key": "comPort.write_timeout", "label": "Write Timeout", "type": "float", "optional": True},
            ],
        },
    ],
    "cell_sorter_manipulator": [
        {
            "label": "FakeCellSorterManip",
            "class": "patcherbot.devices.cellsorter.CellSorter.FakeCellSorterManip",
            "params": {},
            "fields": [],
        },
        {
            "label": "CellSorterManip (serial)",
            "class": "patcherbot.devices.cellsorter.CellSorter.CellSorterManip",
            "params": {
                "comPort": {
                    "port": "COM10",
                    "baudrate": 57600,
                    "timeout": 2,
                    "write_timeout": 1,
                    "stopbits": 2,
                }
            },
            "fields": [
                {"key": "comPort.port", "label": "Port", "type": "str"},
                {"key": "comPort.baudrate", "label": "Baudrate", "type": "int"},
                {"key": "comPort.timeout", "label": "Timeout", "type": "float"},
                {"key": "comPort.write_timeout", "label": "Write Timeout", "type": "float", "optional": True},
                {"key": "comPort.stopbits", "label": "Stop Bits", "type": "int", "optional": True},
            ],
        },
    ],
    "camera": [
        {
            "label": "FakeCalCamera",
            "class": "patcherbot.devices.camera.FakeCalCamera.FakeCalCamera",
            "params": {"image_z": 100},
            "fields": [
                {"key": "image_z", "label": "Image Z", "type": "float"},
            ],
        },
        {
            "label": "PcoCamera",
            "class": "patcherbot.devices.camera.pcocamera.PcoCamera",
            "params": {},
            "fields": [],
        },
    ],
    "pipette_camera": [
        {
            "label": "FakeCamera",
            "class": "patcherbot.devices.camera.camera.FakeCamera",
            "params": {},
            "fields": [],
        },
        {
            "label": "PipetteCamera",
            "class": "patcherbot.devices.camera.PipetteCamera.PipetteCamera",
            "params": {},
            "fields": [],
        },
    ],
    "daq": [
        {
            "label": "FakeDAQ",
            "class": "patcherbot.devices.amplifier.DAQ.FakeDAQ",
            "params": {},
            "fields": [],
        },
        {
            "label": "NiDAQ (Moscow example)",
            "class": "patcherbot.devices.amplifier.DAQ.NiDAQ",
            "params": {"readDev": "cDAQ1Mod1", "readChannel": "ai0", "cmdDev": "cDaq1Mod4", "cmdChannel": "ao0", "respDev": "cDaq1Mod1", "respChannel": "ai3"},
            "fields": [
                {"key": "readDev", "label": "Read Dev", "type": "str"},
                {"key": "readChannel", "label": "Read Channel", "type": "str"},
                {"key": "cmdDev", "label": "Command Dev", "type": "str"},
                {"key": "cmdChannel", "label": "Command Channel", "type": "str"},
                {"key": "respDev", "label": "Response Dev", "type": "str"},
                {"key": "respChannel", "label": "Response Channel", "type": "str"},
                {"key": "current_protocol_rate", "label": "I-clamp rate (S/s)", "type": "int", "optional": True},
            ],
        },
        {
            "label": "NiDAQ (IBB example)",
            "class": "patcherbot.devices.amplifier.DAQ.NiDAQ",
            "params": {"readDev": "cDAQ1Mod3", "readChannel": "ai0", "cmdDev": "cDaq1Mod1", "cmdChannel": "ao1", "respDev": "cDaq1Mod3", "respChannel": "ai1"},
            "fields": [
                {"key": "readDev", "label": "Read Dev", "type": "str"},
                {"key": "readChannel", "label": "Read Channel", "type": "str"},
                {"key": "cmdDev", "label": "Command Dev", "type": "str"},
                {"key": "cmdChannel", "label": "Command Channel", "type": "str"},
                {"key": "respDev", "label": "Response Dev", "type": "str"},
                {"key": "respChannel", "label": "Response Channel", "type": "str"},
                {"key": "current_protocol_rate", "label": "I-clamp rate (S/s)", "type": "int", "optional": True},
            ],
        },
    ],
    "amplifier": [
        {
            "label": "FakeAmplifier",
            "class": "patcherbot.devices.amplifier.amplifier.FakeAmplifier",
            "params": {},
            "fields": [],
        },
        {
            "label": "MultiClampChannel (channel 1)",
            "class": "patcherbot.devices.amplifier.multiclamp.MultiClampChannel",
            "params": {"channel": 1},
            "fields": [
                {"key": "channel", "label": "Channel", "type": "int"},
            ],
        },
    ],
    "pressure": [
        {
            "label": "FakePressureController (fully simulated)",
            "class": "patcherbot.devices.pressurecontroller.BasePressureController.FakePressureController",
            "params": {},
            "fields": [],
        },
        {
            # Same runtime class, but a separate selectable template so choosing
            # fully simulated pressure never silently introduces a hardware port.
            "label": "FakePressureController (real sensors, simulated outputs)",
            "class": "patcherbot.devices.pressurecontroller.BasePressureController.FakePressureController",
            "params": {
                "readerSerial": {"port": "COM4", "baudrate": 9600, "timeout": 0, "boot_delay": 2},
                "sensor_channel": 0,
                # Existing nominal calibration; replace for each physical sensor.
                "sensor_offset": 516.72,
                "sensor_scale": 0.3923,
                "serial_cmd_timeout": 1,
            },
            "fields": [*_PRESSURE_SENSOR_FIELDS],
        },
        {
            "label": "MoscowPressureController",
            "class": "patcherbot.devices.pressurecontroller.MoscowPressureController.MoscowPressureController",
            "params": {
                "channel": 4,
                "controllerSerial": {"port": "COM5", "baudrate": 9600, "timeout": 0},
                "readerSerial": {"port": "COM9", "baudrate": 9600, "timeout": 0, "boot_delay": 2},
                "sensor_channel": 0,
                "sensor_offset": 516.72,
                "sensor_scale": 0.3923,
                "serial_cmd_timeout": 1,
            },
            "fields": [*_PRESSURE_OUTPUT_FIELDS, *_PRESSURE_SENSOR_FIELDS],
        },
        {
            "label": "SerialPressureController (generic)",
            "class": "patcherbot.devices.pressurecontroller.SerialPressureController.SerialPressureController",
            "params": {
                "channel": 4,
                "controllerSerial": {"port": "COM5", "baudrate": 9600, "timeout": 0},
                "readerSerial": {"port": "COM9", "baudrate": 9600, "timeout": 0, "boot_delay": 2},
                "sensor_channel": 0,
                "sensor_offset": 516.72,
                "sensor_scale": 0.3923,
                "serial_cmd_timeout": 1,
                "native_zero": 1962,
                "native_per_mbar": 3062 / 1100,
                "native_min": 0,
                "native_max": None,
                "startup_pressure": 0,
                "startup_atm": False,
                "initialize_output": True,
            },
            "fields": [*_PRESSURE_OUTPUT_FIELDS, *_PRESSURE_SENSOR_FIELDS, *_GENERIC_PRESSURE_FIELDS],
        },
        {
            "label": "SerialPressureController (output only, no sensor)",
            "class": "patcherbot.devices.pressurecontroller.SerialPressureController.SerialPressureController",
            "params": {
                "channel": 4,
                "controllerSerial": {"port": "COM5", "baudrate": 9600, "timeout": 0},
                "serial_cmd_timeout": 1,
                "native_zero": 1962,
                "native_per_mbar": 3062 / 1100,
                "native_min": 0,
                "native_max": None,
                "startup_pressure": 0,
                "startup_atm": False,
                "initialize_output": True,
            },
            "fields": [
                *_PRESSURE_OUTPUT_FIELDS, *_GENERIC_PRESSURE_FIELDS,
                {"key": "serial_cmd_timeout", "label": "Command timeout (s)", "type": "float", "optional": True},
            ],
        },
        {
            "label": "WaynesBoroPressureController",
            "class": "patcherbot.devices.pressurecontroller.WaynesboroPressureController.WaynesBoroPressureController",
            "params": {
                "channel": 1,
                "controllerSerial": {"port": "COM5", "baudrate": 9600, "timeout": 0},
                "readerSerial": {"port": "COM4", "baudrate": 9600, "timeout": 0},
                "serial_cmd_timeout": 1,
            },
            "fields": [
                {"key": "channel", "label": "Channel", "type": "int"},
                {"key": "controllerSerial.port", "label": "Controller Port", "type": "str"},
                {"key": "controllerSerial.baudrate", "label": "Controller Baud", "type": "int"},
                {"key": "controllerSerial.timeout", "label": "Controller Timeout", "type": "float", "optional": True},
                {"key": "readerSerial.port", "label": "Reader Port", "type": "str"},
                {"key": "readerSerial.baudrate", "label": "Reader Baud", "type": "int"},
                {"key": "readerSerial.timeout", "label": "Reader Timeout", "type": "float", "optional": True},
                {"key": "serial_cmd_timeout", "label": "Command Timeout", "type": "float", "optional": True},
            ],
        },
        {
            "label": "IBBPressureController",
            "class": "patcherbot.devices.pressurecontroller.IBBPressureController.IBBPressureController",
            "params": {
                "channel": 1,
                "arduinoSerial": {"port": "COM5", "baudrate": 9600, "timeout": 0},
                "serial_cmd_timeout": 1,
                "startup_pressure": 20,
            },
            "fields": [
                {"key": "channel", "label": "Channel", "type": "int"},
                {"key": "arduinoSerial.port", "label": "Arduino Port", "type": "str"},
                {"key": "arduinoSerial.baudrate", "label": "Arduino Baud", "type": "int"},
                {"key": "arduinoSerial.timeout", "label": "Arduino Timeout", "type": "float", "optional": True},
                {"key": "serial_cmd_timeout", "label": "Command Timeout", "type": "float", "optional": True},
                {"key": "startup_pressure", "label": "Startup Pressure", "type": "float", "optional": True},
            ],
        },
    ],
    "lamp": [
        {
            "label": "FakeLamp",
            "class": "patcherbot.devices.lamp.lamp.FakeLamp",
            "params": {},
            "fields": [],
        },
        {
            "label": "OlympusLamp",
            "class": "patcherbot.devices.lamp.olympus.OlympusLamp",
            "params": {"port": "COM21"},
            "fields": [
                {"key": "port", "label": "Port", "type": "str"},
            ],
        },
        {
            "label": "Lumencore",
            "class": "patcherbot.devices.lamp.lumencor.Lumencore",
            "params": {"com": {"port": "COM6", "baudrate": 9600, "timeout": 1}},
            "fields": [
                {"key": "com.port", "label": "Port", "type": "str"},
                {"key": "com.baudrate", "label": "Baudrate", "type": "int"},
                {"key": "com.timeout", "label": "Timeout", "type": "float", "optional": True},
            ],
        },
    ],
    "laser": [
        {
            "label": "FakeLaser",
            "class": "patcherbot.devices.laser.laser.FakeLaser",
            "params": {},
            "fields": [],
        },
        {
            "label": "LumencorLaser",
            "class": "patcherbot.devices.laser.lumencor.LumencorLaser",
            "params": {"com": {"port": "COM6", "baudrate": 9600, "timeout": 1}},
            "fields": [
                {"key": "com.port", "label": "Port", "type": "str"},
                {"key": "com.baudrate", "label": "Baudrate", "type": "int"},
                {"key": "com.timeout", "label": "Timeout", "type": "float", "optional": True},
            ],
        },
    ],
}


class RigConfigManager:
    """Manager for loading, validating, and instantiating rig configurations."""
    def __init__(self, config_dir: Path | None = None,
                 cal_config_dir: Path | None = None,
                 patch_config_dir: Path | None = None,
                 protocol_config_dir: Path | None = None):
        """
        Initialize RigConfigManager with directory paths.

        Args:
            config_dir (Path, optional): Directory for rig configs.
            cal_config_dir (Path, optional): Directory for calibration configs.
            patch_config_dir (Path, optional): Directory for patch configs.
            protocol_config_dir (Path, optional): Directory for protocol configs.
        """
        self.config_dir = config_dir or CONFIG_DIR
        self.cal_config_dir = cal_config_dir or CAL_CONFIG_DIR
        self.patch_config_dir = patch_config_dir or PATCH_CONFIG_DIR
        self.protocol_config_dir = protocol_config_dir or PROTOCOL_CONFIG_DIR
        # One resource group per build: never reuse connections across rigs.
        self._build_resources = []
        self.config_dir.mkdir(parents=True, exist_ok=True)
        self.cal_config_dir.mkdir(parents=True, exist_ok=True)
        self.patch_config_dir.mkdir(parents=True, exist_ok=True)
        self.protocol_config_dir.mkdir(parents=True, exist_ok=True)

    def default_config_path(self) -> Path:
        """
        Get default configuration file path.

        Returns:
            Path: Path to default config file.
        """
        return self.config_dir / DEFAULT_CONFIG_NAME

    def ensure_default_config(self) -> Path:
        """
        Get default configuration file path.

        Returns:
            Path: Path to default config file.
        """
        path = self.default_config_path()
        if not path.exists():
            self.save_config(
                path,
                {
                    "name": "Fake Rig",
                    "schema_version": SCHEMA_VERSION,
                    "pipette_count": 1,
                    "calibration_file": "fake_cal.yaml",
                    "patch_file": "fake_patch.yaml",
                    "protocol_file": "fake_protocol.yaml",
                    "calibration": _empty_calibration(),
                    "ai_features": _default_ai_features(),
                    "devices": _default_devices(),
                },
            )
        return path

    def list_configs(self) -> List[Path]:
        """
        List all available configuration files.

        Returns:
            List[Path]: Sorted list of config file paths.
        """
        return sorted(self.config_dir.glob("*.json"))

    def save_config(self, path: Path, data: Dict[str, Any]) -> None:
        """
        Save configuration data to a file.

        Args:
            path (Path): File path to save config.
            data (Dict[str, Any]): Configuration data.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        sanitized = {
            key: value for key, value in data.items()
            if not (isinstance(key, str) and key.startswith("_"))
        }
        with path.open("w", encoding="utf-8") as f:
            json.dump(sanitized, f, indent=2)

    def load_config(self, path: Path, load_overlays: bool = True) -> Dict[str, Any]:
        """
        Load and validate a configuration file.

        Args:
            path (Path): Path to configuration file.

        Returns:
            Dict[str, Any]: Loaded configuration.

        Raises:
            RigConfigError: If file does not exist or validation fails.
        """
        if not path.exists():
            raise RigConfigError(f"Configuration file not found: {path}")
        with path.open("r", encoding="utf-8") as f:
            config = json.load(f)
        self._validate_config(config)

        if load_overlays:
            self._load_overlay_configs(config)

        return config

    def build_devices_from_file(self, path: Path, active_pipette_count: int | None = None) -> Dict[str, Any]:
        """
        Load config and instantiate devices.

        Args:
            path (Path): Path to configuration file.

        Returns:
            Dict[str, Any]: Instantiated devices.
        """
        config = self.load_config(path)
        return self.build_devices(config, active_pipette_count=active_pipette_count)

    def build_devices(self, config: Dict[str, Any], active_pipette_count: int | None = None) -> Dict[str, Any]:
        """Build a rig with its own shared serial cache and failure cleanup.

        Repeated port dictionaries within this build inject the SAME serial object.
        Conflicting settings fail rather than opening a port a second time. The
        manager owns these connections; call close_devices() on application exit.
        Earlier successful builds remain independent if this manager is reused.
        """
        resources = {'serial': {}, 'devices': []}
        self._build_resources.append(resources)
        try:
            return self._build_devices(config, active_pipette_count, resources)
        except BaseException:
            self._close_resources(resources)
            self._build_resources = [r for r in self._build_resources if r is not resources]
            raise

    def _build_devices(self, config, active_pipette_count, resources):
        """
        Instantiate all devices from configuration.

        Args:
            config (Dict[str, Any]): Configuration dictionary.

        Returns:
            Dict[str, Any]: All instantiated devices.
        """
        max_pipette_count = int(
            config.get("pipette_count", 1)
        )

        if active_pipette_count is None:
            active_pipette_count = max_pipette_count

        if not 1 <= active_pipette_count <= max_pipette_count:
            raise RigConfigError(
                f"Requested {active_pipette_count} pipettes, "
                f"but this rig supports {max_pipette_count}."
            )
        self._validate_pipette_geometry(config, active_pipette_count)
        devices_cfg = config.get("devices", {})
        self._apply_pressure_calibration(config, devices_cfg)
        # Internal resource state follows recursive parameter/reference resolution.
        # It is removed from the public device mapping returned below.
        base_instances: Dict[str, Any] = {'_rig_resources': resources}
        for slot in DEVICE_SLOTS:
            if slot not in devices_cfg:
                raise RigConfigError(f"Missing device slot '{slot}' in configuration.")
            curr_device = devices_cfg[slot]
            
            if isinstance(curr_device, list):
                if slot not in PIPETTE_DEVICE_SLOTS:
                    hint = (
                        " Configure one DAQ for the rig; each pipette maps to its channels."
                        if slot == "daq" else ""
                    )
                    raise RigConfigError(
                        f"Shared device slot '{slot}' cannot contain multiple devices.{hint}"
                    )
                if not curr_device:
                    raise RigConfigError(f"Device slot '{slot}' contains an empty device list.")
                devices_to_initialize = curr_device[:active_pipette_count]
                instance_dict: Dict[str, Any] = {}
                for i, dev_cfg in enumerate(devices_to_initialize):

                    if not isinstance(dev_cfg, dict):
                        raise RigConfigError(
                            f"Invalid configuration for '{slot}[{i}]'. "
                            "Expected a device mapping."
                        )

                    # Every pipette slot is keyed by the global pipette key;
                    # the slot-specific name is only used in log messages.
                    instance = self._instantiate_slot(
                        f"{slot}_{i}",
                        dev_cfg,
                        base_instances,
                    )

                    instance_dict[pipette_key_for(i)] = instance

                base_instances[slot] = instance_dict

            # Single-instance device slot.
            elif isinstance(curr_device, dict):
                default_kwargs = None
                if slot == "daq":
                    # The single DAQ needs to know which pipettes it serves so
                    # it can key channels/data by the same pipette names.
                    default_kwargs = {"pipette_keys": self._selected_pipette_keys(base_instances)}
                base_instances[slot] = self._instantiate_slot(
                    slot,
                    curr_device,
                    base_instances,
                    default_kwargs=default_kwargs,
                )
            else:
                raise RigConfigError(
                f"Invalid configuration for device slot '{slot}'. "
                "Expected a device mapping or list of device mappings."
            )

        # Auto-wire derived components
        from patcherbot.devices.manipulator.manipulatorunit import ManipulatorUnit
        from patcherbot.devices.manipulator.microscope import Microscope

        stage_controller = base_instances["stage_controller"]
        pipette_controllers = base_instances["pipette_controller"]

        pipette_units = {}
        if isinstance(pipette_controllers, dict):
            for key, controller in pipette_controllers.items():
                pipette_units[key] = ManipulatorUnit(controller, [1, 2, 3])
        else:
            pipette_units = ManipulatorUnit(pipette_controllers, [1, 2, 3])

        derived = {
            "stage": ManipulatorUnit(stage_controller, [1, 2]),
            "pipette_unit": pipette_units,
            "microscope": Microscope(stage_controller, 3),
        }
        derived["microscope"].up_direction = 1.0
        calibration = config.get("calibration")
        if isinstance(calibration, dict):
            units = calibration.get("microscope_units_per_um")
            if units is not None:
                derived["microscope"].set_units_per_um(units)

        # Inject refs into cameras if they declare matching kwargs
        camera = base_instances.get("camera")
        if camera and hasattr(camera, "__dict__"):
            if hasattr(camera, "stageManip"):
                camera.stageManip = stage_controller
            if hasattr(camera, "pipetteManip"):
                camera.pipetteManip = pipette_controllers
            if hasattr(camera, "cellSorterManip") and "cell_sorter_manipulator" in base_instances:
                camera.cellSorterManip = base_instances["cell_sorter_manipulator"]
            calibration_cfg = config.get("_resolved_calibration")
            if not isinstance(calibration_cfg, dict):
                calibration_cfg = config.get("calibration")
            ai_enabled = False
            if isinstance(calibration_cfg, dict) and "use_ai_features" in calibration_cfg:
                ai_enabled = bool(calibration_cfg.get("use_ai_features"))
            setattr(camera, "use_ai_features", ai_enabled)

        all_devices = {k: v for k, v in base_instances.items() if k != '_rig_resources'}
        all_devices.update(derived)
        LOGGER.info("Initialized devices: %s", ", ".join(sorted(all_devices.keys())))
        return all_devices

    @staticmethod
    def _close_resources(resources):
        """Stop initialized acquisition before closing each owned port once.

        Track each successful constructor immediately, including partial device
        lists, so later constructor/post-attribute failures can be cleaned up.
        Cleanup continues after individual stop/close failures.
        """
        seen = set()
        for device in reversed(resources['devices']):
            if id(device) in seen:
                continue
            seen.add(id(device))
            try:
                stop = getattr(device, 'stop_acquisition', None)
                if callable(stop):
                    stop()
            except Exception:
                LOGGER.exception('Failed stopping device during rig cleanup')
        resources['devices'].clear()
        for _, _, connection in resources['serial'].values():
            try:
                connection.close()
            except Exception:
                LOGGER.exception('Failed closing rig serial connection')
        resources['serial'].clear()

    def close_devices(self):
        """Idempotently release rigs built by this manager, including shared ports."""
        while self._build_resources:
            self._close_resources(self._build_resources.pop())

    @staticmethod
    def _selected_pipette_keys(instances: Dict[str, Any]) -> List[str]:
        """Pipette keys in rig order, matching the keys used for pipette units."""
        controllers = instances.get("pipette_controller")
        if isinstance(controllers, dict):
            return list(controllers)
        return [pipette_key_for(0)]   # single-device config; PipetteInterface uses this key

    def _instantiate_slot(self, slot: str, cfg: Dict[str, Any], instances: Dict[str, Any],
                          default_kwargs: Dict[str, Any] | None = None) -> Any:
        """
        Instantiate a device for a given slot.

        Args:
            slot (str): Device slot name.
            cfg (Dict[str, Any]): Slot configuration.
            instances (Dict[str, Any]): Existing instances for reference resolution.
            default_kwargs (Dict[str, Any] | None): Constructor arguments supplied by
                the builder. Each is passed only if the constructor names it
                explicitly and the config doesn't set it.

        Returns:
            Any: Instantiated device.

        Raises:
            RigConfigError: If import or instantiation fails.
        """
        class_path = cfg.get("class") or cfg.get("class_path")
        if not class_path or "." not in class_path:
            raise RigConfigError(f"Invalid class for slot '{slot}'.")
        module_name, class_name = class_path.rsplit(".", 1)
        try:
            module = importlib.import_module(module_name)
            cls = getattr(module, class_name)
        except Exception as exc:
            raise RigConfigError(f"Failed to import {class_path} for slot '{slot}': {exc}") from exc

        params_cfg = cfg.get("params", {}) or {}
        ctor_kwargs, post_attrs = self._split_ctor_params(cls, params_cfg, instances)
        if default_kwargs:
            ctor_params = inspect.signature(cls.__init__).parameters
            for key, value in default_kwargs.items():
                if key in ctor_params and key not in ctor_kwargs:
                    ctor_kwargs[key] = value
        try:
            instance = cls(**ctor_kwargs)
        except Exception as exc:
            raise RigConfigError(f"Failed to instantiate {class_path} for slot '{slot}': {exc}") from exc

        instances['_rig_resources']['devices'].append(instance)
        for attr, value in post_attrs.items():
            try:
                setattr(instance, attr, value)
            except Exception as exc:
                raise RigConfigError(f"Failed to set attribute '{attr}' for slot '{slot}': {exc}") from exc

        LOGGER.info("Initialized slot %s with %s", slot, class_path)
        return instance

    def _split_ctor_params(self, cls: Any, params_cfg: Dict[str, Any], instances: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """
        Split parameters into constructor args and post-init attributes.

        Args:
            cls (Any): Target class.
            params_cfg (Dict[str, Any]): Parameter configuration.
            instances (Dict[str, Any]): Existing instances.

        Returns:
            Tuple[Dict[str, Any], Dict[str, Any]]: Constructor kwargs and post-init attributes.
        """
        resolved = {k: self._resolve_value(v, instances) for k, v in (params_cfg or {}).items()}
        sig = inspect.signature(cls.__init__)
        has_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())

        # Auto-map common aliases (e.g., serial -> comPort) to match ctor signatures.
        if "serial" in resolved and "comPort" in sig.parameters and "comPort" not in resolved:
            resolved["comPort"] = resolved.pop("serial")

        ctor_kwargs: Dict[str, Any] = {}
        post_attrs: Dict[str, Any] = {}
        for key, val in resolved.items():
            if has_kwargs or key in sig.parameters:
                ctor_kwargs[key] = val
            else:
                post_attrs[key] = val
        return ctor_kwargs, post_attrs

    def _resolve_value(self, value: Any, instances: Dict[str, Any]) -> Any:
        """
        Resolve special configuration values.

        Args:
            value (Any): Input value.
            instances (Dict[str, Any]): Existing instances.

        Returns:
            Any: Resolved value.

        Raises:
            RigConfigError: If reference resolution fails or serial creation fails.
        """
        if isinstance(value, str):
            if value.startswith("$ref:"):
                ref = value.split(":", 1)[1]

                # ============================================================
                # NEW: Handle indexed references such as "$ref:pressure[0]"
                # ============================================================
                match = re.fullmatch(
                    r"([A-Za-z_][A-Za-z0-9_]*)\[(\d+)\]",
                    ref
                )

                if match:
                    slot, index = match.groups()
                    index = int(index)

                    # Make sure the slot exists
                    if slot not in instances:
                        raise RigConfigError(
                            f"Reference '{slot}' not available yet."
                        )

                    # Multi-device slots are stored as dictionaries
                    device_group = instances[slot]

                    if not isinstance(device_group, dict):
                        raise RigConfigError(
                            f"Reference '{slot}[{index}]' is not a multi-device slot."
                        )

                    devices = list(device_group.values())

                    if index >= len(devices):
                        raise RigConfigError(
                            f"Reference '{slot}[{index}]' does not exist. "
                            f"Available devices: {len(devices)}"
                        )

                    return devices[index]

                # ============================================================
                # EXISTING: Handle normal references such as "$ref:pressure"
                # ============================================================
                if ref not in instances:
                    raise RigConfigError(
                        f"Reference '{ref}' not available yet."
                    )

                return instances[ref]

            return value
        if isinstance(value, list):
            # Auto-convert flat numeric lists to numpy arrays (keeps JSON simple).
            if value and all(isinstance(v, (int, float)) for v in value):
                try:
                    import numpy as np  # type: ignore
                    return np.array(value, dtype=float)
                except Exception:
                    pass
            return [self._resolve_value(v, instances) for v in value]
        if isinstance(value, dict):
            if "__ref__" in value:
                ref = value["__ref__"]
                if ref not in instances:
                    raise RigConfigError(f"Reference '{ref}' not available yet.")
                return instances[ref]
            # Detect serial configs (simple dict with port + baudrate)
            if "port" in value and ("baudrate" in value or "baud" in value):
                return self._resolve_serial(value, instances['_rig_resources'])
            return {k: self._resolve_value(v, instances) for k, v in value.items()}
        return value

    @staticmethod
    def _resolve_serial(value, resources):
        """Normalize settings and open each port once in the current build.

        Optional boot_delay (seconds, default 0) belongs to rig initialization,
        not pyserial. It runs once after opening, before any device can poll.
        Cache the requested settings separately: sensor drivers may subsequently
        adjust live serial timeouts, which must not change configuration matching.
        """
        try:
            import serial

            kwargs = dict(value)
            boot_delay = float(kwargs.pop('boot_delay', 0))
            if not math.isfinite(boot_delay) or boot_delay < 0:
                raise ValueError('boot_delay must be finite and nonnegative')
            if 'baud' in kwargs:
                baud = kwargs.pop('baud')
                if 'baudrate' in kwargs and kwargs['baudrate'] != baud:
                    raise ValueError('baud and baudrate disagree')
                kwargs['baudrate'] = baud
            port = kwargs['port']
            # Windows COM names are case-insensitive; also recognize \\.\COMn.
            if isinstance(port, str) and re.fullmatch(r'(?:\\\\\.\\)?COM[0-9]+', port, re.I):
                port = port.upper().removeprefix('\\\\.\\')
                kwargs['port'] = port
            # Compare effective defaults, so omitted timeout=None or bytesize=8
            # matches an explicit default. Preserve additional platform kwargs.
            settings = {
                name: p.default
                for name, p in inspect.signature(serial.SerialBase.__init__).parameters.items()
                if name != 'self' and p.default is not inspect.Parameter.empty
            }
            settings.update(kwargs)
            cached = resources['serial'].get(port)
            if cached is not None:
                previous_settings, previous_delay, connection = cached
                if settings != previous_settings or boot_delay != previous_delay:
                    raise RigConfigError(f"Conflicting serial settings for port {port!r}.")
                return connection
            connection = serial.Serial(**kwargs)
            resources['serial'][port] = (settings, boot_delay, connection)
            time.sleep(boot_delay)
            connection._patcherbot_boot_delay = boot_delay
            return connection
        except RigConfigError:
            raise
        except Exception as exc:
            raise RigConfigError(f"Failed opening rig serial port: {exc}") from exc

    def _validate_config(self, config: Dict[str, Any]) -> None:
        """
        Validate configuration structure.

        Args:
            config (Dict[str, Any]): Configuration dictionary.
            
        Raises:
            RigConfigError: If configuration is invalid.
        """
        if config.get("schema_version") not in (None, SCHEMA_VERSION):
            raise RigConfigError("Unsupported schema_version in rig configuration.")
        devices = config.get("devices")
        if not isinstance(devices, dict):
            raise RigConfigError("Configuration must contain a 'devices' mapping.")
        try:
            pipette_count = max(
                1,
                int(config.get("pipette_count", 1)),
            )
        except (TypeError, ValueError):
            raise RigConfigError(
                "Invalid pipette_count in rig configuration."
            )
        for slot in DEVICE_SLOTS:
            if slot not in devices:
                raise RigConfigError(
                    f"Configuration missing required slot '{slot}'."
                )
            if slot in PIPETTE_DEVICE_SLOTS:
                spec = devices[slot]
                # A single amplifier mapping explicitly shares one control
                # handle across all pipettes; lists still select one per pipette.
                if pipette_count > 1 and not (slot == "amplifier" and isinstance(spec, dict)):
                    if not isinstance(spec, list):
                        raise RigConfigError(
                            f"'{slot}' must contain {pipette_count} "
                            "device configurations."
                        )
                    if len(spec) != pipette_count:
                        raise RigConfigError(
                            f"'{slot}' contains {len(spec)} devices, "
                            f"but this rig declares {pipette_count} pipettes."
                        )
            elif isinstance(devices[slot], list):
                hint = (
                    " Configure one DAQ for the rig; each pipette maps to its channels."
                    if slot == "daq" else ""
                )
                raise RigConfigError(f"'{slot}' is shared by all pipettes and must be a single device.{hint}")

    def make_config_path(self, name: str) -> Path:
        """
        Generate a file path for a configuration name.

        Args:
            name (str): Configuration name.

        Returns:
            Path: Generated file path.
        """
        return self.config_dir / f"{_slugify(name)}.json"

    def get_device_options(self) -> Dict[str, List[Dict[str, Any]]]:
        """
        Get available device options.

        Returns:
            Dict[str, List[Dict[str, Any]]]: Device options mapping.
        """
        return DEVICE_OPTIONS

    def build_empty_template(self) -> Dict[str, Any]:
        """
        Get available device options.

        Returns:
            Dict[str, List[Dict[str, Any]]]: Device options mapping.
        """
        return {
            "name": "New Rig",
            "schema_version": SCHEMA_VERSION,
            "pipette_count": 1,
            "calibration_file": None,
            "patch_file": None,
            "protocol_file": None,
            "calibration": _empty_calibration(),
            "ai_features": _default_ai_features(),
            "devices": {slot: {} for slot in DEVICE_SLOTS},
        }

    def _load_overlay_configs(self, config: Dict[str, Any]) -> None:
        calibration = None
        calibration_fallback: Dict[str, Any] = {}
        try:
            from patcherbot.configs.CalibrationConfig import CalibrationConfig
            calibration = CalibrationConfig(name="Calibration")
        except Exception as exc:
            LOGGER.warning("CalibrationConfig import failed; using YAML fallback: %s", exc)

        PatchConfig = None
        try:
            from patcherbot.configs.PatchConfig import PatchConfig as PatchConfigType
            PatchConfig = PatchConfigType
        except Exception as exc:
            LOGGER.warning("Patch overlay disabled because imports failed: %s", exc)

        ProtocolConfig = None
        try:
            from patcherbot.configs.ProtocolConfig import ProtocolConfig as ProtocolConfigType
            ProtocolConfig = ProtocolConfigType
        except Exception as exc:
            LOGGER.warning("Protocol overlay disabled because imports failed: %s", exc)

        has_pressure_overrides = False
        cal_file = config.get("calibration_file")
        if cal_file:
            cal_path = self.cal_config_dir / cal_file
            if cal_path.exists():
                try:
                    if calibration is not None:
                        calibration.from_file(str(cal_path))
                    else:
                        with cal_path.open("r", encoding="utf-8") as f:
                            loaded = yaml.safe_load(f) or {}
                        if isinstance(loaded, dict):
                            calibration_fallback.update({k: v for k, v in loaded.items() if v is not None})
                    has_pressure_overrides = True
                except Exception as exc:
                    LOGGER.warning("Failed to load calibration file %s: %s", cal_path, exc)
            else:
                LOGGER.warning("Calibration file not found: %s (using defaults)", cal_path)

        inline_cal = config.get("calibration")
        if isinstance(inline_cal, dict):
            cleaned = {k: v for k, v in inline_cal.items() if v is not None}
            if calibration is not None:
                calibration.from_dict(cleaned)
            else:
                calibration_fallback.update(cleaned)
            if any(
                key in cleaned
                for key in (*self._PRESSURE_CALIBRATION_KEYS, "pressure_calibrations")
            ):
                has_pressure_overrides = True

        if "ai_features" in config:
            LOGGER.warning(
                "Rig-level 'ai_features' is ignored. Set calibration.use_ai_features in the calibration config file."
            )

        has_patch_overlay = False
        patch = PatchConfig(name="Patch") if PatchConfig is not None else None
        if patch is not None:
            patch_file = config.get("patch_file")
            if patch_file:
                patch_path = self.patch_config_dir / patch_file
                if patch_path.exists():
                    try:
                        patch.from_file(str(patch_path))
                        has_patch_overlay = True
                    except Exception as exc:
                        LOGGER.warning("Failed to load patch file %s: %s", patch_path, exc)
                else:
                    LOGGER.warning("Patch file not found: %s (using defaults)", patch_path)

            inline_patch = config.get("patch")
            if isinstance(inline_patch, dict):
                cleaned = {k: v for k, v in inline_patch.items() if v is not None}
                patch.from_dict(cleaned)
                if cleaned:
                    has_patch_overlay = True

        protocol = ProtocolConfig(name="Protocols") if ProtocolConfig is not None else None
        if protocol is not None:
            protocol_file = config.get("protocol_file")
            if protocol_file:
                protocol_path = self.protocol_config_dir / protocol_file
                if protocol_path.exists():
                    try:
                        protocol.from_file(str(protocol_path))
                    except Exception as exc:
                        LOGGER.warning("Failed to load protocol file %s: %s", protocol_path, exc)
                else:
                    LOGGER.warning("Protocol file not found: %s (using defaults)", protocol_path)
            else:
                LOGGER.warning("No protocol_file specified; using defaults")

            inline_protocol = config.get("protocol")
            if isinstance(inline_protocol, dict):
                cleaned = {k: v for k, v in inline_protocol.items() if v is not None}
                protocol.from_dict(cleaned)

        if calibration is not None:
            resolved_calibration = calibration.to_dict()
        else:
            resolved_calibration = _empty_calibration()
            resolved_calibration.update(calibration_fallback)
            resolved_calibration.setdefault("use_ai_features", False)
        config["_resolved_calibration"] = resolved_calibration
        if has_patch_overlay and patch is not None:
            config["_resolved_patch"] = patch.to_dict()
        if protocol is not None:
            config["_resolved_protocol"] = protocol.to_dict()
        config.pop("ai_features", None)
        config["_has_pressure_calibration_overrides"] = has_pressure_overrides

    @staticmethod
    def _validate_pipette_geometry(config: Dict[str, Any], active_pipette_count: int) -> None:
        """Every selected pipette needs its own geometry in the calibration file.

        Runs before any device is opened, so a missing entry is reported in
        the start-up dialog instead of after hardware initialisation.
        """
        calibration = config.get("_resolved_calibration")
        if not isinstance(calibration, dict):
            # Overlays weren't loaded (load_config(..., load_overlays=False)), so
            # the calibration file hasn't been read; PipetteInterface checks later.
            LOGGER.debug("Calibration file not loaded; per-pipette geometry check skipped")
            return
        source = config.get("calibration_file") or "the rig's calibration settings"
        keys = [pipette_key_for(index) for index in range(active_pipette_count)]
        try:
            warnings = validate_pipette_geometry(calibration, keys, source)
        except ValueError as exc:
            raise RigConfigError(str(exc)) from exc
        for warning in warnings:
            LOGGER.warning(warning)

    _PRESSURE_CALIBRATION_KEYS = ("native_zero", "native_per_mbar", "reader_offset", "reader_scale")

    def _apply_pressure_calibration(self, config: Dict[str, Any], devices_cfg: Dict[str, Any]) -> None:
        """Copy pressure calibration into each real pressure controller's params.

        ``devices.pressure`` may be one device or a per-pipette list (a single
        device counts as entry 0). Every real controller gets the top-level
        calibration values; ``pressure_calibrations[i]`` (optional) overrides
        them for ``pressure[i]``. Fake controllers are skipped.
        """
        if not bool(config.get("_has_pressure_calibration_overrides", False)):
            return
        calibration = config.get("_resolved_calibration")
        if not isinstance(calibration, dict):
            calibration = config.get("calibration")
        if not isinstance(calibration, dict):
            return
        pressure_cfg = devices_cfg.get("pressure")
        entries = pressure_cfg if isinstance(pressure_cfg, list) else [pressure_cfg]
        per_pipette = calibration.get("pressure_calibrations") or []

        for index, entry in enumerate(entries):
            if not isinstance(entry, dict):
                continue
            class_path = str(entry.get("class") or entry.get("class_path") or "")
            if class_path.endswith("FakePressureController"):
                continue
            values = {key: calibration.get(key) for key in self._PRESSURE_CALIBRATION_KEYS}
            override = per_pipette[index] if index < len(per_pipette) else None
            if isinstance(override, dict):
                values.update({k: v for k, v in override.items() if k in self._PRESSURE_CALIBRATION_KEYS})

            updates: Dict[str, Any] = {}
            if values["native_zero"] is not None:
                updates["native_zero"] = values["native_zero"]
            if values["native_per_mbar"] is not None:
                updates["native_per_mbar"] = values["native_per_mbar"]
            if "IBBPressureController" not in class_path:
                if values["reader_offset"] is not None:
                    updates["sensor_offset"] = values["reader_offset"]
                if values["reader_scale"] is not None:
                    updates["sensor_scale"] = values["reader_scale"]

            if updates:
                params = entry.get("params") or {}
                merged = dict(params) if isinstance(params, dict) else {}
                merged.update(updates)
                entry["params"] = merged
