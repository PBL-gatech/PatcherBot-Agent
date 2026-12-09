"""IBB output calibration and legacy API on the shared serial transport."""
import threading
import time

from .SerialPressureController import SerialPressureController

__all__ = ['IBBPressureController']


class IBBPressureController(SerialPressureController):
    """Control one IBB output, optionally measured by a separate sensor board.

    ``arduinoSerial`` remains the output connection and ``get_pressure`` remains
    the commanded setpoint. Without ``readerSerial``, no acquisition starts and
    ``measure`` raises instead of presenting a setpoint as a measured pressure.
    The caller opens connections and closes them after stopping acquisition on
    all controllers that share them. The historical two-second output-board
    boot wait runs once, accounting for a wait already completed by the loader.
    """

    DEFAULT_NATIVE_ZERO = 2048
    DEFAULT_NATIVE_PER_MBAR = 0.75
    DEFAULT_STARTUP_PRESSURE = 20
    nativeZero = DEFAULT_NATIVE_ZERO
    nativePerMbar = DEFAULT_NATIVE_PER_MBAR

    def __init__(self, channel, arduinoSerial=None,
                 native_zero=None, native_per_mbar=None,
                 serial_cmd_timeout=None, startup_pressure=None,
                 readerSerial=None, sensor_channel=0,
                 sensor_offset=None, sensor_scale=None, sensor_pin=None,
                 startup_atm=False, initialize_output=True):
        self.serial = arduinoSerial
        self.isATM = None
        self.startup_pressure = (
            self.DEFAULT_STARTUP_PRESSURE if startup_pressure is None else startup_pressure
        )
        self._wait_for_output_boot(arduinoSerial)
        super().__init__(
            channel, controllerSerial=arduinoSerial, readerSerial=readerSerial,
            native_zero=native_zero, native_per_mbar=native_per_mbar,
            serial_cmd_timeout=serial_cmd_timeout,
            startup_pressure=self.startup_pressure, startup_atm=startup_atm,
            initialize_output=initialize_output, native_max=4095,
            sensor_channel=sensor_channel, sensor_offset=sensor_offset,
            sensor_scale=sensor_scale, sensor_pin=sensor_pin,
        )

    @staticmethod
    def _wait_for_output_boot(connection):
        """Preserve direct callers' boot wait without repeating shared waits."""
        if connection is None or not connection.is_open:
            return  # The common constructor reports invalid output connections.
        with SerialPressureController._sensor_binding_lock:
            lock = getattr(connection, '_patcherbot_boot_lock', None)
            if lock is None:
                lock = threading.Lock()
                connection._patcherbot_boot_lock = lock
        with lock:
            completed = getattr(connection, '_patcherbot_boot_delay', 0.0)
            remaining = max(0.0, 2.0 - completed)
            if remaining:
                time.sleep(remaining)
            connection._patcherbot_boot_delay = max(2.0, completed)

    def get_setpoint(self):
        return self.get_pressure()

    def get_setpoint_raw(self):
        return self.setpoint_raw

    def set_ATM(self, atm):
        super().set_ATM(atm)
        self.isATM = atm
