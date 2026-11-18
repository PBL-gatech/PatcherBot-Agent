"""Moscow pressure outputs using the shared set/pulse/switch serial protocol."""
from .SerialPressureController import SerialPressureController

__all__ = ['MoscowPressureController']


class MoscowPressureController(SerialPressureController):
    """Keep the Moscow driver API and defaults with shared sensor acquisition.

    Output ``channel`` and ``sensor_channel`` identify separate devices. Inject
    the same open reader into several instances to select different sensor IDs;
    optionally map those IDs to physical pins with ``sensor_pin``. Calibration
    aliases and constructor arguments are inherited from SerialPressureController.
    The rig loader owns serial opening, boot delays, and connection cleanup.
    """

    # Preserve the original class-level constants used by existing rig scripts.
    validProducts = SerialPressureController.DEFAULT_VALID_PRODUCTS
    validVIDs = SerialPressureController.DEFAULT_VALID_VIDS
    nativeZero = SerialPressureController.DEFAULT_NATIVE_ZERO
    nativePerMbar = SerialPressureController.DEFAULT_NATIVE_PER_MBAR
    serialCmdTimeout = SerialPressureController.DEFAULT_SERIAL_CMD_TIMEOUT
