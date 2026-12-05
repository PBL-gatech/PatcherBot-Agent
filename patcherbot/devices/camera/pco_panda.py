"""Local compatibility for the pco 0.1.3 binding used by the Moscow pco.panda 4.2."""
from importlib.metadata import version
import time

import pco


class PandaCamera(pco.Camera):
    """Use small SDK queries instead of the legacy binding's undersized PCO_Description."""

    def _needs_panda_compat(self):
        if "_legacy_panda" not in self.__dict__:
            self._legacy_panda = (version("pco") == "0.1.3" and
                self.sdk.get_camera_name()["camera name"].strip().casefold() == "pco.panda 4.2")
        return self._legacy_panda

    def default_configuration(self):
        if not self._needs_panda_compat():
            return super().default_configuration()
        if self.sdk.get_recording_state()["recording state"] == "on":
            self.sdk.set_recording_state("off")
        self.sdk.reset_settings_to_default()
        self.sdk.set_bit_alignment("LSB")
        # This model supports metadata; use its scalar control, checked by the SDK.
        self.sdk.set_metadata_mode("on")
        self._Camera__serial = self.sdk.get_camera_type()["serial number"]
        self._Camera__camera_name = self.sdk.get_camera_name()["camera name"]
        self.sdk.arm_camera()

    def record(self, number_of_images=1, mode="sequence"):
        if not self._needs_panda_compat():
            return super().record(number_of_images, mode)
        modes = {"sequence":"sequence", "sequence non blocking":"sequence",
                 "ring buffer":"ring buffer", "fifo":"fifo"}
        if mode not in modes or number_of_images < (4 if mode in ("ring buffer", "fifo") else 1):
            raise ValueError("Unsupported recorder mode or buffer length")
        if self.rec.recorder_handle.value is not None:
            self.rec.stop_record()
            self.rec.delete()
        self.sdk.arm_camera()
        roi = self.sdk.get_roi()
        sizes = self.sdk.get_sizes()
        # SDK_GetSizes returns the physical single-frame dimensions of the newly armed sensor.
        # Keep the same private geometry consumed by pco 0.1.3 Camera.image() and images().
        if (sizes["x"], sizes["y"]) != (roi["x1"]-roi["x0"]+1, roi["y1"]-roi["y0"]+1):
            raise RuntimeError("Armed Panda pixel dimensions differ from its single-frame ROI")
        self._Camera__roi = dict(roi)
        capacity = self.rec.create("memory")["maximum available images"]
        try:
            if number_of_images > capacity:
                raise ValueError("Requested buffer exceeds available recorder memory")
            self._Camera__number_of_images = number_of_images
            self.rec.init(number_of_images, modes[mode])
            self.rec.set_compression_parameter()
            self.rec.start_record()
            if mode == "sequence":
                while self.rec.get_status()["is running"]:
                    time.sleep(.001)
        except Exception:
            try:
                self.stop()
            finally:
                self.rec.delete()
            raise
