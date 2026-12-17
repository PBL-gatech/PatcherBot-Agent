# coding=utf-8
"""
Calibration configuration parameters for manipulator units.
"""
import param
from .Config import Config, NumberWithUnit, Number, Boolean, Tuple, List, EditorGrid, editor_names

__all__ = ["CalibrationConfig"]


class CalibrationConfig(Config):
    position_update = NumberWithUnit(1000, unit="ms",
                                     doc="dt for updating displayed pos.",
                                     bounds=(0, 10000))
    record_overlays = Boolean(False, doc="Record overlays")

    autofocus_dist = NumberWithUnit(15, unit="um",
                                     doc="z dist to scan for autofocusing.",
                                     bounds=(10, 5000))

    stage_diag_move = NumberWithUnit(500, unit="um",
                                     doc="x, y dist to move for stage cal.",
                                     bounds=(0, 10000))

    frame_lag = NumberWithUnit(4, unit="frames",
                                     doc="number of frames between for computing change with optical flow",
                                     bounds=(1, 20))

    y_delta_scan = NumberWithUnit(750, unit="um",
                                  doc="configured vertical scan distance for stage scans",
                                  bounds=(0, 100000))

    pipette_diag_move = NumberWithUnit(200, unit="um",
                                     doc="x, y dist to move for pipette cal.",
                                     bounds=(50, 10000))
    # The flips set the handedness of a pipette's stage -> manipulator map
    # (applied before pipette_z_rotation in CalibratedUnit.rotate, the only
    # reader). Per pipette in a `pipettes:` section: manipulators mounted on
    # opposite sides of the rig can be mirror images of each other.
    stage_x_axis_flip = Boolean(False,
                                doc="Flip stage x before rotating a stage move into pipette axes")
    stage_y_axis_flip = Boolean(True,
                                doc="Flip stage y before rotating a stage move into pipette axes")
    pipette_z_rotation = NumberWithUnit(-60.75, unit="degrees",
                                doc="Rotation of the pipette in the xy plane (degrees)",
                                bounds=(-360, 360))
    pipette_y_rotation = NumberWithUnit(25, unit="degrees",
                                doc="Rotation of the pipette in the xz plane (degrees)",
                                bounds=(-90, 90))
    clean_move_order = param.List(default=["y", "x", "z"],
                                item_type=str,
                                doc="Axis command order for cleaning approach; safe-space return uses reverse order")
    pipette_k_scale = Number(1.0,
                                doc="Pipette um per stage um (scales the rotated stage move)",
                                bounds=(-10.0, 10.0))

    # Which way +Z on the pipette manipulator moves the tip: +1 up, -1 down
    # (Sensapex here: -1). None = unknown; the Z follow/drift tests refuse to
    # run until it is set. Per pipette in a `pipettes:` section; YAML only.
    pipette_z_up_direction = Number(None, allow_None=True, bounds=(-1, 1),
                                    doc="+1 if pipette +Z moves the tip up, -1 if down")
    microscope_units_per_um = Number(5.0,
                                     doc="Microscope controller units per micron",
                                     bounds=(0.001, 1000))
    # How far Calibrate Stage lifts the microscope above the cell plane before
    # pipette calibration, in TRUE um (positive = up). None (unset) keeps the
    # original lift of 1000 microscope controller units. YAML only.
    calibration_lift_um = Number(None, allow_None=True, bounds=(0, 5000),
                                 doc="Microscope lift above the cell plane for pipette calibration (true um)")
    objective_lift_um = NumberWithUnit(10000, unit="um",
                                     doc="Distance to lift the microscope objective during objective switches",
                                        bounds=(0, 20000))
    home_position_delta_um = NumberWithUnit(-1000, unit="um",
                                           doc="Vertical offset from stage cell surface to pipette home position",
                                             bounds=(-100000, 100000))
    safe_position_delta_um = NumberWithUnit(-8000, unit="um",
                                            doc="Offset from home to safe position along pipette axis",
                                            bounds=(-100000, 100000))
    native_zero = Number(1962,
                         doc="Pressure controller native zero (DAC units at 0 mbar)",
                         bounds=(0, 4096))
    native_per_mbar = Number(2.7836,
                             doc="Pressure controller native units per mbar",
                             bounds=(0.001, 10))
    reader_offset = Number(516.72,
                           doc="Pressure reader offset before scaling to raw units",
                           bounds=(0, 4096))
    reader_scale = Number(0.3923,
                          doc="Pressure reader scale factor to convert to raw units",
                          bounds=(0.001, 10))
    # Optional per-pipette overrides of the four values above. Entry i is
    # None or a dict with any of native_zero, native_per_mbar, reader_offset,
    # reader_scale, and applies to the rig's pressure[i] controller.
    pressure_calibrations = List(default=[],
                                 doc="Per-pipette pressure calibration overrides")
    # Per-pipette values, keyed by pipette: {"pipette_0": {...}, "pipette_1": {...}}.
    # The allowed/required fields are multipipette_helper.PER_PIPETTE_CALIBRATION_FIELDS;
    # read through multipipette_helper.PipetteConfigView. Empty = single-pipette
    # file, whose top-level values below are pipette_0's. When present, the
    # top-level geometry/position values are not used by any pipette.
    pipettes = param.Dict(default={},
                          doc="Per-pipette calibration values keyed by pipette (pipette_0, ...)")
    collision_guard_enabled = param.Boolean(
        default=True,
        # Checks automatic pipette moves so pipettes can't run into each other;
        # start-up default, also toggled by the status-bar shield. Off = debugging only.
        doc="Collision avoidance toggle")
    collision_tolerance_um = NumberWithUnit(
        100, unit="um", bounds=(0, 10000),
        doc="How far short of the line through another pipette's tip a moving pipette must stay")
    collision_velocity_lookahead_s = NumberWithUnit(
        0.5, unit="s", bounds=(0, 10),
        doc="How far ahead the collision guard projects velocity commands")
    collision_overlay = Boolean(
        False,
        # Tints the main camera image in the active pipette's colour where the
        # guard lets it move and shades/hatches where it doesn't (2+ pipettes).
        doc="Show the active pipette's allowed region on the camera image")
    pipette_detector_type = param.Selector(default="v5", objects=["v5", "yolo1"],
                                           doc="Pipette detector type (restart required)")
    pipette_detector_device = param.String(default="auto",
                                            doc="Pipette detector device: auto, cpu, cuda:N (restart required)")
    pipette_detector_model = param.String(default="",
                                          doc="Pipette detector model path")
    pipette_detector_model_version = param.Selector(
        default="R02", objects=["R02", "R12", "X1"],
        doc="Version of the general pipette detector model")
    pipette_brain_slice_model = param.String(
        default="PipetteDetectorNetB.pt",
        doc="Pipette detector checkpoint used during approach and hunt")
    pipette_brain_slice_model_version = param.Selector(
        default="R12", objects=["R02", "R12", "X1"],
        doc="Version of the brain-slice pipette detector model")
    pipette_detection_radius_um = NumberWithUnit(50, bounds=(1, 1000), unit="um",
        doc="Maximum pipette detection distance from its calibrated expected position")
    pipette_focuser_model = param.String(default="",
                                         doc="Pipette focuser model path")
    pipette_focus_crop_feature = Boolean(False,
                                         doc="Whether to crop the image around the pipette tip for the focus model")
    use_ai_features = Boolean(False,
                              doc="Enable AI-based vision features (SAM/LightGlue/robomimic)")
    cell_detector_type = param.Selector(default="pidnet", objects=["pidnet", "segformer", "yolo1", "fake"],
                                        doc="Cell detector type; 'fake' returns synthetic cells for debugging (restart required)")
    cell_roi_radius_px = Number(15, bounds=(1, 500),
                                doc="Cell ROI disk radius in raw-frame pixels (fake cells, centroid-only detectors)")
    # Number (not param.Integer): the settings editor uses a float spin box.
    fake_cell_count = Number(12, bounds=(0, 1000),
                             doc="Number of synthetic cells from the fake cell detector")
    fake_cell_seed = Number(0, bounds=(0, 2 ** 31 - 1),
                            doc="Random seed for the fake cell detector layout")

    home_position =  Tuple((0, 0, 0), doc="Home position of the pipette in um")
    home_position_stage =  Tuple((0, 0, 0), doc="Home position of the stage in um")
    safe_position =  Tuple((0, 0, 0), doc="Safe position of the pipette in um")
    safe_position_stage =  Tuple((0, 0, 0), doc="Safe position of the stage in um")
    bath_position =  Tuple((0, 0, 0), doc="Bath position of the pipette in um")

    categories = [
        ("Stage Calibration", [
            "autofocus_dist",
            "stage_diag_move",
            "frame_lag",
            "y_delta_scan",
            "stage_x_axis_flip",
            "stage_y_axis_flip",
            "microscope_units_per_um",
            "objective_lift_um",
        ]),
        ("Pipette Calibration", [
            "pipette_diag_move",
            "pipette_z_rotation",
            "pipette_y_rotation",
            "clean_move_order",
            "pipette_k_scale",
            "pipette_detector_type",
            "pipette_detector_device",
            "pipette_detector_model",
            "pipette_detector_model_version",
            "pipette_brain_slice_model",
            "pipette_brain_slice_model_version",
            "pipette_detection_radius_um",
            "pipette_focuser_model",
            "pipette_focus_crop_feature",
            "use_ai_features",
            "cell_detector_type",
            "cell_roi_radius_px",
            "fake_cell_count",
            "fake_cell_seed",
        ]),
        ("Display", ["position_update", "record_overlays"]),
        ("Pressure", ["native_zero", "native_per_mbar", "reader_offset", "reader_scale"]),
        ("Positions", ["home_position", "home_position_stage", "safe_position", "safe_position_stage", "bath_position", "safe_position_delta_um", "home_position_delta_um"]),
        ("Collision", ["collision_guard_enabled", "collision_tolerance_um", "collision_velocity_lookahead_s",
                       "collision_overlay"]),
    ]

    # ---- per-pipette values in the config editor ----
    # Editor rows named "<pipette_key>.<field>" (e.g. "pipette_1.pipette_z_rotation")
    # show and edit that pipette's own entry in ``pipettes``.

    def show_pipettes_in_editor(self, pipette_keys):
        """Show the per-pipette values in "Pipette Calibration" as a table with
        one column per selected pipette (after the shared pipette rows). The
        top-level per-pipette values are left out everywhere: no pipette uses
        them once the file has a ``pipettes:`` section."""
        from patcherbot.utils.multipipette_helper import (
            PER_PIPETTE_CALIBRATION_FIELDS, PIPETTE_GEOMETRY_FIELDS, PIPETTE_POSITION_FIELDS,
            pipette_label,
        )
        keys = list(pipette_keys)
        grid = EditorGrid(keys, [pipette_label(key) for key in keys],
                          list(PIPETTE_GEOMETRY_FIELDS + PIPETTE_POSITION_FIELDS))
        hidden = set(PER_PIPETTE_CALIBRATION_FIELDS)
        categories = []
        for category, fields in type(self).categories:
            shown = [name for name in fields if name not in hidden]
            if category == "Pipette Calibration":
                shown.append(grid)
            if shown:
                categories.append((category, shown))
        self.categories = categories

    @staticmethod
    def _split_editor_name(name):
        key, _, field = name.partition(".")
        return (key, field) if field else (None, name)

    def editor_param(self, name):
        """The param object describing editor row ``name``."""
        return self.param[self._split_editor_name(name)[1]]

    def editor_get(self, name):
        key, field = self._split_editor_name(name)
        if key is None:
            return getattr(self, field)
        from patcherbot.utils.multipipette_helper import PipetteConfigView
        return getattr(PipetteConfigView(self, key), field)

    def editor_set(self, name, value):
        key, field = self._split_editor_name(name)
        if key is None:
            setattr(self, field, value)
            return
        from patcherbot.utils.multipipette_helper import PipetteConfigView
        setattr(PipetteConfigView(self, key), field, value)

    def editor_names_for_change(self, changed):
        """Editor rows whose value may change when parameter ``changed`` is set
        (setting ``pipettes`` changes every per-pipette row)."""
        if changed == "pipettes":
            return [name for _, fields in self.categories
                    for name in editor_names(fields) if "." in name]
        return [changed]
