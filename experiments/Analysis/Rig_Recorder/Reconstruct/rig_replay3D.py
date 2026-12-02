import sys
import os
import csv
import bisect
import json
import logging
from pathlib import Path
from PyQt5 import QtWidgets, QtCore, QtGui
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QLabel, QVBoxLayout, QWidget, QPushButton, QComboBox,
    QFileDialog, QShortcut, QHBoxLayout, QFrame, QSlider, QMessageBox, QSizePolicy, QStackedWidget,
    QLineEdit, QGraphicsDropShadowEffect, QDialog, QProgressBar
)
from PyQt5.QtGui import QPixmap, QColor, QKeySequence
from PyQt5.QtCore import Qt, QTimer
import pyqtgraph as pg
import pyqtgraph.opengl as gl
import numpy as np
from itertools import chain
import re

try:
    import cv2
except Exception:  # pragma: no cover - dependency may be unavailable in some environments
    cv2 = None

logger = logging.getLogger(__name__)


def _bootstrap_repo_import_path():
    """Ensure the repository root is importable when running this file directly."""
    try:
        repo_root = Path(__file__).resolve().parents[4]
    except Exception:
        return
    candidate_paths = [
        Path(__file__).resolve().parent,
        repo_root,
        repo_root / "patcherbot" / "deepLearning",
    ]
    for candidate in candidate_paths:
        try:
            if not candidate.exists():
                continue
        except Exception:
            continue
        candidate_str = str(candidate)
        if candidate_str not in sys.path:
            sys.path.insert(0, candidate_str)


_bootstrap_repo_import_path()

CELL_DETECTOR_PIDNET = "pidnet"
CELL_DETECTOR_YOLO = "yolo"

from recorder_settings import RecorderSettingsDialog, load_settings, replay_pipette_color, save_settings
from recorder_geometry import (
    uses_central_cell, select_central_cell, cell_inference_parameters,
    load_moscow_geometry, pipette_for_log_row,
)


def _create_pipette_detector(model_name):
    from patcherbot.deepLearning import pipetteDetector
    detector_classes = {
        "yolo": "PipetteDetectorYOLO1", "onnx": "PipetteDetector1",
        "dino": "PipetteDetector2", "netx": "PipetteDetector4",
    }
    name = str(model_name).strip().lower()
    if name not in detector_classes:
        raise ValueError(f"Unsupported pipette detector model: {model_name!r}")
    if name == "netx":
        return pipetteDetector.PipetteDetector4(model_path=load_moscow_geometry()["pipette_detector_model_path"])
    return getattr(pipetteDetector, detector_classes[name])()


def _create_cell_detector(model_name):
    """Create the selected cell detector without changing the PIDNet path."""
    normalized_name = str(model_name).strip().lower()
    if normalized_name == CELL_DETECTOR_PIDNET:
        from patcherbot.deepLearning.CellDetector import CellDetector2
        return CellDetector2(model_type="pidnet")
    if normalized_name == CELL_DETECTOR_YOLO:
        from patcherbot.deepLearning.CellDetector import CellDetectorYOLO1
        return CellDetectorYOLO1()
    raise ValueError(f"Unsupported cell detector model: {model_name!r}")


def _cell_detector_display_name(model_name):
    normalized_name = str(model_name).strip().lower()
    if normalized_name == CELL_DETECTOR_PIDNET:
        return "CellDetector2 PIDNet"
    if normalized_name == CELL_DETECTOR_YOLO:
        return "CellDetectorYOLO1"
    return str(model_name)


# ------------------- 3D Mesh Creation Functions -------------------

def create_cylinder_mesh(radius=0.5, height=5.0, sectors=32):
    """
    Create vertices and faces for a cylinder.
    """
    vertices = []
    faces = []

    # Bottom circle
    for i in range(sectors):
        angle = 2 * np.pi * i / sectors
        x = radius * np.cos(angle)
        y = radius * np.sin(angle)
        z = 0
        vertices.append([x, y, z])

    # Top circle
    for i in range(sectors):
        angle = 2 * np.pi * i / sectors
        x = radius * np.cos(angle)
        y = radius * np.sin(angle)
        z = height
        vertices.append([x, y, z])

    # Center points
    vertices.append([0, 0, 0])      # Bottom center
    vertices.append([0, 0, height]) # Top center

    bottom_center = len(vertices) - 2
    top_center = len(vertices) - 1

    # Side faces
    for i in range(sectors):
        next_i = (i + 1) % sectors
        # Bottom to top
        faces.append([i, next_i, sectors + next_i])
        faces.append([i, sectors + next_i, sectors + i])

    # Bottom faces
    for i in range(sectors):
        next_i = (i + 1) % sectors
        faces.append([bottom_center, next_i, i])

    # Top faces
    for i in range(sectors):
        next_i = (i + 1) % sectors
        faces.append([top_center, sectors + i, sectors + next_i])

    vertices = np.array(vertices)
    faces = np.array(faces)

    return vertices, faces

def create_box_mesh(width=5.0, depth=10.0, height=0.5):
    """
    Create vertices and faces for a rectangular prism.
    Origin is set to the top center of the box.
    """
    w = width / 2
    d = depth / 2
    h = height

    vertices = np.array([
        [-w, -d, -h],  # 0: Bottom Front Left
        [w, -d, -h],   # 1: Bottom Front Right
        [w, d, -h],    # 2: Bottom Back Right
        [-w, d, -h],   # 3: Bottom Back Left
        [-w, -d, 0],    # 4: Top Front Left
        [w, -d, 0],     # 5: Top Front Right
        [w, d, 0],      # 6: Top Back Right
        [-w, d, 0],     # 7: Top Back Left
    ])

    faces = np.array([
        [0, 1, 2], [0, 2, 3],  # Bottom
        [4, 5, 6], [4, 6, 7],  # Top
        [0, 1, 5], [0, 5, 4],  # Front
        [1, 2, 6], [1, 6, 5],  # Right
        [2, 3, 7], [2, 7, 6],  # Back
        [3, 0, 4], [3, 4, 7],  # Left
    ])

    return vertices, faces

def create_sphere_mesh(radius=0.5, sectors=32, stacks=16):
    """
    Create vertices and faces for a sphere.
    """
    vertices = []
    faces = []

    for stack in range(stacks + 1):
        phi = np.pi / 2 - stack * np.pi / stacks  # from pi/2 to -pi/2
        y = radius * np.sin(phi)
        r = radius * np.cos(phi)

        for sector in range(sectors + 1):
            theta = 2 * np.pi * sector / sectors
            x = r * np.cos(theta)
            z = r * np.sin(theta)
            vertices.append([x, y, z])

    for stack in range(stacks):
        for sector in range(sectors):
            first = stack * (sectors + 1) + sector
            second = first + sectors + 1

            faces.append([first, second, first + 1])
            faces.append([second, second + 1, first + 1])

    vertices = np.array(vertices)
    faces = np.array(faces)

    return vertices, faces

def rotate_vertices(vertices, angle_degrees, axis='x'):
    """
    Rotate vertices by a specified angle around a given axis.

    :param vertices: Nx3 numpy array of vertex coordinates.
    :param angle_degrees: Angle in degrees to rotate.
    :param axis: Axis to rotate around ('x', 'y', or 'z').
    :return: Rotated vertices as Nx3 numpy array.
    """
    angle_rad = np.deg2rad(angle_degrees)
    if axis == 'x':
        rotation_matrix = np.array([
            [1, 0, 0],
            [0, np.cos(angle_rad), -np.sin(angle_rad)],
            [0, np.sin(angle_rad), np.cos(angle_rad)]
        ])
    elif axis == 'y':
        rotation_matrix = np.array([
            [np.cos(angle_rad), 0, np.sin(angle_rad)],
            [0, 1, 0],
            [-np.sin(angle_rad), 0, np.cos(angle_rad)]
        ])
    elif axis == 'z':
        rotation_matrix = np.array([
            [np.cos(angle_rad), -np.sin(angle_rad), 0],
            [np.sin(angle_rad), np.cos(angle_rad), 0],
            [0, 0, 1]
        ])
    else:
        raise ValueError("Invalid axis. Choose from 'x', 'y', or 'z'.")

    rotated_vertices = vertices.dot(rotation_matrix.T)
    return rotated_vertices

# ------------------- 3D Visualization Widget -------------------

def calibrated_tip_from_home(calibration, motor):
    """Tip coordinates in µm relative to the optical axis, with positive Z up.

    Like the live rig's home anchor, each saved home places that tip at image
    center and in focus. Stage XY and pipette XYZ are independent encoder frames.
    Home microscope Z is already stored in physical µm by store_home_position.
    """
    if calibration is None or motor is None:
        return None
    home = calibration['home']
    if home.shape != (6,) or not np.isfinite(home).all():
        return None
    delta = motor[3:] - home[:3]
    delta_pixels = calibration['manip_M'] @ delta
    try:
        tip_xy = np.linalg.solve(calibration['stage_M'], delta_pixels[:2]) + motor[:2] - home[3:5]
    except np.linalg.LinAlgError:
        return None
    return np.r_[tip_xy, -(home[5] + delta[2])]


def shaft_azimuth_degrees(calibration):
    """Project the tip-to-holder (-manipulator X) direction into the replay XY plane."""
    if calibration is not None:
        try:
            xy = np.linalg.solve(calibration['stage_M'], -calibration['manip_M'][:2, 0])
        except np.linalg.LinAlgError:
            pass
        else:
            if np.isfinite(xy).all() and np.linalg.norm(xy) > 1e-12:
                return float(np.degrees(np.arctan2(xy[1], xy[0])))
    # In the local encoder view the shaft points back along its own X axis.
    return 180.0


class GLViewWidgetWithGrid(gl.GLViewWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setBackgroundColor('k')  # Set background to black

        # Set initial isometric view
        self.restore_isometric_view()

        # Add grid to XY plane
        self.add_grid()

        # Add XYZ axes
        self.add_axes()

        # Initialize objects
        self.init_objects()

    def add_grid(self):
        # Create grid lines on the XY plane with millimeter squares
        grid_size = 100  # Define the extent of the grid (100 mm in each direction)
        step = 1  # 1 mm squares
        grid_color = (0.18, 0.20, 0.23, 1)

        # Create lines parallel to X-axis
        for y in np.arange(-grid_size, grid_size + step, step):
            pts = np.array([[-grid_size, y, 0], [grid_size, y, 0]])
            plt = gl.GLLinePlotItem(pos=pts, color=grid_color, width=1, antialias=True)
            self.addItem(plt)

        # Create lines parallel to Y-axis
        for x in np.arange(-grid_size, grid_size + step, step):
            pts = np.array([[x, -grid_size, 0], [x, grid_size, 0]])
            plt = gl.GLLinePlotItem(pos=pts, color=grid_color, width=1, antialias=True)
            self.addItem(plt)

    def add_axes(self):
        # Define axis length
        axis_length = 50  # 50 mm

        # X-axis (Red)
        x_axis = gl.GLLinePlotItem(pos=np.array([[0, 0, 0], [axis_length, 0, 0]]),
                                color=(1, 0, 0, 1), width=2, antialias=True)
        self.addItem(x_axis)
        
        # X-axis label
        x_label = gl.GLTextItem(text='X', color=(1, 0, 0, 1))
        x_label.translate(axis_length + 2, 0, 0)  # Slightly beyond the axis tip
        self.addItem(x_label)

        # Y-axis (Green)
        y_axis = gl.GLLinePlotItem(pos=np.array([[0, 0, 0], [0, axis_length, 0]]),
                                color=(0, 1, 0, 1), width=2, antialias=True)
        self.addItem(y_axis)
        
        # Y-axis label
        y_label = gl.GLTextItem(text='Y', color=(0, 1, 0, 1))
        y_label.translate(0, axis_length + 2, 0)  # Slightly beyond the axis tip
        self.addItem(y_label)

        # Z-axis (Blue)
        z_axis = gl.GLLinePlotItem(pos=np.array([[0, 0, 0], [0, 0, axis_length]]),
                                color=(0, 0, 1, 1), width=2, antialias=True)
        self.addItem(z_axis)
        
        # Z-axis label
        z_label = gl.GLTextItem(text='Z', color=(0, 0, 1, 1))
        z_label.translate(0, 0, axis_length + 2)  # Slightly beyond the axis tip
        self.addItem(z_label)


    def restore_isometric_view(self):
        # Set camera elevation and azimuth for isometric view
        self.opts['azimuth'] = 45  # Rotate 45 degrees around Z-axis
        self.opts['elevation'] = 30  # Tilt 30 degrees from horizontal
        self.update()

    def init_objects(self):
        # Create Microscope as a cylinder
        cyl_vertices, cyl_faces = create_cylinder_mesh(radius=0.5, height=5.0, sectors=32)
        self.microscope_mesh = gl.GLMeshItem(vertexes=cyl_vertices, faces=cyl_faces,
                                            smooth=True, color=(0.70, 0.16, 0.12, 1), shader='edgeHilight', drawEdges=False)
        self.addItem(self.microscope_mesh)

        # Create Stage as a box (rectangular prism) with origin at top center
        box_vertices, box_faces = create_box_mesh(width=5.0, depth=10.0, height=0.5)
        self.stage_mesh = gl.GLMeshItem(vertexes=box_vertices, faces=box_faces,
                                       smooth=False, color=(0.10, 0.44, 0.22, 1), shader='edgeHilight', drawEdges=False)
        self.addItem(self.stage_mesh)

        # Create Pipette as a rotated cylinder
        pipette_vertices, pipette_faces = create_cylinder_mesh(radius=0.2, height=3.0, sectors=32)
        # Multi-pipette snapshots record the XY calibration but not shaft pitch.
        # Render the bodies schematically at 25 degrees above the stage plane.
        self.shaft_vertices = rotate_vertices(pipette_vertices, 65, 'y')
        self.shaft_faces = pipette_faces
        geometry = load_moscow_geometry()
        pipette_vertices = rotate_vertices(pipette_vertices, 90 - geometry["pipette_y_rotation"], 'y')
        pipette_vertices = rotate_vertices(pipette_vertices, geometry["pipette_z_rotation"], 'z')
        self.pipette_mesh = gl.GLMeshItem(vertexes=pipette_vertices, faces=pipette_faces,
                                         smooth=True, color=(0, 0, 1, 1), shader='shaded', drawEdges=False)
        self.addItem(self.pipette_mesh)
        self.tip_markers = {}
        self.shaft_meshes = {}
        self.scene_caption = ''
        self.caption_label = QLabel(self)
        self.caption_label.setStyleSheet("color: white; background-color: black; padding: 3px")
        self.caption_label.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.caption_label.move(8, 8)
        self.caption_label.hide()

    def show_tips(self, tips, selected, caption, calibrations=None):
        """Place a shaft and its labeled tip together for every located pipette."""
        calibrations = calibrations or {}
        for key in self.tip_markers.keys() - tips.keys():
            self.removeItem(self.shaft_meshes.pop(key))
            for item in self.tip_markers.pop(key):
                self.removeItem(item)
        for key, position in tips.items():
            if key not in self.tip_markers:
                color = replay_pipette_color(key)
                shaft = gl.GLMeshItem(vertexes=self.shaft_vertices, faces=self.shaft_faces,
                                      smooth=True, color=color.getRgbF(), shader='edgeHilight')
                self.addItem(shaft)
                self.shaft_meshes[key] = shaft
                marker = gl.GLScatterPlotItem(color=color.getRgbF(), pxMode=True)
                label = gl.GLTextItem(text='  ' + key, color=color)
                self.addItem(marker)
                self.addItem(label)
                self.tip_markers[key] = marker, label
            shaft = self.shaft_meshes[key]
            shaft.resetTransform()
            shaft.rotate(shaft_azimuth_degrees(calibrations.get(key)), 0, 0, 1)
            shaft.translate(*position)
            marker, label = self.tip_markers[key]
            marker.setData(pos=np.asarray([position]), size=15 if key == selected else 10)
            label.setData(pos=position)
        if tips:
            caption += ' · Schematic shafts'
        self.scene_caption = caption
        self.caption_label.setText(caption)
        self.caption_label.adjustSize()
        self.caption_label.setVisible(bool(caption))

    def frame_rig(self, travel=None):
        """Fit the visible rig bodies when entering a coordinate frame."""
        points = [np.zeros((1, 3))]
        for mesh in (self.stage_mesh, self.microscope_mesh, self.pipette_mesh, *self.shaft_meshes.values()):
            if mesh.visible():
                vertices = mesh.opts['meshdata'].vertexes()
                transform = np.asarray(mesh.transform().copyDataTo()).reshape(4, 4)
                points.append(vertices @ transform[:3, :3].T + transform[:3, 3])
        if travel is not None:
            points.append(travel)
        points = np.concatenate(points)
        center = (points.min(axis=0) + points.max(axis=0)) / 2
        radius = np.linalg.norm(points - center, axis=1).max()
        # GLViewWidget's field of view is horizontal. Its stack also has the
        # correct viewport size while the user is looking at the graph tab.
        viewport = self.parentWidget() or self
        aspect = min(1., viewport.height() / max(viewport.width(), 1))
        half_angle = np.arctan(aspect * np.tan(np.deg2rad(self.opts['fov']) / 2))
        distance = max(4., 1.12 * radius / np.sin(half_angle))
        self.setCameraPosition(pos=QtGui.QVector3D(*center), distance=distance)

    def update_objects(self, microscope_z, stage_pos, pipette_pos):
        """
        Update the positions of Stage and Pipette.

        :param microscope_z: Z-coordinate for Microscope (fixed X and Y at 0).
        :param stage_pos: (x, y) position for Stage in the XY-plane.
        :param pipette_pos: (x, y, z) position for Pipette.
        """
        # Update Microscope position (fixed X and Y, variable Z)
        if microscope_z is not None:
            self.microscope_mesh.resetTransform()
            self.microscope_mesh.translate(0, 0, microscope_z)

        # Update Stage position (only in XY-plane, Z is fixed at 0)
        if stage_pos is not None:
            self.stage_mesh.resetTransform()
            self.stage_mesh.translate(stage_pos[0], stage_pos[1], 0)

        # Update Pipette position (in XYZ)
        if pipette_pos is not None:
            self.pipette_mesh.resetTransform()
            self.pipette_mesh.translate(*pipette_pos)

# ------------------- Data Manager -------------------

class RecordedGeometry:
    """Replay recorded geometry causally; missing evidence stays explicitly unavailable."""

    def __init__(self, directory, movement_data, scaling_factor=1 / 1000, pipette_id='pipette_0',
                 multi_pipette=False):
        import bisect
        from pathlib import Path
        import numpy as np

        self.directory = Path(directory)
        self.pipette_id = pipette_id
        self.multi_pipette = multi_pipette
        self.scale = float(scaling_factor)
        self.times, self.states, self.motor_times, self.motors = [], [], [], []
        self._np, self._bisect = np, bisect
        self.status = 'Recorded calibration/anchors unavailable'
        # DataManager already validated and sorted this pipette's encoder rows.
        for row in movement_data:
            self.motor_times.append(row['time'])
            self.motors.append(row['motors'])
        day = self.directory.name[:10]
        candidates = [self.directory.parent.parent / 'log_data' / ('logs_' + day + '.csv')]
        for parent in self.directory.parents:
            candidates.append(parent / 'experiments/Data/log_data' / ('logs_' + day + '.csv'))
        log_path = next((path for path in candidates if path.is_file()), None)
        self._read_events(log_path)

    def _motor(self, timestamp):
        index = self._bisect.bisect_right(self.motor_times, timestamp) - 1
        if index < 0:
            return None
        # Pair events with the closest recorded encoder sample, never extrapolate before recording.
        if index + 1 < len(self.motor_times) and (
                self.motor_times[index + 1] - timestamp < timestamp - self.motor_times[index]):
            index += 1
        if abs(self.motor_times[index] - timestamp) > 1.0:
            return None
        return self.motors[index]

    def _load_calibration(self, filename, timestamp):
        import pickle
        from pathlib import Path, PureWindowsPath
        import numpy as np

        class ArrayUnpickler(pickle.Unpickler):
            def find_class(self, module, name):
                allowed = {'numpy': {'ndarray', 'dtype'},
                    'numpy.core.multiarray': {'_reconstruct', 'scalar'},
                    'numpy._core.multiarray': {'_reconstruct', 'scalar'},
                    'numpy.core.numeric': {'_frombuffer'},
                    'numpy._core.numeric': {'_frombuffer'}}
                if name not in allowed.get(module, set()):
                    raise pickle.UnpicklingError('Unsupported calibration object: ' + module + '.' + name)
                return super().find_class(module, name)

        source = Path(filename.strip())
        if not source.is_file():
            parts = PureWindowsPath(filename.strip()).parts
            source = self.directory.parent.parent / 'calibration_data' / parts[-2] / parts[-1]
        if not source.is_file() or source.stat().st_mtime > timestamp + 1.0:
            raise ValueError('Historical calibration absent or overwritten after this event')
        with source.open('rb') as stream:
            payload = ArrayUnpickler(stream).load()
        stage = np.asarray(payload['stage']['M'], dtype=float)
        entries = payload.get('pipettes', {'pipette_0': payload})
        if self.pipette_id not in entries:
            raise ValueError('No recorded calibration for ' + self.pipette_id)
        entry = entries[self.pipette_id]
        manip = np.asarray(entry['manip']['M'], dtype=float)
        if stage.shape != (2, 2) or manip.shape != (3, 3) or not (
                np.isfinite(stage).all() and np.isfinite(manip).all()):
            raise ValueError('Invalid recorded calibration matrices')
        # Live load_configuration resets r0; saved offsets must not be reintroduced here.
        return dict(stage_M=stage, manip_M=manip, source=str(source),
                    home=np.asarray(entry.get('home', []), dtype=float))

    def _read_events(self, path):
        import ast
        import re
        np = self._np
        state = dict(calibration=None, calibrated=None, accepted=None, cell=None, selected_cell=None,
                     cell_z=None, focus=None, detected=None, status=self.status,
                     scope_units_per_um=None if self.multi_pipette else 5.0)

        def vector(message, label, length=2):
            match = re.search(re.escape(label) + r'\s*[\[(]([^\])]+)[\])]', message)
            if match is None:
                return None
            values = np.fromstring(match.group(1).replace(',', ' '), sep=' ')
            return values[:length] if len(values) >= length and np.isfinite(values).all() else None

        def number(message, label):
            match = re.search(re.escape(label) + r'([-+\d.eE]+)', message)
            return float(match.group(1)) if match else None

        events = []
        # A saved home in this recording's own calibration session is usable
        # from the time it was written, including when no daily log is present.
        snapshot = self.directory.parent.parent / 'calibration_data' / self.directory.name / 'calibration.pickle'
        if snapshot.is_file() and self.motor_times:
            saved_at = snapshot.stat().st_mtime
            if saved_at <= self.motor_times[-1]:
                events.append((saved_at, 'Calibration reloaded from ' + str(snapshot.resolve())))
        if path is not None:
            with path.open(encoding='utf-8-sig', errors='replace', newline='') as stream:
                events.extend(self._log_events(stream))
        for timestamp, message in sorted(events, key=lambda item: item[0]):
            motor = self._motor(timestamp)
            changed = False
            if message.startswith('z position of the microscope:'):
                # add_cell logs the physical focus height (raw encoder / rig scale).
                # Only use it to recover that scale when bracketed by two nearby
                # samples at exactly the same encoder height.
                z_um = number(message, 'z position of the microscope: ')
                i = self._bisect.bisect_right(self.motor_times, timestamp)
                if (z_um and 0 < i < len(self.motor_times)
                        and self.motor_times[i] - self.motor_times[i - 1] <= 0.25):
                    before, after = self.motors[i - 1][2], self.motors[i][2]
                    scale = before / z_um
                    if before == after and np.isfinite(scale) and scale > 0:
                        changed = state['calibration'] is not None and state['scope_units_per_um'] != scale
                        state['scope_units_per_um'] = scale
            elif 'Calibration reloaded from ' in message:
                filename = message.split('Calibration reloaded from ', 1)[1].split('; file saved at:', 1)[0]
                state.update(calibration=None, calibrated=None, accepted=None, focus=None,
                             cell=None, selected_cell=None, cell_z=None, detected=None)
                try:
                    calibration = self._load_calibration(filename, timestamp)
                    state['calibration'] = calibration
                    home = calibration['home']
                    if home.shape == (6,) and np.isfinite(home).all():
                        state['focus'] = (float(home[5]), float(home[2]))
                    state['status'] = 'Recorded calibration: ' + calibration['source']
                except Exception as error:
                    state['status'] = str(error)
                changed = True
            elif 'Pipette calibration selected matrix:' in message:
                try:
                    matrix = np.asarray(ast.literal_eval(message.split('matrix:', 1)[1].strip()), dtype=float)
                    if state['calibration'] is not None and matrix.shape == (3, 4) and np.isfinite(matrix).all():
                        state['calibration'] = dict(state['calibration'], manip_M=matrix[:, :3])
                        state.update(calibrated=None, accepted=None, focus=None, detected=None)
                        state['status'] += '; pipette matrix updated from log at epoch ' + str(timestamp)
                        changed = True
                except (ValueError, SyntaxError):
                    pass
            elif 'Moving to Cell position:' in message:
                cell = vector(message, 'Moving to Cell position:', 3)
                if cell is not None:
                    state.update(cell=cell[:2], selected_cell=cell[:2], cell_z=float(cell[2]), accepted=None, detected=None)
                    changed = True
            if motor is not None:
                anchor = vector(message, 'anchor_xy=')
                if 'pipette FOCUS CONFIRM:' in message and anchor is not None:
                    state['calibrated'] = (anchor, motor[3:].copy(), motor[:2].copy())
                    changed = True
                if 'pipette FOCUS CONFIRM:' in message:
                    tip = vector(message, '; xy=')
                    if tip is not None:
                        state['detected'] = (timestamp, tip)
                        changed = True
                    count = number(message, 'qualifying_count=')
                    plane = number(message, 'microscope_z_um=')
                    if tip is not None and plane is not None and count is not None and count >= 3:
                        state['accepted'] = (tip, motor[3:].copy(), motor[:2].copy())
                        state['focus'] = (plane, float(motor[5]))
                        changed = True
                if 'SCAN calibrated fallback after' in message:
                    anchor, plane = vector(message, 'xy='), number(message, 'focus_z=')
                    if anchor is not None:
                        state['calibrated'] = (anchor, motor[3:].copy(), motor[:2].copy())
                        changed = True
                    if plane is not None:
                        state['focus'] = (plane, float(motor[5]))
                        changed = True
                if 'Pipette XY correction:' in message:
                    tip = vector(message, 'detected=')
                    if tip is not None:
                        state['accepted'] = (tip, motor[3:].copy(), motor[:2].copy())
                        changed = True
                if 'Centering on cell at approx.' in message and state['calibration'] is not None:
                    cell_xy = vector(message, 'Centering on cell at approx.')
                    if cell_xy is not None:
                        state['cell'] = state['calibration']['stage_M'] @ motor[:2] - cell_xy
                        scope_scale = state['scope_units_per_um']
                        state['cell_z'] = float(motor[2] / scope_scale) if scope_scale else None
                        changed = True
                if 'SEARCH FOCUS SWEEP: finished' in message or 'SEARCH calibrated fallback after' in message:
                    plane = number(message, 'microscope_z_um=')
                    if plane is None:
                        plane = number(message, 'focus_z=')
                    if plane is not None and state['cell'] is not None:
                        state['cell_z'] = plane
                        changed = True
                if 'cell FOCUS CONFIRM:' in message:
                    count = number(message, 'qualifying_count=')
                    plane = number(message, 'microscope_z_um=')
                    if count is not None and count >= 3 and plane is not None:
                        state['cell_z'] = plane
                        changed = True
            if changed:
                self.times.append(timestamp)
                self.states.append(dict(state))
        if self.states:
            self.status = self.states[-1]['status']

    def _log_events(self, stream):
        from datetime import datetime
        from zoneinfo import ZoneInfo

        try:
            # Several program runs append to the same daily log. The recorder
            # folder records this run's start minute (before recording begins).
            zone = ZoneInfo('America/New_York')
            start = datetime.strptime(self.directory.name, '%Y_%m_%d-%H_%M').replace(tzinfo=zone).timestamp()
        except ValueError:
            start = float('-inf')
        end = self.motor_times[-1] if self.motor_times else float('inf')
        for row in csv.reader(stream):
            if len(row) < 4:
                continue
            # Older log format leaves commas inside messages unquoted.
            message = ','.join(row[3:-2]) if len(row) >= 6 else row[3]
            scope_reading = self.multi_pipette and message.startswith('z position of the microscope:')
            if not scope_reading and not any(text in message for text in ('Calibration reloaded from ',
                    'Pipette calibration selected matrix:', 'Moving to Cell position:',
                    'FOCUS CONFIRM:', 'FOCUS SWEEP: finished', 'calibrated fallback after',
                    'Pipette XY correction:', 'Centering on cell at approx.')):
                continue
            owner = pipette_for_log_row(row)
            # The interface reloads one calibration file for all selected pipettes.
            shared_reload = owner == 'pipette_0' and 'Calibration reloaded from ' in message
            if owner != self.pipette_id and not (shared_reload or scope_reading):
                continue
            try:
                timestamp = datetime.strptime(row[0] + ',' + row[1], '%Y-%m-%d %H:%M:%S,%f').replace(
                    tzinfo=zone).timestamp()
            except ValueError:
                continue
            if start <= timestamp <= end:
                yield timestamp, message

    def calibration_and_motor_at(self, timestamp):
        index = self._bisect.bisect_right(self.times, timestamp) - 1
        calibration = self.states[index]['calibration'] if index >= 0 else None
        return calibration, self._motor(timestamp)

    def at(self, timestamp):
        np = self._np
        result = dict(calibrated_tip_xy=None, accepted_tip_xy=None, cell_xy=None, accepted_cell_xy=None,
                      detected_tip_xy=None, positions=None, status='No recorded geometry at this time')
        index = self._bisect.bisect_right(self.times, float(timestamp)) - 1
        if index < 0:
            return result
        state, motor = self.states[index], self._motor(float(timestamp))
        result['status'] = state['status']
        detected = state['detected']
        if detected is not None and 0 <= timestamp - detected[0] <= .5:
            result['detected_tip_xy'] = detected[1].copy()
        calibration = state['calibration']
        if calibration is None or motor is None:
            result['status'] += '; missing calibration or synchronized motor sample'
            return result
        stage_M, manip_M = calibration['stage_M'], calibration['manip_M']
        for key, anchor_key in (('calibrated_tip_xy', 'calibrated'), ('accepted_tip_xy', 'accepted')):
            anchor = state[anchor_key]
            if anchor is not None:
                xy, unit, stage = anchor
                result[key] = xy + (manip_M @ (motor[3:] - unit))[:2] + stage_M @ (motor[:2] - stage)
        if state['cell'] is not None:
            result['accepted_cell_xy'] = stage_M @ motor[:2] - state['cell']
        if state['selected_cell'] is not None:
            result['cell_xy'] = stage_M @ motor[:2] - state['selected_cell']
        tip = result['accepted_tip_xy']
        if tip is None:
            tip = result['calibrated_tip_xy']
        if tip is None or result['cell_xy'] is None or state['focus'] is None or state['cell_z'] is None:
            result['status'] += '; incomplete recorded tip/cell/focus anchors'
            return result
        separation = np.linalg.pinv(stage_M) @ (tip - result['cell_xy'])
        plane, unit_z = state['focus']
        tip_z = plane + motor[5] - unit_z
        result['positions'] = dict(
            pipette=np.r_[separation, state['cell_z'] - tip_z] * self.scale,
            cell_position=np.zeros(3),
            microscope_z=((state['cell_z'] - motor[2] / state['scope_units_per_um']) * self.scale
                          if state['scope_units_per_um'] else None),
            stage=(np.linalg.pinv(stage_M) @ result['cell_xy']) * self.scale)
        return result


class DataManager:
    def __init__(self, scaling_factor=1/1000):
        self.image_paths = []
        self.timestamps = []
        self.image_index = []
        self.aux_image_paths = []
        self.aux_timestamps = []
        self.aux_image_index = []
        self.movement_data = []
        self.graph_data = []
        self.graph_times = []
        self.active_pipette = 'pipette_0'
        self.pipette_ids = ()
        self.movement_by_pipette = {}
        self._movement_times = {}
        self.graph_by_pipette = {}
        self._graph_times_by_pipette = {}
        self.states_by_pipette = {}
        self.geometry_by_pipette = {}
        self.directory = None
        self.scaling_factor = scaling_factor  # micrometers to millimeters
        self.init_image_time = 0.0
        self.state_windows = []
        self._state_window_starts = []
        self.recorded_geometry = None

    def load_directory(self, directory):
        self.directory = directory
        camera_frames_dir = os.path.join(directory, 'camera_frames')
        aux_camera_frames_dir = os.path.join(directory, 'aux_camera_frames')

        # Load images
        self.load_images(camera_frames_dir)
        self.load_aux_images(aux_camera_frames_dir)

        # The first recorder keeps the historical filename. Secondary streams
        # may be missing (for example when no DAQ samples were recorded).
        streams = {}
        for path in Path(directory).glob('*_recording*.csv'):
            match = re.fullmatch(r'(movement|graph)_recording(?:_(pipette_(?:0|[1-9]\d*)))?\.csv', path.name)
            if match:
                kind, pipette_id = match.groups()
                files = streams.setdefault(pipette_id or 'pipette_0', {})
                if kind in files:
                    raise ValueError(f'Ambiguous {kind} recordings: {files[kind].name} and {path.name}')
                files[kind] = path
        if not streams:
            raise FileNotFoundError('No movement or graph recordings found in the selected directory.')

        self.pipette_ids = tuple(sorted(streams, key=lambda key: int(key.split('_')[1])))
        self.movement_by_pipette.clear()
        self._movement_times.clear()
        self.graph_by_pipette.clear()
        self._graph_times_by_pipette.clear()
        self.states_by_pipette.clear()
        self.geometry_by_pipette.clear()
        for pipette_id in self.pipette_ids:
            files = streams[pipette_id]
            self.movement_data = []
            self.graph_data = []
            self.graph_times = []
            if 'movement' in files:
                self.load_movement_data(files['movement'])
            if 'graph' in files:
                self.load_graph_data(files['graph'])
            self.movement_by_pipette[pipette_id] = self.movement_data
            self._movement_times[pipette_id] = [row['time'] for row in self.movement_data]
            self.graph_by_pipette[pipette_id] = self.graph_data
            self._graph_times_by_pipette[pipette_id] = self.graph_times
            self.load_state_attempts(Path(directory).name, *self._get_valid_recording_window(), pipette_id)
            self.states_by_pipette[pipette_id] = self.state_windows
            self.geometry_by_pipette[pipette_id] = (
                RecordedGeometry(directory, self.movement_data, self.scaling_factor, pipette_id,
                                 multi_pipette=self.has_secondary_pipettes)
                if self.movement_data else None)
        self.select_pipette(self.pipette_ids[0])

    @property
    def has_secondary_pipettes(self):
        return any(key != 'pipette_0' for key in self.pipette_ids)

    @property
    def graph_pipette_ids(self):
        """Pipettes with recorded signals, in numeric order."""
        return tuple(key for key in self.pipette_ids if self.graph_by_pipette[key])

    def select_pipette(self, pipette_id):
        """Switch all pipette-specific streams, keeping the shared camera timeline."""
        self.movement_data = self.movement_by_pipette[pipette_id]
        self.graph_data = self.graph_by_pipette[pipette_id]
        self.graph_times = self._graph_times_by_pipette[pipette_id]
        self.state_windows = self.states_by_pipette[pipette_id]
        self._state_window_starts = [row[0] for row in self.state_windows]
        self.recorded_geometry = self.geometry_by_pipette[pipette_id]
        self.active_pipette = pipette_id

    def _get_valid_recording_window(self):
        if self.timestamps:
            return self.timestamps[0], self.timestamps[-1]
        if self.graph_data:
            return self.graph_data[0]['time'], self.graph_data[-1]['time']
        return 0.0, 0.0

    @staticmethod
    def _slugify_state_name(name):
        cleaned = name.strip().lower().replace(" ", "_")
        slug = ''.join(ch if (ch.isalnum() or ch == '_') else '_' for ch in cleaned)
        slug = slug.strip('_')
        return slug or 'state'

    def load_state_attempts(self, rig_recorder_data_folder, valid_start, valid_end, pipette_id='pipette_0'):
        self.state_windows = []
        self._state_window_starts = []

        day_token = rig_recorder_data_folder.split('-', 1)[0]
        tolerance = 0.5

        state_roots = self._candidate_state_roots()
        if not state_roots:
            return

        seen_json_paths = set()
        for state_root in state_roots:
            for day_dir in sorted(state_root.glob(f"{day_token}*")):
                if not day_dir.is_dir():
                    continue
                attempt_root = day_dir if pipette_id == 'pipette_0' else day_dir / pipette_id
                for attempt_dir in sorted(attempt_root.glob("attempt_*")):
                    if not attempt_dir.is_dir():
                        continue
                    for json_path in sorted(attempt_dir.glob("*.json")):
                        try:
                            json_key = str(json_path.resolve())
                        except OSError:
                            json_key = str(json_path)
                        if json_key in seen_json_paths:
                            continue
                        seen_json_paths.add(json_key)
                        try:
                            with open(json_path, "r", encoding="utf-8") as fh:
                                payload = json.load(fh)
                        except (OSError, json.JSONDecodeError):
                            continue

                        started = payload.get("started")
                        finished = payload.get("finished")
                        if started is None or finished is None:
                            continue
                        try:
                            started = float(started)
                            finished = float(finished)
                        except (TypeError, ValueError):
                            continue
                        if finished <= started:
                            continue
                        if finished < (valid_start - tolerance) or started > (valid_end + tolerance):
                            continue

                        stem = json_path.stem
                        parts = stem.split("_")
                        if len(parts) >= 3:
                            state_name = "_".join(parts[1:-1])
                        else:
                            state_name = stem
                        state_name = self._slugify_state_name(state_name)
                        outcome = payload.get("outcome")
                        try:
                            outcome_code = int(outcome) if outcome is not None else None
                        except (TypeError, ValueError):
                            outcome_code = None

                        self.state_windows.append((started, finished, state_name, outcome_code))

        self.state_windows.sort(key=lambda window: window[0])
        self._state_window_starts = [window[0] for window in self.state_windows]

    def _candidate_state_roots(self):
        """Return candidate state_recorder_data roots, preferring paths near the selected recording."""
        roots = []
        seen = set()

        def add_root(path):
            try:
                resolved = path.resolve()
            except OSError:
                resolved = path
            key = str(resolved)
            if key in seen:
                return
            if path.exists() and path.is_dir():
                roots.append(path)
                seen.add(key)

        if self.directory:
            recording_path = Path(self.directory)
            for ancestor in recording_path.parents:
                add_root(ancestor / "state_recorder_data")

        add_root(Path("experiments/Data/state_recorder_data"))
        return roots

    def get_active_state_for_timestamp(self, timestamp):
        if not self.state_windows:
            return None, None

        idx = bisect.bisect_right(self._state_window_starts, timestamp)
        for j in range(idx - 1, -1, -1):
            started, finished, state_name, outcome_code = self.state_windows[j]
            if started <= timestamp <= finished:
                return state_name, outcome_code
        return None, None

    def _parse_image_directory(self, directory, allow_empty=False, empty_message=None):
        if not os.path.exists(directory):
            if allow_empty:
                return [], [], []
            raise FileNotFoundError(f"{directory} does not exist.")

        image_files = [os.path.join(directory, f) for f in os.listdir(directory) if f.endswith('.webp')]
        if not image_files:
            if allow_empty:
                return [], [], []
            raise FileNotFoundError(empty_message or f"No .webp images found in {directory}.")

        parsed_images = []
        for img_path in image_files:
            idx, ts = self.extract_image_data(img_path)
            parsed_images.append((ts, idx, img_path))
        parsed_images.sort(key=lambda item: (item[0], item[1]))
        paths = [item[2] for item in parsed_images]
        indices = [item[1] for item in parsed_images]
        timestamps = [item[0] for item in parsed_images]
        return paths, indices, timestamps

    def load_images(self, directory):
        paths, indices, timestamps = self._parse_image_directory(
            directory,
            allow_empty=False,
            empty_message="No .webp images found in the camera_frames directory."
        )
        self.image_paths = paths
        self.image_index = indices
        self.timestamps = timestamps
        self.init_image_time = self.timestamps[0] if self.timestamps else 0.0

    def load_aux_images(self, directory):
        self.aux_image_paths = []
        self.aux_image_index = []
        self.aux_timestamps = []
        if not os.path.isdir(directory):
            return

        paths, indices, timestamps = self._parse_image_directory(directory, allow_empty=True)
        if paths:
            self.aux_image_paths = paths
            self.aux_image_index = indices
            self.aux_timestamps = timestamps

    @staticmethod
    def _parse_numeric_list(value):
        """Decode recorded traces into compact arrays, including legacy NumPy reprs."""
        value = (value or '').strip().strip('[]')
        if 'np.float64(' in value:
            value = re.sub(r'np\.float64\((.*?)\)', r'\1', value)
        return np.asarray([item for item in value.split(',') if item.strip()], dtype=float)

    def has_aux_images(self):
        return bool(self.aux_image_paths)

    def get_aux_image_for_timestamp(self, timestamp):
        if not self.aux_timestamps:
            return None

        idx = bisect.bisect_left(self.aux_timestamps, timestamp)
        if idx == 0:
            return self.aux_image_paths[0]
        if idx >= len(self.aux_timestamps):
            return self.aux_image_paths[-1]

        before_ts = self.aux_timestamps[idx - 1]
        after_ts = self.aux_timestamps[idx]
        if abs(timestamp - before_ts) <= abs(after_ts - timestamp):
            return self.aux_image_paths[idx - 1]
        return self.aux_image_paths[idx]

    def load_movement_data(self, file_path):
        fields = ('timestamp', 'st_x', 'st_y', 'st_z', 'pi_x', 'pi_y', 'pi_z')
        movement = []
        with open(file_path, encoding='utf-8-sig', newline='') as stream:
            first = stream.readline()
            stream.seek(0)
            if ';' in first:
                rows = csv.reader(stream, delimiter=';')
                first_row = [value.strip().lower() for value in first.split(';')]
                if any(field in first_row for field in fields):
                    if not all(field in first_row for field in fields):
                        raise ValueError(f'Movement header missing required columns in {file_path}.')
                    columns = [first_row.index(field) for field in fields]
                    next(rows)
                else:
                    columns = range(len(fields))
            else:
                # Legacy format: timestamp:value st_x:value ... pi_z:value.
                rows = ([part.partition(':')[2] for part in line.split()] for line in stream)
                columns = range(len(fields))

            for row in rows:
                try:
                    timestamp, *coordinates = (float(row[i]) for i in columns)
                except (ValueError, IndexError):
                    continue
                motors = np.asarray(coordinates)
                if not np.isfinite(timestamp) or not np.isfinite(motors).all():
                    continue
                st_x, st_y, st_z, pi_x, pi_y, pi_z = motors * self.scaling_factor
                movement.append(dict(time=timestamp, motors=motors, microscope_z=-st_z,
                                     stage=(-st_x, -st_y), pipette=(-pi_x, -pi_y, 1.365 - pi_z)))
        if not movement:
            raise ValueError(f'No valid movement data found in {file_path}.')
        movement.sort(key=lambda entry: entry['time'])
        self.movement_data = movement

    def get_closest_movement_entry(self, timestamp, pipette_id=None):
        key = self.active_pipette if pipette_id is None else pipette_id
        movement = self.movement_data if pipette_id is None else self.movement_by_pipette.get(key, [])
        if not movement:
            return None
        times = self._movement_times.get(key)
        if times is None or movement is not self.movement_by_pipette.get(key):
            # load_movement_data can also be used on a standalone file.
            times = [entry['time'] for entry in movement]
        index = bisect.bisect_left(times, timestamp)
        if index == len(times) or (index and timestamp - times[index - 1] <= times[index] - timestamp):
            index -= 1
        return movement[index]

    def load_graph_data(self, file_path):
        # Stream rows: each pipette can contribute hundreds of MB of CSV text.
        fields = ('timestamp', 'pressure', 'resistance', 'current', 'voltage')
        self.graph_data.clear()
        with open(file_path, encoding='utf-8-sig', newline='') as stream:
            first_line = stream.readline()
            stream.seek(0)
            if ';' in first_line:
                reader = csv.reader(stream, delimiter=';')
                first = next(reader)
                header = [cell.strip().lower() for cell in first]
                if any(field in header for field in fields):
                    if not all(field in header for field in fields):
                        raise ValueError(f"Missing required graph columns in {file_path}")
                    indexes = [header.index(field) for field in fields]
                    rows = reader
                else:
                    indexes = range(len(fields))
                    rows = chain((first,), reader)
                for row in rows:
                    try:
                        timestamp, pressure, resistance, current, voltage = (row[i] for i in indexes)
                        self._append_graph_entry(timestamp, pressure, resistance, current, voltage)
                    except (IndexError, ValueError):
                        continue
            else:
                for line in stream:
                    parts = [part for part in line.strip().split(':') if part]
                    if len(parts) < 6:
                        continue
                    try:
                        self._append_graph_entry(
                            *(parts[i].split(' ')[0] for i in (1, 2, 3)),
                            parts[4].split('[')[-1].split(']')[0],
                            parts[5].split('[')[-1].split(']')[0],
                        )
                    except ValueError:
                        continue
        self.graph_data.sort(key=lambda entry: entry['time'])
        self.graph_times = [entry['time'] for entry in self.graph_data]

    def _append_graph_entry(self, timestamp, pressure, resistance, current, voltage):
        timestamp = float(timestamp)
        if np.isfinite(timestamp):
            self.graph_data.append({
                'time': timestamp,
                'pressure': float(pressure),
                'resistance': float(resistance),
                'current': self._parse_numeric_list(current),
                'voltage': self._parse_numeric_list(voltage),
            })

    def get_graph_history(self, timestamp, pipette_id=None):
        """Up to 100 snapshots on this pipette's clock through the camera time."""
        if pipette_id is None:
            data, times = self.graph_data, self.graph_times
        else:
            data = self.graph_by_pipette[pipette_id]
            times = self._graph_times_by_pipette[pipette_id]
        end = bisect.bisect_right(times, timestamp)
        return data[max(0, end - 100):end]

    def extract_image_data(self, image_path):
        """
        Extract the image index and timestamp from the image filename.
        Assumes filenames are in the format 'index_timestamp.webp'.
        """
        try:
            filename = os.path.basename(image_path)
            index_str = int(filename.split('_')[0])
            timestamp_str = float(filename.split('_')[1].rsplit('.', 1)[0])
        except Exception as e:
            print(f"Error extracting index and timestamp from {image_path}: {e}")
            index_str, timestamp_str = 0, 0.0  # Default values in case of error
        return index_str, timestamp_str


class DirectoryLoadWorker(QtCore.QObject):
    finished = QtCore.pyqtSignal(object)
    error = QtCore.pyqtSignal(str, str)
    progress = QtCore.pyqtSignal(str)

    def __init__(self, directory, scaling_factor):
        super().__init__()
        self.directory = directory
        self.scaling_factor = scaling_factor

    @QtCore.pyqtSlot()
    def run(self):
        try:
            self.progress.emit("Loading camera, movement, and graph recordings...")
            manager = DataManager(scaling_factor=self.scaling_factor)
            manager.load_directory(self.directory)
            self.finished.emit(manager)
        except FileNotFoundError as exc:
            self.error.emit("File Not Found", str(exc))
        except IOError as exc:
            self.error.emit("IO Error", str(exc))
        except Exception as exc:
            self.error.emit("Error", f"An unexpected error occurred: {exc}")


class InferenceEnableWorker(QtCore.QObject):
    finished = QtCore.pyqtSignal(object)
    error = QtCore.pyqtSignal(str)
    progress = QtCore.pyqtSignal(str)

    def __init__(
        self,
        *,
        enable_pipette_detector,
        enable_cell_detector,
        enable_pipette_focuser,
        cell_detector_model=CELL_DETECTOR_PIDNET,
        pipette_detector_model="netx",
    ):
        super().__init__()
        self.enable_pipette_detector = bool(enable_pipette_detector)
        self.enable_cell_detector = bool(enable_cell_detector)
        self.enable_pipette_focuser = bool(enable_pipette_focuser)
        self.cell_detector_model = str(cell_detector_model).strip().lower()
        self.pipette_detector_model = str(pipette_detector_model).strip().lower()

    @QtCore.pyqtSlot()
    def run(self):
        result = {
            "pipette_detector": None,
            "cell_detector": None,
            "pipette_focuser": None,
            "pipette_detector_init_failed": False,
            "cell_detector_init_failed": False,
            "pipette_focuser_init_failed": False,
            "warnings": [],
        }
        try:
            if self.enable_pipette_detector:
                self.progress.emit("Initializing pipette detector...")
                try:
                    result["pipette_detector"] = _create_pipette_detector(self.pipette_detector_model)
                except Exception as exc:
                    result["pipette_detector_init_failed"] = True
                    result["warnings"].append(
                        f"{self.pipette_detector_model} pipette detector init failed: {exc}"
                    )

            if self.enable_cell_detector:
                detector_name = _cell_detector_display_name(self.cell_detector_model)
                self.progress.emit(f"Initializing {detector_name}...")
                try:
                    result["cell_detector"] = _create_cell_detector(self.cell_detector_model)
                except Exception as exc:
                    result["cell_detector_init_failed"] = True
                    result["warnings"].append(
                        f"{detector_name} init failed; disabling cell overlay: {exc}"
                    )

            if self.enable_pipette_focuser:
                self.progress.emit("Initializing pipette focuser...")
                try:
                    from patcherbot.deepLearning.pipetteFocuser import PipetteFocuser
                    result["pipette_focuser"] = PipetteFocuser(model_path=load_moscow_geometry()["pipette_focuser_model_path"])
                except Exception as exc:
                    result["pipette_focuser_init_failed"] = True
                    result["warnings"].append(
                        f"PipetteFocuser init failed; disabling focus readout: {exc}"
                    )

            self.finished.emit(result)
        except Exception as exc:
            self.error.emit(f"Inference initialization failed: {exc}")

# ------------------- Main Integrated Window -------------------

class IntegratedTimeline(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Integrated Timeline and 3D Visualization")
        self.recorder_settings = load_settings()
        self.setGeometry(50, 50, 1600, 900)  # Adjusted size for better visibility

        # Central Widget
        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)

        # Main Layout
        self.main_layout = QVBoxLayout(self.central_widget)
        self.main_layout.setContentsMargins(10, 10, 10, 10)
        self.main_layout.setSpacing(10)

        # Top Layout: Image and Graphs/3D Plot
        self.top_layout = QHBoxLayout()
        self.top_layout.setSpacing(10)
        self.main_layout.addLayout(self.top_layout, stretch=8)  # Allocate most space to top_layout

        # Image Display
        self.image = QLabel("No Image loaded yet!")
        self.image.setAlignment(Qt.AlignCenter)
        self.image.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        self.image_frame = QFrame()
        image_layout = QVBoxLayout(self.image_frame)
        image_layout.addWidget(self.image)
        self.image_frame.setFrameShape(QFrame.StyledPanel)
        self.image_frame.setFrameShadow(QFrame.Sunken)
        self.image_frame.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        self.top_layout.addWidget(self.image_frame, stretch=1)  # Image takes 1 part

        # Graphs and 3D Plot
        self.graph_stack = QStackedWidget()
        self.graph_stack.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        # 2D Graphs Widget
        self.graph_frame = QFrame()
        self.graph_frame.setFrameShape(QFrame.StyledPanel)
        self.graph_frame.setFrameShadow(QFrame.Sunken)
        self.graph_frame.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.graph_frame.setMinimumSize(600, 400)  # Set minimum size for graph_frame

        self.graph_layout = QVBoxLayout(self.graph_frame)
        self.graph_layout.setContentsMargins(5, 5, 5, 5)
        self.graph_layout.setSpacing(5)

        self.graphics_layout = pg.GraphicsLayoutWidget()
        self.graphics_layout.addLabel("Load a recording to see ephys.")
        self.graph_scroll = QtWidgets.QScrollArea()
        self.graph_scroll.setFrameShape(QFrame.NoFrame)
        self.graph_scroll.setWidgetResizable(True)
        self.graph_scroll.setWidget(self.graphics_layout)
        self.graph_layout.addWidget(self.graph_scroll)
        self.plots = []
        self.graph_curves = {}

        self.graph_stack.addWidget(self.graph_frame)  # Add 2D graphs to stack

        # 3D Plot Widget
        self.three_d_view = GLViewWidgetWithGrid()
        self.graph_stack.addWidget(self.three_d_view)  # Add 3D view to stack

        # Aux Camera Widget (populated when data is available)
        self.aux_frame = QFrame()
        self.aux_frame.setFrameShape(QFrame.StyledPanel)
        self.aux_frame.setFrameShadow(QFrame.Sunken)
        self.aux_frame.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        aux_layout = QVBoxLayout(self.aux_frame)
        aux_layout.setContentsMargins(5, 5, 5, 5)
        aux_layout.setSpacing(5)
        self.aux_image_label = QLabel("Aux camera data not loaded.")
        self.aux_image_label.setAlignment(Qt.AlignCenter)
        self.aux_image_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        aux_layout.addWidget(self.aux_image_label)
        self.graph_stack.addWidget(self.aux_frame)  # Aux camera view

        self.view_widgets = {
            'graphs': self.graph_frame,
            'three_d': self.three_d_view,
            'aux': self.aux_frame
        }
        self.view_labels = {
            'graphs': "2D Graphs",
            'three_d': "3D View",
            'aux': "Aux Camera"
        }
        self.view_order = ['graphs', 'three_d']
        self.current_view_key = 'graphs'
        self.graph_stack.setCurrentWidget(self.graph_frame)

        self.top_layout.addWidget(self.graph_stack, stretch=1)  # Graphs take 1 part

        # Slider Frame
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setMaximumHeight(30)
        self.slider.setTickPosition(QSlider.NoTicks)
        self.slider.valueChanged.connect(self.slider_changed)
        self.slider.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

        self.slider_frame = QFrame()
        slider_layout = QHBoxLayout(self.slider_frame)
        slider_layout.setContentsMargins(0, 0, 0, 0)
        slider_layout.addWidget(self.slider)
        self.slider_frame.setFrameShape(QFrame.StyledPanel)
        self.slider_frame.setFrameShadow(QFrame.Sunken)
        self.slider_frame.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

        self.main_layout.addWidget(self.slider_frame, stretch=1)  # Allocate less space

        # Middle Layout: Info and Buttons
        self.middle_layout = QVBoxLayout()
        self.middle_layout.setSpacing(5)

        # Info Frame
        self.info_frame = QFrame()
        info_frame_layout = QHBoxLayout(self.info_frame)
        info_frame_layout.setContentsMargins(5, 5, 5, 5)
        info_frame_layout.setSpacing(10)

        # Info Label
        self.info = QLabel("No info yet!")
        self.info.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self.info.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.info.setStyleSheet("color: white;")  # Ensure text is visible on dark background

        info_frame_layout.addWidget(self.info, stretch=1)

        self.pipette_selector = QComboBox()
        self.pipette_selector.setAccessibleName("Replay pipette")
        self.pipette_selector.setToolTip("Choose the pipette for movement readouts, state chapters, and export clip boundaries.")
        self.pipette_selector.currentIndexChanged.connect(self._on_pipette_changed)
        self.pipette_selector.hide()
        info_frame_layout.addWidget(self.pipette_selector)

        self.chapter_label = QLabel("Chapter:")
        info_frame_layout.addWidget(self.chapter_label)

        self.chapter_selector = QComboBox()
        self.chapter_selector.setMinimumWidth(240)
        self.chapter_selector.setMaximumWidth(360)
        self.chapter_selector.addItem("Entire Replay", (0, -1))
        self.chapter_selector.currentIndexChanged.connect(self._on_chapter_changed)
        info_frame_layout.addWidget(self.chapter_selector)

        self.state_indicator = QLineEdit("No state")
        self.state_indicator.setReadOnly(True)
        self.state_indicator.setFocusPolicy(Qt.NoFocus)
        self.state_indicator.setAlignment(Qt.AlignCenter)
        self.state_indicator.setMinimumWidth(180)
        self.state_indicator.setMaximumWidth(260)
        self.state_glow_effect = None
        self._last_state_indicator_key = ("__unset__", "__unset__")
        self._set_state_indicator(None)
        info_frame_layout.addWidget(self.state_indicator)

        # Buttons Layout
        self.buttons_layout = QHBoxLayout()
        self.buttons_layout.setSpacing(10)

        # Previous Timepoint Button
        self.prev_image_button = QPushButton("Previous Timepoint")
        self.prev_image_button.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.prev_image_button.clicked.connect(self.show_previous_timepoint)
        self.buttons_layout.addWidget(self.prev_image_button)

        # Next Timepoint Button
        self.next_image_button = QPushButton("Next Timepoint")
        self.next_image_button.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.next_image_button.clicked.connect(self.show_next_timepoint)
        self.buttons_layout.addWidget(self.next_image_button)

        # Play/Pause Button
        self.toggle_video_button = QPushButton("Play")
        self.toggle_video_button.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.toggle_video_button.clicked.connect(self.toggle_video)
        self.buttons_layout.addWidget(self.toggle_video_button)

        # Select Data Directory Button
        self.select_image_dir_button = QPushButton("Select Data Directory")
        self.select_image_dir_button.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.select_image_dir_button.clicked.connect(self.open_directory)
        self.buttons_layout.addWidget(self.select_image_dir_button)

        # Toggle View Button
        self.toggle_view_button = QPushButton("")
        self.toggle_view_button.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.toggle_view_button.clicked.connect(self.toggle_view)
        self.buttons_layout.addWidget(self.toggle_view_button)
        self.update_toggle_button_text()

        # Toggle Inference Button
        self.toggle_inference_button = QPushButton("")
        self.toggle_inference_button.setCheckable(True)
        self.toggle_inference_button.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.toggle_inference_button.clicked.connect(self.toggle_replay_inference)
        self.buttons_layout.addWidget(self.toggle_inference_button)

        self.cell_detector_model_label = QLabel("Cell model:")
        self.cell_detector_model_label.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.buttons_layout.addWidget(self.cell_detector_model_label)

        self.cell_detector_model_selector = QComboBox()
        self.cell_detector_model_selector.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.cell_detector_model_selector.addItem("PIDNet", CELL_DETECTOR_PIDNET)
        self.cell_detector_model_selector.addItem("YOLO", CELL_DETECTOR_YOLO)
        self.cell_detector_model_selector.setCurrentIndex(max(0, self.cell_detector_model_selector.findData(
            self.recorder_settings["cell_detector_model"])))
        self.cell_detector_model_selector.setToolTip(
            "Choose the cell detector used when replay inference is enabled."
        )
        self.cell_detector_model_selector.currentIndexChanged.connect(
            self._on_cell_detector_model_changed
        )
        self.buttons_layout.addWidget(self.cell_detector_model_selector)
        self.cell_detector_model_label.hide()
        self.cell_detector_model_selector.hide()

        self.settings_button = QPushButton("Settings")
        self.settings_button.clicked.connect(self.open_settings)
        self.buttons_layout.addWidget(self.settings_button)
        self.export_button = QPushButton("Export Videos")
        self.export_button.clicked.connect(self.export_videos)
        self.buttons_layout.addWidget(self.export_button)

        # Add a spacer to push buttons to the left
        self.buttons_layout.addStretch()

        # Add buttons layout to info_frame_layout

        # Add info_frame to middle_layout
        self.middle_layout.addWidget(self.info_frame)
        self.middle_layout.addLayout(self.buttons_layout)

        # Add middle_layout to main_layout
        self.main_layout.addLayout(self.middle_layout, stretch=1)  # Allocate less space

        # Initialize Data Manager
        self.data_manager = DataManager()

        # Inference/overlay settings (configure in-file as needed)
        self.enable_replay_inference = False
        self.enable_pipette_detector = self.recorder_settings["enable_pipette_detection"]
        self.enable_cell_detector = self.recorder_settings["enable_cell_detection"]
        self.enable_pipette_focuser = self.recorder_settings["enable_pipette_focus"]
        self.cell_detector_model = self.cell_detector_model_selector.currentData()
        self.pipette_detector_model = self.recorder_settings["pipette_detector_model"]
        self.overlay_point_radius = 6
        self.overlay_text_margin = 10

        # Lazy-loaded model holders and runtime state
        self._pipette_detector = None
        self._cell_detector = None
        self._pipette_focuser = None

        self._pipette_detector_init_failed = False
        self._cell_detector_init_failed = False
        self._pipette_focuser_init_failed = False
        self._frame_overlay_results = None
        self._cv2_unavailable_warned = False
        self._inference_disabled_notice_printed = False
        self._loading_dialog = None
        self._loading_elapsed_timer = None
        self._load_thread = None
        self._load_worker = None
        self._pending_directory = None
        self._inference_enable_thread = None
        self._inference_enable_worker = None

        self.toggle_inference_button.setChecked(self.enable_replay_inference)
        self.update_inference_toggle_button_text()

        # Initialize variables
        self.current_index = 0
        self._chapter_start_index = 0
        self._chapter_end_index = -1
        self.directory = None

        # Timer for playback
        self.timer = QTimer()
        self.interval = 33  # 33ms for ~30 frames per second
        self.timer.setInterval(self.interval)
        self.timer.timeout.connect(self.advance_timepoint)

        # Keyboard Shortcuts
        self.shortcut_left = QShortcut(QKeySequence(Qt.Key_Left), self)
        self.shortcut_left.activated.connect(self.show_previous_timepoint)
        self.shortcut_right = QShortcut(QKeySequence(Qt.Key_Right), self)
        self.shortcut_right.activated.connect(self.show_next_timepoint)

        # Styling
        self.apply_styles()

    def open_settings(self):
        if self._inference_enable_thread is not None and self._inference_enable_thread.isRunning():
            return
        was_playing = self.timer.isActive()
        self.timer.stop()
        previous_tracking = self.recorder_settings["tracking_states"]
        dialog = RecorderSettingsDialog(self.recorder_settings, self)
        if dialog.exec_() == QDialog.Accepted:
            self.recorder_settings = dialog.get_settings()
            self.enable_pipette_detector = self.recorder_settings["enable_pipette_detection"]
            self.enable_cell_detector = self.recorder_settings["enable_cell_detection"]
            self.enable_pipette_focuser = self.recorder_settings["enable_pipette_focus"]
            self.pipette_detector_model = self.recorder_settings["pipette_detector_model"]
            self.cell_detector_model_selector.setCurrentIndex(
                self.cell_detector_model_selector.findData(self.recorder_settings["cell_detector_model"]))
            self._pipette_detector = self._cell_detector = self._pipette_focuser = None
            self._pipette_detector_init_failed = False
            self._cell_detector_init_failed = False
            self._pipette_focuser_init_failed = False
            self._reset_inference_state()
            if previous_tracking != self.recorder_settings["tracking_states"]:
                self._populate_chapters(self.current_index)
            if self.enable_replay_inference:
                self.toggle_replay_inference(True)
            elif self.data_manager.image_paths:
                self.update_view()
        if was_playing and self._inference_enable_thread is None:
            self.timer.start()

    def export_videos(self):
        if not self.check_data_loaded():
            return
        if self._inference_enable_thread is not None and self._inference_enable_thread.isRunning():
            return
        directory = QFileDialog.getExistingDirectory(self, "Export videos to", self.directory or "")
        if not directory:
            return
        try:
            from recorder_export import export_recording
            settings = dict(self.recorder_settings)
            history = self.data_manager.recorded_geometry
            if history is not None and history.states:
                # Replay the recorded decisions without requiring a second model run.
                settings['export_inference'] = False
            outputs = export_recording(self, settings, directory)
            message = f"Exported {len(outputs)} video(s) to:\n{directory}"
            if getattr(self, "_export_cancelled", False):
                message += "\nExport cancelled; completed videos were retained."
            QMessageBox.information(self, "Video export", message)
        except Exception as exc:
            logger.exception("Video export failed")
            QMessageBox.critical(self, "Video export failed", str(exc))

    def apply_styles(self):
        """Apply dark theme styling to the application."""
        self.setStyleSheet("""
            QWidget {
                background-color: #2e2e2e;
                color: white;
            }
            QPushButton {
                background-color: #4a4a4a;
                color: white;
                border: 1px solid #5a5a5a;
                padding: 5px 10px;
                border-radius: 4px;
            }
            QPushButton:hover {
                background-color: #5a5a5a;
            }
            QSlider::groove:horizontal {
                height: 8px;
                background: #4a4a4a;
                border: 1px solid #5a5a5a;
                border-radius: 4px;
            }
            QSlider::handle:horizontal {
                background: #ffffff;
                border: 1px solid #5a5a5a;
                width: 14px;
                margin: -3px 0;
                border-radius: 7px;
            }
        """)

    def _ensure_state_glow_effect(self):
        effect = self.state_indicator.graphicsEffect()
        if effect is None or not isinstance(effect, QGraphicsDropShadowEffect):
            effect = QGraphicsDropShadowEffect(self.state_indicator)
            effect.setOffset(0, 0)
            effect.setBlurRadius(18)
            self.state_indicator.setGraphicsEffect(effect)
        self.state_glow_effect = effect
        return effect

    def _set_state_indicator(self, state_name, outcome_code=None):
        glow_effect = self._ensure_state_glow_effect()
        if state_name:
            # Outcome code colors:
            # 0 -> green (success), 1 -> red (failure), 2 -> yellow (abort), 3+ -> orange
            if outcome_code == 0:
                bg_color = "#0f3a1d"
                text_color = "#9dffb6"
                border_color = "#2ee66f"
                glow_color = QColor(46, 230, 111)
            elif outcome_code == 1:
                bg_color = "#3b1414"
                text_color = "#ffb0b0"
                border_color = "#ff5c5c"
                glow_color = QColor(255, 92, 92)
            elif outcome_code == 2:
                bg_color = "#3b320f"
                text_color = "#ffe88f"
                border_color = "#ffd84d"
                glow_color = QColor(255, 216, 77)
            else:
                bg_color = "#3a240f"
                text_color = "#ffc991"
                border_color = "#ff9e42"
                glow_color = QColor(255, 158, 66)

            self.state_indicator.setText(state_name)
            self.state_indicator.setStyleSheet(
                "QLineEdit { "
                f"background-color: {bg_color}; color: {text_color}; "
                f"border: 2px solid {border_color}; border-radius: 4px; padding: 4px 8px; font-weight: 600; }}"
            )
            glow_effect.setColor(glow_color)
            glow_effect.setEnabled(True)
        else:
            self.state_indicator.setText("No state")
            self.state_indicator.setStyleSheet(
                "QLineEdit { background-color: #3a3a3a; color: #d8d8d8; "
                "border: 1px solid #5a5a5a; border-radius: 4px; padding: 4px 8px; }"
            )
            glow_effect.setEnabled(False)
        self.state_indicator.update()

    def toggle_view(self):
        """Cycle through available right-side views."""
        next_view = self._get_next_view_key()
        if not next_view:
            return

        self.current_view_key = next_view
        target_widget = self.view_widgets[next_view]
        self.graph_stack.setCurrentWidget(target_widget)

        if next_view == 'aux':
            self.update_aux_image()

        self.update_toggle_button_text()

    def _get_next_view_key(self):
        if not self.view_order:
            return None
        try:
            current_index = self.view_order.index(self.current_view_key)
        except ValueError:
            self.current_view_key = self.view_order[0]
            current_index = 0
        return self.view_order[(current_index + 1) % len(self.view_order)]

    def update_toggle_button_text(self):
        next_view = self._get_next_view_key()
        if not next_view:
            self.toggle_view_button.setText("Switch View")
            return
        self.toggle_view_button.setText(f"Switch to {self.view_labels[next_view]}")

    def update_inference_toggle_button_text(self):
        if self.enable_replay_inference:
            self.toggle_inference_button.setText("Disable Inference")
        else:
            self.toggle_inference_button.setText("Enable Inference")

    def _show_loading_popup(self, message):
        self._close_loading_popup()
        dialog = QDialog(self)
        dialog.setModal(True)
        dialog.setWindowTitle("Loading Replay")
        dialog.setWindowFlags(dialog.windowFlags() & ~Qt.WindowContextHelpButtonHint)
        dialog.setMinimumWidth(420)

        layout = QVBoxLayout(dialog)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(10)

        title_label = QLabel("Loading data into view...")
        title_label.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        title_label.setStyleSheet("color: #7dff9b; font-weight: 700; font-size: 14px;")
        layout.addWidget(title_label)

        self._loading_message_label = QLabel(message)
        self._loading_message_label.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self._loading_message_label.setStyleSheet("color: #d9ffe3;")
        layout.addWidget(self._loading_message_label)

        self._loading_elapsed_label = QLabel("Elapsed: 0.0 s")
        self._loading_elapsed_label.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self._loading_elapsed_label.setStyleSheet("color: #9dffb6;")
        layout.addWidget(self._loading_elapsed_label)

        bar = QProgressBar(dialog)
        bar.setRange(0, 0)
        bar.setTextVisible(False)
        bar.setFixedHeight(14)
        bar.setStyleSheet(
            "QProgressBar {"
            "border: 1px solid #2e7d44; border-radius: 6px; background-color: #132318;"
            "}"
            "QProgressBar::chunk {"
            "background-color: #2ee66f;"
            "}"
        )
        layout.addWidget(bar)

        self._loading_dialog = dialog
        self._loading_elapsed_timer = QtCore.QElapsedTimer()
        self._loading_elapsed_timer.start()

        self._loading_tick_timer = QTimer(self)
        self._loading_tick_timer.setInterval(100)
        self._loading_tick_timer.timeout.connect(self._update_loading_popup_elapsed)
        self._loading_tick_timer.start()

        dialog.show()
        QApplication.processEvents()

    def _update_loading_popup_elapsed(self):
        if self._loading_dialog is None or self._loading_elapsed_timer is None:
            return
        try:
            elapsed_s = self._loading_elapsed_timer.elapsed() / 1000.0
        except Exception:
            elapsed_s = 0.0
        if hasattr(self, "_loading_elapsed_label") and self._loading_elapsed_label is not None:
            self._loading_elapsed_label.setText(f"Elapsed: {elapsed_s:.1f} s")
        QApplication.processEvents()

    def _set_loading_popup_message(self, message):
        if self._loading_dialog is None:
            return
        if hasattr(self, "_loading_message_label") and self._loading_message_label is not None:
            self._loading_message_label.setText(message)
        QApplication.processEvents()

    def _close_loading_popup(self):
        tick_timer = getattr(self, "_loading_tick_timer", None)
        if tick_timer is not None:
            try:
                tick_timer.stop()
            except Exception:
                pass
            self._loading_tick_timer = None
        dialog = self._loading_dialog
        self._loading_dialog = None
        self._loading_elapsed_timer = None
        self._loading_message_label = None
        self._loading_elapsed_label = None
        if dialog is not None:
            try:
                dialog.close()
            except Exception:
                pass

    def _start_directory_load_worker(self, directory):
        if self._load_thread is not None and self._load_thread.isRunning():
            self._close_loading_popup()
            QMessageBox.warning(self, "Loading In Progress", "A directory load is already running.")
            return

        self._pending_directory = directory
        self._load_thread = QtCore.QThread(self)
        self._load_worker = DirectoryLoadWorker(
            directory=directory,
            scaling_factor=self.data_manager.scaling_factor,
        )
        self._load_worker.moveToThread(self._load_thread)

        self._load_thread.started.connect(self._load_worker.run)
        self._load_worker.progress.connect(self._set_loading_popup_message)
        self._load_worker.finished.connect(self._on_directory_load_finished)
        self._load_worker.error.connect(self._on_directory_load_error)

        self._load_worker.finished.connect(self._load_thread.quit)
        self._load_worker.error.connect(self._load_thread.quit)
        self._load_worker.finished.connect(self._load_worker.deleteLater)
        self._load_worker.error.connect(self._load_worker.deleteLater)
        self._load_thread.finished.connect(self._load_thread.deleteLater)
        self._load_thread.finished.connect(self._on_directory_load_thread_finished)

        self._load_thread.start()

    def _on_directory_load_thread_finished(self):
        self._load_thread = None
        self._load_worker = None
        self._pending_directory = None

    def _on_directory_load_finished(self, loaded_manager):
        try:
            self.data_manager = loaded_manager
            self.directory = loaded_manager.directory or self._pending_directory
            self.info.setText(f"Loaded data from {self.directory}")
            self._last_state_indicator_key = ("__unset__", "__unset__")
            self.current_view_key = 'graphs'
            self.graph_stack.setCurrentWidget(self.view_widgets[self.current_view_key])
            self._reset_inference_state()
            self._geometry_camera_initialized = False
            self.refresh_view_order()
            self._populate_pipettes()
            self._configure_graph_curves()

            self._set_loading_popup_message("Preparing timeline chapters...")
            self._populate_chapters()

            self._set_loading_popup_message("Rendering first frame...")
            self.update_view()
        except Exception as exc:
            QMessageBox.critical(self, "Error", f"An unexpected error occurred: {exc}")
        finally:
            self._close_loading_popup()

    def _on_directory_load_error(self, title, message):
        self._close_loading_popup()
        QMessageBox.critical(self, title, message)

    def _start_inference_enable_worker(self):
        if self._inference_enable_thread is not None and self._inference_enable_thread.isRunning():
            return

        self._inference_enable_thread = QtCore.QThread(self)
        self._inference_enable_worker = InferenceEnableWorker(
            enable_pipette_detector=self.enable_pipette_detector,
            enable_cell_detector=self.enable_cell_detector,
            enable_pipette_focuser=self.enable_pipette_focuser,
            cell_detector_model=self.cell_detector_model,
            pipette_detector_model=self.pipette_detector_model,
        )
        self._inference_enable_worker.moveToThread(self._inference_enable_thread)

        self._inference_enable_thread.started.connect(self._inference_enable_worker.run)
        self._inference_enable_worker.progress.connect(self._set_loading_popup_message)
        self._inference_enable_worker.finished.connect(self._on_inference_enable_worker_finished)
        self._inference_enable_worker.error.connect(self._on_inference_enable_worker_error)

        self._inference_enable_worker.finished.connect(self._inference_enable_thread.quit)
        self._inference_enable_worker.error.connect(self._inference_enable_thread.quit)
        self._inference_enable_worker.finished.connect(self._inference_enable_worker.deleteLater)
        self._inference_enable_worker.error.connect(self._inference_enable_worker.deleteLater)
        self._inference_enable_thread.finished.connect(self._inference_enable_thread.deleteLater)
        self._inference_enable_thread.finished.connect(self._on_inference_enable_thread_finished)

        self._inference_enable_thread.start()

    def _on_inference_enable_thread_finished(self):
        self._inference_enable_thread = None
        self._inference_enable_worker = None

    def _on_inference_enable_worker_finished(self, result):
        try:
            self._pipette_detector = result.get("pipette_detector")
            self._cell_detector = result.get("cell_detector")
            self._pipette_focuser = result.get("pipette_focuser")
            self._pipette_detector_init_failed = bool(result.get("pipette_detector_init_failed", False))
            self._cell_detector_init_failed = bool(result.get("cell_detector_init_failed", False))
            self._pipette_focuser_init_failed = bool(result.get("pipette_focuser_init_failed", False))
            for warning_text in result.get("warnings", []):
                logger.warning(warning_text)
        except Exception as exc:
            logger.error("Failed to apply inference initialization results: %s", exc)
            self._on_inference_enable_worker_error(f"Inference initialization failed: {exc}")
            return

        self._complete_enable_inference()

    def _on_inference_enable_worker_error(self, message):
        logger.error("%s", message)
        self.enable_replay_inference = False
        self.toggle_inference_button.setChecked(False)
        self.update_inference_toggle_button_text()
        self.toggle_inference_button.setEnabled(True)
        self.cell_detector_model_selector.setEnabled(True)
        self._close_loading_popup()
        QMessageBox.critical(self, "Inference Error", message)

    def _complete_enable_inference(self):
        try:
            logger.info("Replay deep-learning inference enabled.")
            if self.data_manager.image_paths and 0 <= self.current_index < len(self.data_manager.image_paths):
                self._set_loading_popup_message("Rendering first inferred frame...")
                self.update_view()
        except Exception as exc:
            logger.error("Failed while enabling replay inference: %s", exc)
            self.enable_replay_inference = False
            self.toggle_inference_button.setChecked(False)
            self.update_inference_toggle_button_text()
            self.cell_detector_model_selector.setEnabled(True)
            QMessageBox.critical(self, "Inference Error", f"Failed to enable inference: {exc}")
        finally:
            self.toggle_inference_button.setEnabled(True)
            self._close_loading_popup()

    def toggle_replay_inference(self, checked):
        self.enable_replay_inference = bool(checked)
        self.update_inference_toggle_button_text()
        self.cell_detector_model_selector.setEnabled(not self.enable_replay_inference)

        if self.enable_replay_inference:
            self._inference_disabled_notice_printed = False
            self._show_loading_popup("Enabling deep-learning inference...")
            self._set_loading_popup_message("Initializing inference and loading models...")
            self.toggle_inference_button.setEnabled(False)
            self._start_inference_enable_worker()
            return

        logger.error("Replay deep-learning inference disabled by toggle; continuing without inference overlays.")
        self._frame_overlay_results = None
        if self.data_manager.image_paths and 0 <= self.current_index < len(self.data_manager.image_paths):
            self.display_image(self.data_manager.image_paths[self.current_index])

    def _on_cell_detector_model_changed(self):
        selected_model = self.cell_detector_model_selector.currentData()
        if selected_model is None:
            return
        self.cell_detector_model = str(selected_model).strip().lower()
        self.recorder_settings["cell_detector_model"] = self.cell_detector_model
        try:
            save_settings(self.recorder_settings)
        except OSError as exc:
            logger.warning("Unable to persist cell model selection: %s", exc)
        self._cell_detector = None
        self._cell_detector_init_failed = False
        self._reset_inference_state()

    def refresh_view_order(self):
        self.view_order = ['graphs', 'three_d']
        if self.data_manager.has_aux_images():
            self.view_order.append('aux')
        else:
            self.aux_image_label.setText("Aux camera data not loaded.")
            self.aux_image_label.setPixmap(QPixmap())

        if self.current_view_key not in self.view_order:
            self.current_view_key = 'graphs'
            self.graph_stack.setCurrentWidget(self.view_widgets[self.current_view_key])

        if self.current_view_key == 'aux':
            self.update_aux_image()

        self.update_toggle_button_text()

    def _reset_inference_state(self):
        self._frame_overlay_results = None

    def _ensure_pipette_detector(self):
        if self._pipette_detector is not None:
            return self._pipette_detector
        if self._pipette_detector_init_failed:
            return None
        try:
            self._pipette_detector = _create_pipette_detector(self.pipette_detector_model)
        except Exception as exc:
            self._pipette_detector_init_failed = True
            logger.warning("%s pipette detector init failed: %s", self.pipette_detector_model, exc)
            self._pipette_detector = None
        return self._pipette_detector

    def _ensure_cell_detector(self):
        if self._cell_detector is not None:
            return self._cell_detector
        if self._cell_detector_init_failed:
            return None
        detector_name = _cell_detector_display_name(self.cell_detector_model)
        try:
            self._cell_detector = _create_cell_detector(self.cell_detector_model)
        except Exception as exc:
            self._cell_detector_init_failed = True
            logger.warning("%s init failed; disabling cell overlay: %s", detector_name, exc)
            self._cell_detector = None
        return self._cell_detector

    def _ensure_pipette_focuser(self):
        if self._pipette_focuser is not None:
            return self._pipette_focuser
        if self._pipette_focuser_init_failed:
            return None
        try:
            from patcherbot.deepLearning.pipetteFocuser import PipetteFocuser
            self._pipette_focuser = PipetteFocuser(model_path=load_moscow_geometry()["pipette_focuser_model_path"])
        except Exception as exc:
            self._pipette_focuser_init_failed = True
            logger.warning("PipetteFocuser init failed; disabling focus readout: %s", exc)
            self._pipette_focuser = None
        return self._pipette_focuser

    @staticmethod
    def _normalize_point(point, width, height):
        if point is None:
            return None
        try:
            x = float(point[0])
            y = float(point[1])
        except Exception:
            return None
        if not np.isfinite([x, y]).all():
            return None
        x_i = int(round(x))
        y_i = int(round(y))
        if x_i < 0 or y_i < 0 or x_i >= int(width) or y_i >= int(height):
            return None
        return x_i, y_i

    def _run_frame_inference(self, image_path, active_state):
        self._frame_overlay_results = {
            "image_path": image_path,
            "pipette_point": None,
            "pipette_parameters": None,
            "cell_points": [],
            "focus_value": None,
            "target_cell": None,
            "cell_parameters": None,
        }

        if not self.enable_replay_inference:
            if not self._inference_disabled_notice_printed:
                logger.error("Replay deep-learning inference is disabled; continuing without inference overlays.")
                self._inference_disabled_notice_printed = True
            return
        self._inference_disabled_notice_printed = False
        if cv2 is None:
            if not self._cv2_unavailable_warned:
                logger.warning("OpenCV (cv2) is unavailable; replay inference overlays are disabled.")
                self._cv2_unavailable_warned = True
            return

        try:
            frame_bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
        except Exception as exc:
            logger.warning("Failed to read replay frame for inference %s: %s", image_path, exc)
            return

        if frame_bgr is None:
            logger.warning("Failed to read replay frame for inference: %s", image_path)
            return

        h, w = frame_bgr.shape[:2]

        if self.enable_pipette_detector:
            detector = self._ensure_pipette_detector()
            if detector is not None:
                try:
                    if hasattr(detector, "detect_pipette_details"):
                        details = detector.detect_pipette_details(frame_bgr)
                        self._frame_overlay_results["pipette_parameters"] = details
                        point = details.get("tip_xy")
                    else:
                        point = detector.detect_pipette(frame_bgr)
                    self._frame_overlay_results["pipette_point"] = self._normalize_point(point, w, h)
                except Exception as exc:
                    logger.warning("Pipette detector inference failed on replay frame: %s", exc)

        if self.enable_cell_detector:
            detector = self._ensure_cell_detector()
            if detector is not None:
                try:
                    detections = detector.detect_cells(frame_bgr, max_outputs=20)
                    self._frame_overlay_results["cell_points"] = [
                        point
                        for detection in detections
                        if (point := self._normalize_point(detection, w, h)) is not None
                    ]
                    if self.recorder_settings["centered_cell_only"] or uses_central_cell(active_state):
                        valid_detections = [d for d in detections if self._normalize_point(d, w, h) is not None]
                        target = select_central_cell(valid_detections, w, h)
                        self._frame_overlay_results["target_cell"] = target
                        if target is not None and uses_central_cell(active_state):
                            self._frame_overlay_results["cell_parameters"] = cell_inference_parameters(
                                target, w, h, pipette_point=self._frame_overlay_results["pipette_point"])
                        if self.recorder_settings["centered_cell_only"]:
                            self._frame_overlay_results["cell_points"] = [] if target is None else [
                                self._normalize_point(target, w, h)]
                except Exception as exc:
                    logger.warning("Cell detector inference failed on replay frame: %s", exc)

        if self.enable_pipette_focuser:
            focuser = self._ensure_pipette_focuser()
            if focuser is not None:
                try:
                    focus_value = float(focuser.get_pipette_focus_value(frame_bgr))
                    if np.isfinite(focus_value):
                        self._frame_overlay_results["focus_value"] = focus_value
                except Exception as exc:
                    logger.warning("Pipette focus inference failed on replay frame: %s", exc)

    def _draw_overlay_point(self, painter, point, color):
        if point is None:
            return
        try:
            x, y = int(point[0]), int(point[1])
        except Exception:
            return
        painter.setPen(QtGui.QPen(color, 2))
        painter.setBrush(QtGui.QBrush(color))
        painter.drawEllipse(QtCore.QPointF(float(x), float(y)), float(self.overlay_point_radius), float(self.overlay_point_radius))

    def _apply_frame_overlays(self, pixmap, image_path):
        if pixmap is None or pixmap.isNull():
            return pixmap
        overlay = self._frame_overlay_results or {}
        if overlay.get('image_path') != image_path:
            overlay = {}

        painter = QtGui.QPainter(pixmap)
        painter.setRenderHint(QtGui.QPainter.Antialiasing, True)

        history = self.data_manager.recorded_geometry
        timestamp = self.data_manager.extract_image_data(image_path)[1]
        recorded = history.at(timestamp) if history is not None else {}
        legend = []
        for key, label, color in (
                ('detected_tip_xy', 'Logged detection', QtGui.QColor(255, 140, 40)),
                ('calibrated_tip_xy', 'Calibrated tip', QtGui.QColor(0, 220, 255)),
                ('accepted_tip_xy', 'Accepted tip', QtGui.QColor(80, 255, 100)),
                ('cell_xy', 'Calibrated cell', QtGui.QColor(80, 140, 255)),
                ('accepted_cell_xy', 'Accepted cell', QtGui.QColor(255, 220, 0))):
            point = self._normalize_point(recorded.get(key), pixmap.width(), pixmap.height())
            if point is not None:
                self._draw_overlay_point(painter, point, color)
                legend.append((label, color))
        for index, (label, color) in enumerate(legend):
            painter.setPen(color)
            painter.drawText(10, 22 + 20 * index, label)
        painter.setPen(QtGui.QColor(255, 255, 255))
        status = recorded.get('status', 'Recorded geometry unavailable')
        if self.data_manager.has_secondary_pipettes:
            label = self.pipette_selector.currentText()
            status = f"{label} · {status}"
            if self.enable_replay_inference:
                painter.drawText(10, 42 + 20 * len(legend), "Camera inference · pipette identity unknown")
        painter.drawText(10, 22 + 20 * len(legend), status)

        self._draw_overlay_point(
            painter,
            overlay.get("pipette_point"),
            QtGui.QColor(255, 0, 0),
        )
        pipette_parameters = overlay.get("pipette_parameters") or {}
        if overlay.get("pipette_point") is not None:
            details = []
            for key, label in (("z_um", "Z (um)"), ("box_confidence", "XY confidence"), ("z_confidence", "Z confidence")):
                value = pipette_parameters.get(key)
                if value is not None:
                    details.append(f"{label}: {value:.2f}")
            if details:
                painter.setPen(QtGui.QPen(QtGui.QColor(255, 160, 150)))
                painter.drawText(pixmap.rect().adjusted(10, 10, -10, -10), Qt.AlignBottom | Qt.AlignLeft, "  ".join(details))
        for cell_point in overlay.get("cell_points", []):
            self._draw_overlay_point(painter, cell_point, QtGui.QColor(70, 150, 255))
        target = overlay.get("target_cell")
        if target is not None:
            painter.setPen(QtGui.QPen(QtGui.QColor(255, 220, 60), 2))
            painter.setBrush(Qt.NoBrush)
            painter.drawEllipse(QtCore.QPointF(float(target[0]), float(target[1])), 12.0, 12.0)
            parameters = overlay.get("cell_parameters") or {}
            confidence = parameters.get("confidence")
            label = f"Target cell ({int(target[0])}, {int(target[1])})"
            if confidence is not None:
                label += f"  confidence {confidence:.2f}"
            if parameters.get("tip_distance_um") is not None:
                label += f"  tip distance {parameters['tip_distance_um']:.1f} um (XY)"
            painter.drawText(QtCore.QPointF(float(target[0]) + 16, max(20.0, float(target[1]) - 16)), label)
        focus_value = overlay.get("focus_value")
        if focus_value is not None:
            text_rect = pixmap.rect().adjusted(
                self.overlay_text_margin,
                self.overlay_text_margin,
                -self.overlay_text_margin,
                -self.overlay_text_margin,
            )
            font = painter.font()
            font.setPointSize(12)
            font.setBold(True)
            painter.setFont(font)
            painter.setPen(QtGui.QPen(QtGui.QColor(0, 255, 0)))
            painter.drawText(
                text_rect,
                Qt.AlignTop | Qt.AlignRight,
                f"Focus: {focus_value:.2f}",
            )

        painter.end()
        return pixmap

    def _populate_pipettes(self):
        manager = self.data_manager
        with QtCore.QSignalBlocker(self.pipette_selector):
            self.pipette_selector.clear()
            for key in manager.pipette_ids:
                self.pipette_selector.addItem(key.replace("_", " ").capitalize(), key)
            self.pipette_selector.setCurrentIndex(self.pipette_selector.findData(manager.active_pipette))
        self.pipette_selector.setVisible(len(manager.pipette_ids) > 1)

    def _on_pipette_changed(self, index):
        key = self.pipette_selector.itemData(index)
        if key is None or key == self.data_manager.active_pipette:
            return
        self.data_manager.select_pipette(key)
        self._reset_inference_state()
        self._populate_chapters(self.current_index)
        self.update_view()

    def update_movement_info(self, timestamp):
        manager = self.data_manager
        entry = manager.get_closest_movement_entry(timestamp)
        stage = entry
        if stage is None:
            # All movement CSVs carry the same stage and microscope encoders.
            for key in manager.pipette_ids:
                stage = manager.get_closest_movement_entry(timestamp, key)
                if stage is not None:
                    break
        details = [f"{timestamp - manager.init_image_time:.2f} s"]
        if stage is not None:
            if manager.has_secondary_pipettes:
                x, y, z = stage['motors'][:3]
                details.extend((f"Stage XY ({x:.1f}, {y:.1f}) µm", f"Scope Z encoder {z:g}"))
            else:
                x, y = stage['stage']
                details.extend((f"Stage XY ({x:.3f}, {y:.3f}) mm", f"Microscope Z {stage['microscope_z']:.3f} mm"))
        pipette_label = manager.active_pipette.replace("_", " ").capitalize()
        if entry is None:
            details.append(f"{pipette_label} movement unavailable")
        elif manager.has_secondary_pipettes:
            x, y, z = entry['motors'][3:]
            details.append(f"{pipette_label} XYZ ({x:.1f}, {y:.1f}, {z:.1f}) µm")
        else:
            x, y, z = entry['pipette']
            details.append(f"{pipette_label} XYZ ({x:.3f}, {y:.3f}, {z:.3f}) mm")
        if not manager.graph_data:
            details.append(f"No signal recording for {pipette_label}")
        self.info.setText("  |  ".join(details))

    def _populate_chapters(self, frame_index=0):
        """Build selectable replay ranges from recorded state windows."""
        frame_count = len(self.data_manager.timestamps)
        full_end = frame_count - 1
        self._chapter_start_index = 0
        self._chapter_end_index = full_end
        self.current_index = max(0, min(frame_index, full_end))

        self.chapter_selector.blockSignals(True)
        self.slider.blockSignals(True)
        try:
            self.chapter_selector.clear()
            self.chapter_selector.addItem("Entire Replay", (0, full_end))

            occurrences = {}
            windows = self.data_manager.state_windows if self.recorder_settings["tracking_states"] else []
            for started, finished, state_name, outcome_code in windows:
                start_index = bisect.bisect_left(self.data_manager.timestamps, started)
                end_index = bisect.bisect_right(self.data_manager.timestamps, finished) - 1
                if start_index >= frame_count or end_index < start_index:
                    continue

                occurrences[state_name] = occurrences.get(state_name, 0) + 1
                display_name = state_name.replace("_", " ").title()
                label = f"{display_name} #{occurrences[state_name]}"
                if outcome_code is not None:
                    label += f" — outcome {outcome_code}"
                self.chapter_selector.addItem(label, (start_index, min(end_index, full_end)))

            self.chapter_selector.setCurrentIndex(0)
            self.slider.setMinimum(0)
            self.slider.setMaximum(max(0, full_end))
            self.slider.setValue(self.current_index)
        finally:
            self.slider.blockSignals(False)
            self.chapter_selector.blockSignals(False)

    def _on_chapter_changed(self, chapter_index):
        """Activate a chapter and constrain all replay navigation to its frames."""
        if not self.data_manager.image_paths:
            return
        chapter_range = self.chapter_selector.itemData(chapter_index)
        if not chapter_range or len(chapter_range) != 2:
            return

        start_index, end_index = (int(chapter_range[0]), int(chapter_range[1]))
        if end_index < start_index:
            return

        self.timer.stop()
        self.toggle_video_button.setText("Play")
        self._chapter_start_index = start_index
        self._chapter_end_index = end_index
        self.current_index = start_index

        self.slider.blockSignals(True)
        try:
            self.slider.setMinimum(start_index)
            self.slider.setMaximum(end_index)
            self.slider.setValue(start_index)
        finally:
            self.slider.blockSignals(False)
        self.update_view()

    def open_directory(self):
        """Open a directory dialog to select data directory."""
        directory = QFileDialog.getExistingDirectory(self, "Open Directory", "")
        if directory:
            self._show_loading_popup("Scanning files...")
            self._set_loading_popup_message("Loading camera, movement, and graph recordings...")
            self._start_directory_load_worker(directory)

    def check_data_loaded(self):
        """Check if data is loaded before allowing navigation."""
        if not self.data_manager.image_paths:
            QMessageBox.warning(self, "No Data Loaded", "Please load a directory with images first.")
            return False
        return True

    def show_previous_timepoint(self):
        """Show the previous timepoint."""
        if not self.check_data_loaded():
            return

        if self.current_index > self._chapter_start_index:
            self.current_index -= 1
            self.slider.setValue(self.current_index)

    def show_next_timepoint(self):
        """Show the next timepoint."""
        if not self.check_data_loaded():
            return

        if self.current_index < self._chapter_end_index:
            self.current_index += 1
            self.slider.setValue(self.current_index)

    def toggle_video(self):
        """Toggle play/pause functionality."""
        if not self.check_data_loaded():
            return

        if self.timer.isActive():
            self.toggle_video_button.setText("Play")
            self.timer.stop()
        else:
            self.toggle_video_button.setText("Pause")
            self.timer.start()

    def advance_timepoint(self):
        """Advance to the next timepoint during playback."""
        if not self.check_data_loaded():
            return

        if self.current_index < self._chapter_end_index:
            self.current_index += 1
            self.slider.setValue(self.current_index)
        else:
            self.toggle_video_button.setText("Play")
            self.timer.stop()

    def slider_changed(self, value):
        """Update view based on slider's position."""
        if not self.check_data_loaded():
            return

        self.current_index = value
        self.update_view()

    def update_view(self):
        """Update image, 2D graphs, and 3D plot based on current index."""
        image_path = self.data_manager.image_paths[self.current_index]
        current_timestamp = self.data_manager.timestamps[self.current_index]
        history = self.data_manager.recorded_geometry
        self._recorded_geometry = history.at(current_timestamp) if history is not None else {}
        active_state, outcome_code = self.data_manager.get_active_state_for_timestamp(current_timestamp)
        if not self.recorder_settings["tracking_states"]:
            active_state, outcome_code = None, None
        self._run_frame_inference(image_path, active_state)
        self.display_image(image_path)
        indicator_key = (active_state, outcome_code)
        if indicator_key != self._last_state_indicator_key:
            self._set_state_indicator(active_state, outcome_code)
            self._last_state_indicator_key = indicator_key
        if self.data_manager.has_aux_images():
            self.update_aux_image()
        self.update_graphs()
        self.update_3d_view()

    def display_image(self, image_path):
        """Display the image on the QLabel."""
        if not os.path.exists(image_path):
            QMessageBox.warning(self, "Error", f"Image file {image_path} does not exist.")
            return

        pixmap = QPixmap(image_path)
        if pixmap.isNull():
            QMessageBox.warning(self, "Error", "Unable to load image.")
        else:
            pixmap = self._apply_frame_overlays(pixmap, image_path)
            # Scale the pixmap to fit the label while maintaining aspect ratio
            scaled_pixmap = pixmap.scaled(
                self.image.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
            )
            self.image.setPixmap(scaled_pixmap)
            self.image.show()

    def update_aux_image(self):
        """Display the aux camera frame that matches the current timestamp."""
        if not self.data_manager.has_aux_images():
            return
        if not self.data_manager.timestamps:
            return
        if not (0 <= self.current_index < len(self.data_manager.timestamps)):
            return

        aux_image_path = self.data_manager.get_aux_image_for_timestamp(
            self.data_manager.timestamps[self.current_index]
        )
        if not aux_image_path or not os.path.exists(aux_image_path):
            self.aux_image_label.clear()
            self.aux_image_label.setText("Aux frame missing for this timepoint.")
            return

        pixmap = QPixmap(aux_image_path)
        if pixmap.isNull():
            self.aux_image_label.clear()
            self.aux_image_label.setText("Unable to load aux camera image.")
            return

        target_size = self.aux_image_label.size()
        if target_size.width() > 0 and target_size.height() > 0:
            pixmap = pixmap.scaled(
                target_size, Qt.KeepAspectRatio, Qt.SmoothTransformation
            )

        self.aux_image_label.setText("")
        self.aux_image_label.setPixmap(pixmap)
        self.aux_image_label.show()

    def resizeEvent(self, event):
        """Handle window resize events to scale the image appropriately."""
        if self.data_manager.image_paths and 0 <= self.current_index < len(self.data_manager.image_paths):
            self.display_image(self.data_manager.image_paths[self.current_index])
        if self.data_manager.has_aux_images() and self.current_view_key == 'aux':
            self.update_aux_image()
        super().resizeEvent(event)  # Ensure the base class resizeEvent is also called

    def _configure_graph_curves(self):
        self.graphics_layout.clear()
        self.plots.clear()
        self.graph_curves.clear()
        manager = self.data_manager
        keys = manager.graph_pipette_ids
        multiple = len(keys) > 1
        self.graphics_layout.setMinimumSize(275 * len(keys) if multiple else 0,
                                            540 if multiple else 0)
        self.graph_scroll.horizontalScrollBar().setValue(0)
        self.graph_scroll.verticalScrollBar().setValue(0)
        if not keys:
            self.graphics_layout.addLabel("No ephys recorded.")
            return
        metrics = (
            ('voltage', 'Voltage (V)', 'Sample', 'b'),
            ('current', 'Current (A)', 'Sample', 'r'),
            ('pressure', 'Pressure (mbar)', 'Time (s)', 'g'),
            ('resistance', 'Resistance (MΩ)', 'Time (s)', 'm'),
        )
        for column, key in enumerate(keys):
            label = key.replace('_', ' ').capitalize()
            channel_color = replay_pipette_color(key)
            show_header = manager.has_secondary_pipettes
            if show_header:
                self.graphics_layout.addLabel(label, row=0, col=column, colspan=1 if multiple else 2,
                                              color=channel_color, bold=True)
            curves = {}
            for index, (metric, axis_label, x_axis, metric_color) in enumerate(metrics):
                row, col = (index, column) if multiple else divmod(index, 2)
                plot = self.graphics_layout.addPlot(row=row + int(show_header), col=col)
                plot.setLabels(left=axis_label, bottom=x_axis)
                if not multiple:
                    plot.setTitle(metric.capitalize())
                pen = pg.mkPen(channel_color if show_header else metric_color, width=2)
                curves[metric] = plot.plot([], name=label, pen=pen)
                self.plots.append(plot)
            self.graph_curves[key] = curves

    def update_graphs(self):
        """Show each pipette's electrical and pressure signals at the camera time."""
        if not self.check_data_loaded():
            return
        timestamp = self.data_manager.timestamps[self.current_index]
        for key, curves in self.graph_curves.items():
            history = self.data_manager.get_graph_history(timestamp, key)
            entry = history[-1] if history else {}
            times = [row['time'] - self.data_manager.init_image_time for row in history]
            curves['voltage'].setData(entry.get('voltage', []))
            curves['current'].setData(entry.get('current', []))
            curves['pressure'].setData(times, [row['pressure'] for row in history])
            curves['resistance'].setData(times, [row['resistance'] for row in history])
        self.update_movement_info(timestamp)

    def _shared_rig_pose(self, timestamp, scene, positions=None):
        """Place the shared stage and objective in the displayed tips' frame (mm)."""
        manager = self.data_manager
        clearance = (self.recorder_settings['microscope_offset_um'] * manager.scaling_factor
                     if self.recorder_settings['apply_microscope_offset'] else 0.)
        if positions is not None:
            if positions['microscope_z'] is not None:
                return positions['stage'], positions['microscope_z'], ''
            return positions['stage'], clearance, 'Schematic objective height'

        # Each movement CSV repeats the shared encoders. A near first sample
        # also covers cameras that started a fraction of a second earlier.
        sample = None
        home = None
        scope_scale = None
        for key, history in manager.geometry_by_pipette.items():
            if sample is None:
                entry = manager.get_closest_movement_entry(timestamp, key)
                if entry is not None and abs(entry['time'] - timestamp) <= 1.0:
                    sample = entry['motors']
            if history is None:
                continue
            idx = bisect.bisect_right(history.times, timestamp) - 1
            if idx >= 0:
                state = history.states[idx]
                if scope_scale is None:
                    scope_scale = state['scope_units_per_um']
                if scene == 'homes' and home is None and state['calibration'] is not None:
                    candidate = state['calibration']['home']
                    if candidate.shape == (6,) and np.isfinite(candidate).all():
                        home = candidate

        if sample is None:
            return (0., 0.), clearance, 'Rig schematic (no synchronized stage sample)'
        if home is not None:
            stage = (sample[:2] - home[3:5]) * manager.scaling_factor
            if scope_scale:
                z = (home[5] - sample[2] / scope_scale) * manager.scaling_factor
                return stage, z, ''
            return stage, clearance, 'Schematic objective height'

        # In the motor-displacement scene only relative travel is meaningful.
        # Use the same starting sample as the selected pipette when available.
        rows = manager.movement_data or next(rows for rows in manager.movement_by_pipette.values() if rows)
        origin = rows[0]['motors']
        stage = (sample[:2] - origin[:2]) * manager.scaling_factor
        if scope_scale:
            delta_z = (origin[2] - sample[2]) * manager.scaling_factor / scope_scale
            return stage, clearance + delta_z, 'Rig relative to start (schematic objective offset)'
        return stage, clearance, 'Rig relative to start (schematic objective height)'

    def _rig_tips(self, timestamp):
        manager = self.data_manager
        tips = {}
        calibrations = {}
        reference_z = None
        for key, history in manager.geometry_by_pipette.items():
            if history is None:
                continue
            calibration, motor = history.calibration_and_motor_at(timestamp)
            if calibration is not None:
                calibrations[key] = calibration
            if reference_z is None and calibration is not None:
                home = calibration['home']
                if home.shape == (6,) and np.isfinite(home).all():
                    reference_z = home[5]
            tip = calibrated_tip_from_home(calibration, motor)
            if tip is not None:
                tips[key] = tip
        selected = manager.active_pipette
        entry = manager.get_closest_movement_entry(timestamp)
        has_sample = entry is not None and abs(entry['time'] - timestamp) <= 1.0
        if tips and (selected in tips or not has_sample):
            # All tips share the optical axis and one Z datum, even when the
            # individual home positions were saved at different scope heights.
            for key, tip in tips.items():
                tip[2] += reference_z
                tips[key] = tip * manager.scaling_factor
            return tips, calibrations, 'Tips from saved homes (mm)', 'homes'

        # Without a calibration the motor coordinates of different manipulators
        # have unrelated origins. Show only the selected encoder's travel.
        rows = manager.movement_by_pipette.get(selected, [])
        if rows and has_sample:
            delta = (entry['motors'][3:] - rows[0]['motors'][3:]) * manager.scaling_factor
            return {selected: delta}, calibrations, f'{selected} motor displacement (mm)', selected
        return {}, calibrations, f'No synchronized movement for {selected}', selected

    def update_3d_view(self, timestamp=None):
        manager = self.data_manager
        if not self.check_data_loaded() or self.current_index >= len(manager.image_paths):
            return
        if timestamp is None:
            timestamp = manager.timestamps[self.current_index]
        view = self.three_d_view
        positions = (manager.recorded_geometry.at(timestamp).get('positions')
                     if manager.recorded_geometry is not None else None)
        selected = manager.active_pipette
        tips, calibrations, caption, scene = {}, {}, '', 'single'
        if manager.has_secondary_pipettes or positions is None:
            tips, calibrations, caption, scene = self._rig_tips(timestamp)
            if positions is not None:
                if scene == 'homes' and selected in tips:
                    # Both frames use inverse stage calibration for XY and
                    # positive-up Z, in mm. Translate all tips together so the
                    # selected tip coincides with its observed cell-relative pose.
                    offset = positions['pipette'] - tips[selected]
                    tips = {key: tip + offset for key, tip in tips.items()}
                else:
                    tips = {selected: positions['pipette']}
                caption = f'Tips relative to {selected} target cell (mm)'
                scene = ('cell', selected)
        if scene == selected:
            # Displacement is in the manipulator's local axes.
            calibrations = {}
        stage, scope, note = self._shared_rig_pose(timestamp, scene, positions)
        if note:
            caption = ' · '.join(filter(None, (caption, note)))
        if manager.has_secondary_pipettes:
            view.show_tips(tips, selected, caption, calibrations)
            legacy_tip = None
        else:
            view.show_tips({}, selected, caption)
            legacy_tip = positions['pipette'] if positions is not None else tips.get(selected)
        view.pipette_mesh.setVisible(legacy_tip is not None)
        view.stage_mesh.setVisible(stage is not None)
        view.microscope_mesh.setVisible(scope is not None)
        view.update_objects(scope, stage, legacy_tip)
        self._reconstruction_positions = positions
        if positions is not None and not hasattr(self, '_cell_3d_marker'):
            self._cell_3d_marker = gl.GLScatterPlotItem(size=12, color=(1, .85, .2, 1), pxMode=True)
            view.addItem(self._cell_3d_marker)
        if hasattr(self, '_cell_3d_marker'):
            cell = positions.get('cell_position') if positions else None
            self._cell_3d_marker.setData(pos=np.array([cell]) if cell is not None else np.empty((0, 3)))
        if not getattr(self, '_geometry_camera_initialized', False) or scene != self._camera_scene:
            travel = None
            if scene == selected and tips:
                motors = np.array([row['motors'][3:] for row in manager.movement_data])
                travel = (motors - motors[0]) * manager.scaling_factor
            view.frame_rig(travel)
            self._camera_scene = scene
            self._geometry_camera_initialized = True

# ------------------- Main Function -------------------

def main():
    app = QApplication(sys.argv)
    timeline = IntegratedTimeline()
    timeline.show()
    sys.exit(app.exec_())

if __name__ == '__main__':
    main()
