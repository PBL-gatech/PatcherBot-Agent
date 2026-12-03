# coding=utf-8
from types import MethodType
import logging
import time

from PyQt5 import QtCore, QtGui, QtWidgets
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QFont
import numpy as np


from patcherbot.utils.RecordingStateManager import RecordingStateManager
from patcherbot.controller import TaskController
from patcherbot.gui import CameraGui
from patcherbot.interface import command
from patcherbot.devices.manipulator.calibratedunit import CalibrationError
from patcherbot.utils.multipipette_helper import pipette_color, pipette_label
import datetime
import cv2


class ManipulatorGui(CameraGui):

    pipette_command_signal = QtCore.pyqtSignal(MethodType, object)
    pipette_reset_signal = QtCore.pyqtSignal(TaskController)

    def __init__(self, camera, aux_camera, pipette_interface, with_tracking=False, recording_state_manager: RecordingStateManager = None):
        super(ManipulatorGui, self).__init__(camera, aux_camera=aux_camera, with_tracking=with_tracking, recording_state_manager=recording_state_manager)
        self.setWindowTitle("Pipette GUI")
        self.microscope_camera = camera
        self.pipette_camera = aux_camera
        self.interface = pipette_interface
        for video in (self.main_video, self.aux_video):
            if video is not None:
                video.recording_config = self.interface.calibration_config
        self.control_thread = QtCore.QThread()
        self.control_thread.setObjectName('PipetteControlThread')
        self.interface.moveToThread(self.control_thread)
        self.control_thread.start()
        self.interface_signals[self.interface] = (self.pipette_command_signal,
                                                  self.pipette_reset_signal)
        # Collision overlay first, so the other overlays are drawn on top of it.
        self.display_edit_funcs.append(self.draw_collision_overlay)
        self.display_edit_funcs.append(self.draw_scale_bar)
        self.display_edit_funcs.append(self.display_manipulator)
        self.display_edit_funcs.append(self.show_tip)
        self.add_config_gui(self.interface.calibration_config)

        # Collision overlay (Calibration tab > Collision): the active pipette's
        # allowed region, recomputed a few times a second while switched on.
        self._collision_region = None
        self._collision_region_error = None
        if len(getattr(self.interface, "calibrated_units", {})) > 1:
            self._collision_overlay_timer = QtCore.QTimer(self)
            self._collision_overlay_timer.setInterval(200)
            self._collision_overlay_timer.timeout.connect(self._refresh_collision_region)
            self._collision_overlay_timer.start()

        self.show_tip_on = False
        self.tip_x, self.tip_y = None, None
        self.tip_t0 = None

        # Stage position for display
        self._last_stage_measurement = None
        self._stage_position = (None, None, None)

        #number of images we've saved so far.  Allows images to have different names
        self.image_save_number = 0
        self.recording_state_manager = recording_state_manager
        if recording_state_manager is None:
            raise ValueError("RecordingStateManager must be provided")

    def display_manipulator(self, pixmap):
        '''
        Displays the number of the selected manipulator.
        '''
        if getattr(self, 'active_camera_role', 'main') != 'main':
            return
        painter = QtGui.QPainter(pixmap)
        pen = QtGui.QPen(QtGui.QColor(200, 0, 0, 125))
        painter.setPen(pen)
        painter.setFont(QFont("Arial", int(pixmap.height()/20)))
        c_x, c_y = pixmap.width() *19.0 / 20, pixmap.height() * 19.0 / 20

    # ---- collision overlay ----
    def _refresh_collision_region(self):
        """Recompute the active pipette's allowed region (only while the overlay is on)."""
        if not getattr(self.interface.calibration_config, "collision_overlay", False):
            self._collision_region = None
            return
        camera = self.microscope_camera
        try:
            key = self.interface.active_pipette
            stage_xy = np.asarray(self.interface.calibrated_stage.position(), dtype=float).reshape(-1)[:2]
            region = self.interface.collision_guard.allowed_region(
                key, stage_xy, (camera.width, camera.height))
        except Exception as error:  # e.g. a device busy or not yet calibrated
            message = f"Collision overlay unavailable: {error}"
            if message != self._collision_region_error:
                self._collision_region_error = message
                logging.getLogger(__name__).debug(message)
            self._collision_region = dict(key=None, reason=str(error), at=time.monotonic())
            return
        self._collision_region_error = None
        if region is not None:
            region = dict(region, key=key, at=time.monotonic(),
                          image_shape=(camera.height, camera.width))
        self._collision_region = region

    def draw_collision_overlay(self, pixmap):
        """Tint where the active pipette may move automatically in its colour;
        shade and hatch where the collision guard would stop it."""
        if getattr(self, 'active_camera_role', 'main') != 'main':
            return
        if not getattr(self.interface.calibration_config, "collision_overlay", False):
            return
        region = self._collision_region
        if region is None or time.monotonic() - region["at"] > 2.:
            return
        painter = QtGui.QPainter(pixmap)
        try:
            painter.setRenderHint(QtGui.QPainter.Antialiasing)
            painter.setFont(QFont("Arial", max(8, int(pixmap.height() / 45))))
            key = region.get("key")
            label = pipette_label(key) if key is not None else "Collision overlay"
            if region.get("reason") is not None:
                self._draw_overlay_text(painter, f"{label}: no collision limits shown "
                                                 f"({region['reason']})", QtGui.QColor("#ff8c00"))
                return
            camera = self.microscope_camera
            if region["image_shape"] != (camera.height, camera.width):
                return
            width, height = camera.width, camera.height
            sx, sy = pixmap.width() / width, pixmap.height() / height
            flipped = getattr(camera, "flipped", False)

            def to_display(point):
                x, y = float(point[0]), float(point[1])
                if flipped:
                    x = width - 1 - x
                return QtCore.QPointF(x * sx, y * sy)

            color = QtGui.QColor(pipette_color(key))
            whole = QtGui.QPainterPath()
            whole.addRect(QtCore.QRectF(0, 0, pixmap.width(), pixmap.height()))
            allowed = QtGui.QPainterPath()
            if len(region["allowed"]) >= 3:
                allowed.addPolygon(QtGui.QPolygonF([to_display(p) for p in region["allowed"]]))
                allowed.closeSubpath()
            forbidden = whole.subtracted(allowed)

            # Forbidden: dark shade + hatching in the pipette's colour.
            painter.fillPath(forbidden, QtGui.QColor(0, 0, 0, 80))
            hatch = QtGui.QColor(color)
            hatch.setAlpha(130)
            painter.fillPath(forbidden, QtGui.QBrush(hatch, Qt.BDiagPattern))
            # Allowed: light tint in the pipette's colour, solid outline at the limit.
            tint = QtGui.QColor(color)
            tint.setAlpha(45)
            painter.fillPath(allowed, tint)
            outline = QtGui.QColor(color)
            outline.setAlpha(220)
            pen = QtGui.QPen(outline, 2)
            pen.setCosmetic(True)
            painter.setPen(pen)
            painter.setBrush(Qt.NoBrush)
            painter.drawPath(allowed)

            # The other pipettes' tips (the limits go through them), in their colours.
            for other_key, tip in region["others"].items():
                ring = QtGui.QPen(QtGui.QColor(pipette_color(other_key)), 2)
                ring.setCosmetic(True)
                painter.setPen(ring)
                painter.drawEllipse(to_display(tip), 7, 7)

            guard = self.interface.collision_guard
            notes = []
            if not guard.enabled:
                notes.append("guard OFF")
            if not region["inside"]:
                notes.append("tip is past a limit: it may only move back")
            text = f"{label}: allowed region (tolerance {guard.tolerance:.0f} µm)"
            if notes:
                text += " - " + ", ".join(notes)
            self._draw_overlay_text(painter, text, color if not notes else QtGui.QColor("#f2c200"))
        finally:
            painter.end()

    @staticmethod
    def _draw_overlay_text(painter, text, color):
        metrics = painter.fontMetrics()
        x, y = 8, 8 + metrics.ascent()
        backing = QtCore.QRectF(4, 4, metrics.boundingRect(text).width() + 8, metrics.height() + 8)
        painter.fillRect(backing, QtGui.QColor(0, 0, 0, 140))
        painter.setPen(color)
        painter.drawText(x, y + 2, text)

    def draw_scale_bar(self, pixmap, text=True, autoscale=True,
                       position=True):
        if getattr(self, 'active_camera_role', 'main') != 'main':
            return
        if autoscale and not text:
            raise ValueError('Automatic scaling of the bar without showing text '
                             'will not be very helpful...')
        stage = self.interface.calibrated_stage
        camera_pixel_per_um = getattr(self.camera, 'pixel_per_um', None)
        if stage.calibrated or camera_pixel_per_um:
            pen_width = 4
            if camera_pixel_per_um is not None:
                bar_length = camera_pixel_per_um
            else:
                bar_length = stage.pixel_per_um()[0]
            scale = 1.0 * self.camera.width / pixmap.size().width()
            scaled_length = bar_length/scale
            if autoscale:
                lengths = np.array([1, 2, 5, 10, 20, 50, 100])
                if scaled_length*lengths[-1] < pen_width:
                    # even the longest bar is not long enough -- don't show
                    # any scale bar
                    return
                elif scaled_length*lengths[0] > 20*pen_width:
                    # the shortest bar is not short enough (>20x the width)
                    length_in_um = lengths[0]
                else:
                    # Use the length that gives a bar of about 10x its width
                    length_in_um = lengths[np.argmin(np.abs(scaled_length*lengths - 10*pen_width))]
            else:
                length_in_um = 10

            painter = QtGui.QPainter(pixmap)
            pen = QtGui.QPen(QtGui.QColor(0, 0, 0, 255))
            pen.setWidth(pen_width)
            painter.setPen(pen)
            c_x, c_y = pixmap.width() / 20, pixmap.height() * 19.0 / 20
            c_x = int(c_x)
            c_y = int(c_y)
            painter.drawLine(int(c_x), c_y,
                             int(c_x + round(length_in_um*scaled_length)), c_y)
            if text:
                painter.drawText(c_x, c_y - 10, '{}µm'.format(length_in_um))
            painter.end()

    def register_commands(self, manipulator_keys = True):
        super(ManipulatorGui, self).register_commands()

        if manipulator_keys:
            # Commands to move the stage
            # Note that we do not use the automatic documentation mechanism here,
            # as we one entry for every possible keypress
            modifiers = [Qt.NoModifier, Qt.AltModifier, Qt.ShiftModifier]
            distances = [0.4, 0.1, 1.0]
            self.help_window.register_custom_action('Stage',  'Arrows',
                                                    'Move stage')
            self.help_window.register_custom_action('Stage',
                                                    '/'.join(QtGui.QKeySequence(mod).toString()
                                                                 if mod is not Qt.NoModifier else 'No modifier'
                                                             for mod in modifiers),
                                                    'Move stage by ' + '/'.join(str(x) for x in distances) + ' µm')
            self.help_window.register_custom_action('Manipulators', 'A/S/W/D',
                                                    'Move pipette by in x/y direction')
            self.help_window.register_custom_action('Manipulators', 'Q/E',
                                                    'Move pipette by in z direction')
            self.help_window.register_custom_action('Manipulators',
                                                    '/'.join(QtGui.QKeySequence(mod).toString()
                                                                 if mod is not Qt.NoModifier else 'No modifier'
                                                             for mod in modifiers),
                                                    'Move pipette by ' + '/'.join(str(x) for x in distances) + ' µm')

            for modifier, distance in zip(modifiers, distances):
                self.register_key_action(Qt.Key_Up, modifier,
                                         self.interface.move_stage_vertical,
                                         argument=-distance, default_doc=False)
                self.register_key_action(Qt.Key_Down, modifier,
                                         self.interface.move_stage_vertical,
                                         argument=distance, default_doc=False)
                self.register_key_action(Qt.Key_Left, modifier,
                                         self.interface.move_stage_horizontal,
                                         argument=-distance, default_doc=False)
                self.register_key_action(Qt.Key_Right, modifier,
                                         self.interface.move_stage_horizontal,
                                         argument=distance, default_doc=False)
                self.register_key_action(Qt.Key_W, modifier,
                                         self.interface.move_pipette_y,
                                         argument=distance, default_doc=False)
                self.register_key_action(Qt.Key_S, modifier,
                                         self.interface.move_pipette_y,
                                         argument=-distance, default_doc=False)
                self.register_key_action(Qt.Key_A, modifier,
                                         self.interface.move_pipette_x,
                                         argument=distance, default_doc=False)
                self.register_key_action(Qt.Key_D, modifier,
                                         self.interface.move_pipette_x,
                                         argument=-distance, default_doc=False)
                self.register_key_action(Qt.Key_Q, modifier,
                                         self.interface.move_pipette_z,
                                         argument=distance, default_doc=False)
                self.register_key_action(Qt.Key_E, modifier,
                                         self.interface.move_pipette_z,
                                         argument=-distance, default_doc=False)

        # #save image command
        # self.register_key_action(Qt.Key_I, Qt.NoModifier,
        #                          self.save_image)

        # Show the tip
        self.register_key_action(Qt.Key_T, Qt.NoModifier,
                                 self.show_tip_switch)

        # Calibration commands
        self.register_key_action(Qt.Key_C, Qt.ControlModifier,
                                 self.interface.calibrate_stage)
        self.register_key_action(Qt.Key_C, Qt.NoModifier,
                                 self.interface.calibrate_manipulator)
        self.register_key_action(Qt.Key_F, Qt.ControlModifier,
                                 self.interface.focus_pipette)

        # Move pipette by clicking
        self.register_mouse_action(Qt.LeftButton, Qt.ShiftModifier,
                                   self.interface.move_pipette)

        # Move stage by clicking
        self.register_mouse_action(Qt.RightButton, Qt.NoModifier,
                                   self.interface.move_stage)

        # Microscope control
        self.register_key_action(Qt.Key_PageUp, None,
                                 self.interface.move_microscope,
                                 argument=10, default_doc=False)
        self.register_key_action(Qt.Key_PageDown, None,
                                 self.interface.move_microscope,
                                 argument=-10, default_doc=False)
        key_string = (QtGui.QKeySequence(Qt.Key_PageUp).toString() + '/' +
                      QtGui.QKeySequence(Qt.Key_PageDown).toString())
        self.help_window.register_custom_action('Microscope', key_string,
                                                'Move microscope up/down by 10µm')
        self.register_key_action(Qt.Key_F, None,
                                 self.interface.set_floor)
        self.register_key_action(Qt.Key_G, None,
                                 self.interface.go_to_floor)

        # Show configuration pane
        self.register_key_action(Qt.Key_P, None,
                                 self.configuration_keypress)

        # Toggle overlays
        self.register_key_action(Qt.Key_O, None,
                                 self.toggle_overlay)

    @command(category='Manipulators',
             description='Show the tip of selected manipulator')
    def show_tip_switch(self):
        try:
            self.tip_x, self.tip_y, _ = self.interface.calibrated_unit.reference_position()
            self.tip_t0 = time.time()
            self.show_tip_on = True
        except CalibrationError:  # not yet calibrated
            return

    def display_edit(self, pixmap, *, camera=None):
        if camera is self.main_camera and camera is not self.active_camera:
            # Cell overlays also belong in microscope recordings while the
            # operator views the auxiliary camera; pipette UI stays view-local.
            self.show_tip(pixmap, camera=camera, cell_only=True)
            return
        super().display_edit(pixmap, camera=camera)

    def show_tip(self, pixmap, *, camera=None, cell_only=False):
        """Render interface-supplied cell/pipette positions and the temporary tip."""
        if camera is None:
            if getattr(self, 'active_camera_role', 'main') != 'main':
                return
            camera = self.camera
        if not getattr(self, 'show_overlay', True):
            return
        width, height = camera.width, camera.height
        painter = QtGui.QPainter(pixmap)
        try:
            painter.scale(pixmap.width() / width, pixmap.height() / height)
            positions = getattr(self.interface, "display_positions", None)
            indicator_active = bool(positions and positions.get("alignment_active", False))
            if (positions is not None
                    and positions["image_shape"] == (height, width)
                    and 0 <= time.monotonic() - positions["at"] <= 1.):
                self.draw_position_markers(painter, positions['markers'], camera, cell_only=cell_only)
            self._draw_temporary_tip(painter, pixmap, camera,
                indicator_active=indicator_active, cell_only=cell_only)
        finally:
            painter.end()

    def _draw_temporary_tip(self, painter, pixmap, camera, *, indicator_active, cell_only):
        width = camera.width
        if self.show_tip_on and not indicator_active and not cell_only:
            if self.tip_x is not None and self.tip_y is not None:
                x = width - 1 - self.tip_x if camera.flipped else self.tip_x
                pen = QtGui.QPen(QtGui.QColor(0, 0, 200, 125), 3)
                pen.setCosmetic(True)
                painter.setPen(pen)
                scale = width / pixmap.width()
                painter.drawRect(QtCore.QRectF(x - 10 * scale, self.tip_y - 10 * scale,
                                              10 * scale, 10 * scale))
            if time.time() > self.tip_t0 + 1.:
                self.show_tip_on = False


    @command(category='Camera',
             description='Save the current image to the outputs folder')
    def save_image(self):
        #get the current image
        currImg = self.camera.get_16bit_image()

        #save the image
        cv2.imwrite(f'outputs/{self.image_save_number}.png', currImg)
        print(f'Saved image as outputs/{self.image_save_number}.png')
        self.image_save_number += 1


    def display_timer(self, pixmap):
        interface = self.interface
        painter = QtGui.QPainter(pixmap)
        pen = QtGui.QPen(QtGui.QColor(200, 0, 0, 125))
        pen.setWidth(1)
        painter.setPen(pen)
        c_x, c_y = pixmap.width() / 20, pixmap.height() / 20
        t = int(time.time() - interface.timer_t0)
        hours = t//3600
        minutes = (t-hours*3600)//60
        seconds = t-hours*3600-minutes*60
        painter.drawText(c_x, c_y, '{}'.format(datetime.time(hours,minutes,seconds)))
        painter.end()
