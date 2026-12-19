from __future__ import absolute_import

from types import MethodType

from PyQt5 import QtCore, QtWidgets
from PyQt5.QtCore import Qt, pyqtSignal, QObject
import PyQt5.QtGui as QtGui
import numpy as np
import logging
import qtawesome as qta

from PyQt5.QtWidgets import QFileDialog, QWidget,QMessageBox

from patcherbot.controller import TaskController
from patcherbot.utils.multipipette_helper import pipette_color, pipette_key_for, pipette_label, tint
from patcherbot.gui.tabs.experiment_book_tab import ExperimentBookTab
from patcherbot.gui.tabs.atlas_widget import AtlasWindow
from patcherbot.gui.tabs.show_cells import CellListWindow
from patcherbot.gui.manipulator import ManipulatorGui
from patcherbot.interface.patch import AutoPatchInterface
from patcherbot.interface.pipettes import PipetteInterface
from patcherbot.gui.ParamConfig import ParamConfig
from patcherbot.utils.RecordingStateManager import RecordingStateManager
from patcherbot.interface.base import command

from patcherbot.utils.movement_recorder import MovementRecorder
from patcherbot.utils.FileLogger import FileLogger
from datetime import datetime
import json
import pickle
import os

class PatchGui(ManipulatorGui):

    patch_command_signal = QtCore.pyqtSignal(MethodType, object)
    patch_reset_signal = QtCore.pyqtSignal(TaskController)

    def __init__(self, camera, aux_camera, pipette_interface: PipetteInterface, patch_interface: AutoPatchInterface, recording_state_manager: RecordingStateManager, with_tracking=False):
        super(PatchGui, self).__init__(camera, aux_camera, pipette_interface, with_tracking=with_tracking, recording_state_manager=recording_state_manager)

        self.setWindowTitle("Patch GUI")

        self.patch_interface = patch_interface
        self.pipette_interface = pipette_interface
        self.recording_state_manager = recording_state_manager
        self._cell_list_signature = None
        self.cell_list_window = CellListWindow(self)
        self.cell_list_window.closed.connect(self._cells_window_closed)
        self.cell_list_window.locate_requested.connect(self._locate_selected_cell)
        self.cell_list_window.remove_requested.connect(
            lambda cell_id: self._send_cell_command(self.patch_interface.remove_cell, cell_id))
        self.cell_list_window.move_requested.connect(
            lambda cell_id, delta: self._send_cell_command(
                self.patch_interface.move_cell, (cell_id, delta)))
        self.pipette_interface.active_pipette_changed.connect(
            lambda _key: self._refresh_cell_list_window(force=True))
        self.show_cells_button = QtWidgets.QPushButton("Show Cells")
        self.show_cells_button.setCheckable(True)
        self.show_cells_button.clicked.connect(self.toggle_cell_list_window)
        self.status_bar.insertPermanentWidget(0, self.show_cells_button)
        self.atlas_window = AtlasWindow(self)
        self.atlas_window.finished.connect(self._atlas_window_closed)
        self.show_atlas_button = QtWidgets.QPushButton("Show Atlas")
        self.show_atlas_button.setCheckable(True)
        self.show_atlas_button.clicked.connect(self.toggle_atlas_window)
        self.status_bar.insertPermanentWidget(1, self.show_atlas_button)
        self._cell_list_timer = QtCore.QTimer(self)
        self._cell_list_timer.setInterval(500)
        self._cell_list_timer.timeout.connect(self._refresh_cell_list_window)

        self.patch_interface.moveToThread(pipette_interface.thread())
        self._display_position_timer = QtCore.QTimer(self)
        self._display_position_timer.setInterval(50)
        self._display_position_timer.timeout.connect(
            lambda: self.patch_interface.update_camera_cell_list())
        self._display_position_timer.start()
        self.interface_signals[self.patch_interface] = (self.patch_command_signal,
                                                        self.patch_reset_signal)
        self.add_config_gui(self.patch_interface.config)
        self._add_protocol_config_gui()
        self.experiment_book_tab = self.add_config_gui(
            self.patch_interface.experiment_book_config,
            gui_class=ExperimentBookTab,
        )
        self.experiment_book_tab.attach_recording_state_manager(
            self.recording_state_manager
        )
        self.patch_interface.state_press_tally_changed.connect(
            self.experiment_book_tab.handle_state_press_tally
        )
        self.snapshot_captured.connect(self.experiment_book_tab.handle_snapshot)
        self.atlas_window.atlas_widget.saveRequested.connect(self._save_atlas_image)
        self._origin_busy = False
        self.patch_interface.origin_saved.connect(self._origin_saved)
        self.patch_interface.task_finished.connect(self._origin_task_finished)
        self.fluor_windows = []  # open Fluor Connection result windows (kept referenced)
        self.patch_interface.fluor_connection_ready.connect(self._show_fluor_connection)
        logging.debug("Added config GUI.")
        classic_patching_tab = ClassicPatchButtons(self.patch_interface, pipette_interface, self.start_task, self.interface_signals, self.recording_state_manager)
        self.classic_patching_tab = classic_patching_tab
        classic_patching_tab.origin_requested.connect(self._request_origin)
        # With several pipettes: a banner and frame in the active pipette's
        # colour around the tabs, an active-pipette indicator and the collision
        # guard in the status bar (the index buttons are in the 'multipipette' section).
        self._add_collision_guard_icon()
        if len(self.pipette_interface.calibrated_units) > 1:
            self._add_active_pipette_indicator()
            self.pipette_interface.active_pipette_changed.connect(self._show_active_pipette_color)
            self._show_active_pipette_color(self.pipette_interface.active_pipette)
        self.experiment_book_tab.reload_requested.connect(self._reload_book_details)
        self._last_book_tares = None
        self.pipette_interface.task_finished.connect(self._tare_task_finished)
        self.experiment_book_tab.save_details_button.clicked.connect(
            lambda: self._record_book_tares(self._current_tares()))
        self.add_tab(classic_patching_tab, 'PatcherBot Agent', index = 0)
        self.record_button.clicked.disconnect(self.toggle_recording)
        self.record_button.clicked.connect(classic_patching_tab.toggle_recording)
        self.record_button.setToolTip('Start/stop recording')
        self._recording_indicator_timer = QtCore.QTimer(self)
        self._recording_indicator_timer.timeout.connect(
            lambda: self.record_button.setChecked(self.recording_state_manager.is_recording_enabled())
        )
        self._recording_indicator_timer.start(100)

    # ---- active pipette (2+ pipettes) ----
    ACTIVE_PIPETTE_FRAME_PX = 7

    @QtCore.pyqtSlot(str)
    def _show_active_pipette_color(self, key):
        """Frame the tabs (PatcherBot Agent, Calibration, Patch, ...) in the
        active pipette's colour and name it in the status-bar indicator."""
        color = pipette_color(key)
        self.config_tab.setObjectName("ConfigTabs")
        self.config_tab.setStyleSheet(
            f"#ConfigTabs::pane {{ border: {self.ACTIVE_PIPETTE_FRAME_PX}px solid "
            f"{color}; border-radius: 4px; }}")
        self.active_pipette_indicator.setText(f" {pipette_label(key)} ")
        self.active_pipette_indicator.setStyleSheet(
            f"font-weight: bold; color: white; background-color: {color}; "
            f"padding: 2px 6px; border-radius: 4px;")

    def _add_active_pipette_indicator(self):
        """Status-bar label naming the active pipette, left of Switch View."""
        label = QtWidgets.QLabel()
        label.setToolTip("Active pipette (change it in the 'multipipette' section "
                         "of the PatcherBot Agent tab)")
        self.active_pipette_indicator = label
        index = self._status_widget_index(self.switch_view_button)
        if index is None:
            self.status_bar.addPermanentWidget(label)
        else:
            self.status_bar.insertPermanentWidget(index - 1, label)

    # ---- collision guard icon (status bar, 2+ pipettes) ----
    _GUARD_ICONS = {
        "off": ("fa.exclamation-triangle", "#f2c200"),
        "unlocated": ("fa.shield", "#ff8c00"),
        "on": ("fa.shield", "#2e9e44"),
    }

    def _add_collision_guard_icon(self):
        """Status-bar toggle for the collision guard, next to the record button.
        Green shield = on; orange shield = on but a pipette can't be located (so
        isn't protected); yellow warning sign = off. The tooltip explains."""
        self.collision_guard_button = None
        if len(self.pipette_interface.calibrated_units) < 2:
            return
        button = QtWidgets.QToolButton(clicked=self._toggle_collision_guard)
        button.setAutoRaise(True)
        self.collision_guard_button = button
        self._guard_state = None
        self._insert_status_widget_after(self.record_button, button)
        self._guard_timer = QtCore.QTimer(self)
        self._guard_timer.setInterval(500)
        self._guard_timer.timeout.connect(self._refresh_collision_guard_icon)
        self._guard_timer.start()
        self.pipette_interface.collision_blocked.connect(self._show_collision_blocked)
        self._collision_box = None
        self._refresh_collision_guard_icon()

    def _status_widget_index(self, anchor):
        """QStatusBar index just after ``anchor`` (it counts every widget
        before it, normal and permanent); None if not found."""
        def find(layout):
            count = 0
            for i in range(layout.count()):
                item = layout.itemAt(i)
                if item.widget() is not None:
                    count += 1
                    if item.widget() is anchor:
                        return count
                elif item.layout() is not None:
                    found = find(item.layout())
                    if found is not None:
                        return found
            return None
        return find(self.status_bar.layout())

    def _insert_status_widget_after(self, anchor, widget):
        """Put ``widget`` right after ``anchor`` among the status bar's permanent widgets."""
        index = self._status_widget_index(anchor)
        if index is None:
            self.status_bar.addPermanentWidget(widget)
        else:
            self.status_bar.insertPermanentWidget(index, widget)

    def _toggle_collision_guard(self):
        enabled = not self.pipette_interface.collision_guard.status()["enabled"]
        command_signal = self.interface_signals[self.pipette_interface][0]
        command_signal.emit(self.pipette_interface.set_collision_guard, enabled)
        QtCore.QTimer.singleShot(100, self._refresh_collision_guard_icon)

    def _refresh_collision_guard_icon(self):
        button = self.collision_guard_button
        if button is None:
            return
        status = self.pipette_interface.collision_guard.status()  # no device access
        if not status["enabled"]:
            state = "off"
            tooltip = ("Collision guard is OFF: automatic pipette moves are not checked, so "
                       "pipettes can run into each other. Turn off only for debugging.\n"
                       "Click to turn it on.")
        elif status["unlocated"]:
            state = "unlocated"
            tooltip = ("Collision guard is ON, but these pipettes are not protected:\n"
                       + "\n".join(f"- {key}: {reason}" for key, reason in status["unlocated"].items())
                       + "\nClick to turn the guard off (debugging only).")
        else:
            state = "on"
            tooltip = ("Collision guard is ON: every automatic move keeps each pipette on its "
                       "own side of the others.\nClick to turn it off (debugging only).")
        if state != self._guard_state:
            name, color = self._GUARD_ICONS[state]
            button.setIcon(qta.icon(name, color=color))
            self._guard_state = state
        if button.toolTip() != tooltip:
            button.setToolTip(tooltip)

    @QtCore.pyqtSlot(str)
    def _show_collision_blocked(self, message):
        """Explain a refused move in a (non-blocking) dialog, one at a time."""
        box = getattr(self, "_collision_box", None)
        if box is not None and box.isVisible():
            box.setText(message)
            return
        box = QMessageBox(QMessageBox.Warning, "Collision guard", message, QMessageBox.Ok, self)
        box.setModal(False)
        box.show()
        self._collision_box = box

    def _show_fluor_connection(self, analysis, session):
        """Open the results of a Fluor Connection Detection run (GUI thread).
        Edits saved from the window rewrite the run's folder."""
        from patcherbot.fluorescence.viewer import make_viewer

        try:
            window = make_viewer(analysis, analysis.settings, out_dir=session.out_dir,
                                 status_note=session.status_text(), on_save=session.save)
        except Exception:
            logging.exception("Could not open the Fluor Connection results")
            QtWidgets.QMessageBox.warning(self, "Fluor connections",
                                          "Analysis finished but the viewer failed to open.\n"
                                          f"Results are in {session.out_dir}")
            return
        window.setWindowTitle(f"Fluor connections - {session.out_dir.name}")
        window.setAttribute(Qt.WA_DeleteOnClose)
        window.destroyed.connect(lambda *_, w=window: self.fluor_windows.remove(w) if w in self.fluor_windows else None)
        self.fluor_windows.append(window)
        window.show()

    def _add_protocol_config_gui(self):
        protocol_config = self.patch_interface.protocol_config
        widget = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(widget)
        selection_group = QtWidgets.QGroupBox("Run Protocols", widget)
        grid = QtWidgets.QGridLayout(selection_group)
        pipette_keys = list(self.patch_interface.protocol_selections)
        protocol_rows = (
            ("voltage_protocol", "Voltage"),
            ("current_protocol", "Current"),
            ("voltage_sweep_protocol", "Voltage Sweep"),
            ("holding_protocol", "Holding"),
            ("opto_random_wavelength_protocol", "Optogenetic Wavelength"),
            ("opto_random_power_protocol", "Optogenetic Power"),
            ("fluor_connection_protocol", "Fluor. Connections"),
        )

        grid.addWidget(QtWidgets.QLabel("Protocol"), 0, 0)
        # One frame per pipette column, behind its header and checkboxes:
        # border = pipette colour, fill = last Locate / Break in / Escape press
        # on that pipette (see _update_protocol_column). Added before the
        # widgets so it is drawn underneath them.
        self.protocol_column_frames = {}
        for column, pipette_key in enumerate(pipette_keys, start=1):
            frame = QtWidgets.QFrame()
            frame.setObjectName(f"protocolColumn_{pipette_key}")
            grid.addWidget(frame, 0, column, len(protocol_rows) + 1, 1)
            self.protocol_column_frames[pipette_key] = frame
            self._update_protocol_column(
                pipette_key, self.patch_interface.last_patch_button.get(pipette_key))
        self.patch_interface.patch_button_changed.connect(self._update_protocol_column)
        for column, pipette_key in enumerate(pipette_keys, start=1):
            grid.addWidget(QtWidgets.QLabel(pipette_label(pipette_key)), 0, column, alignment=Qt.AlignCenter)

        self.protocol_checkboxes = {}
        for row, (protocol_name, label) in enumerate(protocol_rows, start=1):
            grid.addWidget(QtWidgets.QLabel(label), row, 0)
            for column, pipette_key in enumerate(pipette_keys, start=1):
                checkbox = QtWidgets.QCheckBox()
                checkbox.setChecked(
                    self.patch_interface.protocol_selections[pipette_key][protocol_name]
                )
                checkbox.stateChanged.connect(
                    lambda state, key=pipette_key, name=protocol_name:
                    self.patch_interface.set_protocol_selection(
                        key, name, state == Qt.Checked
                    )
                )
                grid.addWidget(checkbox, row, column, alignment=Qt.AlignCenter)
                self.protocol_checkboxes[(pipette_key, protocol_name)] = checkbox

        layout.addWidget(selection_group)
        layout.addWidget(ParamConfig(protocol_config))
        layout.addStretch(1)
        self.add_tab(widget, protocol_config.name)

    # Fill of a pipette's Run Protocols column by the last of these buttons
    # pressed on it: share of the pipette colour mixed with white.
    _PROTOCOL_COLUMN_FILL = {None: 0.0, "escape": 0.0, "locate_cell": 0.25, "break_in": 0.5}

    @QtCore.pyqtSlot(str, str)
    def _update_protocol_column(self, pipette_key, state):
        frame = self.protocol_column_frames.get(pipette_key)
        if frame is None:
            return
        color = pipette_color(pipette_key)
        fill = tint(color, self._PROTOCOL_COLUMN_FILL.get(state or None, 0.0))
        # Scoped to this frame's objectName so the checkboxes keep their style.
        frame.setStyleSheet(
            f"QFrame#{frame.objectName()} {{ border: 2px solid {color}; "
            f"border-radius: 4px; background-color: {fill}; }}")

    def close(self):
        self.classic_patching_tab.movement_recorder.close()
        self._display_position_timer.stop()
        self.pipette_interface.display_positions = None
        return super(PatchGui, self).close()

    def _origin_experiment_details(self):
        book = self.experiment_book_tab
        if book.active_details is not None:
            return dict(book.active_details)
        return {key: str(getattr(book.config, key, "")) for key in
                ("experiment_name", "strain_culture", "gender", "age")}

    @QtCore.pyqtSlot(str)
    def _request_origin(self, axis):
        if self._origin_busy:
            return
        if (getattr(self, "running_task", None) is not None
                or self.patch_interface._current_controller is not None
                or self.pipette_interface._current_controller is not None):
            self.classic_patching_tab.set_origin_status(
                "Wait for the current movement/task to finish.", error=True)
            return
        request = {
            "experiment": self._origin_experiment_details(),
            "logger": self.experiment_book_tab.logger,
            "camera_interface": self.main_interface,
        }
        command = (self.patch_interface.save_x_origin if axis == "x"
                   else self.patch_interface.save_y_origin)
        self._origin_busy = True
        self.classic_patching_tab.set_origin_busy(True)
        self.classic_patching_tab.set_origin_status("Saving origin and microscope image...")
        self.start_task(command.task_description, self.patch_interface)
        self.patch_command_signal.emit(command, request)

    @QtCore.pyqtSlot(object, object)
    def _origin_saved(self, record, frame):
        if self._origin_experiment_details() != record["experiment"]:
            self.classic_patching_tab.set_origin_status(
                "Origin recorded for the previous experiment; current origin unchanged.", error=True)
            return
        self.patch_command_signal.emit(self.patch_interface.accept_origin, record)
        self.experiment_book_tab.add_origin_entry(record, frame)
        self.classic_patching_tab.set_origin_complete(record["axis"])
        self.classic_patching_tab.set_origin_status(
            record["axis"].upper() + " origin saved to Experiment Book.")

    @QtCore.pyqtSlot(int, object)
    def _origin_task_finished(self, exit_code, result):
        if not self._origin_busy:
            return
        self._origin_busy = False
        self.classic_patching_tab.set_origin_busy(False)
        if exit_code:
            self.classic_patching_tab.set_origin_status(
                "Origin not saved; see the task error for details.", error=True)

    def _setup_reload_busy(self):
        return (self.running_task is not None or self._origin_busy
                or self.patch_interface._current_controller is not None
                or self.pipette_interface._current_controller is not None)

    def _current_tares(self):
        # The book's tares are pipette_0's, like tare.pickle.
        return {name: [None if value is None else float(value) for value in values]
                for name, values in (("pipette", self.pipette_interface.pipette_tare(pipette_key_for(0))),
                                     ("stage", self.pipette_interface.tare_stage))}

    @QtCore.pyqtSlot(int, object)
    def _tare_task_finished(self, exit_code, message):
        if exit_code == 0 and isinstance(message, str) and message == 'Tared position written to file':
            self._record_book_tares(self._current_tares())

    def _record_book_tares(self, tares):
        if not self.experiment_book_tab.book_active:
            return
        snapshot = (self.experiment_book_tab.logger,
                    tuple(tares['pipette']), tuple(tares['stage']))
        # The existing command channel can report a successful command twice.
        if snapshot == self._last_book_tares:
            return
        try:
            self.experiment_book_tab.logger.write_tares(tares)
            self._last_book_tares = snapshot
        except Exception:
            logging.exception("Unable to record tares in Experiment Book")
            self.experiment_book_tab._set_status("Tares could not be saved to the book.", error=True)

    def _record_calibration_reload(self):
        book = self.experiment_book_tab
        reference = self.pipette_interface.loaded_calibration_reference
        timestamp = datetime.fromisoformat(reference["reloaded_at"])
        text = "\n".join([
            f"Calibration source: {reference['source_file']}",
            f"Source saved at: {reference['source_saved_at'] or 'not recorded in this older file'}",
            f"Source session folder: {reference['source_session']}",
            f"Reloaded at: {reference['reloaded_at']}",
        ])
        try:
            book.logger.write_note(text, timestamp)
            book._add_text_card("Reloaded Calibration", text, timestamp)
        except Exception:
            logging.exception("Calibration loaded but source history could not be recorded")
            book._set_status("Calibration loaded; source note could not be saved.", error=True)

    def _reload_book_details(self):
        book = self.experiment_book_tab
        if self._setup_reload_busy():
            book._set_status("Wait for the current movement/task to finish.", error=True)
            return
        source, _ = QFileDialog.getOpenFileName(
            self, "Reload Experiment Book Details",
            "experiments/Data/experiment_book_data", "Experiment Books (*.log)")
        if not source:
            return
        try:
            payload = book.logger.read_details(source)
            tares = payload["tares"]
            pipette_tares = None
            if tares is None:
                tare_path, _ = QFileDialog.getOpenFileName(
                    self, "Select saved tares (Cancel to keep current tares)",
                    "experiments/Data/calibration_data", "Saved Tares (*.pickle)")
                if tare_path:
                    with open(tare_path, "rb") as stream:
                        tares = pickle.load(stream)
                    # Other pipettes' display tares are saved next to tare.pickle.
                    sibling = os.path.join(os.path.dirname(tare_path), "tare_pipettes.pickle")
                    if os.path.isfile(sibling):
                        with open(sibling, "rb") as stream:
                            pipette_tares = pickle.load(stream)
            # Decode images before committing any imported runtime state.
            import cv2
            frames = {}
            for axis, record in payload["origins"].items():
                if record is not None:
                    frame = cv2.imread(record["image_path"], cv2.IMREAD_UNCHANGED)
                    if frame is None:
                        raise ValueError(f"Cannot read {axis.upper()} origin image")
                    frames[axis] = frame
            atlas_images = []
            for atlas in payload.get("atlases", []):
                image = QtGui.QImage(atlas["image_path"])
                if image.isNull():
                    raise ValueError(f"Cannot read saved atlas image: {atlas['image_path']}")
                atlas_images.append(image)
            if self._setup_reload_busy():
                raise ValueError("Wait for the current movement/task to finish.")
            payload = book.logger.import_details(source, tares=tares)
            self._last_book_tares = None
            for name, value in payload["details"].items():
                setattr(book.config, name, value)
            book.active_details = dict(payload["details"])
            book.book_active = True
            book.send_button.setEnabled(True)
            book._add_text_card("Reloaded Details", "\n".join(
                [f"Source: {payload['source_path']}",
                 f"Source first entry: {payload.get('source_started_at') or 'not recorded'}",
                 f"Details recorded at: {payload.get('details_saved_at') or 'not recorded'}"] +
                [f"{name}: {value}" for name, value in payload["details"].items()]),
                datetime.now().astimezone())
            for note in payload["notes"]:
                book._add_text_card("Imported Note", note["text"],
                                    datetime.fromisoformat(note["saved_at"]))
            for atlas, image in zip(payload.get("atlases", []), atlas_images):
                book.add_atlas_entry(atlas["image_path"], image, atlas["caption"],
                                     datetime.fromisoformat(atlas["saved_at"]), persist=False)
            self.classic_patching_tab.restore_tares(payload["tares"], pipette_tares)
            for axis, record in payload["origins"].items():
                if record is None:
                    continue
                self.patch_interface.origins[axis] = float(record["origins_um"][axis])
                book.add_origin_entry(record, frames[axis])
                self.classic_patching_tab.set_origin_complete(axis)
            message = "Book details, notes, atlas images, and available origins reloaded."
            if payload["tares"] is None:
                message += " No saved tares selected; current tares retained."
            book._set_status(message)
        except Exception as error:
            logging.exception("Unable to reload experiment book details")
            book._set_status(f"Details reload failed: {error}", error=True)

    def register_commands(self):
        super(PatchGui, self).register_commands()
        # self.register_mouse_action(Qt.LeftButton, Qt.ShiftModifier,
        #                            self.patch_interface.patch_with_move)
        self.register_mouse_action(Qt.LeftButton, Qt.NoModifier,
                                   self.patch_interface.add_cell)
        self.register_mouse_action(Qt.RightButton, Qt.ShiftModifier,
                                   self.patch_interface.handle_corner_right_click)
        self.register_key_action(Qt.Key_B, None,
                                 self.patch_interface.break_in)
        self.register_key_action(Qt.Key_F2, None,
                                 self.patch_interface.store_cleaning_position)
        self.register_key_action(Qt.Key_F3, None,
                                 self.patch_interface.store_rinsing_position)
        self.register_key_action(Qt.Key_F4, None,
                                 self.patch_interface.clean_pipette)

    def _save_atlas_image(self):
        atlas = self.atlas_window.atlas_widget
        book = self.experiment_book_tab
        if not book.book_active:
            atlas.status.setText("Save experiment details in the Experiment Book first.")
            return
        timestamp = datetime.now().astimezone()
        try:
            image, caption = atlas.snapshot()
            folder = self.main_interface.snap_image_recorder.camera_folder_path
            os.makedirs(folder, exist_ok=True)
            image_path = os.path.join(folder, f"atlas_{timestamp.strftime('%Y%m%d_%H%M%S_%f')}.png")
            if not image.save(image_path, "PNG"):
                raise OSError("Unable to write the atlas PNG.")
        except (OSError, ValueError) as error:
            logging.exception("Unable to save atlas image")
            atlas.status.setText(f"Atlas image could not be saved: {error}")
            return
        if book.add_atlas_entry(image_path, image, caption, timestamp):
            atlas.status.setText(f"Atlas image saved and added to Experiment Book: {image_path}")
        else:
            atlas.status.setText(f"Image saved to {image_path}, but could not be added to Experiment Book.")

    def toggle_atlas_window(self, checked=None):
        if checked is None:
            checked = self.show_atlas_button.isChecked()
        if checked:
            self.show_atlas_button.setText("Hide Atlas")
            self.atlas_window.show()
            self.atlas_window.raise_()
            self.atlas_window.activateWindow()
        else:
            self.atlas_window.close()

    def _atlas_window_closed(self, _result=None):
        self.show_atlas_button.setChecked(False)
        self.show_atlas_button.setText("Show Atlas")

    def toggle_cell_list_window(self, checked=None):
        if checked is None:
            checked = self.show_cells_button.isChecked()
        if checked:
            self.show_cells_button.setText("Hide Cells")
            self._refresh_cell_list_window(force=True)
            self.cell_list_window.show()
            self.cell_list_window.raise_()
            self.cell_list_window.activateWindow()
            self._cell_list_timer.start()
        else:
            self.cell_list_window.close()

    def _cells_window_closed(self):
        self._cell_list_timer.stop()
        if self.show_cells_button.isChecked():
            self.show_cells_button.blockSignals(True)
            self.show_cells_button.setChecked(False)
            self.show_cells_button.blockSignals(False)
        self.show_cells_button.setText("Show Cells")

    def _refresh_cell_list_window(self, force=False):
        if not self.cell_list_window.isVisible():
            return
        cells = list(self.patch_interface.cells_to_patch)
        try:
            stage_reference = self.patch_interface.current_autopatcher.calibrated_stage.reference_position()
        except Exception:
            stage_reference = None
        owners = {id(cell): self.patch_interface.cell_owner(cell) for cell in cells}
        owners = {cell_id: key for cell_id, key in owners.items() if key is not None}
        next_cell = self.patch_interface.next_cell()
        next_id = None if next_cell is None else id(next_cell)
        signature = tuple(id(cell) for cell in cells)
        full_refresh = force or (signature != self._cell_list_signature)
        self.cell_list_window.update_cells(cells, stage_reference, full_refresh=full_refresh,
                                           owners=owners, next_id=next_id)
        self._cell_list_signature = signature

    def _patch_task_running(self):
        return (self.patch_interface._current_controller is not None
                or self.pipette_interface._current_controller is not None)

    def _locate_selected_cell(self, cell_id):
        if self._patch_task_running():
            self.status_bar.showMessage("Wait for the current task to finish.", 5000)
            return
        command = self.patch_interface.locate_cell
        self.start_task(command.task_description, self.patch_interface)
        self.patch_command_signal.emit(command, cell_id)

    def _send_cell_command(self, command, argument):
        # Plain (non-blocking) commands, run on the interface's thread.
        self.patch_command_signal.emit(command, argument)
        QtCore.QTimer.singleShot(100, lambda: self._refresh_cell_list_window(force=True))

class CollapsibleGroupBox(QtWidgets.QGroupBox):
    def __init__(self, title="", parent=None):
        super(CollapsibleGroupBox, self).__init__(parent)
        self.setTitle("")  # Set the group box title to be blank to allow custom styling

        # Apply styles for rounded corners, grey borders, and consistent font
        self.setStyleSheet("""
            QGroupBox {
                border: 1px solid lightgray;  /* Light grey border */
                border-radius: 8px;           /* Rounded corners with 8px radius */
                margin-top: 10px;             /* Adjust top margin for visual separation */
                font-family: Arial, Helvetica, sans-serif;  /* Consistent font family */
                font-size: 14px;              /* Consistent font size for the group box */
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                subcontrol-position: top center;
                padding: 0 3px;
                font-weight: bold;            /* Bold for the group box title */
            }
            QWidget {
                background-color: #f9f9f9;    /* Light grey background for the content area */
                border-radius: 8px;
                font-family: Arial, Helvetica, sans-serif;  /* Consistent font family */
                font-size: 14px;              /* Consistent font size for content area */
            }
            QPushButton {
                background-color: #ffffff;     /* White background for buttons */
                border: 1px solid lightgray;   /* Light grey border for buttons */
                border-radius: 6px;            /* Slightly rounded corners for buttons */
                padding: 6px;                  /* Padding for a better button look */
                font-family: Arial, Helvetica, sans-serif;  /* Consistent font family */
                font-size: 14px;               /* Adjusted font size for buttons */
                outline: none;                 /* Remove default focus outline */
            }
            QPushButton:hover {
                background-color: rgba(173, 216, 230, 0.5);  /* Light blue with 50% transparency on hover */
                border: 1px solid #87CEEB;       /* Soft blue border on hover */
            }
            QPushButton:pressed {
                background-color: #d1e7ff;     /* Light blue when pressed for a subtle effect */
            }
            QPushButton:focus {
                border: 1px solid #87CEEB;      /* Consistent border color on focus (soft blue) */
                outline: none;                  /* Remove blue edge or highlight on focus */
            }
        """)

        # Create a toggle button (arrow) for expanding/collapsing
        self.toggle_button = QtWidgets.QToolButton()
        self.toggle_button.setStyleSheet("QToolButton { border: none; font-family: Arial, Helvetica, sans-serif; font-size: 14px; }")
        self.toggle_button.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.toggle_button.setArrowType(Qt.DownArrow)
        self.toggle_button.setText(title)
        self.toggle_button.setCheckable(True)
        self.toggle_button.setChecked(True)
        self.toggle_button.clicked.connect(self.on_toggle)

        # Layout for the toggle button
        self.header_layout = QtWidgets.QHBoxLayout()
        self.header_layout.addWidget(self.toggle_button, alignment=Qt.AlignLeft)
        self.header_layout.addStretch()

        # Content area
        self.content_area = QtWidgets.QWidget()
        self.content_layout = QtWidgets.QVBoxLayout()
        self.content_area.setLayout(self.content_layout)

        # Main layout of the collapsible group box
        self.main_layout = QtWidgets.QVBoxLayout()
        self.main_layout.addLayout(self.header_layout)
        self.main_layout.addWidget(self.content_area)
        self.main_layout.setContentsMargins(5, 5, 5, 5)  # Add some margin to create spacing inside
        self.setLayout(self.main_layout)

    def on_toggle(self):
        if self.toggle_button.isChecked():
            self.content_area.show()
            self.toggle_button.setArrowType(Qt.DownArrow)
        else:
            self.content_area.hide()
            self.toggle_button.setArrowType(Qt.RightArrow)

    def setContentLayout(self, layout):
        # Remove existing layout if any
        while self.content_layout.count():
            child = self.content_layout.takeAt(0)
            if child.widget():
                child.widget().setParent(None)
        self.content_layout.addLayout(layout)



class ButtonTabWidget(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        self.pos_update_timers = []
        self.pos_labels = []
        self.interface_signals = {}
        self.start_task = None
        self.section_buttons = {}  # Dictionary to store buttons by section
        self.section_button_map = {}  # section -> {button_name: button}
        self.active_buttons_by_section = {}  # section -> set(button_name)
        self.color_change_sections = []  # Sections that should change color on completion
        self.section_colors = {}  # Store custom colors for different sections


    def do_nothing(self):
        pass  # a dummy function for buttons that aren't implemented yet
    
    def run_sequential_commands(self, cmds, button=None, section=None, button_name=None, repeat=1):
        # Ensure cmds is a list
        if not isinstance(cmds, list):
            cmds = [cmds]
        else:
            cmds = self._flatten_sequential_cmds(cmds)
        try:
            repeat_count = max(1, int(repeat))
        except (TypeError, ValueError):
            repeat_count = 1
        if repeat_count > 1:
            cmds = cmds * repeat_count
            
        # Have the button immediately lose focus to prevent persistent outline
        if button:
            button.clearFocus()
            
        # Store the command list and reset index
        self._seq_cmds = cmds
        self._seq_index = 0
        self._seq_button = button
        self._seq_section = section
        self._seq_button_name = button_name
        self._seq_active_style = False
        
        # Special case for reset button in any section (assuming it contains "Clear" or "Reset")
        if (section in self.section_buttons and button and 
            ("Clear" in button_name or "Reset" in button_name)):
            # Reset all section button colors before running the command
            self._reset_section_button_colors(section)
        elif (
            button
            and section in self.active_buttons_by_section
            and button_name in self.active_buttons_by_section[section]
        ):
            self._set_button_active_style(button)
            self._seq_active_style = True
        
        self._run_next_seq_command()

    def _flatten_sequential_cmds(self, cmds):
        flat_cmds = []
        for cmd in cmds:
            if isinstance(cmd, list):
                flat_cmds.extend(self._flatten_sequential_cmds(cmd))
            else:
                flat_cmds.append(cmd)
        return flat_cmds

    def _reset_section_button_colors(self, section):
        """Reset colors for all buttons in a section"""
        if section in self.section_buttons:
            for button_info in self.section_buttons[section]:
                button = button_info[0]
                button.setStyleSheet("")  # This will revert to the style from CollapsibleGroupBox

    def _run_next_seq_command(self):
        if self._seq_index >= len(self._seq_cmds):
            # No more commands; sequence complete
            # Update button color if this section should change colors and it's not a reset button
            if (self._seq_section in self.color_change_sections and self._seq_button and 
                not any(reset_term in self._seq_button_name for reset_term in ["Clear", "Reset"])):
                # Get the color for this section, or use default blue
                color = self.section_colors.get(self._seq_section, "rgba(0, 0, 255, 0.3)")
                self._set_button_completion_style(self._seq_button, color)
            elif self._seq_active_style and self._seq_button:
                self._seq_button.setStyleSheet("")
            return

        # Rest of the method implementation unchanged
        cmd = self._seq_cmds[self._seq_index]
        self._seq_index += 1

        # Check if the command is asynchronous (has task_description)
        if hasattr(cmd, 'task_description'):
            interface = cmd.__self__
            # Define a temporary slot that waits for the command to finish
            def on_finished(exit_code, message):
                try:
                    interface.task_finished.disconnect(on_finished)
                except Exception:
                    pass
                if exit_code != 0 and self._seq_active_style and self._seq_button:
                    self._seq_button.setStyleSheet("")
                    self._seq_active_style = False
                if exit_code != 0 and self._seq_cmds == getattr(self, "pipette_calibration", None):
                    self._seq_index = len(self._seq_cmds)
                    return
                # Launch next command after current one finishes
                self._run_next_seq_command()
            # Connect to the task_finished signal
            interface.task_finished.connect(on_finished)
            # Start the task and execute the command
            self.start_task(cmd.task_description, interface)
            if interface in self.interface_signals:
                command_signal, _ = self.interface_signals[interface]
                command_signal.emit(cmd, None)
            else:
                cmd(None)
        else:
            # Synchronous command: run it immediately
            cmd()
            self._run_next_seq_command()


    def run_command(self, cmds, repeat=1):
        try:
            repeat_count = max(1, int(repeat))
        except (TypeError, ValueError):
            repeat_count = 1

        for _ in range(repeat_count):
            if isinstance(cmds, list):
                for cmd in cmds:
                    if isinstance(cmd, list):
                        for sub_cmd in cmd:
                            self.execute_command(sub_cmd)
                    else:
                        self.execute_command(cmd)
            else:
                self.execute_command(cmds)
    

    def execute_command(self, cmd):
        logging.info(f"Executing command: {cmd}")
        if hasattr(cmd, 'task_description'):
            self.start_task(cmd.task_description, cmd.__self__)
            if cmd.__self__ in self.interface_signals:
                command_signal, _ = self.interface_signals[cmd.__self__]
                command_signal.emit(cmd, None)
            else:
                cmd(None)
        else:
            cmd()

    def _set_button_completion_style(self, button, color="rgba(0, 0, 255, 0.3)"):
        if button is None:
            return
        button.setStyleSheet(f"""
            QPushButton {{
                background-color: {color}; 
                border: 1px solid lightgray;
                border-radius: 6px;
            }}
            QPushButton:hover {{
                background-color: rgba(173, 216, 230, 0.5);
                border: 1px solid #87CEEB;
            }}
            QPushButton:pressed {{
                background-color: #d1e7ff;
            }}
            QPushButton:focus {{
                border: 1px solid lightgray;
                outline: none;
            }}
        """)

    def _set_button_active_style(self, button, color="rgba(173, 216, 230, 0.5)"):
        self._set_button_completion_style(button, color)

    def addPositionBox(self, name: str, layout, update_func, tare_func=None, axes=['x', 'y', 'z']):
        # Use CollapsibleGroupBox instead of QGroupBox
        box = CollapsibleGroupBox(name)
        row = QtWidgets.QHBoxLayout()
        indices = []
        # Create a new row for each position
        for j, axis in enumerate(axes):
            # Create a label for the position
            label = QtWidgets.QLabel(f'{axis}: TODO')
            row.addWidget(label)

            indices.append(len(self.pos_labels))
            self.pos_labels.append(label)
        box.setContentLayout(row)
        layout.addWidget(box)

        if tare_func is not None:
            # Add a button to tare the manipulator
            tare_button = QtWidgets.QPushButton('Tare')
            tare_button.clicked.connect(lambda: tare_func())
            row.addWidget(tare_button)

        # Periodically update the position labels
        pos_timer = QtCore.QTimer()
        pos_timer.timeout.connect(lambda: update_func(indices))
        pos_timer.start(16)
        self.pos_update_timers.append(pos_timer)

    def positionAndTareBox(self, name: str, layout, update_func, tare_funcs, axes=['x', 'y', 'z']):
        # Use CollapsibleGroupBox instead of QGroupBox
        box = CollapsibleGroupBox(name)
        main_layout = QtWidgets.QHBoxLayout()
        indices = []

        for j, axis in enumerate(axes):
            axis_layout = QtWidgets.QVBoxLayout()

            # Create a label for the position
            label = QtWidgets.QLabel(f'{axis}: 0.00')
            axis_layout.addWidget(label)
            indices.append(len(self.pos_labels))
            self.pos_labels.append(label)

            # Add a button to tare the manipulator
            tare_button = QtWidgets.QPushButton(f'Tare {axis}')
            tare_button.clicked.connect(tare_funcs[j])
            axis_layout.addWidget(tare_button)

            main_layout.addLayout(axis_layout)

        box.setContentLayout(main_layout)
        layout.addWidget(box)

        # Periodically update the position labels
        pos_timer = QtCore.QTimer()
        pos_timer.timeout.connect(lambda: update_func(indices))
        pos_timer.start(16)
        self.pos_update_timers.append(pos_timer)

    def addButtonList(self, box_name: str, layout: QtWidgets.QVBoxLayout, buttonNames: list[list[str]], 
                    cmds, freq=None, sequential=False, change_color_on_complete=False, 
                    completion_color="rgba(0, 0, 255, 0.3)", change_color_during=None,
                    extra_widget=None):
        # Use CollapsibleGroupBox instead of QGroupBox
        box = CollapsibleGroupBox(box_name)
        rows = QtWidgets.QVBoxLayout()
        
        # Initialize list to store buttons for this section
        section_buttons = []
        
        # Store color change preference and custom color for this section
        if change_color_on_complete:
            self.color_change_sections.append(box_name)
            self.section_colors[box_name] = completion_color
        
        for i, buttons_in_row in enumerate(buttonNames):
            new_row = QtWidgets.QHBoxLayout()
            new_row.setAlignment(Qt.AlignLeft)

            for j, button_name in enumerate(buttons_in_row):
                button = QtWidgets.QPushButton(button_name)
                button.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
                button.setMinimumWidth(50)
                button.setMinimumHeight(50)

                button_freq = 1
                if freq is not None and i < len(freq) and j < len(freq[i]):
                    try:
                        button_freq = max(1, int(freq[i][j]))
                    except (TypeError, ValueError):
                        button_freq = 1
                
                # Track this button for this section
                section_buttons.append((button, i, j, button_name))
                self.section_button_map.setdefault(box_name, {})[button_name] = button

                # Use a lambda function with default arguments to correctly capture the command
                if i < len(cmds) and j < len(cmds[i]):
                    button_cmd = cmds[i][j]
                    if sequential:
                        button.clicked.connect(lambda state, cmd=button_cmd, btn=button, section=box_name, 
                                            name=button_name, repeat=button_freq: self.run_sequential_commands(cmd, btn, section, name, repeat))
                    else:
                        button.clicked.connect(lambda state, cmd=button_cmd, repeat=button_freq: self.run_command(cmd, repeat))
                else:
                    button.clicked.connect(self.do_nothing)

                new_row.addWidget(button)
            rows.addLayout(new_row)
        
        # Store buttons for this section
        self.section_buttons[box_name] = section_buttons
        if change_color_during:
            if change_color_during is True:
                active_names = {name for row in buttonNames for name in row}
            else:
                active_names = set(change_color_during)
            self.active_buttons_by_section[box_name] = active_names

        if extra_widget is not None:
            rows.addWidget(extra_widget)
        box.setContentLayout(rows)
        layout.addWidget(box)
        return section_buttons

    def get_section_button(self, section: str, name: str):
        return self.section_button_map.get(section, {}).get(name)


class FileSelector(QWidget):
    fileSelected = pyqtSignal(str)  # Signal to emit the selected file path

    def __init__(self):
        super().__init__()

    def open_file_dialog(self):
        # Open the file dialog in non-blocking mode
        options = QFileDialog.Options()
        options |= QFileDialog.ReadOnly
        file_name, _ = QFileDialog.getOpenFileName(self, 
                                                   "Select CSV File", 
                                                   "", 
                                                   "CSV Files (*.csv);;All Files (*)", 
                                                   options=options)
        if file_name:
            # Emit the signal with the selected file path
            self.fileSelected.emit(file_name)
class ClassicPatchButtons(ButtonTabWidget):
    origin_requested = QtCore.pyqtSignal(str)

    def __init__(self, patch_interface: AutoPatchInterface, pipette_interface: PipetteInterface, start_task, interface_signals, recording_state_manager: RecordingStateManager):
        super().__init__()
        self.patch_interface = patch_interface
        self.pipette_interface = pipette_interface

        self.start_task = start_task

        self.interface_signals = interface_signals

        self.recording_state_manager = recording_state_manager

        layout = QtWidgets.QVBoxLayout()
        layout.setAlignment(Qt.AlignTop)

        # Display tare per pipette; ``tare_pipette_pos`` is the active one's.
        self._tare_pipette_by_key = {}

        self.currx_stage_pos = [0, 0, 0]
        self.curry_stage_pos = [0, 0, 0]
        self.currz_stage_pos = [0, 0, 0]

        self.file_selector = FileSelector()


        movement_writers = FileLogger.for_pipettes(
            recording_state_manager, "movement_recording", pipette_interface.pipette_units)
        self.movement_recorder = MovementRecorder(
            recording_state_manager, pipette_interface, movement_writers)

        self.positionAndTareBox(
            'stage position (um)',
            layout,
            self.update_stage_pos_labels,
            tare_funcs=[self.tare_stage_x, self.tare_stage_y, self.tare_stage_z]
        )
        self.addPositionBox(
            'pipette position (um)',
            layout,
            self.update_pipette_pos_labels,
            tare_func=self.tare_pipette
        )

        self.stage_calibration = [self.pipette_interface.set_floor, self.pipette_interface.calibrate_stage, self.pipette_interface.move_to_calibration_height]
        self.pipette_calibration = [
            self.pipette_interface.calibrate_manipulator,
            self.patch_interface.store_calibration_positions,
            self.patch_interface.move_to_safe_space,
        ]
        self.pipette_cleaning_calibration = [self.patch_interface.store_cleaning_position,self.patch_interface.move_pipette_up,self.patch_interface.move_to_safe_space]


        origin_controls = QtWidgets.QWidget()
        origin_layout = QtWidgets.QVBoxLayout(origin_controls)
        origin_layout.setContentsMargins(0, 0, 0, 0)
        origin_row = QtWidgets.QHBoxLayout()
        self.origin_buttons = {}
        for axis in ("x", "y"):
            button = QtWidgets.QPushButton(axis.upper() + " Origin")
            button.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
            button.setMinimumSize(50, 50)
            button.clicked.connect(lambda checked, a=axis: self.origin_requested.emit(a))
            self.origin_buttons[axis] = button
            origin_row.addWidget(button)
        origin_layout.addLayout(origin_row)
        self.origin_status = QtWidgets.QLabel()
        self.origin_status.setWordWrap(True)
        self.origin_status.hide()
        origin_layout.addWidget(self.origin_status)

        # Add a box for calibration setup
        # buttonList = [['Calibrate Stage','Calibrate Pipette'],['set home space','set safe space'],['Store Cleaning Position'],['Clear Calibration']]
        buttonList = [['Calibrate Stage','Calibrate Pipette'],['Store Cleaning Position'],['Load Calibration','Clear Calibration']]
        cmds = [[self.stage_calibration, self.pipette_calibration],
                # [self.patch_interface.store_home_position, self.patch_interface.store_safe_position],
                [self.pipette_cleaning_calibration],
                [self.load_calibration, self.patch_interface.clear_positions]
        ]
        self.addButtonList('calibration', layout, buttonList, cmds, sequential=True, 
                        change_color_on_complete=True, completion_color="rgba(173, 216, 230, 0.5)",
                        extra_widget=origin_controls)
        load_button = self.get_section_button('calibration', 'Load Calibration')
        load_button.clicked.disconnect()
        load_button.clicked.connect(self.load_calibration)

        # Add a box for movement commands 
        buttonList = [
            ['Move to Safe Position','Move to Home Position'],
            ['Move to cell plane','Focus Stage'],
            ['Store corners', 'Start Scan'],
            ['Move group up', 'Move group down'],
            ['Center Pipette','Clean pipette','Focus Pipette'],
        ]
        cmds = [
            [self.patch_interface.move_to_safe_space, self.patch_interface.move_to_home_space],

            [self.pipette_interface.go_to_floor,self.pipette_interface.focus_stage],
            [
                self.patch_interface.start_selecting_corners,
                [[self.patch_interface.move_to_scan_start, self.start_recording, self.patch_interface.start_scan, self.stop_recording]],
            ],
            [self.patch_interface.move_group_up, self.patch_interface.move_group_down],
            [self.pipette_interface.center_pipette,self.patch_interface.clean_pipette,self.pipette_interface.focus_pipette]
        ]
        self.addButtonList('movement', layout, buttonList, cmds, sequential=True)

        # Find Pipette path
        self.pipette_location = [self.pipette_interface.center_pipette,self.pipette_interface.focus_pipette,self.pipette_interface.move_pipette_random,self.patch_interface.find_pipette]
        # add a box for testing controllability of the pipette and stage
        buttonList = [['Find Pipette','Test Pipette Movement'],
                      ['Detect Pipette','Detect Cells'],
                      ['Test Pipette Planar Drift', 'Follow Stage'],
                      ['Test Z-Stage Movement', 'Follow Stage Z'],
                      ['Test Pipette Z Drift', 'Test Z-Backlash']]
        cmds = [[self.pipette_location,self.pipette_interface.move_pipette_random_velocity],
                [self.pipette_interface.detect_pipette, self.patch_interface.detect_cells],
                # Follow Stage: random stage step, then the active pipette moves by the
                # step rotated by its pipette_z_rotation; the tip should end where it was.
                [self.patch_interface.test_pipette_planar_drift, self.pipette_interface.follow_stage],
                # Z drift: microscope cycles cell plane <-> calibration height by encoder only.
                # Follow Stage Z: random focal-plane moves within +-100 um of the start, the
                # pipette following each by the same distance; one image per move.
                [self.patch_interface.test_z_stage_movement, self.patch_interface.test_follow_stage_z],
                # Pipette Z drift: microscope fixed, pipette cycles focus <-> 250 um up, then focus from both sides (100 um down).
                # Z backlash: microscope 0 -> -100 um (up) -> +100 um in 10 um steps, imaging each.
                [self.patch_interface.test_pipette_z_drift, self.patch_interface.test_z_backlash]]
        freq = [[1, 3],
                [1, 1],
                [1, 1],
                [1, 1],
                [1, 1]]
        self.addButtonList('testing', layout, buttonList, cmds, freq=freq, sequential=True)

        # # Add a box for lamp commands
        buttonList = [['toggle shutter', 'toggle fluorescense'],['move cube left','move cube right'],
                      ['cell sorter LED']]
        cmds = [[ self.patch_interface.toggle_shutter, self.patch_interface.toggle_fluorescence],
                [self.patch_interface.move_cube_left, self.patch_interface.move_cube_right]
        ]
        self.addButtonList('fluorescence', layout, buttonList, cmds, sequential=True)
        # The LED button is a checkable on/off toggle, so it is wired here
        # instead of through the command list.
        self.cell_sorter_led_button = self.get_section_button('fluorescence', 'cell sorter LED')
        self.cell_sorter_led_button.setCheckable(True)
        self.cell_sorter_led_button.clicked.connect(self.toggle_cell_sorter_led)
        controller = self.pipette_interface.calibrated_cellsorter.cellsorterController
        if not hasattr(controller, 'set_led'):
            self.cell_sorter_led_button.setEnabled(False)
            self.cell_sorter_led_button.setToolTip(
                f'{type(controller).__name__} has no LED control; check '
                'cell_sorter_controller in the rig config.')

        self._add_multipipette_section(layout)

        # Add a box for patching commands
        buttonList = [['Select Cell','Remove Last Cell','Center on Cell'],
                      ['Locate Cell','Approach Cell','Hunt Cell'],
                      ['Gigaseal','Break-in','Escape Cell'],
                      ['Patch Cell','Run Protocols']]
        cmds = [[self.patch_interface.start_selecting_cells, self.patch_interface.remove_last_cell, self.patch_interface.center_on_cell],
                [self.patch_interface.locate_cell, self.patch_interface.approach_cell,
                 [self.start_recording,self.patch_interface.hunt_cell]],
                [[self.patch_interface.gigaseal], [self.patch_interface.break_in],
                 [self.stop_recording,  self.patch_interface.escape_cell]],
                [[self.start_recording,  self.patch_interface.patch, self.stop_recording],
                 [self.stop_recording,  self.patch_interface.run_protocols]]
]
        self.addButtonList('patching', layout, buttonList, cmds, sequential=True, change_color_during={
            'Locate Cell',
            'Approach Cell',
            'Hunt Cell',
            'Gigaseal',
            'Break-in',
            'Escape Cell',
            'Run Protocols',
        })

        # Add a box for Rig Recorder
        self.record_button = QtWidgets.QPushButton("Start Recording")
        self.record_button.clicked.connect(self.toggle_recording)
        self.record_button.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        self.record_button.setMinimumWidth(50)
        self.record_button.setMinimumHeight(50)
        layout.addWidget(self.record_button)

        self.setLayout(layout)
        QtWidgets.QApplication.instance().aboutToQuit.connect(self.movement_recorder.close)
        self.movement_recorder.start()

    def set_origin_busy(self, busy):
        for button in self.origin_buttons.values():
            button.setEnabled(not busy)

    def set_origin_status(self, message, error=False):
        self.origin_status.setText(message)
        self.origin_status.setVisible(error)
        for button in self.origin_buttons.values():
            button.setToolTip(message)

    def set_origin_complete(self, axis):
        self._set_button_completion_style(
            self.origin_buttons[axis], self.section_colors['calibration'])

    def restore_tares(self, tares, pipette_tares=None):
        """Restore display tares. ``tares['pipette']`` is pipette_0's;
        ``pipette_tares`` (from tare_pipettes.pickle) optionally holds every
        pipette's."""
        if tares is None:
            return
        stage = tares['stage']
        interface = self.pipette_interface
        per_pipette = {pipette_key_for(0): tares['pipette']}
        per_pipette.update(pipette_tares or {})
        for key, values in per_pipette.items():
            if key not in interface.calibrated_units or values is None:
                continue
            interface.set_pipette_tare(key, values)
            display = list(self._tare_pipette_by_key.get(key, [0, 0, 0]))
            for index, value in enumerate(values):
                if value is not None:
                    display[index] = value
            self._tare_pipette_by_key[key] = display
        interface.tare_stage = np.asarray(interface.tare_stage, dtype=object).copy()
        for index, value in enumerate(stage):
            if value is not None:
                interface.tare_stage[index] = value
        if stage[0] is not None:
            self.currx_stage_pos = [stage[0], 0, 0]
        if stage[1] is not None:
            self.curry_stage_pos = [0, stage[1], 0]
        if stage[2] is not None:
            scale = float(interface.calibration_config.microscope_units_per_um)
            self.currz_stage_pos = [0, 0, stage[2] * scale]

    def load_calibration(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, 'Load Calibration', 'experiments/Data/calibration_data',
            'Calibration Files (*.pickle);;All Files (*)')
        if file_path:
            self.load_calibration_file(file_path)

    def load_calibration_file(self, file_path):
        gui = self.window()
        if (getattr(gui, 'running_task', None) is not None
                or getattr(gui, '_origin_busy', False)
                or self.patch_interface._current_controller is not None
                or self.pipette_interface._current_controller is not None):
            QMessageBox.warning(self, 'Calibration Reload',
                                'Wait for the current movement/task to finish.')
            return
        button = self.get_section_button('calibration', 'Load Calibration')
        button.setStyleSheet('')
        try:
            self.patch_interface.read_calibration(file_path)
        except Exception as error:
            logging.exception('Failed to load calibration: %s', file_path)
            QMessageBox.critical(self, 'Calibration Load Failed', str(error))
            return
        # Blue confirms restored data; the pipette's offset-refresh flag remains active.
        for name in ('Load Calibration', 'Calibrate Stage', 'Calibrate Pipette'):
            self._set_button_completion_style(
                self.get_section_button('calibration', name),
                self.section_colors['calibration'])
        pipette_button = self.get_section_button('calibration', 'Calibrate Pipette')
        if self.pipette_interface.calibrated_unit.must_be_recalibrated:
            pipette_button.setToolTip('Calibration loaded; pipette offset refresh required.')
        else:
            pipette_button.setToolTip('Calibration loaded.')
        cleaning_button = self.get_section_button('calibration', 'Store Cleaning Position')
        if self.pipette_interface.cleaning_bath_position is not None:
            self._set_button_completion_style(cleaning_button, self.section_colors['calibration'])
        else:
            cleaning_button.setStyleSheet('')
        gui._record_calibration_reload()
        # Refresh only the displayed tip anchor; this command does not move hardware.
        self.execute_command(self.pipette_interface.detect_pipette)

    def test_movement(self):
        # check if recording is enabled
        if self.recording_state_manager.is_recording_enabled():
            # Opens the file selector dialog without blocking the main thread
            self.file_selector.fileSelected.connect(self.load_movement_file)  # Connect the signal to the slot
            self.file_selector.open_file_dialog()
        else:
            # if not recording then start recording
            self.toggle_recording()
            # Opens the file selector dialog without blocking the main thread
            self.file_selector.open_file_dialog()
        
    def load_movement_file(self, file_path):
        logging.info(f"Loading movement file: {file_path}")
        # # send file to the pipette interface
        self.patch_interface.send_movement_file(file_path)

        
    def toggle_recording(self):
        if self.recording_state_manager.is_recording_enabled():
            self.stop_recording()
        else:
            self.start_recording()

    def start_recording(self):
        self.recording_state_manager.set_recording(True)
        self.record_button.setText("Stop Recording")
        self.record_button.setStyleSheet("background-color: red; color: white;border-radius: 5px; padding: 5px;")
        logging.info("Recording started")

    def stop_recording(self):
        self.recording_state_manager.set_recording(False)
        self.record_button.setText("Start Recording")
        self.record_button.setStyleSheet("")
        logging.info("Recording stopped")

    def _update_cell_sorter_led_button_style(self, enabled: bool):
        if self.cell_sorter_led_button is None:
            return
        if enabled:
            self.cell_sorter_led_button.setStyleSheet("""
                QPushButton {
                    background-color: rgba(173, 216, 230, 0.5);
                    border: 1px solid lightgray;
                    border-radius: 6px;
                }
                QPushButton:hover {
                    background-color: rgba(173, 216, 230, 0.5);
                    border: 1px solid #87CEEB;
                }
                QPushButton:pressed {
                    background-color: #d1e7ff;
                }
                QPushButton:focus {
                    border: 1px solid lightgray;
                    outline: none;
                }
            """)
        else:
            self.cell_sorter_led_button.setStyleSheet("")

    def _set_cell_sorter_led_state(self, enabled: bool):
        if self.cell_sorter_led_button is not None and self.cell_sorter_led_button.isChecked() != enabled:
            self.cell_sorter_led_button.blockSignals(True)
            self.cell_sorter_led_button.setChecked(enabled)
            self.cell_sorter_led_button.blockSignals(False)
        self._update_cell_sorter_led_button_style(enabled)
        if enabled:
            self.patch_interface.cell_sorter_led_on()
        else:
            self.patch_interface.cell_sorter_led_off()

    def cell_sorter_led_off(self):
        self._set_cell_sorter_led_state(False)

    def cell_sorter_led_on(self):
        self._set_cell_sorter_led_state(True)

    def toggle_cell_sorter_led(self, checked=None):
        if self.cell_sorter_led_button is None:
            return
        enabled = self.cell_sorter_led_button.isChecked() if checked is None else bool(checked)
        self._set_cell_sorter_led_state(enabled)



    def closeEvent(self, event):
        self.movement_recorder.close()
        super(ClassicPatchButtons, self).closeEvent(event)

    @property
    def tare_pipette_pos(self):
        return self._tare_pipette_by_key.setdefault(self.pipette_interface.active_pipette, [0, 0, 0])

    @tare_pipette_pos.setter
    def tare_pipette_pos(self, value):
        self._tare_pipette_by_key[self.pipette_interface.active_pipette] = value

    def _add_multipipette_section(self, layout):
        """'multipipette' section (2+ pipettes only): Decrement/Increment
        Pipette Index change the active pipette, wrapping around (index
        modulo the number of pipettes)."""
        if len(self.pipette_interface.calibrated_units) < 2:
            return
        names = ['Decrement Pipette Index', 'Increment Pipette Index']
        self.addButtonList('multipipette', layout, [names], [])
        buttons = self.section_button_map['multipipette']
        for name, step in zip(names, (-1, +1)):
            buttons[name].clicked.connect(lambda checked, st=step: self._step_active_pipette(st))
        self.decrement_pipette_button = buttons[names[0]]
        self.increment_pipette_button = buttons[names[1]]
        self.pipette_interface.active_pipette_changed.connect(self._update_step_tooltips)
        self._update_step_tooltips(self.pipette_interface.active_pipette)

    @QtCore.pyqtSlot(str)
    def _update_step_tooltips(self, active_key):
        keys = list(self.pipette_interface.calibrated_units)
        for button, step in ((self.decrement_pipette_button, -1), (self.increment_pipette_button, +1)):
            target = keys[(keys.index(active_key) + step) % len(keys)]
            button.setToolTip(f"Active: {pipette_label(active_key)}. "
                              f"Click to switch to {pipette_label(target)}.")

    def _step_active_pipette(self, step):
        command_signal = self.interface_signals[self.pipette_interface][0]
        command_signal.emit(self.pipette_interface.step_active_pipette, step)

    def tare_pipette(self):
        currPos = self.pipette_interface.calibrated_unit.unit.position()
        self.tare_pipette_pos = currPos
        self.pipette_interface.tare_pipette = np.array(self.tare_pipette_pos)
        print("Tare pipette: ", self.tare_pipette_pos)
        self.pipette_interface.write_tare()

    def update_pipette_pos_labels(self, indices):
        sample = self.movement_recorder.latest
        if sample is None:
            return
        active = self.pipette_interface.active_pipette
        currPos = sample.pipettes[active] - self._tare_pipette_by_key.get(active, (0, 0, 0))

        for i, ind in enumerate(indices):
            label = self.pos_labels[ind]
            label.setText(f'{label.text().split(":")[0]}: {currPos[i]:.2f}')

    def tare_stage_x(self):
        xPos = self.pipette_interface.calibrated_stage.position(0)
        self.currx_stage_pos = [xPos, 0, 0]
        # update pipette controller stage tare at x position as a numpy array
        self.pipette_interface.tare_stage[0] = xPos
        print("Tare stage x: ", self.currx_stage_pos)
        self.pipette_interface.write_tare()

    def tare_stage_y(self):
        yPos = self.pipette_interface.calibrated_stage.position(1)
        self.curry_stage_pos = [0, yPos, 0]
        # update pipette controller stage tare at y position as a numpy array
        self.pipette_interface.tare_stage[1] = yPos
        print("Tare stage y: ", self.curry_stage_pos)
        self.pipette_interface.write_tare()

    def tare_stage_z(self):
        zPos = self.pipette_interface.microscope.position()
        self.currz_stage_pos = [0, 0, zPos]
        # update pipette controller stage tare at z position as a numpy array
        z_scale = self.pipette_interface.calibrated_unit.config.microscope_units_per_um
        self.pipette_interface.tare_stage[2] = zPos / z_scale
        print("Tare stage z: ", self.currz_stage_pos)
        self.pipette_interface.write_tare()

    def update_stage_pos_labels(self, indices):
        sample = self.movement_recorder.latest
        if sample is None:
            return
        xyRecPos = np.asarray(sample.stage[:2])
        zRecPos = sample.stage[2]
        xyPos = xyRecPos - self.currx_stage_pos[0:2] - self.curry_stage_pos[0:2]
        zPos = zRecPos - self.currz_stage_pos[2]
        for i, ind in enumerate(indices):
            label = self.pos_labels[ind]
            if i < 2:
                label.setText(f'{label.text().split(":")[0]}: {xyPos[i]:.2f}')
            else:
                # microscope.position() is controller units * scale, so one division
                # gives controller units and a second gives TRUE um.
                z_scale = self.pipette_interface.calibrated_unit.config.microscope_units_per_um
                label.setText(f'{label.text().split(":")[0]}: {zPos / z_scale / z_scale:.2f}')


