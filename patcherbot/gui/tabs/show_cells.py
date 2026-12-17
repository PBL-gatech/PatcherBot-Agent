"""Detected-cell list window."""
import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets
from PyQt5.QtCore import Qt

from patcherbot.utils.multipipette_helper import pipette_color, pipette_label


class CellListWindow(QtWidgets.QDialog):
    closed = QtCore.pyqtSignal()
    # Each carries the cell's id (id() of its list entry), not its row, so a
    # list change between click and handling can't act on the wrong cell.
    locate_requested = QtCore.pyqtSignal(object)
    remove_requested = QtCore.pyqtSignal(object)
    move_requested = QtCore.pyqtSignal(object, int)

    def __init__(self, parent=None, thumbnail_size=96):
        super().__init__(parent=parent)
        self.setWindowTitle("Selected Cells")
        self.setWindowFlags(self.windowFlags() | Qt.Tool)
        self.setAttribute(Qt.WA_ShowWithoutActivating)

        self.thumbnail_size = thumbnail_size
        self._cell_ids = []
        self.table = QtWidgets.QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels([
            "Image",
            "Fluo Image",
            "Cell",
            "Pipette",
            "Stage (px)",
            "Stage (um)",
        ])
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        self.table.setWordWrap(False)
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
        self.table.verticalHeader().setDefaultSectionSize(self.thumbnail_size + 12)

        self.locate_button = QtWidgets.QPushButton("Locate selected")
        self.locate_button.setToolTip("Run Locate Cell on this cell with the active pipette, "
                                      "which then claims it")
        self.remove_button = QtWidgets.QPushButton("Remove selected")
        self.up_button = QtWidgets.QPushButton("Move up")
        self.down_button = QtWidgets.QPushButton("Move down")
        self.locate_button.clicked.connect(lambda: self._emit_selected(self.locate_requested))
        self.remove_button.clicked.connect(lambda: self._emit_selected(self.remove_requested))
        self.up_button.clicked.connect(lambda: self._move_selected(-1))
        self.down_button.clicked.connect(lambda: self._move_selected(1))
        self._buttons = (self.locate_button, self.remove_button, self.up_button, self.down_button)
        buttons = QtWidgets.QHBoxLayout()
        for button in self._buttons:
            buttons.addWidget(button)
        self.table.itemSelectionChanged.connect(self._update_buttons)
        self._pending_select = None

        layout = QtWidgets.QVBoxLayout()
        layout.addWidget(self.table)
        layout.addLayout(buttons)
        self.setLayout(layout)
        self._update_buttons()

    def selected_cell_id(self):
        rows = self.table.selectionModel().selectedRows()
        if not rows or rows[0].row() >= len(self._cell_ids):
            return None
        return self._cell_ids[rows[0].row()]

    def _update_buttons(self):
        row = self.table.currentRow() if self.selected_cell_id() is not None else -1
        self.locate_button.setEnabled(row >= 0)
        self.remove_button.setEnabled(row >= 0)
        self.up_button.setEnabled(row > 0)
        self.down_button.setEnabled(0 <= row < len(self._cell_ids) - 1)

    def _emit_selected(self, signal):
        cell_id = self.selected_cell_id()
        if cell_id is not None:
            signal.emit(cell_id)

    def _move_selected(self, delta):
        cell_id = self.selected_cell_id()
        if cell_id is not None:
            self._pending_select = cell_id  # keep it selected at its new row
            self.move_requested.emit(cell_id, delta)

    def closeEvent(self, event):
        self.closed.emit()
        super().closeEvent(event)

    def update_cells(self, cells, stage_reference=None, full_refresh=True,
                     owners=None, next_id=None):
        """``owners`` maps cell id to the claiming pipette key; ``next_id`` is
        the cell the active pipette would take next."""
        owners = owners or {}
        selected = self._pending_select or self.selected_cell_id()
        self._pending_select = None
        if self.table.rowCount() != len(cells):
            self.table.setRowCount(len(cells))
            full_refresh = True
        self._cell_ids = [id(cell) for cell in cells]

        for row, cell in enumerate(cells):
            stage_px, img, stage_um, img_fluo = self._unpack_cell(cell)

            if full_refresh:
                self._set_image_cell(row, 0, img)
                self._set_image_cell(row, 1, img_fluo, empty_text="N/A")
                self._set_item(row, 2, str(row + 1))
                self._set_item(row, 4, self._format_vec(stage_px))
                self._set_item(row, 5, self._format_vec(stage_um))
            self._set_owner(row, owners.get(id(cell)), id(cell) == next_id)

        if selected in self._cell_ids:
            self.table.selectRow(self._cell_ids.index(selected))
        self._update_buttons()

    def _set_owner(self, row, owner, is_next):
        if owner is not None:
            text, background, foreground = pipette_label(owner), QtGui.QColor(pipette_color(owner)), Qt.white
        elif is_next:
            text, background, foreground = "next", QtGui.QColor("#d0d0d0"), Qt.black
        else:
            text, background, foreground = "", None, None
        self._set_item(row, 3, text)
        item = self.table.item(row, 3)
        item.setBackground(QtGui.QBrush(background) if background is not None else QtGui.QBrush())
        item.setForeground(QtGui.QBrush(foreground) if foreground is not None else QtGui.QBrush())
        item.setTextAlignment(Qt.AlignCenter)

    def _unpack_cell(self, cell):
        if cell is None:
            return None, None, None, None
        if len(cell) >= 4:
            return cell[0], cell[1], cell[2], cell[3]
        if len(cell) == 3:
            return cell[0], cell[1], cell[2], None
        return None, None, None, None

    def _set_item(self, row, col, text):
        item = self.table.item(row, col)
        if item is None:
            item = QtWidgets.QTableWidgetItem()
            item.setFlags(item.flags() ^ Qt.ItemIsEditable)
            self.table.setItem(row, col, item)
        item.setText(text)

    def _set_image_cell(self, row, col, image, empty_text=""):
        if image is None:
            self.table.removeCellWidget(row, col)
            item = QtWidgets.QTableWidgetItem(empty_text)
            item.setFlags(item.flags() ^ Qt.ItemIsEditable)
            self.table.setItem(row, col, item)
            return

        pixmap = self._image_to_pixmap(image)
        label = QtWidgets.QLabel()
        label.setAlignment(Qt.AlignCenter)
        if pixmap is not None:
            label.setPixmap(
                pixmap.scaled(
                    self.thumbnail_size,
                    self.thumbnail_size,
                    Qt.KeepAspectRatio,
                    Qt.SmoothTransformation,
                )
            )
        self.table.setCellWidget(row, col, label)

    def _image_to_pixmap(self, image):
        if image is None:
            return None
        img = np.array(image)
        if img.ndim == 2:
            img8 = self._normalize_to_uint8(img)
            q_image = QtGui.QImage(
                img8.data,
                img8.shape[1],
                img8.shape[0],
                img8.strides[0],
                QtGui.QImage.Format_Grayscale8,
            ).copy()
        else:
            img8 = self._normalize_to_uint8(img[..., 0])
            q_image = QtGui.QImage(
                img8.data,
                img8.shape[1],
                img8.shape[0],
                img8.strides[0],
                QtGui.QImage.Format_Grayscale8,
            ).copy()
        return QtGui.QPixmap.fromImage(q_image)

    def _normalize_to_uint8(self, img):
        img = img.astype(np.float32)
        min_val = float(np.min(img))
        max_val = float(np.max(img))
        if max_val > min_val:
            img = (img - min_val) / (max_val - min_val) * 255.0
        else:
            img = np.zeros_like(img, dtype=np.float32)
        return img.astype(np.uint8)

    def _format_vec(self, vec):
        if vec is None:
            return "N/A"
        arr = np.array(vec).astype(float).ravel()
        return ", ".join(f"{v:.1f}" for v in arr)

