"""Synthetic cell detector for debugging without cells or a working model.

Returns a seeded, fixed-in-pixels layout of non-overlapping circular cells. The
layout depends only on (seed, frame height, frame width), so every call (GUI
button, Observer per frame, focus sweep) returns the same cells. Image content
is ignored. Selected with ``cell_detector_type: fake`` in the calibration config.
"""
import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from patcherbot.deepLearning.CellDetector import CellDetector
from patcherbot.fluorescence.rois import disk_roi, roi_table, rois_to_detections

logger = logging.getLogger(__name__)

_warned = False


class FakeCellDetector(CellDetector):
    RADIUS_JITTER = 0.3      # each cell radius = radius_px * U(1 - j, 1 + j)
    SPACING_MARGIN_PX = 2.0  # min gap between neighbouring disks
    MAX_ATTEMPTS_PER_CELL = 200
    provides_footprints = True  # detect_rois pixels are the detector's own, not default disks

    def __init__(self, n_cells: int = 12, radius_px: float = 15.0, seed: int = 0,
                 conf: float = 0.20) -> None:
        super().__init__()
        global _warned
        self.n_cells = max(int(n_cells), 0)
        self.radius_px = max(float(radius_px), 1.0)
        self.seed = int(seed)
        # Attributes read by patching phases from the real detectors.
        self.conf_threshold = float(conf)
        self.cell_class = 0
        self.device = "cpu"
        self.model_type = "fake"
        self._layouts: Dict[Tuple[int, int], pd.DataFrame] = {}
        if not _warned:
            logger.warning("FAKE cell detector active - detections are synthetic "
                           "(%d cells, radius %.1f px, seed %d)", self.n_cells, self.radius_px, self.seed)
            _warned = True

    def reseed(self, seed: Optional[int] = None) -> None:
        """Switch to a new layout (a fresh random one if ``seed`` is None)."""
        self.seed = int(np.random.SeedSequence().entropy % (2 ** 31)) if seed is None else int(seed)
        self._layouts.clear()

    def detect_rois(self, img: np.ndarray) -> pd.DataFrame:
        """ROI table for ``img``: a frame (H, W), (H, W, C) or a movie (T, H, W).
        Only the frame size is used."""
        if img is None:
            return roi_table([])
        shape = self._frame_shape(img)
        if shape not in self._layouts:
            self._layouts[shape] = self._make_layout(shape)
        return self._layouts[shape].copy()

    def detect_cells(self, img: np.ndarray, max_outputs: Optional[int] = None) -> List[Tuple[int, int, float]]:
        return rois_to_detections(self.detect_rois(img), max_outputs=max_outputs)

    def detect_cell(self, img: np.ndarray) -> Optional[Tuple[int, int]]:
        detections = self.detect_cells(img, max_outputs=1)
        return detections[0][:2] if detections else None

    @staticmethod
    def _frame_shape(img: np.ndarray) -> Tuple[int, int]:
        shape = np.shape(img)
        if len(shape) == 3 and shape[-1] in (3, 4):  # colour frame (H, W, C)
            return int(shape[0]), int(shape[1])
        return int(shape[-2]), int(shape[-1])         # (H, W) or movie (T, H, W)

    def _make_layout(self, shape: Tuple[int, int]) -> pd.DataFrame:
        height, width = shape
        rng = np.random.default_rng([self.seed, height, width])
        placed: List[Tuple[float, float, float]] = []
        for _ in range(self.n_cells):
            radius = self.radius_px * rng.uniform(1 - self.RADIUS_JITTER, 1 + self.RADIUS_JITTER)
            margin = radius + self.SPACING_MARGIN_PX
            if width <= 2 * margin or height <= 2 * margin:
                break
            for _ in range(self.MAX_ATTEMPTS_PER_CELL):
                x = rng.uniform(margin, width - margin)
                y = rng.uniform(margin, height - margin)
                if all(np.hypot(x - px, y - py) >= radius + pr + self.SPACING_MARGIN_PX
                       for px, py, pr in placed):
                    placed.append((x, y, radius))
                    break
        if len(placed) < self.n_cells:
            logger.warning("Fake cell detector placed %d of %d cells in a %dx%d frame",
                           len(placed), self.n_cells, width, height)
        rows = [disk_roi(roi_id, x, y, radius, shape, cell_prob=rng.uniform(0.5, 1.0), source="fake")
                for roi_id, (x, y, radius) in enumerate(placed)]
        return roi_table(rows)
