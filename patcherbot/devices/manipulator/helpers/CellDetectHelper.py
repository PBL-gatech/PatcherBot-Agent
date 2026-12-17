import logging
from typing import List, Tuple

import numpy as np


class CellDetectHelper:
    """Run cell detection on the latest camera frame and display the results."""

    def __init__(self, camera, config=None):
        self.camera = camera
        self.config = config
        self.cellDetector = None
        self.last_rois = None

    def _ensure_detector(self):
        if self.cellDetector is None:
            from patcherbot.deepLearning.CellDetector import make_cell_detector

            self.cellDetector = make_cell_detector(self.config)
        return self.cellDetector

    def _latest_frame(self):
        frame = self.camera.last_raw_frame_data()
        return None if frame is None else frame[2]

    def detect_cells(self) -> List[Tuple[int, int, float]]:
        image = self._latest_frame()
        if image is None:
            self.camera.show_circles([])
            return []
        detections = self._ensure_detector().detect_cells(image)
        height, width = image.shape[:2]
        valid_detections = []
        for detection in detections if detections is not None else []:
            try:
                x, y, confidence = map(float, detection[:3])
            except (TypeError, ValueError):
                continue
            if np.isfinite([x, y, confidence]).all() and 0 <= round(x) < width and 0 <= round(y) < height:
                valid_detections.append((int(round(x)), int(round(y)), confidence))
        if getattr(self.cellDetector, "provides_footprints", False):
            # Detector gives real ROI footprints: show them as outlined ROIs.
            self._show_rois(self.cellDetector.detect_rois(image))
        else:
            self.camera.show_circles([(x, y) for x, y, _ in valid_detections])
        if valid_detections:
            logging.info("Cell detector locations: %s", valid_detections)
        else:
            logging.info("Cell detector: no cells detected.")
        return valid_detections

    def detect_rois(self):
        """Run ROI detection on the latest raw frame, keep and display the ROI table."""
        image = self._latest_frame()
        if image is None:
            self.camera.show_circles([])
            return None
        self.last_rois = self._ensure_detector().detect_rois(image)
        self._show_rois(self.last_rois)
        logging.info("Cell detector: %d ROIs", len(self.last_rois))
        return self.last_rois

    def _show_rois(self, rois):
        from patcherbot.fluorescence.rois import equivalent_radius

        circles = [] if rois is None else [
            (row.med_x, row.med_y, equivalent_radius(row.npix)) for row in rois.itertuples(index=False)]
        self.camera.show_circles(circles, duration=5.0, thickness=2)
