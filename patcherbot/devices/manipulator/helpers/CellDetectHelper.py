import logging
from typing import List, Tuple

import numpy as np


class CellDetectHelper:
    """Run cell detection on the latest camera frame and display the results."""

    def __init__(self, camera):
        self.camera = camera
        self.cellDetector = None

    def _ensure_detector(self):
        if self.cellDetector is None:
            from patcherbot.deepLearning.CellDetector import CellDetector2

            self.cellDetector = CellDetector2(model_type="pidnet")
        return self.cellDetector

    @staticmethod
    def refine_soma(image, row, stage, detector):
        """Refine the selected detection on its captured frame and return native coordinates."""
        import cv2

        cx, cy, confidence, box = row
        height, width = image.shape[:2]
        left, top = int(round(cx)) - 100, int(round(cy)) - 100
        x0, y0 = max(0, left), max(0, top)
        x1, y1 = min(width, left + 200), min(height, top + 200)
        crop = image[y0:y1, x0:x1]
        if not crop.size:
            return None
        if crop.ndim == 3:
            crop = crop[..., 0] if crop.shape[2] == 1 else cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        crop = cv2.copyMakeBorder(crop, y0 - top, top + 200 - y1, x0 - left,
                                  left + 200 - x1, cv2.BORDER_REPLICATE)
        result = detector.detect_crop(crop)
        if result is None:
            return None
        (x, y), local_mask = result
        point = (x + left, y + top)
        if not (x0 <= point[0] < x1 and y0 <= point[1] < y1 and
                box[0] <= point[0] < box[2] and box[1] <= point[1] < box[3]):
            return None
        mask = np.zeros((height, width), dtype=bool)
        visible = local_mask[y0-top:y1-top, x0-left:x1-left]
        mask[y0:y1, x0:x1] = visible
        ys, xs = np.nonzero(visible)
        bounds = (x0 + xs.min(), y0 + ys.min(), x0 + xs.max() + 1, y0 + ys.max() + 1)
        centroid = (x0 + xs.mean(), y0 + ys.mean())
        target = dict(seed_point_xy=point, target_points_xy=[point], box_xyxy=bounds, mask=mask)
        return dict(cell_detections=[(*point, confidence, bounds)], cell_masks=[mask],
                    cell_centroids=[centroid], cell_targets=[target], cell_seed_points=[point],
                    cell_boxes=[bounds], stage=stage)
    def detect_cells(self, frame=None) -> List[Tuple[int, int, float]]:
        if frame is None:
            frame = self.camera.last_raw_frame_data()
        if frame is None or frame[2] is None:
            self.camera.show_circles([])
            return []
        detections = self._ensure_detector().detect_cells(frame[2])
        height, width = frame[2].shape[:2]
        valid_detections = []
        for detection in detections if detections is not None else []:
            try:
                x, y, confidence = map(float, detection)
            except (TypeError, ValueError):
                continue
            if np.isfinite([x, y, confidence]).all() and 0 <= round(x) < width and 0 <= round(y) < height:
                valid_detections.append((int(round(x)), int(round(y)), confidence))
        self.camera.show_circles([(x, y) for x, y, _ in valid_detections])
        if valid_detections:
            logging.info("Cell detector locations: %s", valid_detections)
        else:
            logging.info("Cell detector: no cells detected.")
        return valid_detections
