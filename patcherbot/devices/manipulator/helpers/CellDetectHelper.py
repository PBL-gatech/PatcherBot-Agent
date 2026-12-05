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

    def _normal_search_batch(self, images):
        return self._ensure_detector().detect_cells_batch(images, include_boxes=True)

    @staticmethod
    def _hunt_search_policy():
        from importlib import import_module
        name = "patcherbot.deepLearning.soma_runtime.pidnet_search_policy"
        try:
            return import_module(name)
        except ModuleNotFoundError as exc:
            if exc.name != name and not name.startswith(exc.name + "."):
                raise
            return None

    def preload_hunt_search(self):
        policy = self._hunt_search_policy()
        if policy is not None and policy.selected():
            policy.shared_search().preload()

    def detect_search_batch(self, images, *, soma_active=False):
        if not soma_active or len(images) != 10:
            return self._normal_search_batch(images)
        policy = self._hunt_search_policy()
        if policy is None:
            return self._normal_search_batch(images)
        if policy.selected():
            return policy.shared_search().detect(images, self._normal_search_batch)
        # Also signal a hybrid runner explicitly selected for an instrumented Hunt.
        with policy.pidnet_search_burst():
            return self._normal_search_batch(images)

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
