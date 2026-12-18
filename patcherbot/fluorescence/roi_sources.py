"""Turn cell locations into ROIs.

Points come from the cell detector (``detect_points``, CellDetector2 returns
(x, y, confidence) in image pixels and no size) or from user clicks. Each
point becomes an ROI in one of two shapes:

    disk  a fixed-radius disk (``radius_px``)
    sam   the mask a SAM segmentor returns when prompted with the point,
          falling back to a disk when the mask is empty, does not contain the
          point, or is larger than ``max_area_px``

Both give rows of the same ROI table (patcherbot.fluorescence.rois), so the
rest of the pipeline does not care which was used. Detector and segmentor are
imported lazily: torch / model checkpoints are only needed if you use them.
"""
import logging
from typing import Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import ndimage

from patcherbot.fluorescence.rois import disk_roi, empty_roi_table, mask_roi, roi_table

logger = logging.getLogger(__name__)

SHAPE_MODES = ("disk", "sam")
DETECTOR_TYPES = ("pidnet", "segformer")
SEGMENTOR_TYPES = ("sam2", "mobilesam")


def to_uint8(image: np.ndarray, lower_pct: float = 0.5, upper_pct: float = 99.5) -> np.ndarray:
    """Contrast-stretch any image to uint8, like the camera's normalized frames
    (PcoCamera.raw_snap clips between bounds and scales to 0-255). Percentile
    bounds keep a few hot pixels from flattening the image."""
    img = np.asarray(image, dtype=np.float32)
    if img.ndim == 3:
        img = img.mean(axis=-1)
    lo, hi = np.percentile(img, [lower_pct, upper_pct])
    span = max(float(hi - lo), 1e-6)
    return np.clip((img - lo) / span * 255.0, 0, 255).astype(np.uint8)


def load_detector(name: str = "pidnet", device: Optional[str] = None, conf: float = 0.20):
    """The patching cell detector (CellDetector2) by model name."""
    from patcherbot.deepLearning.CellDetector import CellDetector2

    return CellDetector2(model_type=name, device=device, conf=conf)


def load_segmentor(name: str = "sam2", device: Optional[str] = None):
    """A point-prompted SAM segmentor: 'sam2' (CellSegmentor2) or 'mobilesam' (CellSegmentor1)."""
    from patcherbot.deepLearning import cellSegmentor

    if name == "sam2":
        return cellSegmentor.CellSegmentor2(device=device)
    if name == "mobilesam":
        return cellSegmentor.CellSegmentor1(device=device)
    raise ValueError(f"Unknown segmentor {name!r}; expected one of {SEGMENTOR_TYPES}")


def detect_points(image: np.ndarray, detector, min_conf: float = 0.0,
                  max_outputs: Optional[int] = None) -> List[tuple]:
    """Run ``detector.detect_cells`` on the uint8-normalized image; returns
    [(x, y, conf)] with conf >= min_conf, highest confidence first."""
    detections = detector.detect_cells(to_uint8(image), max_outputs=max_outputs) or []
    return [(float(x), float(y), float(c)) for x, y, c in detections if float(c) >= min_conf]


def _sam_mask(segmentor, img8: np.ndarray, x: float, y: float, first: bool) -> Optional[np.ndarray]:
    """Mask from one point prompt. The image embedding is computed on the first
    call only; later prompts reuse it."""
    mask = segmentor.segment(image=img8 if first else None,
                             input_point=np.array([[x, y]], dtype=np.float32),
                             input_label=np.array([1]))
    if mask is None:
        return None
    mask = np.asarray(mask, dtype=bool)
    while mask.ndim > 2:
        mask = mask[0]
    return mask


def _component_at(mask: np.ndarray, x: float, y: float) -> Optional[np.ndarray]:
    """The connected piece of ``mask`` that contains (x, y), or None."""
    row, col = int(round(y)), int(round(x))
    if not (0 <= row < mask.shape[0] and 0 <= col < mask.shape[1]) or not mask[row, col]:
        return None
    labels, _ = ndimage.label(mask)
    return labels == labels[row, col]


def make_rois(image: np.ndarray, points: Iterable[Sequence[float]], shape_mode: str = "disk",
              radius_px: float = 10.0, segmentor=None, max_area_px: Optional[float] = None,
              source: str = "detector", start_id: int = 0) -> pd.DataFrame:
    """ROI table for ``points`` [(x, y) or (x, y, conf)] on ``image`` (H, W).

    ``max_area_px`` defaults to the area of a disk 3x ``radius_px``; masks
    larger than that (SAM grabbing the background) fall back to a disk."""
    if shape_mode not in SHAPE_MODES:
        raise ValueError(f"shape_mode must be one of {SHAPE_MODES}, got {shape_mode!r}")
    if shape_mode == "sam" and segmentor is None:
        raise ValueError("shape_mode='sam' needs a segmentor (see load_segmentor)")
    shape = np.shape(image)[:2]
    if max_area_px is None:
        max_area_px = np.pi * (3.0 * radius_px) ** 2
    img8 = to_uint8(image) if shape_mode == "sam" else None

    rows, first = [], True
    for i, point in enumerate(points):
        x, y = float(point[0]), float(point[1])
        conf = float(point[2]) if len(point) > 2 else 1.0
        roi_id = start_id + i
        if shape_mode == "sam":
            mask = _sam_mask(segmentor, img8, x, y, first)
            first = False
            piece = None
            if mask is not None and mask.shape == tuple(shape):
                piece = _component_at(mask, x, y)
            if piece is not None and piece.sum() <= max_area_px:
                rows.append(mask_roi(roi_id, piece, cell_prob=conf, source=f"{source}+sam"))
                continue
            logger.info("ROI %d at (%.0f, %.0f): SAM mask unusable (%s), using a disk", roi_id, x, y,
                        "none" if piece is None else f"{int(piece.sum())} px > {max_area_px:.0f}")
        rows.append(disk_roi(roi_id, x, y, radius_px, shape, cell_prob=conf, source=source))
    return roi_table(rows)


def add_roi(rois: pd.DataFrame, image: np.ndarray, x: float, y: float, shape_mode: str = "disk",
            radius_px: float = 10.0, segmentor=None, source: str = "manual") -> pd.DataFrame:
    """Append one ROI at (x, y). ROI ids are never reused, so trace columns
    stay stable while editing."""
    next_id = 0 if rois is None or len(rois) == 0 else int(rois["roi_id"].max()) + 1
    new = make_rois(image, [(x, y)], shape_mode, radius_px, segmentor, source=source, start_id=next_id)
    if rois is None or len(rois) == 0:
        return new
    return pd.concat([rois, new], ignore_index=True)


def remove_nearest(rois: pd.DataFrame, x: float, y: float,
                   max_dist_px: Optional[float] = None) -> pd.DataFrame:
    """Drop the ROI whose centroid is nearest (x, y), if within ``max_dist_px``."""
    if rois is None or len(rois) == 0:
        return empty_roi_table() if rois is None else rois
    d = np.hypot(rois["med_x"].astype(float) - x, rois["med_y"].astype(float) - y).to_numpy()
    i = int(np.argmin(d))
    if max_dist_px is not None and d[i] > max_dist_px:
        return rois
    return rois.drop(rois.index[i]).reset_index(drop=True)
