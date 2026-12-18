"""Suite2p-style ROI table shared by all cell detectors.

One row per ROI. Columns mirror suite2p's ``stat.npy`` / ``iscell.npy`` so a
suite2p adapter is a plain conversion:

    roi_id    int
    is_cell   bool    (suite2p iscell[:, 0])
    cell_prob float   (suite2p iscell[:, 1]); detector confidence
    med_y     float   centroid row, raw-frame pixels (suite2p med[0])
    med_x     float   centroid column, raw-frame pixels (suite2p med[1])
    npix      int     number of pixels in the ROI
    ypix      ndarray[int]   pixel rows
    xpix      ndarray[int]   pixel columns
    lam       ndarray[float] pixel weights (sum to 1 for uniform disks)
    source    str     who made it: "pidnet", "manual", "pidnet+sam", ...

The pixel lists define the ROI; there is deliberately no radius column, so a
fixed disk (``disk_roi``) and a segmentation mask (``mask_roi``) are the same
kind of row and everything downstream treats them alike. Use
``equivalent_radius`` (sqrt(npix / pi)) when a circle is needed for display.
"""
from typing import List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

ROI_COLUMNS = ("roi_id", "is_cell", "cell_prob", "med_y", "med_x",
               "npix", "ypix", "xpix", "lam", "source")


def empty_roi_table() -> pd.DataFrame:
    return pd.DataFrame({column: pd.Series(dtype=object) for column in ROI_COLUMNS})


def disk_pixels(x: float, y: float, radius: float, shape: Sequence[int]) -> Tuple[np.ndarray, np.ndarray]:
    """Return (ypix, xpix) of a filled disk, clipped to an image of ``shape`` (H, W)."""
    height, width = int(shape[0]), int(shape[1])
    radius = max(float(radius), 0.5)
    y0, y1 = max(int(np.floor(y - radius)), 0), min(int(np.ceil(y + radius)), height - 1)
    x0, x1 = max(int(np.floor(x - radius)), 0), min(int(np.ceil(x + radius)), width - 1)
    if y1 < y0 or x1 < x0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
    yy, xx = np.mgrid[y0:y1 + 1, x0:x1 + 1]
    inside = (yy - y) ** 2 + (xx - x) ** 2 <= radius ** 2
    return yy[inside].astype(np.int32), xx[inside].astype(np.int32)


def disk_roi(roi_id: int, x: float, y: float, radius: float, shape: Sequence[int],
             cell_prob: float = 1.0, source: str = "disk") -> dict:
    """One ROI-table row for a uniform-weight disk centred on (x, y)."""
    ypix, xpix = disk_pixels(x, y, radius, shape)
    npix = int(ypix.size)
    lam = np.full(npix, 1.0 / npix if npix else 0.0, dtype=np.float32)
    return dict(roi_id=int(roi_id), is_cell=True, cell_prob=float(cell_prob),
                med_y=float(y), med_x=float(x), npix=npix,
                ypix=ypix, xpix=xpix, lam=lam, source=str(source))


def mask_roi(roi_id: int, mask: np.ndarray, cell_prob: float = 1.0,
             source: str = "mask") -> dict:
    """One ROI-table row from a boolean (H, W) mask, with uniform weights.
    The centroid is the mean pixel position of the mask."""
    ypix, xpix = np.nonzero(np.asarray(mask, dtype=bool))
    npix = int(ypix.size)
    if npix == 0:
        raise ValueError(f"ROI {roi_id}: mask is empty")
    lam = np.full(npix, 1.0 / npix, dtype=np.float32)
    return dict(roi_id=int(roi_id), is_cell=True, cell_prob=float(cell_prob),
                med_y=float(ypix.mean()), med_x=float(xpix.mean()), npix=npix,
                ypix=ypix.astype(np.int32), xpix=xpix.astype(np.int32), lam=lam,
                source=str(source))


def neuropil_pixels(roi, all_rois: pd.DataFrame, shape: Sequence[int],
                    inner_px: float = 2.0, outer_px: float = 15.0) -> Tuple[np.ndarray, np.ndarray]:
    """(ypix, xpix) of an annulus around ``roi``'s centroid for neuropil
    subtraction. The annulus starts ``inner_px`` outside the ROI's equivalent
    radius, extends ``outer_px`` beyond that, and excludes every ROI in
    ``all_rois`` so no cell contributes to another's neuropil."""
    r_cell = equivalent_radius(roi.npix)
    r_in, r_out = r_cell + inner_px, r_cell + inner_px + outer_px
    ypix, xpix = disk_pixels(roi.med_x, roi.med_y, r_out, shape)
    keep = (ypix - roi.med_y) ** 2 + (xpix - roi.med_x) ** 2 > r_in ** 2
    occupied = rois_to_label_image(all_rois, shape) > 0
    keep &= ~occupied[ypix, xpix]
    return ypix[keep], xpix[keep]


def roi_table(rows: List[dict]) -> pd.DataFrame:
    if not rows:
        return empty_roi_table()
    return pd.DataFrame(rows, columns=list(ROI_COLUMNS))


def rois_from_detections(detections, shape: Sequence[int], radius_px: float,
                         source: str = "detector") -> pd.DataFrame:
    """Build disk ROIs around centroid-only detections ``[(x, y, conf), ...]``."""
    rows = []
    for roi_id, detection in enumerate(detections or ()):
        x, y, conf = (float(v) for v in detection[:3])
        rows.append(disk_roi(roi_id, x, y, radius_px, shape, cell_prob=conf, source=source))
    return roi_table(rows)


def rois_to_detections(rois: pd.DataFrame, max_outputs: Optional[int] = None) -> List[Tuple[int, int, float]]:
    """Convert an ROI table to the patching detector format ``[(x, y, conf), ...]``,
    cells only, sorted by confidence (highest first)."""
    if rois is None or len(rois) == 0:
        return []
    cells = rois[rois["is_cell"].astype(bool)].sort_values("cell_prob", ascending=False, kind="stable")
    detections = [(int(round(row.med_x)), int(round(row.med_y)), float(row.cell_prob))
                  for row in cells.itertuples(index=False)]
    if max_outputs is not None:
        detections = detections[:max(0, int(max_outputs))]
    return detections


def rois_to_label_image(rois: pd.DataFrame, shape: Sequence[int]) -> np.ndarray:
    """Integer label map (H, W): 0 = background, roi_id + 1 inside each ROI.
    Later rows overwrite earlier ones where ROIs overlap."""
    labels = np.zeros((int(shape[0]), int(shape[1])), dtype=np.int32)
    if rois is None:
        return labels
    for row in rois.itertuples(index=False):
        labels[np.asarray(row.ypix, dtype=int), np.asarray(row.xpix, dtype=int)] = int(row.roi_id) + 1
    return labels


def equivalent_radius(npix) -> float:
    """Radius of the circle with the same area as the ROI (for display only)."""
    return float(np.sqrt(max(float(npix), 0.0) / np.pi))


def validate_roi_table(rois: pd.DataFrame, shape: Optional[Sequence[int]] = None) -> None:
    """Raise ValueError if ``rois`` does not follow the ROI-table schema."""
    missing = [column for column in ROI_COLUMNS if column not in rois.columns]
    if missing:
        raise ValueError(f"ROI table is missing columns: {missing}")
    if rois["roi_id"].duplicated().any():
        raise ValueError("ROI table has duplicate roi_id values")
    for row in rois.itertuples(index=False):
        ypix, xpix, lam = (np.asarray(v) for v in (row.ypix, row.xpix, row.lam))
        if not (ypix.shape == xpix.shape == lam.shape == (int(row.npix),)):
            raise ValueError(f"ROI {row.roi_id}: ypix/xpix/lam lengths do not match npix")
        if shape is not None and ypix.size and (
                ypix.min() < 0 or xpix.min() < 0 or ypix.max() >= shape[0] or xpix.max() >= shape[1]):
            raise ValueError(f"ROI {row.roi_id}: pixels fall outside image of shape {tuple(shape)}")
        if not 0.0 <= float(row.cell_prob) <= 1.0:
            raise ValueError(f"ROI {row.roi_id}: cell_prob {row.cell_prob} outside [0, 1]")
