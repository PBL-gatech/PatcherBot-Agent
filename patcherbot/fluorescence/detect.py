"""Find active cells in a fluorescence movie, suite2p-style ("sparsery").

Reimplements the idea of suite2p's sparse detection (Pachitariu et al.,
"Suite2p: beyond 10,000 neurons with standard two-photon microscopy", bioRxiv
2017; github.com/MouseLand/suite2p, GPL-3.0 like this repository) in plain
numpy/scipy, without importing suite2p:

  1. bin the movie in time (~ one indicator decay per bin, keeping >= min_bins
     bins) and high-pass it in time (removes bleaching and slow drift)
  2. high-pass it in space (removes the out-of-focus haze of 1-photon imaging)
  3. divide every pixel by its noise, so all pixels are in noise units
  4. at spatial scales 1, 2, 4, 8 px: pool, smooth 3x3 and score each location
     by the energy of its above-threshold (positive) excursions; a cell lights
     up at the scale matching its size. Scores are divided by the highest
     score negative excursions reach (a noise-only null), so scales compare
     and noise alone never passes
  5. repeatedly take the best location, grow an ROI from it (pixel weights =
     mean signal over the frames where the ROI is active, pixels above 1/5 of
     the peak weight, connected to the peak), subtract the ROI's activity
     from the movie, rescore locally, until no location beats the null

Output is the ROI table of patcherbot.fluorescence.rois (ypix, xpix, lam), so
traces, dF/F and neuropil work unchanged. The suite2p cell classifier is
replaced by the rule-based patcherbot.fluorescence.roi_quality.
"""
import logging
import time
from typing import Callable, Optional

import numpy as np
from scipy import ndimage

from patcherbot.fluorescence.rois import roi_table
from patcherbot.fluorescence.traces import bin_movie

logger = logging.getLogger(__name__)

DEFAULT_PARAMS = dict(
    diameter_px=10.0,        # expected cell diameter: the one parameter to set
    tau_s=1.0,               # indicator decay (s): sets the time bin
    threshold_scaling=1.0,   # > 1: fewer, stronger ROIs; < 1: more, weaker
    max_rois=500,
    highpass_s=10.0,         # temporal high-pass window (s); capped at 1/3 of the recording
    spatial_hp_px=None,      # spatial high-pass sigma; None = 2 x diameter
    max_iterations=None,     # None = 4 x max_rois
    min_bins=200,            # shrink the time bin so short movies keep this many bins
    max_bytes=4e8,           # memory cap for the binned movie
)
SCALES = (1, 2, 4, 8)
EXCURSION_SD = 3.0          # excursions above this many noise SDs count as activity
GROW_ITERATIONS = 4
LAM_FRACTION = 0.2          # keep pixels above this fraction of the peak weight

ProgressFn = Optional[Callable[[int, int], None]]


def preprocess(frames: np.ndarray, fps: float, p: dict) -> tuple:
    """Steps 1-3: binned, high-passed, noise-normalized movie (n_bins, H, W)."""
    n_frames = len(frames)
    bin_frames = max(1, int(round(p["tau_s"] * fps)))
    bin_frames = max(1, min(bin_frames, n_frames // max(int(p["min_bins"]), 1)))
    mov, bin_frames = bin_movie(frames, bin_frames, p["max_bytes"])
    if len(mov) < 10:
        raise ValueError(f"Only {len(mov)} time bins; the movie is too short to detect activity")
    bin_fps = fps / bin_frames
    # The rolling-mean high-pass must be much shorter than the recording:
    # otherwise its "baseline" is the mean of a busy cell's activity, the cell's
    # quiet stretches look like strong negative excursions, and they inflate
    # the noise null (step 4) until real cells fail it.
    highpass_s = min(float(p["highpass_s"]), n_frames / fps / 3.0)
    if highpass_s < float(p["highpass_s"]):
        logger.info("sparsery: %.1f s recording, temporal high-pass shortened to %.1f s",
                    n_frames / fps, highpass_s)
    win = max(3, int(round(highpass_s * bin_fps)))
    mov -= ndimage.uniform_filter1d(mov, win, axis=0, mode="nearest")
    sigma = p["spatial_hp_px"] or 2.0 * p["diameter_px"]
    for t in range(len(mov)):  # frame by frame: no second full-size copy
        mov[t] -= ndimage.gaussian_filter(mov[t], sigma, mode="nearest")
    noise = mov.std(axis=0)
    mov /= np.where(noise > 0, noise, np.inf)
    return mov, bin_frames


def _score_region(mov, f, th, cy0, cy1, cx0, cx1, coarse_shape, chunk=64):
    """Step 4 for coarse rows cy0:cy1, cols cx0:cx1 at pooling factor f.
    Returns (positive score, negative score). A one-cell margin is computed and
    dropped so the 3x3 smoothing matches a full-image computation."""
    hc, wc = coarse_shape
    ey0, ey1, ex0, ex1 = max(cy0 - 1, 0), min(cy1 + 1, hc), max(cx0 - 1, 0), min(cx1 + 1, wc)
    pos = np.zeros((ey1 - ey0, ex1 - ex0))
    neg = np.zeros_like(pos)
    for t0 in range(0, len(mov), chunk):
        block = mov[t0:t0 + chunk, ey0 * f:ey1 * f, ex0 * f:ex1 * f]
        pooled = block.reshape(len(block), ey1 - ey0, f, ex1 - ex0, f).mean(axis=(2, 4)) * f
        smooth = ndimage.uniform_filter(pooled, size=(1, 3, 3), mode="constant") * 3.0
        pos += np.sum(np.where(smooth > th, smooth, 0.0) ** 2, axis=0)
        neg += np.sum(np.where(smooth < -th, smooth, 0.0) ** 2, axis=0)
    inner = (slice(cy0 - ey0, cy1 - ey0), slice(cx0 - ex0, cx1 - ex0))
    return np.sqrt(pos[inner]), np.sqrt(neg[inner])


def _robust_sd(x):
    return 1.4826 * np.median(np.abs(x - np.median(x))) + 1e-12


def _grow_roi(mov, y, x, f, diameter, th):
    """Step 5 for one seed (full-res y, x). Returns (ys, xs, lam, timecourse) or None."""
    _, height, width = mov.shape
    half = int(np.ceil(max(1.5 * diameter, 2 * f)))
    y0, y1, x0, x1 = max(y - half, 0), min(y + half + 1, height), max(x - half, 0), min(x + half + 1, width)
    box = mov[:, y0:y1, x0:x1]
    yy, xx = np.mgrid[y0:y1, x0:x1]
    seed_r = max(1.0, f / 2.0, diameter / 4.0)
    mask = (yy - y) ** 2 + (xx - x) ** 2 <= seed_r ** 2
    lam_box = None
    for _ in range(GROW_ITERATIONS):
        tc = box[:, mask].mean(axis=1)
        active = tc > EXCURSION_SD * _robust_sd(tc)
        if active.sum() < 3:
            active = np.zeros_like(active)
            active[np.argsort(tc)[-3:]] = True
        lam_box = box[active].mean(axis=0)
        peak_in_mask = np.unravel_index(np.argmax(np.where(mask, lam_box, -np.inf)), lam_box.shape)
        lam_max = lam_box[peak_in_mask]
        if not lam_max > 0:
            return None
        labels, _ = ndimage.label(lam_box > LAM_FRACTION * lam_max)
        new_mask = labels == labels[peak_in_mask]
        if np.array_equal(new_mask, mask):
            break
        mask = new_mask
    if mask.sum() < 3:
        return None
    lam = np.clip(lam_box[mask], 0, None).astype(np.float64)
    pix = box[:, mask]
    timecourse = pix @ lam / (lam @ lam)
    return yy[mask], xx[mask], lam, timecourse


def detect_rois(frames: np.ndarray, fps: float, params: Optional[dict] = None,
                progress: ProgressFn = None, start_id: int = 0):
    """Detect ROIs in a (T, H, W) movie. Returns (rois table, info) where info
    holds 'timecourses' (n_rois, n_bins, in noise units), 'bin_frames',
    'n_bins', 'elapsed_s' and 'stopped' (why the search ended)."""
    p = dict(DEFAULT_PARAMS, **(params or {}))
    t_start = time.perf_counter()
    mov, bin_frames = preprocess(frames, fps, p)
    n_bins, height, width = mov.shape
    th = EXCURSION_SD * float(p["threshold_scaling"])
    diameter = float(p["diameter_px"])
    max_rois = int(p["max_rois"])
    max_iter = int(p["max_iterations"] or 4 * max_rois)

    scales = [f for f in SCALES if height // f >= 3 and width // f >= 3 and f <= max(2 * diameter, 1)]
    shapes = {f: (height // f, width // f) for f in scales}
    scores, nulls = {}, {}
    for f in scales:
        pos, neg = _score_region(mov, f, th, 0, shapes[f][0], 0, shapes[f][1], shapes[f])
        # null: the highest score noise alone reaches at this scale, taken from
        # negative excursions (calcium is positive, so these are ~pure noise).
        # The maximum, not a percentile: on bigger images noise peaks climb
        # higher, and a percentile let them through as false ROIs
        nulls[f] = max(float(neg.max()), 2.0 * th)
        scores[f] = pos / nulls[f]

    rows, timecourses = [], []
    occupied = np.zeros((height, width), dtype=bool)
    stopped = "max_iterations"
    for iteration in range(max_iter):
        best_f = max(scales, key=lambda f: scores[f].max())
        cy, cx = np.unravel_index(np.argmax(scores[best_f]), scores[best_f].shape)
        if scores[best_f][cy, cx] < 1.0:
            stopped = "no location above the noise null"
            break
        y = int(min(round((cy + 0.5) * best_f - 0.5), height - 1))
        x = int(min(round((cx + 0.5) * best_f - 0.5), width - 1))
        grown = _grow_roi(mov, y, x, best_f, diameter, th)
        if grown is None:
            scores[best_f][cy, cx] = 0.0  # nothing to grow here: never pick it again
            continue
        ys, xs, lam, tc = grown
        overlap = occupied[ys, xs].mean()
        if overlap < 0.5:  # otherwise it is a duplicate of an ROI already found
            rows.append(dict(roi_id=start_id + len(rows), is_cell=True, cell_prob=1.0,
                             med_y=float(np.average(ys, weights=lam + 1e-12)),
                             med_x=float(np.average(xs, weights=lam + 1e-12)), npix=int(ys.size),
                             ypix=ys.astype(np.int32), xpix=xs.astype(np.int32),
                             lam=(lam / lam.sum()).astype(np.float32), source="sparsery"))
            timecourses.append(tc)
            occupied[ys, xs] = True
        mov[:, ys, xs] -= np.outer(tc, lam).astype(np.float32)  # explain this activity away
        # rescore around the ROI at every scale; drop the picked location for good
        for f in scales:
            hc, wc = shapes[f]
            cy0, cy1 = max(ys.min() // f - 1, 0), min(ys.max() // f + 2, hc)
            cx0, cx1 = max(xs.min() // f - 1, 0), min(xs.max() // f + 2, wc)
            pos, _ = _score_region(mov, f, th, cy0, cy1, cx0, cx1, shapes[f])
            scores[f][cy0:cy1, cx0:cx1] = pos / nulls[f]
        scores[best_f][cy, cx] = 0.0
        if progress is not None:
            progress(len(rows), max_rois)
        if len(rows) >= max_rois:
            stopped = "max_rois"
            break

    info = dict(timecourses=np.array(timecourses).reshape(len(timecourses), n_bins),
                bin_frames=bin_frames, n_bins=n_bins, elapsed_s=time.perf_counter() - t_start,
                stopped=stopped, iterations=iteration + 1 if max_iter else 0)
    logger.info("sparsery: %d ROIs in %.1f s (%s)", len(rows), info["elapsed_s"], stopped)
    return roi_table(rows), info
