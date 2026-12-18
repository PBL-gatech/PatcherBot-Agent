"""Cell / not-cell from ROI shape and activity: a transparent stand-in for
suite2p's trained classifier, using the same kind of features.

    npix_norm  npix / area of a disk of the expected diameter (size)
    compact    mean pixel distance from the centroid / that of a disk with the
               same npix (1 = disk, larger = elongated or ragged)
    aspect     sqrt of the ratio of the pixel covariance eigenvalues
    skew       skewness of the ROI's activity: calcium traces are positively
               skewed (brief rises from a quiet baseline); noise is not

Each feature gets a 0-1 score (1 inside its accepted range, ramping to 0
outside); ``cell_prob`` is their product and ``is_cell`` requires every
feature inside its range.
"""
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats

LIMITS = dict(npix_norm=(0.2, 4.0), compact=(None, 1.25), aspect=(None, 2.5), skew=(0.3, None))


def roi_features(rois: pd.DataFrame, timecourses: Optional[np.ndarray], diameter_px: float) -> pd.DataFrame:
    """Feature table (one row per ROI, same order). ``timecourses``
    (n_rois, T) may be None, which leaves skew NaN (not judged)."""
    disk_area = np.pi * (float(diameter_px) / 2.0) ** 2
    out = []
    for i, r in enumerate(rois.itertuples(index=False)):
        ys, xs = np.asarray(r.ypix, float), np.asarray(r.xpix, float)
        n = ys.size
        dist = np.hypot(ys - ys.mean(), xs - xs.mean())
        disk_mean = (2.0 / 3.0) * np.sqrt(n / np.pi)  # mean radius of a filled disk
        compact = float(dist.mean() / disk_mean) if n > 1 else np.nan
        if n > 2:
            eig = np.linalg.eigvalsh(np.cov(np.vstack([ys, xs])))
            aspect = float(np.sqrt(eig[-1] / max(eig[0], 1e-6)))
        else:
            aspect = np.nan
        skew = float(stats.skew(timecourses[i])) if timecourses is not None and len(timecourses[i]) > 2 else np.nan
        out.append(dict(npix_norm=n / disk_area, compact=compact, aspect=aspect, skew=skew))
    return pd.DataFrame(out, columns=list(LIMITS))


def _score(value, lo, hi, soft=0.25):
    """1 inside [lo, hi], falling linearly to 0 over ``soft`` x the limit outside."""
    if not np.isfinite(value):
        return 1.0  # not measured: do not judge
    s = 1.0
    if lo is not None and value < lo:
        s = min(s, max(0.0, 1.0 - (lo - value) / (soft * max(abs(lo), 1e-6))))
    if hi is not None and value > hi:
        s = min(s, max(0.0, 1.0 - (value - hi) / (soft * max(abs(hi), 1e-6))))
    return s


def classify(rois: pd.DataFrame, timecourses: Optional[np.ndarray], diameter_px: float,
             limits: Optional[dict] = None) -> pd.DataFrame:
    """Copy of ``rois`` with is_cell / cell_prob set from the features, plus
    the feature columns (kept in the table so they can be inspected)."""
    limits = dict(LIMITS, **(limits or {}))
    feats = roi_features(rois, timecourses, diameter_px)
    probs, cells = [], []
    for row in feats.itertuples(index=False):
        scores = [_score(getattr(row, k), *limits[k]) for k in limits]
        probs.append(float(np.prod(scores)))
        cells.append(all(s >= 1.0 for s in scores))
    out = rois.copy()
    out["is_cell"] = cells
    out["cell_prob"] = probs
    for k in feats.columns:
        out[k] = feats[k].to_numpy()
    return out
