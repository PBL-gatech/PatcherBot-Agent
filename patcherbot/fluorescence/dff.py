"""dF/F from raw ROI fluorescence.

Order of operations in ``compute_dff``:
    1. subtract the camera dark offset from F (and the neuropil trace)
    2. optional neuropil correction  F - r * Fneu
    3. baseline F0 per ROI (see BASELINE_METHODS)
    4. dF/F = (F - F0) / F0, NaN where F0 <= 0

Baseline methods (window_s is the sliding-window length in seconds):
    percentile  sliding ``pct`` percentile; tracks slow drift and bleaching
    maximin     suite2p's: Gaussian smooth (sigma_s), sliding min, sliding max
    first_n     mean of the first window_s seconds (a pre-stimulus baseline)
    global      one ``pct`` percentile over the whole trace

Choosing window_s: it must be several times longer than a transient (or F0
rides up into the events), but on a bleaching or drifting trace a low
percentile lags the trend by about (0.5 - pct/100) * window_s * slope, which
shows up as a small dF/F offset. Shorter windows track bleaching better.
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import ndimage

BASELINE_METHODS = ("percentile", "maximin", "first_n", "global")


def subtract_offset(F: np.ndarray, offset: float) -> np.ndarray:
    return np.asarray(F, dtype=np.float32) - np.float32(offset)


def neuropil_correct(F: np.ndarray, Fneu: np.ndarray, r: float = 0.7) -> np.ndarray:
    """F - r * Fneu; ROIs whose neuropil trace is NaN are left uncorrected."""
    Fneu = np.where(np.isnan(Fneu), 0.0, Fneu)
    return F - np.float32(r) * Fneu


def _window(fps: float, window_s: float, n_frames: int) -> int:
    return int(np.clip(round(float(window_s) * float(fps)), 1, max(n_frames, 1)))


def _sliding_percentile(F: np.ndarray, win: int, pct: float) -> np.ndarray:
    """Centered sliding percentile along the last axis. Evaluated exactly every
    ``step`` samples and linearly interpolated between, so long windows stay fast."""
    n_frames = F.shape[-1]
    step = max(1, win // 20)
    pad_l, pad_r = win // 2, win - 1 - win // 2
    padded = np.pad(F, ((0, 0), (pad_l, pad_r)), mode="reflect" if n_frames > max(pad_l, pad_r) else "edge")
    centers = np.arange(0, n_frames, step)
    if centers[-1] != n_frames - 1:
        centers = np.append(centers, n_frames - 1)
    windows = sliding_window_view(padded, win, axis=-1)[:, centers, :]
    sampled = np.percentile(windows, pct, axis=-1)
    if len(centers) == n_frames:
        return sampled.astype(np.float32)
    t = np.arange(n_frames)
    return np.stack([np.interp(t, centers, row) for row in sampled]).astype(np.float32)


def baseline(F: np.ndarray, fps: float, method: str = "percentile", window_s: float = 30.0,
             pct: float = 8.0, sigma_s: float = 1.0) -> np.ndarray:
    """F0 with the same shape as F (n_rois, T)."""
    F = np.atleast_2d(np.asarray(F, dtype=np.float32))
    n_frames = F.shape[-1]
    win = _window(fps, window_s, n_frames)
    if method == "percentile":
        return _sliding_percentile(F, win, pct)
    if method == "maximin":
        smooth = ndimage.gaussian_filter1d(F, sigma=max(float(sigma_s) * float(fps), 1e-3), axis=-1)
        low = ndimage.minimum_filter1d(smooth, size=win, axis=-1, mode="nearest")
        return ndimage.maximum_filter1d(low, size=win, axis=-1, mode="nearest").astype(np.float32)
    if method == "first_n":
        return np.repeat(F[:, :win].mean(axis=-1, keepdims=True), n_frames, axis=-1)
    if method == "global":
        return np.repeat(np.percentile(F, pct, axis=-1, keepdims=True), n_frames, axis=-1).astype(np.float32)
    raise ValueError(f"Unknown baseline method {method!r}; expected one of {BASELINE_METHODS}")


def dff(F: np.ndarray, F0: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        out = (F - F0) / F0
    out[~(F0 > 0)] = np.nan
    return out.astype(np.float32)


def compute_dff(F: np.ndarray, fps: float, Fneu: np.ndarray = None, offset: float = 0.0,
                neuropil_r: float = 0.7, method: str = "percentile", window_s: float = 30.0,
                pct: float = 8.0, sigma_s: float = 1.0) -> dict:
    """Full pipeline. Returns dict with ``F`` (corrected), ``F0`` and ``dff``,
    each (n_rois, T)."""
    F = subtract_offset(F, offset)
    if Fneu is not None:
        F = neuropil_correct(F, subtract_offset(Fneu, offset), neuropil_r)
    F0 = baseline(F, fps, method=method, window_s=window_s, pct=pct, sigma_s=sigma_s)
    return dict(F=F, F0=F0, dff=dff(F, F0))
