"""Reference images and raw fluorescence traces from a (T, H, W) movie.

Work is done in chunks of frames so memory-mapped stacks larger than RAM can
be processed. Each ROI's trace is the ``lam``-weighted mean of its pixels,
computed for all ROIs at once as a sparse (n_rois, H*W) matrix product.
"""
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import sparse

ProgressFn = Optional[Callable[[int, int], None]]


PROJECTIONS = ("mean", "max", "std", "corr")


def reference_image(frames: np.ndarray, mode: str = "mean", n: Optional[int] = None,
                    chunk: int = 256) -> np.ndarray:
    """Static image summarizing the first ``n`` frames (all if None), float32.

    mean  average brightness: where the cells are, active or not
    max   brightest value each pixel reached: cells that fired at least once
    std   temporal standard deviation: pixels that change (also picks up
          bleaching and noise in bright regions)
    corr  local correlation image (see ``correlation_image``): pixels that
          change together with their neighbours, i.e. active cells
    """
    total = len(frames) if n is None else min(int(n), len(frames))
    if total == 0:
        raise ValueError("No frames")
    if mode not in PROJECTIONS:
        raise ValueError(f"mode must be one of {PROJECTIONS}, got {mode!r}")
    if mode == "corr":
        return correlation_image(frames[:total], chunk=chunk)
    acc = acc_sq = None
    for t0 in range(0, total, chunk):
        block = np.asarray(frames[t0:min(t0 + chunk, total)], dtype=np.float64 if mode == "std" else np.float32)
        if mode == "max":
            part = block.max(axis=0)
            acc = part if acc is None else np.maximum(acc, part)
            continue
        part = block.sum(axis=0)
        acc = part if acc is None else acc + part
        if mode == "std":
            part_sq = np.square(block).sum(axis=0)
            acc_sq = part_sq if acc_sq is None else acc_sq + part_sq
    if mode == "max":
        return acc.astype(np.float32)
    mean = acc / total
    if mode == "mean":
        return mean.astype(np.float32)
    return np.sqrt(np.maximum(acc_sq / total - mean ** 2, 0.0)).astype(np.float32)


def bin_movie(frames: np.ndarray, bin_frames: int = 1, max_bytes: float = 4e8,
              chunk: int = 256) -> Tuple[np.ndarray, int]:
    """Average consecutive frames in bins of ``bin_frames`` (float32, read in
    chunks so memory-mapped movies work). The bin is raised automatically so
    the result stays under ``max_bytes``; trailing frames that do not fill a
    bin are dropped. Returns (binned (n_bins, H, W), bin_frames used)."""
    n_frames, height, width = len(frames), int(frames.shape[1]), int(frames.shape[2])
    bin_frames = max(int(bin_frames), 1, int(np.ceil(n_frames * height * width * 4 / max_bytes)))
    n_bins = n_frames // bin_frames
    binned = np.empty((n_bins, height, width), dtype=np.float32)
    step = max(1, chunk // bin_frames) * bin_frames
    for t0 in range(0, n_bins * bin_frames, step):
        t1 = min(t0 + step, n_bins * bin_frames)
        block = np.asarray(frames[t0:t1], dtype=np.float32)
        binned[t0 // bin_frames:t1 // bin_frames] = block.reshape(-1, bin_frames, height, width).mean(axis=1)
    return binned, bin_frames


# Neighbour offsets (dy, dx) covering the 8-neighbourhood once per pair.
_NEIGHBOUR_PAIRS = ((0, 1), (1, 0), (1, 1), (1, -1))


def correlation_image(frames: np.ndarray, bin_frames: Optional[int] = None,
                      highpass_frames: Optional[float] = None, max_bytes: float = 4e8,
                      chunk: int = 256) -> np.ndarray:
    """Local correlation image, ported in spirit from suite2p's ``Vcorr``
    (suite2p bins the movie in time, removes slow trends, and correlates each
    pixel with its neighbours to seed cell detection; no suite2p import here).

    Steps:
      1. bin frames in time (``bin_frames``; raised automatically so the binned
         movie stays under ``max_bytes`` in memory), which averages out shot noise
      2. high-pass each pixel in time: subtract a Gaussian-smoothed copy with
         sigma ``highpass_frames`` binned frames (default: 1/10 of the binned
         length, at least 3), so bleaching / drift common to the whole field
         does not make every pixel look correlated
      3. z-score each pixel's trace
      4. each pixel's value = mean Pearson correlation with its 8 neighbours

    Values lie in [-1, 1]: inside an active cell they approach 1; static
    bright spots, background and pure noise sit near 0.
    """
    from scipy.ndimage import gaussian_filter1d

    n_frames, height, width = len(frames), int(frames.shape[1]), int(frames.shape[2])
    if n_frames < 3:
        raise ValueError("Correlation image needs at least 3 frames")
    binned, bin_frames = bin_movie(frames, bin_frames or 1, max_bytes, chunk)
    n_bins = len(binned)
    if n_bins < 3:
        raise ValueError(f"Only {n_bins} binned frames (bin {bin_frames}); not enough for correlations")

    sigma = float(highpass_frames) if highpass_frames else max(n_bins / 10.0, 3.0)
    binned -= gaussian_filter1d(binned, sigma=sigma, axis=0, mode="nearest")
    binned -= binned.mean(axis=0)
    std = binned.std(axis=0)
    binned /= np.where(std > 0, std, np.inf)  # flat pixels become 0, not NaN

    total = np.zeros((height, width), dtype=np.float64)
    count = np.zeros((height, width), dtype=np.float64)
    for dy, dx in _NEIGHBOUR_PAIRS:
        a_rows, b_rows = slice(0, height - dy), slice(dy, height)
        a_cols = slice(max(0, -dx), width - max(0, dx))
        b_cols = slice(max(0, dx), width + min(0, dx))
        corr = np.zeros((height - dy, a_cols.stop - a_cols.start), dtype=np.float64)
        for t0 in range(0, n_bins, chunk):
            t1 = min(t0 + chunk, n_bins)
            corr += np.einsum("tij,tij->ij", binned[t0:t1, a_rows, a_cols], binned[t0:t1, b_rows, b_cols])
        corr /= n_bins
        total[a_rows, a_cols] += corr
        total[b_rows, b_cols] += corr
        count[a_rows, a_cols] += 1
        count[b_rows, b_cols] += 1
    return (total / count).astype(np.float32)


def _weight_matrix(pixel_sets: Sequence[Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]],
                   shape: Sequence[int]) -> sparse.csr_matrix:
    """Sparse (n, H*W) matrix whose rows are normalized pixel weights."""
    height, width = int(shape[0]), int(shape[1])
    rows, cols, vals = [], [], []
    for i, (ypix, xpix, lam) in enumerate(pixel_sets):
        ypix, xpix = np.asarray(ypix, dtype=np.int64), np.asarray(xpix, dtype=np.int64)
        if ypix.size == 0:
            continue
        w = np.ones(ypix.size, dtype=np.float64) if lam is None else np.asarray(lam, dtype=np.float64)
        rows.append(np.full(ypix.size, i))
        cols.append(ypix * width + xpix)
        vals.append(w / w.sum())
    n = len(pixel_sets)
    if not rows:
        return sparse.csr_matrix((n, height * width), dtype=np.float32)
    return sparse.csr_matrix((np.concatenate(vals).astype(np.float32),
                              (np.concatenate(rows), np.concatenate(cols))),
                             shape=(n, height * width))


def extract_traces(frames: np.ndarray, rois: pd.DataFrame,
                   neuropil: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None,
                   chunk: int = 256, progress: ProgressFn = None):
    """Return ``(F, Fneu)``: (n_rois, T) float32 arrays in ROI-table row order.
    ``Fneu`` is None unless ``neuropil`` (one (ypix, xpix) per ROI) is given.
    An ROI with no neuropil pixels gets a NaN neuropil trace."""
    n_frames = len(frames)
    shape = frames.shape[1:]
    weights = _weight_matrix([(r.ypix, r.xpix, r.lam) for r in rois.itertuples(index=False)], shape)
    neu_weights = None if neuropil is None else _weight_matrix([(y, x, None) for y, x in neuropil], shape)

    F = np.empty((len(rois), n_frames), dtype=np.float32)
    Fneu = None if neu_weights is None else np.empty((len(rois), n_frames), dtype=np.float32)
    for t0 in range(0, n_frames, chunk):
        t1 = min(t0 + chunk, n_frames)
        block = np.asarray(frames[t0:t1], dtype=np.float32).reshape(t1 - t0, -1).T  # (H*W, t)
        F[:, t0:t1] = weights @ block
        if Fneu is not None:
            Fneu[:, t0:t1] = neu_weights @ block
        if progress is not None:
            progress(t1, n_frames)
    if Fneu is not None and neuropil is not None:
        Fneu[[i for i, (y, _) in enumerate(neuropil) if len(y) == 0]] = np.nan
    return F, Fneu
