"""Holding-protocol current next to fluorescence: loading, alignment, binning
to frames, and (cross-)correlation with dF/F.

Everything works on arrays so the same code serves the live experiment, where
the DAQ hands over ``holding_protocol_data`` (3 x N: time_s, current_A,
command_V; DAQ.getDataFromHoldingProtocol) before anything is saved, and
offline files (``load_holding``), which are only an adapter to that array.

Holding files (EPhysLogger via gui/graph.py) are headerless, space separated
``time_s current_A command_V``. Note the order: current is column 2, unlike
the voltage/current protocols. Old layouts
(``HoldingProtocol/HoldingProtocol_18_k.csv``) and new ones
(``HoldingProtocol_<pipette>/HoldingProtocol_<pipette>_<n>_<color>.csv``) use
the same columns; the column order is still checked by magnitude, 2-column
files (time, current) load too, and recordings appended to one file (time
restarting at 0) are split into sweeps.

Alignment: no common clock is saved yet, so the movie and the recording are
assumed to start together (``offset_s`` shifts, ``stretch`` also forces the
ends together).

Lag convention: positive lag = fluorescence follows the current.
"""
import logging
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

# |values| below this are amps, above it volts: currents are pA-nA (1e-12..1e-8 A),
# commands are mV (1e-3..1e-1 V)
_AMP_VOLT_SPLIT = 1e-6


def _split_sweeps(t: np.ndarray):
    """Index ranges of recordings appended to one file (time jumps backwards)."""
    breaks = np.flatnonzero(np.diff(t) < 0) + 1
    edges = np.concatenate([[0], breaks, [len(t)]])
    return [(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:]) if b - a > 1]


def holding_from_array(data, source: str = "live", sweep: int = -1,
                       columns: Optional[str] = None) -> dict:
    """Holding recording from an array: 3 x N or N x 3 (time_s, current_A,
    command_V), or 2 columns (time_s, current_A).

    ``columns`` forces the order of the non-time columns: "IV" (current then
    command, the saved format) or "VI". By default the order is checked by
    magnitude and fixed if swapped.

    Returns dict: t (s, from 0), current_pA, command_mV (NaN if absent), fs,
    duration, n_sweeps, sweep, source.
    """
    arr = np.asarray(data, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected a 2-D array, got shape {arr.shape}")
    rows = arr if arr.shape[0] in (2, 3) and arr.shape[1] > 3 else arr.T
    if rows.shape[0] not in (2, 3):
        raise ValueError(f"Expected 2 or 3 columns (time, current[, command]), got {rows.shape[0]}")

    sweeps = _split_sweeps(rows[0])
    if not sweeps:
        raise ValueError("Recording has fewer than 2 samples")
    if len(sweeps) > 1:
        logger.warning("%s holds %d appended recordings; using sweep %d", source, len(sweeps), sweep)
    start, stop = sweeps[sweep]
    rows = rows[:, start:stop]

    t = rows[0] - rows[0, 0]
    current = rows[1]
    command = rows[2] if rows.shape[0] == 3 else np.full_like(t, np.nan)
    if rows.shape[0] == 3:
        if columns is None:
            m_cur, m_cmd = np.median(np.abs(current)), np.median(np.abs(command))
            if m_cur >= _AMP_VOLT_SPLIT > m_cmd:
                logger.warning("%s: column 2 looks like volts and column 3 like amps; swapping", source)
                current, command = command, current
        elif columns.upper() == "VI":
            current, command = command, current
        elif columns.upper() != "IV":
            raise ValueError(f"columns must be 'IV' or 'VI', got {columns!r}")

    dt = float(np.median(np.diff(t)))
    return dict(t=t, current_pA=current * 1e12, command_mV=command * 1e3, fs=1.0 / dt,
                duration=float(t[-1]), n_sweeps=len(sweeps), sweep=sweep, source=str(source))


def load_holding(path, sweep: int = -1, columns: Optional[str] = None) -> dict:
    """Holding recording from a saved CSV (see module docstring)."""
    import pandas as pd

    path = Path(path)
    try:  # fast path: clean numeric file, the normal case
        df = pd.read_csv(path, sep=" ", header=None, engine="c", dtype=np.float64)
    except (ValueError, pd.errors.ParserError):  # stray text / ragged lines: slow, tolerant path
        df = pd.read_csv(path, sep=r"\s+", header=None, engine="python", comment="#",
                         on_bad_lines="skip").apply(pd.to_numeric, errors="coerce")
    df = df.dropna(axis=1, how="all").dropna()
    if df.empty:
        raise ValueError(f"{path}: no numeric rows")
    return holding_from_array(df.to_numpy(), source=str(path), sweep=sweep, columns=columns)


def align_time(t: np.ndarray, movie_duration: float, stretch: bool = False, offset_s: float = 0.0):
    """Ephys sample times on the movie clock: starts together, shifted by
    ``offset_s``; with ``stretch`` the recording is also rescaled so its last
    sample lands on the movie's end. Returns (t_aligned, info)."""
    t = np.asarray(t, dtype=np.float64)
    t = t - t[0]
    ephys_duration = float(t[-1])
    if stretch and ephys_duration > 0:
        t = t * (float(movie_duration) / ephys_duration)
    mismatch = ephys_duration - float(movie_duration)
    info = dict(ephys_duration=ephys_duration, movie_duration=float(movie_duration),
                mismatch_s=mismatch,
                mismatch_pct=100.0 * mismatch / movie_duration if movie_duration else np.nan)
    return t + float(offset_s), info


def bin_to_frames(t: np.ndarray, x: np.ndarray, frame_times: np.ndarray, frame_dt: float) -> np.ndarray:
    """Mean of ``x`` over each frame's window [t_k, t_k + frame_dt); NaN for
    frames with no samples. ``t`` must be increasing. Averaging over the
    window also acts as the anti-aliasing filter for the downsampling."""
    t = np.asarray(t, dtype=np.float64)
    starts = np.asarray(frame_times, dtype=np.float64)
    i0 = np.searchsorted(t, starts, side="left")
    i1 = np.searchsorted(t, starts + float(frame_dt), side="left")
    csum = np.concatenate([[0.0], np.cumsum(np.asarray(x, dtype=np.float64))])
    counts = i1 - i0
    with np.errstate(invalid="ignore", divide="ignore"):
        out = (csum[i1] - csum[i0]) / counts
    out[counts == 0] = np.nan
    return out


def detrend(x: np.ndarray, fps: float, window_s: float) -> np.ndarray:
    """High-pass: subtract a centered moving mean over ``window_s`` (NaN-aware;
    NaNs stay NaN). Removes slow holding-current drift, which otherwise
    correlates with any slow trend left in dF/F and inflates r between
    unrelated recordings. ``window_s`` <= 0 returns x unchanged."""
    x = np.asarray(x, dtype=np.float64)
    win = int(round(float(window_s) * float(fps)))
    if win < 2:
        return x.copy()
    from scipy.ndimage import uniform_filter1d

    valid = np.isfinite(x)
    filled = np.where(valid, x, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        trend = (uniform_filter1d(filled, win, mode="nearest")
                 / uniform_filter1d(valid.astype(np.float64), win, mode="nearest"))
    return np.where(valid, x - trend, np.nan)


def _pearson_rows(A: np.ndarray, b: np.ndarray):
    """Pearson r of each row of A with b over samples finite in both.
    Returns (r, n); r is NaN when n < 3 or either side is constant."""
    A = np.atleast_2d(np.asarray(A, dtype=np.float64))
    b = np.asarray(b, dtype=np.float64)[None, :]
    mask = np.isfinite(A) & np.isfinite(b)
    n = mask.sum(axis=1)
    a0, b0 = np.where(mask, A, 0.0), np.where(mask, b, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        ma, mb = a0.sum(axis=1) / n, b0.sum(axis=1) / n
        da = np.where(mask, A - ma[:, None], 0.0)
        db = np.where(mask, b - mb[:, None], 0.0)
        cov = (da * db).sum(axis=1)
        va, vb = (da * da).sum(axis=1), (db * db).sum(axis=1)
        r = cov / np.sqrt(va * vb)
    bad = (n < 3) | ~(va > 0) | ~(vb > 0)
    r[bad] = np.nan
    return r, n


def correlate(dff: np.ndarray, x: np.ndarray):
    """Zero-lag Pearson r of each ROI's dF/F (n_rois, T) with x (T,)."""
    return _pearson_rows(dff, x)


def cross_correlate(dff: np.ndarray, x: np.ndarray, fps: float, max_lag_s: float = 2.0) -> dict:
    """Pearson r at every frame lag in +-max_lag_s, each over the overlapping
    frames. Positive lag: fluorescence at time t + lag vs current at t.

    Returns dict: lags_s (n_lags,), r_lag (n_rois, n_lags), r0, n0 (zero lag),
    peak_r and peak_lag_s (lag of largest |r|, sign kept; NaN if none)."""
    dff = np.atleast_2d(np.asarray(dff, dtype=np.float64))
    x = np.asarray(x, dtype=np.float64)
    n_frames = dff.shape[1]
    max_lag = int(np.clip(round(float(max_lag_s) * float(fps)), 0, max(n_frames - 3, 0)))
    lags = np.arange(-max_lag, max_lag + 1)
    r_lag = np.full((dff.shape[0], lags.size), np.nan)
    for j, k in enumerate(lags):
        if k >= 0:
            r_lag[:, j], _ = _pearson_rows(dff[:, k:], x[:n_frames - k])
        else:
            r_lag[:, j], _ = _pearson_rows(dff[:, :n_frames + k], x[-k:])
    r0, n0 = _pearson_rows(dff, x)
    peak_r = np.full(dff.shape[0], np.nan)
    peak_lag = np.full(dff.shape[0], np.nan)
    for i, row in enumerate(r_lag):
        if np.isfinite(row).any():
            j = int(np.nanargmax(np.abs(row)))
            peak_r[i], peak_lag[i] = row[j], lags[j] / float(fps)
    return dict(lags_s=lags / float(fps), r_lag=r_lag, r0=r0, n0=n0, peak_r=peak_r, peak_lag_s=peak_lag)
