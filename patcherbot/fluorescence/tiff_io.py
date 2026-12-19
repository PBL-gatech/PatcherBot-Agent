"""Load and save fluorescence movies as TIFF.

``load_tiff_series`` accepts either one multi-page TIFF (ImageJ / OME / plain)
or a folder of single-frame TIFFs, and always returns frames shaped (T, H, W).
Uncompressed multi-page files are memory-mapped, so multi-GB stacks open
instantly; anything else is read into memory.
"""
import logging
import re
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

TIFF_SUFFIXES = (".tif", ".tiff")


def _natural_key(path: Path):
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", path.name)]


def _fps_from_metadata(tif) -> Optional[float]:
    """Frame rate from ImageJ (finterval / fps), tifffile 'shaped' (fps, as
    written by fluorescence.recorder) or OME (TimeIncrement) metadata."""
    for shaped in tif.shaped_metadata or ():
        if shaped and shaped.get("fps"):
            return float(shaped["fps"])
    ij = tif.imagej_metadata or {}
    if ij.get("finterval"):
        return 1.0 / float(ij["finterval"])
    if ij.get("fps"):
        return float(ij["fps"])
    ome = tif.ome_metadata
    if ome:
        match = re.search(r'TimeIncrement="([0-9.eE+-]+)"', ome)
        if match and float(match.group(1)) > 0:
            unit = re.search(r'TimeIncrementUnit="([^"]+)"', ome)
            scale = {"ms": 1e-3, "us": 1e-6, "µs": 1e-6, "min": 60.0}.get(unit.group(1) if unit else "s", 1.0)
            return 1.0 / (float(match.group(1)) * scale)
    return None


def _to_tyx(arr: np.ndarray, axes: str, channel: Optional[int]) -> np.ndarray:
    """Reduce an array with tifffile axis letters to (T, H, W)."""
    axes = axes.upper()
    if "S" in axes:  # RGB samples: average to grayscale
        arr = np.asarray(arr).mean(axis=axes.index("S"))
        axes = axes.replace("S", "")
    if "C" in axes:
        n_channels = arr.shape[axes.index("C")]
        if n_channels > 1 and channel is None:
            raise ValueError(f"Movie has {n_channels} channels (axes {axes}, shape {arr.shape}); "
                             f"pick one with channel=")
        arr = np.take(arr, channel or 0, axis=axes.index("C"))
        axes = axes.replace("C", "")
    if arr.ndim == 2:
        return arr[np.newaxis]
    if arr.ndim > 3:  # e.g. Z and T: fold every non-image axis into time
        logger.warning("Folding axes %s (shape %s) into one time axis", axes, arr.shape)
        arr = arr.reshape(-1, *arr.shape[-2:])
    return arr


def load_tiff_series(path, channel: Optional[int] = None) -> Tuple[np.ndarray, dict]:
    """Return ``(frames, meta)``: frames is (T, H, W), meta has ``fps`` (or None),
    ``source``, ``n_files`` and ``memmapped``."""
    import tifffile

    path = Path(path)
    if path.is_dir():
        files = sorted((p for p in path.iterdir() if p.suffix.lower() in TIFF_SUFFIXES), key=_natural_key)
        if not files:
            raise FileNotFoundError(f"No .tif/.tiff files in {path}")
        with tifffile.TiffFile(files[0]) as tif:
            fps = _fps_from_metadata(tif)
            axes = tif.series[0].axes
        frames = np.stack([_to_tyx(tifffile.imread(f), axes, channel)[0] for f in files])
        return frames, dict(fps=fps, source=str(path), n_files=len(files), memmapped=False)

    if not path.is_file():
        raise FileNotFoundError(path)
    with tifffile.TiffFile(path) as tif:
        fps = _fps_from_metadata(tif)
        axes = tif.series[0].axes
        extra = dict((tif.shaped_metadata or ({},))[0] or {})
    try:
        arr, memmapped = tifffile.memmap(path, mode="r"), True
    except ValueError:  # compressed or non-contiguous: read into memory
        arr, memmapped = tifffile.imread(path), False
    frames = _to_tyx(arr, axes, channel)
    return frames, dict(fps=fps, source=str(path), n_files=1, memmapped=memmapped, extra=extra)


def save_tiff_stack(path, frames: np.ndarray, fps: Optional[float] = None) -> None:
    """Write (T, H, W) frames as an ImageJ hyperstack, frame interval included."""
    import tifffile

    metadata = {"axes": "TYX"}
    if fps:
        metadata["finterval"] = 1.0 / float(fps)
    tifffile.imwrite(path, np.asarray(frames), imagej=True, metadata=metadata)
