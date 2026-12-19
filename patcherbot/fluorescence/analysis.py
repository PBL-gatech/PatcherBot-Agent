"""State and pipeline behind the fluorescence ROI viewer, without Qt.

``Analysis`` holds one movie and everything derived from it: static images,
ROIs (detector, sparsery or manual), raw traces, dF/F and, with holding
recordings loaded, the binned current and the cross-correlation of every
cell with it. It is shared by the offline test bed
(experiments/Analysis/Fluorescence/FluorescenceROIViewer.py), the viewer window
(patcherbot.fluorescence.viewer) and the Fluor Connection Detection
protocol (patcherbot.fluorescence.protocol).
"""
import logging
from pathlib import Path

import numpy as np

from patcherbot.fluorescence import dff as dff_mod
from patcherbot.fluorescence.ephys import (align_time, bin_to_frames, cross_correlate,
                                           detrend, load_holding)
from patcherbot.fluorescence.detect import detect_rois
from patcherbot.fluorescence.export import load_rois_json, save_correlation, save_results
from patcherbot.fluorescence.roi_quality import classify
from patcherbot.fluorescence.roi_sources import (DETECTOR_TYPES, detect_points, load_detector,
                                                 load_segmentor, make_rois, remove_nearest)
from patcherbot.fluorescence.rois import (empty_roi_table, equivalent_radius, neuropil_pixels,
                                          rois_to_label_image)
from patcherbot.fluorescence.tiff_io import load_tiff_series
from patcherbot.fluorescence.traces import extract_traces, reference_image

logger = logging.getLogger(__name__)

# Static images: label in the viewer -> name for Analysis.ref / traces.reference_image
PROJECTION_LABELS = {"Mean": "mean", "Max": "max", "Std": "std", "Correlation": "corr", "DIC": "dic"}
DETECT_ON = tuple(PROJECTION_LABELS.values())
ROI_LINE, ROI_LINE_SELECTED = 3.0, 5.0  # outline widths in screen pixels
AXIS_WIDTH = 70  # fixed left-axis width so the dF/F and current plots line up in time

DEFAULTS = dict(offset=0.0, neuropil=False, neuropil_r=0.7, neuropil_inner=2.0, neuropil_outer=15.0,
                method="percentile", window_s=30.0, pct=8.0, sigma_s=1.0, shape_mode="disk",
                radius_px=10.0, detector="pidnet", detect_on="mean", min_conf=0.2,
                holding_offset_s=0.0, holding_stretch=False, holding_invert=True, max_lag_s=2.0,
                holding_detrend_s=10.0, tip_radius_px=0.0,
                sp_diameter_px=10.0, sp_tau_s=1.0, sp_threshold=1.0, sp_max_rois=500, sp_spatial_hp_px=0.0)
SPARSERY = "sparsery"  # detector name for the suite2p-style fluorescence detector
ALL_DETECTORS = (*DETECTOR_TYPES, SPARSERY)
MISMATCH_WARN_PCT = 2.0  # holding vs movie duration mismatch shown in orange above this


# ----------------------------------------------------------------------------
# Analysis state (no Qt): shared by the GUI and --no-gui
# ----------------------------------------------------------------------------
class Analysis:
    def __init__(self, frames, fps, source, dic=None):
        self.frames, self.fps, self.source = frames, float(fps), str(source)
        self.shape = tuple(frames.shape[1:])
        self.dic = None
        if dic is not None:
            self.set_dic(dic)
        self.settings = dict(DEFAULTS)
        self.rois = empty_roi_table()
        self.F_raw = self.Fneu = self.result = None
        self._refs = {}
        self._cache = {}  # roi_id -> raw trace; valid while neuropil is off (ids are never reused)
        self._next_id = 0
        self._detector = self._detector_name = self._segmentor = None
        self.ephys = None  # selected holding recording (patcherbot.fluorescence.ephys dict)
        self.holdings = {}  # label (e.g. pipette) -> holding recording; ephys is one of them
        self.holding_label = None
        self.tips = {}  # label -> (x, y) pipette tip in movie pixels, for flagging ROIs
        self.last_detection = None  # info dict of the last sparsery run
        self._binned = self._binned_key = None

    # --- images ---
    @property
    def t(self):
        return np.arange(len(self.frames)) / self.fps

    def set_dic(self, image):
        image = np.asarray(image, dtype=np.float32)
        if image.ndim == 3 and image.shape[-1] in (3, 4):
            image = image[..., :3].mean(axis=-1)
        elif image.ndim == 3:
            image = image.mean(axis=0)
        if image.shape != self.shape:
            raise ValueError(f"DIC image is {image.shape}, movie frames are {self.shape}; "
                             f"they must show the same field at the same size")
        self.dic = image

    def ref(self, name):
        if name == "dic":
            if self.dic is None:
                raise ValueError("No DIC image loaded")
            return self.dic
        if name not in self._refs:
            self._refs[name] = reference_image(self.frames, name)
        return self._refs[name]

    # --- models (lazy) ---
    def detector(self):
        name = self.settings["detector"]
        if self._detector is None or self._detector_name != name:
            self._detector, self._detector_name = load_detector(name), name
        return self._detector

    def segmentor(self):
        if self._segmentor is None:
            self._segmentor = load_segmentor("sam2")
        return self._segmentor

    # --- ROIs ---
    def _new_rois(self, image, points, source):
        s = self.settings
        rois = make_rois(image, points, s["shape_mode"], s["radius_px"],
                         self.segmentor() if s["shape_mode"] == "sam" else None,
                         source=source, start_id=self._next_id)
        self._next_id += len(rois)
        return rois

    def sparsery_params(self):
        s = self.settings
        return dict(diameter_px=s["sp_diameter_px"], tau_s=s["sp_tau_s"], threshold_scaling=s["sp_threshold"],
                    max_rois=int(s["sp_max_rois"]), spatial_hp_px=s["sp_spatial_hp_px"] or None)

    def run_sparsery(self, progress=None):
        """Pure (thread-safe): suite2p-style detection on the movie plus the
        cell filter. Returns (rois, info); apply with ``apply_detection``."""
        params = self.sparsery_params()
        rois, info = detect_rois(self.frames, self.fps, params, progress, start_id=self._next_id)
        return classify(rois, info["timecourses"], params["diameter_px"]), info

    def apply_detection(self, new, replace=True):
        self.set_rois(new if replace or len(self.rois) == 0 else self._concat(self.rois, new))

    @property
    def cells(self):
        """ROIs that are cells (is_cell): the ones traces, dF/F and correlation use."""
        if len(self.rois) == 0:
            return self.rois
        return self.rois[self.rois["is_cell"].astype(bool)].reset_index(drop=True)

    def toggle_cell(self, row):
        """Flip cell / not-cell for ROI table row ``row``."""
        self.rois.loc[row, "is_cell"] = not bool(self.rois.loc[row, "is_cell"])

    def detect(self, replace=True, progress=None):
        s = self.settings
        if s["detector"] == SPARSERY:
            new, info = self.run_sparsery(progress)
            self.apply_detection(new, replace)
            self.last_detection = info
            return len(new)
        image = self.ref(s["detect_on"])
        points = detect_points(image, self.detector(), min_conf=s["min_conf"])
        new = self._new_rois(image, points, source=s["detector"])
        self.set_rois(new if replace or len(self.rois) == 0 else self._concat(self.rois, new))
        return len(new)

    def add_at(self, x, y):
        """Manual ROI at (x, y); SAM is prompted on the detection image."""
        image_name = self.settings["detect_on"]
        if image_name == "dic" and self.dic is None:
            image_name = "mean"
        new = self._new_rois(self.ref(image_name), [(x, y)], source="manual")
        self.set_rois(self._concat(self.rois, new))

    def remove_near(self, x, y, max_dist_px):
        self.set_rois(remove_nearest(self.rois, x, y, max_dist_px))

    def set_rois(self, rois):
        self.rois = rois.reset_index(drop=True)
        if len(self.rois):
            self._next_id = max(self._next_id, int(self.rois["roi_id"].max()) + 1)

    @staticmethod
    def _concat(a, b):
        import pandas as pd
        return b if len(a) == 0 else pd.concat([a, b], ignore_index=True)

    def neuropil_sets(self, rois, exclude=None):
        """Neuropil annuli for ``rois``, keeping clear of every ROI in
        ``exclude`` (default: all ROIs, rejected ones included)."""
        s = self.settings
        exclude = self.rois if exclude is None else exclude
        return [neuropil_pixels(r, exclude, self.shape, s["neuropil_inner"], s["neuropil_outer"])
                for r in rois.itertuples(index=False)]

    # --- traces ---
    def compute_traces(self, rois, use_neuropil, cache, progress=None, exclude=None):
        """Pure: returns (F, Fneu, new_cache_entries). Safe to run in a thread
        given snapshots of ``rois`` (the cells), ``cache`` and ``exclude`` (all ROIs)."""
        n_frames = len(self.frames)
        if len(rois) == 0:
            return np.zeros((0, n_frames), np.float32), None, {}
        if use_neuropil:
            F, Fneu = extract_traces(self.frames, rois, neuropil=self.neuropil_sets(rois, exclude),
                                     progress=progress)
            return F, Fneu, {}
        missing = rois[~rois["roi_id"].isin(list(cache))]
        new = {}
        if len(missing):
            Fm, _ = extract_traces(self.frames, missing, progress=progress)
            new = {int(i): row for i, row in zip(missing["roi_id"], Fm)}
        lookup = {**cache, **new}
        return np.stack([lookup[int(i)] for i in rois["roi_id"]]), None, new

    def apply_traces(self, F, Fneu, new_cache):
        self._cache.update(new_cache)
        self.F_raw, self.Fneu = F, Fneu
        self.recompute_dff()

    def extract(self, progress=None):
        self.apply_traces(*self.compute_traces(self.cells, self.settings["neuropil"], dict(self._cache), progress))

    def recompute_dff(self):
        if self.F_raw is None or len(self.F_raw) == 0:
            self.result = None
            return
        s = self.settings
        self.result = dff_mod.compute_dff(
            self.F_raw, self.fps, Fneu=self.Fneu if s["neuropil"] else None, offset=s["offset"],
            neuropil_r=s["neuropil_r"], method=s["method"], window_s=s["window_s"], pct=s["pct"],
            sigma_s=s["sigma_s"])

    # --- holding protocol ---
    @property
    def duration(self):
        return len(self.frames) / self.fps

    def set_holding(self, holding, label=None):
        """Add (and select) a holding recording: a dict from ephys.load_holding
        / holding_from_array, stored under ``label`` (default: its source).
        ``None`` removes all recordings."""
        if holding is None:
            self.holdings, self.holding_label, self.ephys = {}, None, None
        else:
            label = str(label or holding["source"])
            self.holdings[label] = holding
            self.holding_label, self.ephys = label, holding
        self._binned = self._binned_key = None

    def select_holding(self, label):
        self.holding_label, self.ephys = label, self.holdings[label]
        self._binned = self._binned_key = None

    def near_tip(self, rois=None):
        """Boolean per ROI (default: the cells): centroid within
        settings['tip_radius_px'] of any pipette tip in ``self.tips``. Such an
        ROI may be the patched cell itself, whose own current it would match."""
        rois = self.cells if rois is None else rois
        radius = float(self.settings.get("tip_radius_px", 0) or 0)
        if not self.tips or radius <= 0 or len(rois) == 0:
            return np.zeros(len(rois), dtype=bool)
        x, y = rois["med_x"].to_numpy(float), rois["med_y"].to_numpy(float)
        return np.any([np.hypot(x - tx, y - ty) <= radius for tx, ty in self.tips.values()], axis=0)

    def ranking(self, top=None):
        """Cells ordered by |cross-correlation peak| with the selected holding
        recording: list of dicts (row = index among the cells, roi_id, peak_r,
        peak_lag_s, r0, near_tip). Empty without correlations."""
        xc = self.correlations()
        if xc is None:
            return []
        cells, flags = self.cells, self.near_tip()
        order = [i for i in np.argsort(-np.nan_to_num(np.abs(xc["peak_r"]), nan=-1)) if np.isfinite(xc["peak_r"][i])]
        rows = [dict(row=int(i), roi_id=int(cells["roi_id"].iloc[i]), peak_r=float(xc["peak_r"][i]),
                     peak_lag_s=float(xc["peak_lag_s"][i]), r0=float(xc["r0"][i]), near_tip=bool(flags[i]))
                for i in order]
        return rows[:top] if top else rows

    def holding_times(self):
        """(ephys sample times on the movie clock, alignment info)."""
        s = self.settings
        return align_time(self.ephys["t"], self.duration, s["holding_stretch"], s["holding_offset_s"])

    def binned_current(self):
        """Holding current (pA, as recorded) averaged over each frame; cached."""
        s = self.settings
        key = (s["holding_offset_s"], s["holding_stretch"], self.fps, len(self.frames), id(self.ephys))
        if key != self._binned_key:
            t_aligned, _ = self.holding_times()
            self._binned = bin_to_frames(t_aligned, self.ephys["current_pA"], self.t, 1.0 / self.fps)
            self._binned_key = key
        return self._binned

    def correlations(self):
        """Cross-correlation of every ROI's dF/F with the binned current, or
        None without a holding recording or traces. The current is first
        high-passed (holding_detrend_s; slow drift would otherwise correlate
        with slow dF/F trends) and sign-flipped if holding_invert, so inward
        PSCs count as positive."""
        if self.ephys is None or self.result is None:
            return None
        x = detrend(self.binned_current(), self.fps, self.settings["holding_detrend_s"])
        if self.settings["holding_invert"]:
            x = -x
        return cross_correlate(self.result["dff"], x, self.fps, self.settings["max_lag_s"])

    # --- export ---
    def save(self, out_dir):
        if self.result is None:
            raise ValueError("Nothing to export: no ROIs / traces yet")
        settings = dict(self.settings, fps=self.fps, source=self.source, n_frames=len(self.frames),
                        frame_shape=list(self.shape))
        if self.ephys is not None:
            _, info = self.holding_times()
            settings.update(holding_source=self.ephys["source"], holding_fs=self.ephys["fs"],
                            holding_sweep=self.ephys["sweep"], holding_n_sweeps=self.ephys["n_sweeps"],
                            **{f"holding_{k}": v for k, v in info.items()})
        cells = self.cells
        out = save_results(out_dir, self.t, self.F_raw, self.result, cells, settings, all_rois=self.rois)
        save_trace_png(out / "traces.png", self.t, self.result["dff"], list(cells["roi_id"]),
                       title=Path(self.source).name)
        xc = self.correlations()
        if xc is not None:
            save_correlation(out, self.t, self.binned_current(), xc, cells)
        return out


def save_trace_png(path, t, dff, roi_ids, title=""):
    """Stacked dF/F traces, written without pyplot so it works inside Qt or headless."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    spacing = trace_spacing(dff)
    fig = Figure(figsize=(10, max(3.0, 0.5 * len(roi_ids) + 1.5)))
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    for i, (rid, row) in enumerate(zip(roi_ids, dff)):
        ax.plot(t, row + i * spacing, lw=0.8)
        ax.text(t[0], i * spacing, f"{int(rid)} ", ha="right", va="center", fontsize=8)
    ax.set_xlabel("time (s)")
    ax.set_ylabel(f"dF/F (stacked, {spacing:.2g} per row)")
    ax.set_yticks([])
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)


def detection_summary(analysis):
    """'sparsery: 37 ROIs found, 29 pass the cell filter (12.4 s); cells are
    ~9.8 px across' after a sparsery run."""
    info, rois = analysis.last_detection, analysis.rois
    found = rois[rois["source"] == SPARSERY]
    cells = found[found["is_cell"].astype(bool)]
    text = (f"{SPARSERY}: {len(found)} ROIs found, {len(cells)} pass the cell filter "
            f"({info['elapsed_s']:.1f} s)")
    if len(cells):
        diameter = 2 * np.sqrt(np.median(cells["npix"].astype(float)) / np.pi)
        text += f"; cells are ~{diameter:.1f} px across (Diameter is {analysis.settings['sp_diameter_px']:g})"
    return text


def correlation_text(xc, i):
    """'r0 +0.12 | peak +0.38 @ +0.25 s' for ROI row i."""
    fmt = lambda v: "  n/a" if not np.isfinite(v) else f"{v:+.2f}"  # noqa: E731
    lag = xc["peak_lag_s"][i]
    lag_text = "" if not np.isfinite(lag) else f" @ {lag:+.2f} s"
    return f"r0 {fmt(xc['r0'][i])} | peak {fmt(xc['peak_r'][i])}{lag_text}"


def trace_spacing(dff):
    if dff is None or len(dff) == 0 or not np.isfinite(dff).any():
        return 1.0
    lo, hi = np.nanpercentile(dff, [0.5, 99.5], axis=1)
    return float(max(np.nanmax(hi - lo) * 1.1, 0.05))


def default_out_dir(source):
    source = Path(source)
    return source.parent / f"{source.stem if source.is_file() else source.name}_roi_analysis"


def read_image(path):
    path = Path(path)
    if path.suffix.lower() in (".tif", ".tiff"):
        import tifffile
        return tifffile.imread(path)
    import cv2
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(path)
    return img


# ----------------------------------------------------------------------------
# GUI
# ----------------------------------------------------------------------------


def clean_path(text):
    """Path from pasted text: strips whitespace and the quotes Windows
    'Copy as path' adds."""
    return Path(str(text).strip().strip('"').strip("'").strip())


def open_analysis(path, settings, fps=None, fallback_fps=1.0, channel=None, dic_path=None):
    """Load a movie into a new Analysis using ``settings``. Frame rate: ``fps``
    if given, else the TIFF metadata, else ``fallback_fps`` (with a note).
    Returns (analysis, note)."""
    frames, meta = load_tiff_series(clean_path(path), channel=channel)
    fps, note = fps or meta["fps"], ""
    if not fps:
        fps = fallback_fps
        note = f"No frame rate in the TIFF metadata: assuming {fps:g} fps; set it under dF/F"
        logger.warning(note)
    logger.info("Loaded %s: %d frames of %s, %g fps%s", meta["source"], *frames.shape[:1],
                frames.shape[1:], fps, " (memory-mapped)" if meta["memmapped"] else "")
    analysis = Analysis(frames, fps, meta["source"], dic=read_image(dic_path) if dic_path else None)
    analysis.settings.update(settings)
    return analysis, note
