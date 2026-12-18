"""Test bed for fluorescence dF/F in cell ROIs.

Loads a TIFF movie (one multi-page file or a folder of single-frame TIFFs),
plays it, places ROIs around cells found by the patching cell detector
(CellDetector2: pidnet / segformer) or by clicking, and plots dF/F per ROI.
All analysis lives in patcherbot.fluorescence, the same code a fluorescence
recording in patch_gui will use; this script is only the viewer around it.

Static image ("Static image" checkbox or S; computed once, then cached)
  * Mean: average brightness; Max: brightest value each pixel reached;
    Std: temporal standard deviation; DIC: the loaded DIC image.
  * Correlation: suite2p-style local correlation image (binned, high-passed,
    each pixel's mean correlation with its 8 neighbours). Active cells light
    up; bleaching, background and bright silent spots stay near 0. The best
    view for placing ROIs on active cells by hand.

ROIs
  * Detect: runs the detector on any static image above, typically the DIC
    image of the same field (--dic / "Load DIC..."). The detector was
    trained on DIC, so expect it to do better there than on fluorescence.
  * Shape: Disk (fixed radius) or SAM (mask from SAM2 prompted with each
    point; falls back to a disk if the mask is unusable). SAM needs torch and
    transformers, and downloads facebook/sam2.1-hiera-tiny on first use.
  * Image clicks: left-click inside an ROI selects it, left-click elsewhere
    adds one, right-click removes the nearest. Clicking a trace selects too.
  * ROI ids never change while editing, so trace columns stay stable.
  * "Show ROIs" (or R) hides / shows the outlines and ids.

dF/F = (F - F0) / F0 after subtracting the camera dark offset and, optionally,
r * neuropil (an annulus around each ROI excluding all ROIs). See
patcherbot/fluorescence/dff.py for the baseline (F0) methods.

Holding protocol (patcherbot/fluorescence/ephys.py)
  * Load a HoldingProtocol CSV (old HoldingProtocol/HoldingProtocol_18_k.csv
    or new HoldingProtocol_<pipette>/... layout; --holding / the Holding
    protocol box). The current is plotted under the dF/F traces on the same,
    linked time axis, raw (grey) and averaged per frame (orange).
  * Movie and recording are assumed to start together; Offset shifts the
    recording, "Stretch to movie length" also forces the ends together.
  * Per ROI: r at zero lag and the cross-correlation peak (largest |r| within
    +-Max lag; positive lag = fluorescence follows the current), shown on the
    trace labels and as r vs lag on the right (selected ROI, or all).
  * For r only, the binned current is high-passed (Detrend, default 10 s) so
    slow drift does not inflate r, and sign-flipped so inward PSCs count as
    positive (untick "Inward current positive" to correlate as recorded).

Export writes dff.csv, F_raw.csv, F0.csv, rois.json and traces.png (plus
holding_binned.csv, correlation.csv and xcorr.csv with a recording) into
<data>_roi_analysis next to the data (or --out). rois.json can be reloaded
with --rois / "Load ROIs..." to reproduce an analysis exactly.

Opening a movie
  * Run with no arguments and the viewer opens empty. Paste a path into the
    Movie bar and press Enter (surrounding quotes, as Windows "Copy as path"
    adds, are fine), browse with File... / Folder..., or drop a .tif or a
    folder onto the window. Opening another movie later drops the ROIs and
    traces of the current one but keeps all settings.

Usage:
    python experiments/Analysis/Fluorescence/FluorescenceROIViewer.py [movie.tif | folder]
        [--fps 20] [--dic dic.tif] [--rois rois.json] [--detector pidnet|segformer|none]
        [--detect-on mean|max|std|corr|dic] [--shape disk|sam] [--radius-px 10] [--offset 100]
        [--baseline percentile] [--window-s 30] [--pct 8] [--neuropil] [--out DIR] [--no-gui]
        [--holding HoldingProtocol.csv] [--holding-offset 0] [--holding-stretch] [--no-invert]
        [--holding-detrend 10] [--max-lag 2]

--no-gui detects (or loads --rois), extracts, exports and exits.
"""
import argparse
import logging
import sys
import traceback
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from patcherbot.fluorescence import dff as dff_mod  # noqa: E402
from patcherbot.fluorescence.ephys import (align_time, bin_to_frames, cross_correlate,  # noqa: E402
                                           detrend, load_holding)
from patcherbot.fluorescence.detect import detect_rois  # noqa: E402
from patcherbot.fluorescence.export import load_rois_json, save_correlation, save_results  # noqa: E402
from patcherbot.fluorescence.roi_quality import classify  # noqa: E402
from patcherbot.fluorescence.roi_sources import (DETECTOR_TYPES, detect_points, load_detector,  # noqa: E402
                                                 load_segmentor, make_rois, remove_nearest)
from patcherbot.fluorescence.rois import (empty_roi_table, equivalent_radius, neuropil_pixels,  # noqa: E402
                                          rois_to_label_image)
from patcherbot.fluorescence.tiff_io import load_tiff_series  # noqa: E402
from patcherbot.fluorescence.traces import extract_traces, reference_image  # noqa: E402

logger = logging.getLogger("FluorescenceROIViewer")

# Static images: label in the viewer -> name for Analysis.ref / traces.reference_image
PROJECTION_LABELS = {"Mean": "mean", "Max": "max", "Std": "std", "Correlation": "corr", "DIC": "dic"}
DETECT_ON = tuple(PROJECTION_LABELS.values())
ROI_LINE, ROI_LINE_SELECTED = 3.0, 5.0  # outline widths in screen pixels
AXIS_WIDTH = 70  # fixed left-axis width so the dF/F and current plots line up in time

DEFAULTS = dict(offset=0.0, neuropil=False, neuropil_r=0.7, neuropil_inner=2.0, neuropil_outer=15.0,
                method="percentile", window_s=30.0, pct=8.0, sigma_s=1.0, shape_mode="disk",
                radius_px=10.0, detector="pidnet", detect_on="mean", min_conf=0.2,
                holding_offset_s=0.0, holding_stretch=False, holding_invert=True, max_lag_s=2.0,
                holding_detrend_s=10.0,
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
        self.ephys = None  # holding recording (patcherbot.fluorescence.ephys dict)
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

    def set_holding(self, holding):
        """``holding``: dict from ephys.load_holding / holding_from_array, or None."""
        self.ephys = holding
        self._binned = self._binned_key = None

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
EMPTY_HINT = ("Open a movie: paste its path above and press Enter, use File... / Folder..., "
              "or drop a .tif or folder onto the window")


def run_gui(analysis, settings, out_dir=None, status_note="", fps=None, channel=None, holding=None):
    """``analysis`` may be None: the viewer then opens empty with only the movie
    bar active. ``fps`` / ``channel`` (from the command line) apply to every
    movie opened in the GUI."""
    import pyqtgraph as pg
    from PyQt5 import QtCore, QtGui, QtWidgets

    pg.setConfigOptions(imageAxisOrder="row-major", antialias=True)

    class TraceWorker(QtCore.QThread):
        progress = QtCore.pyqtSignal(int, int)
        done = QtCore.pyqtSignal(object)
        failed = QtCore.pyqtSignal(str)

        def __init__(self, job):
            super().__init__()
            self.job = job

        def run(self):
            try:
                self.done.emit(self.job(lambda d, n: self.progress.emit(d, n)))
            except Exception:
                self.failed.emit(traceback.format_exc())

    class Viewer(QtWidgets.QMainWindow):
        def __init__(self):
            super().__init__()
            self.a = None
            self.settings = dict(settings)  # initial widget values
            self.out_dir = None
            self.frame = 0
            self.selected = None
            self.worker = None
            self.rerun = False
            self.rois_version = 0
            self.label_image = None
            self.showing_static = False
            self.movie_levels = (0.0, 1.0)
            self.pending_holding = holding  # (path, sweep) from the command line
            self.setAcceptDrops(True)
            self.timer = QtCore.QTimer(self)
            self.timer.timeout.connect(self.tick)
            self.debounce = QtCore.QTimer(self, singleShot=True, interval=250)
            self.debounce.timeout.connect(self.start_extract)
            self._build()
            if analysis is not None:
                self.set_analysis(analysis, status_note, out_dir)
            else:
                self.setWindowTitle("Fluorescence ROI viewer")
                self.set_loaded(False)
                self.statusBar().showMessage(EMPTY_HINT)

        # --- opening movies ---
        def set_loaded(self, on):
            for w in (self.playback_panel, self.controls_panel):
                w.setEnabled(on)

        def browse_movie(self, folder=False):
            start = str(Path(self.a.source).parent) if self.a else str(Path.cwd())
            if folder:
                path = QtWidgets.QFileDialog.getExistingDirectory(self, "Folder of single-frame TIFFs", start)
            else:
                path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open movie", start,
                                                                "TIFF movies (*.tif *.tiff);;All files (*)")
            if path:
                self.path_edit.setText(path)
                self.load_movie(path)

        def load_movie(self, path=None):
            path = clean_path(self.path_edit.text() if path is None else path)
            if not str(path) or str(path) == ".":
                self.statusBar().showMessage(EMPTY_HINT)
                return
            if not path.exists():
                self.error("Movie not found", f"{path} does not exist")
                return
            self.statusBar().showMessage(f"Loading {path} ...")
            QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
            QtWidgets.QApplication.processEvents()
            try:
                carry = self.a.settings if self.a else self.settings
                new, note = open_analysis(path, carry, fps=fps, fallback_fps=self.fps_spin.value(),
                                          channel=channel)
                if self.a is not None and self.a.ephys is not None:
                    new.set_holding(self.a.ephys)  # re-binned to the new movie's frames
            except Exception as exc:
                QtWidgets.QApplication.restoreOverrideCursor()
                self.error("Could not open movie", f"{exc}\n\n{traceback.format_exc()}")
                self.statusBar().showMessage(EMPTY_HINT if self.a is None else "")
                return
            QtWidgets.QApplication.restoreOverrideCursor()
            self.set_analysis(new, note)

        def set_analysis(self, new, note="", out=None):
            """Switch the viewer to a freshly loaded movie: ROIs, traces and
            static images belong to the old movie and are dropped; settings
            are kept."""
            if self.timer.isActive():
                self.toggle_play()
            if self.worker is not None and self.worker.isRunning():
                self.worker.wait()
            self.a = new
            self.rerun = False
            self.selected = None
            self.frame = 0
            self.out_dir = Path(out) if out else default_out_dir(new.source)
            self.out_lbl.setText(str(self.out_dir))
            self.path_edit.setText(new.source)
            self.setWindowTitle(f"Fluorescence ROI viewer - {Path(new.source).name}")
            for w, value in ((self.slider, None), (self.fps_spin, new.fps), (self.static_chk, False)):
                w.blockSignals(True)
                if w is self.slider:
                    w.setRange(0, len(new.frames) - 1)
                    w.setValue(0)
                elif w is self.fps_spin:
                    w.setValue(value)
                else:
                    w.setChecked(value)
                w.blockSignals(False)
            self.showing_static = False
            # contrast from the first frames: quick even for huge memory-mapped movies
            first = np.asarray(new.frames[:min(20, len(new.frames))], dtype=np.float32)
            self.movie_levels = tuple(np.percentile(first, [1, 99.8]))
            self.img.clear()
            self.show_frame(0)
            self.vb.autoRange()
            self.set_loaded(True)
            self.progress.setValue(0)
            self.rois_changed()
            self.draw_traces()
            self.plot.enableAutoRange()
            self.draw_holding()
            self.iplot.enableAutoRange(axis="y")
            if self.pending_holding and new.ephys is None:
                path, sweep = self.pending_holding
                self.pending_holding = None
                self.sweep_spin.setValue(sweep)
                self.load_holding_file(path)
            elif new.ephys is not None:
                self.hold_edit.setText(new.ephys["source"])
                self.sweep_spin.blockSignals(True)
                self.sweep_spin.setValue(new.ephys["sweep"])
                self.sweep_spin.blockSignals(False)
            self.statusBar().showMessage(note or f"{Path(new.source).name}: {len(new.frames)} frames, "
                                         f"{new.shape[1]}x{new.shape[0]} px, {new.fps:g} fps")

        def dragEnterEvent(self, ev):
            if ev.mimeData().hasUrls():
                ev.acceptProposedAction()

        def dropEvent(self, ev):
            urls = ev.mimeData().urls()
            if urls:
                self.load_movie(urls[0].toLocalFile())

        # --- layout ---
        def _build(self):
            central = QtWidgets.QWidget()
            outer = QtWidgets.QVBoxLayout(central)
            bar = QtWidgets.QHBoxLayout()
            self.path_edit = QtWidgets.QLineEdit()
            self.path_edit.setPlaceholderText("Paste the path of a .tif movie or a folder of .tif frames, "
                                              "then press Enter")
            self.path_edit.returnPressed.connect(lambda: self.load_movie())
            open_btn = QtWidgets.QPushButton("Load")
            open_btn.clicked.connect(lambda: self.load_movie())
            file_btn = QtWidgets.QPushButton("File...")
            file_btn.clicked.connect(lambda: self.browse_movie(folder=False))
            folder_btn = QtWidgets.QPushButton("Folder...")
            folder_btn.clicked.connect(lambda: self.browse_movie(folder=True))
            bar.addWidget(QtWidgets.QLabel("Movie"))
            for w in (self.path_edit, open_btn, file_btn, folder_btn):
                bar.addWidget(w, 1 if w is self.path_edit else 0)
            outer.addLayout(bar)
            split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
            outer.addWidget(split, 1)
            self.setCentralWidget(central)

            left = QtWidgets.QWidget()
            lv = QtWidgets.QVBoxLayout(left)
            self.glw = pg.GraphicsLayoutWidget()
            self.vb = self.glw.addViewBox()
            self.vb.setAspectLocked(True)
            self.vb.invertY(True)
            self.vb.setMenuEnabled(False)
            self.img = pg.ImageItem()
            self.vb.addItem(self.img)
            self.hist = pg.HistogramLUTItem()
            self.hist.setImageItem(self.img)
            self.glw.addItem(self.hist)
            self.glw.scene().sigMouseClicked.connect(self.on_image_click)
            self.roi_items = []
            lv.addWidget(self.glw, 1)

            self.playback_panel = QtWidgets.QWidget()
            pv = QtWidgets.QVBoxLayout(self.playback_panel)
            pv.setContentsMargins(0, 0, 0, 0)
            row = QtWidgets.QHBoxLayout()
            self.play_btn = QtWidgets.QPushButton("Play")
            self.play_btn.clicked.connect(self.toggle_play)
            self.slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
            self.slider.setRange(0, 0)
            self.slider.valueChanged.connect(self.show_frame)
            self.frame_lbl = QtWidgets.QLabel()
            self.frame_lbl.setMinimumWidth(150)
            self.speed = QtWidgets.QComboBox()
            self.speed.addItems(["0.25x", "0.5x", "1x", "2x", "4x", "8x"])
            self.speed.setCurrentText("1x")
            self.speed.currentTextChanged.connect(self._restart_timer)
            self.static_chk = QtWidgets.QCheckBox("Static image")
            self.static_chk.setToolTip("Show a static image computed from the whole movie instead of "
                                       "the movie (S). Useful for placing ROIs by hand.")
            self.static_chk.toggled.connect(self.show_static)
            QtWidgets.QShortcut(QtGui.QKeySequence("S"), self, activated=self.static_chk.toggle)
            self.proj_combo = QtWidgets.QComboBox()
            self.proj_combo.addItems(list(PROJECTION_LABELS))
            self.proj_combo.setToolTip(
                "Mean: average brightness (all labelled cells)\n"
                "Max: brightest value (cells that fired at least once)\n"
                "Std: temporal standard deviation (anything that changes, incl. bleaching)\n"
                "Correlation: suite2p-style local correlation (pixels that change together\n"
                "    with their neighbours = active cells; ignores bleaching and static spots)\n"
                "DIC: the loaded DIC image")
            # changing the choice refreshes a static image already shown; picking any
            # entry by hand (even the current one) turns the static image on
            self.proj_combo.currentTextChanged.connect(
                lambda _: self.show_static() if self.static_chk.isChecked() else None)
            self.proj_combo.activated.connect(
                lambda _: self.static_chk.setChecked(True) if not self.static_chk.isChecked() else None)
            self.show_rois_chk = QtWidgets.QCheckBox("Show ROIs")
            self.show_rois_chk.setChecked(True)
            self.show_rois_chk.setToolTip("Show / hide ROI outlines and ids (R)")
            self.show_rois_chk.toggled.connect(lambda _: self.draw_rois())
            QtWidgets.QShortcut(QtGui.QKeySequence("R"), self, activated=self.show_rois_chk.toggle)
            for w in (self.play_btn, self.slider, self.frame_lbl, QtWidgets.QLabel("Speed"), self.speed):
                row.addWidget(w, 1 if w is self.slider else 0)
            pv.addLayout(row)
            display_row = QtWidgets.QHBoxLayout()
            self.rejected_chk = QtWidgets.QCheckBox("Show rejected")
            self.rejected_chk.setChecked(True)
            self.rejected_chk.setToolTip("Show ROIs the cell filter rejected (grey, dashed)")
            self.rejected_chk.toggled.connect(lambda _: self.draw_rois())
            for w in (self.static_chk, self.proj_combo, self.show_rois_chk, self.rejected_chk):
                display_row.addWidget(w)
            display_row.addStretch(1)
            pv.addLayout(display_row)
            lv.addWidget(self.playback_panel)
            split.addWidget(left)

            right = QtWidgets.QSplitter(QtCore.Qt.Vertical)
            self.plot = pg.PlotWidget()
            self.plot.setLabel("bottom", "time", units="s")
            self.plot.setLabel("left", "dF/F (stacked)")
            self.plot.getAxis("left").setTicks([[]])
            self.cursor = pg.InfiniteLine(angle=90, movable=True, pen=pg.mkPen("y", width=1))
            self.cursor.sigPositionChanged.connect(self.cursor_moved)
            self.plot.addItem(self.cursor)
            self.plot.getAxis("left").setWidth(AXIS_WIDTH)
            self.curves = []

            # holding current under the dF/F plot, same width so the linked time
            # axes line up over the full range; r vs lag to the right of both
            time_col = QtWidgets.QSplitter(QtCore.Qt.Vertical)
            time_col.addWidget(self.plot)
            self.iplot = pg.PlotWidget()
            self.iplot.setXLink(self.plot)  # x follows the dF/F plot; y fits what is visible
            self.iplot.getViewBox().enableAutoRange(x=False, y=True)
            self.iplot.getViewBox().setAutoVisible(y=True)
            self.iplot.setLabel("left", "holding current (pA)")
            self.iplot.setLabel("bottom", "time", units="s")
            self.iplot.getAxis("left").setWidth(AXIS_WIDTH)
            self.raw_curve = self.iplot.plot(pen=pg.mkPen((170, 170, 170), width=1))
            self.raw_curve.setDownsampling(auto=True, method="peak")  # 1.5 M points per 30 s
            self.raw_curve.setClipToView(True)
            self.bin_curve = self.iplot.plot(pen=pg.mkPen((255, 150, 0), width=2), connect="finite")
            self.icursor = pg.InfiniteLine(angle=90, movable=True, pen=pg.mkPen("y", width=1))
            self.icursor.sigPositionChanged.connect(self.cursor_moved)
            self.iplot.addItem(self.icursor)
            self.xplot = pg.PlotWidget()
            self.xplot.setLabel("bottom", "lag (s), > 0: fluorescence follows")
            self.xplot.setLabel("left", "r")
            self.xplot.addItem(pg.InfiniteLine(angle=90, pos=0, pen=pg.mkPen((120, 120, 120), style=QtCore.Qt.DashLine)))
            self.xplot.addItem(pg.InfiniteLine(angle=0, pos=0, pen=pg.mkPen((120, 120, 120), style=QtCore.Qt.DashLine)))
            self.xcurves = []
            time_col.addWidget(self.iplot)
            time_col.setSizes([450, 220])
            plots_row = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
            plots_row.addWidget(time_col)
            plots_row.addWidget(self.xplot)
            plots_row.setSizes([800, 260])
            self.ephys_widgets = (self.iplot, self.xplot)
            for w in self.ephys_widgets:
                w.hide()
            right.addWidget(plots_row)

            self.controls_panel = self._controls()
            right.addWidget(self.controls_panel)
            right.setSizes([650, 300])
            split.addWidget(right)
            split.setSizes([700, 700])

        def _spin(self, value, lo, hi, step, decimals=2, slot=None):
            w = QtWidgets.QDoubleSpinBox()
            w.setRange(lo, hi)
            w.setDecimals(decimals)
            w.setSingleStep(step)
            w.setValue(value)
            w.setKeyboardTracking(False)
            if slot:
                w.valueChanged.connect(slot)
            return w

        def _controls(self):
            s = self.settings
            panel = QtWidgets.QWidget()
            grid = QtWidgets.QHBoxLayout(panel)

            box = QtWidgets.QGroupBox("ROIs")
            f = QtWidgets.QFormLayout(box)
            self.det_combo = QtWidgets.QComboBox()
            self.det_combo.addItems(ALL_DETECTORS)
            self.det_combo.setCurrentText(s["detector"])
            self.det_combo.setToolTip("pidnet / segformer: the DIC-trained patching detector, on a static image\n"
                                      "sparsery: suite2p-style detection of active cells from the movie itself")
            self.det_combo.currentTextChanged.connect(self.detector_changed)
            self.on_combo = QtWidgets.QComboBox()
            self.on_combo.addItems(DETECT_ON)
            self.on_combo.setCurrentText(s["detect_on"])
            self.conf_spin = self._spin(s["min_conf"], 0, 1, 0.05)
            self.shape_combo = QtWidgets.QComboBox()
            self.shape_combo.addItems(["disk", "sam"])
            self.shape_combo.setCurrentText(s["shape_mode"])
            self.radius_spin = self._spin(s["radius_px"], 1, 200, 1, 1)
            self.replace_chk = QtWidgets.QCheckBox("Replace existing ROIs")
            self.replace_chk.setChecked(True)
            self.detect_btn = QtWidgets.QPushButton("Detect")
            self.detect_btn.clicked.connect(self.detect)
            # sparsery (suite2p-style) parameters
            self.sp_diam_spin = self._spin(s["sp_diameter_px"], 1, 500, 1, 1)
            self.sp_diam_spin.setToolTip("Expected cell diameter in pixels: the one parameter that matters most")
            self.sp_tau_spin = self._spin(s["sp_tau_s"], 0.01, 20, 0.1, 2)
            self.sp_tau_spin.setToolTip("Indicator decay time (s): about 1.0 for GCaMP6s, 0.7 for GCaMP6f")
            self.sp_thr_spin = self._spin(s["sp_threshold"], 0.1, 10, 0.1, 2)
            self.sp_thr_spin.setToolTip("Above 1: fewer, stronger ROIs. Below 1: more, weaker ones")
            self.sp_max_spin = QtWidgets.QSpinBox()
            self.sp_max_spin.setRange(1, 100000)
            self.sp_max_spin.setValue(int(s["sp_max_rois"]))
            self.sp_hp_spin = self._spin(s["sp_spatial_hp_px"], 0, 1000, 1, 1)
            self.sp_hp_spin.setToolTip("Spatial high-pass sigma (px) that removes 1-photon haze; 0 = 2 x diameter")
            self.dl_box, self.sp_box = QtWidgets.QWidget(), QtWidgets.QWidget()
            dl, sp = QtWidgets.QFormLayout(self.dl_box), QtWidgets.QFormLayout(self.sp_box)
            for layout in (dl, sp):
                layout.setContentsMargins(0, 0, 0, 0)
            dl.addRow("Detect on", self.on_combo)
            dl.addRow("Min conf", self.conf_spin)
            sp.addRow("Diameter (px)", self.sp_diam_spin)
            sp.addRow("Indicator tau (s)", self.sp_tau_spin)
            sp.addRow("Threshold", self.sp_thr_spin)
            sp.addRow("Max ROIs", self.sp_max_spin)
            sp.addRow("Spatial high-pass (px)", self.sp_hp_spin)
            clear_btn = QtWidgets.QPushButton("Clear")
            clear_btn.clicked.connect(lambda: (self.a.set_rois(empty_roi_table()), self.rois_changed()))
            load_btn = QtWidgets.QPushButton("Load ROIs...")
            load_btn.clicked.connect(self.load_rois)
            dic_btn = QtWidgets.QPushButton("Load DIC...")
            dic_btn.clicked.connect(self.load_dic)
            self.count_lbl = QtWidgets.QLabel()
            f.addRow("Detector", self.det_combo)
            f.addRow(self.dl_box)
            f.addRow(self.sp_box)
            f.addRow("Click shape", self.shape_combo)
            f.addRow("Click radius (px)", self.radius_spin)
            f.addRow(self.replace_chk)
            f.addRow(self.detect_btn, clear_btn)
            f.addRow(load_btn, dic_btn)
            f.addRow(QtWidgets.QLabel("Image: L-click add/select, R-click remove,\n"
                                      "Ctrl/middle-click: cell <-> not cell"))
            self.detector_changed(s["detector"])
            f.addRow(self.count_lbl)
            grid.addWidget(box)

            box = QtWidgets.QGroupBox("dF/F")
            f = QtWidgets.QFormLayout(box)
            self.fps_spin = self._spin(fps or 1.0, 0.01, 10000, 1, 3, self.params_changed)
            self.offset_spin = self._spin(s["offset"], -1e6, 1e6, 10, 1, self.params_changed)
            self.method_combo = QtWidgets.QComboBox()
            self.method_combo.addItems(dff_mod.BASELINE_METHODS)
            self.method_combo.setCurrentText(s["method"])
            self.method_combo.currentTextChanged.connect(self.params_changed)
            self.window_spin = self._spin(s["window_s"], 0.05, 1e5, 1, 2, self.params_changed)
            self.pct_spin = self._spin(s["pct"], 0, 100, 1, 1, self.params_changed)
            self.sigma_spin = self._spin(s["sigma_s"], 0, 100, 0.1, 2, self.params_changed)
            self.neu_chk = QtWidgets.QCheckBox("Neuropil subtraction")
            self.neu_chk.setChecked(s["neuropil"])
            self.neu_chk.toggled.connect(self.neuropil_toggled)
            self.neu_r_spin = self._spin(s["neuropil_r"], 0, 2, 0.05, 2, self.params_changed)
            self.auto_chk = QtWidgets.QCheckBox("Auto-extract on ROI change")
            self.auto_chk.setChecked(True)
            extract_btn = QtWidgets.QPushButton("Extract traces")
            extract_btn.clicked.connect(self.start_extract)
            self.progress = QtWidgets.QProgressBar()
            self.progress.setRange(0, 100)
            f.addRow("Frame rate (fps)", self.fps_spin)
            f.addRow("Dark offset", self.offset_spin)
            f.addRow("Baseline", self.method_combo)
            f.addRow("Window (s)", self.window_spin)
            f.addRow("Percentile", self.pct_spin)
            f.addRow("Smooth sigma (s)", self.sigma_spin)
            f.addRow(self.neu_chk)
            f.addRow("Neuropil r", self.neu_r_spin)
            f.addRow(self.auto_chk)
            f.addRow(extract_btn, self.progress)
            grid.addWidget(box)

            box = QtWidgets.QGroupBox("Holding protocol")
            f = QtWidgets.QFormLayout(box)
            path_row = QtWidgets.QHBoxLayout()
            self.hold_edit = QtWidgets.QLineEdit()
            self.hold_edit.setPlaceholderText("Paste a HoldingProtocol ... .csv path, Enter")
            self.hold_edit.returnPressed.connect(lambda: self.load_holding_file())
            hold_btn = QtWidgets.QPushButton("File...")
            hold_btn.clicked.connect(self.browse_holding)
            hold_clear = QtWidgets.QPushButton("Clear")
            hold_clear.clicked.connect(self.clear_holding)
            for w in (self.hold_edit, hold_btn, hold_clear):
                path_row.addWidget(w, 1 if w is self.hold_edit else 0)
            self.hold_info = QtWidgets.QLabel("No recording loaded")
            self.hold_info.setWordWrap(True)
            self.sweep_spin = QtWidgets.QSpinBox()
            self.sweep_spin.setRange(-1, 999)
            self.sweep_spin.setValue(-1)
            self.sweep_spin.setToolTip("Recordings appended to one file are split into sweeps; -1 = last")
            self.sweep_spin.valueChanged.connect(lambda _: self.load_holding_file() if self.a and self.a.ephys else None)
            self.stretch_chk = QtWidgets.QCheckBox("Stretch to movie length")
            self.stretch_chk.setChecked(s["holding_stretch"])
            self.stretch_chk.setToolTip("Rescale the recording so it starts and ends with the movie")
            self.stretch_chk.toggled.connect(self.holding_params_changed)
            self.hold_offset_spin = self._spin(s["holding_offset_s"], -1e4, 1e4, 0.05, 3, self.holding_params_changed)
            self.invert_chk = QtWidgets.QCheckBox("Inward current positive (for r)")
            self.invert_chk.setChecked(s["holding_invert"])
            self.invert_chk.setToolTip("PSCs are inward (negative) in voltage clamp; flipping the sign makes "
                                       "'fluorescence rises with synaptic input' a positive r. Plots stay as recorded.")
            self.invert_chk.toggled.connect(self.holding_params_changed)
            self.lag_spin = self._spin(s["max_lag_s"], 0, 60, 0.5, 2, self.holding_params_changed)
            self.detrend_spin = self._spin(s["holding_detrend_s"], 0, 1e4, 1, 1, self.holding_params_changed)
            self.detrend_spin.setToolTip("High-pass the binned current over this window before correlating, so "
                                         "slow drift does not inflate r (0 = off). Plots stay as recorded.")
            f.addRow(path_row)
            f.addRow(self.hold_info)
            f.addRow("Sweep", self.sweep_spin)
            f.addRow(self.stretch_chk)
            f.addRow("Offset (s)", self.hold_offset_spin)
            f.addRow(self.invert_chk)
            f.addRow("Max lag (s)", self.lag_spin)
            f.addRow("Detrend current (s)", self.detrend_spin)
            grid.addWidget(box)

            box = QtWidgets.QGroupBox("Export")
            v = QtWidgets.QVBoxLayout(box)
            self.out_lbl = QtWidgets.QLabel("")
            self.out_lbl.setWordWrap(True)
            out_btn = QtWidgets.QPushButton("Choose folder...")
            out_btn.clicked.connect(self.choose_out)
            export_btn = QtWidgets.QPushButton("Export")
            export_btn.clicked.connect(self.export)
            for w in (self.out_lbl, out_btn, export_btn):
                v.addWidget(w)
            v.addStretch(1)
            grid.addWidget(box)
            return panel

        # --- settings plumbing ---
        def read_roi_settings(self):
            s = self.a.settings
            s.update(detector=self.det_combo.currentText(), detect_on=self.on_combo.currentText(),
                     min_conf=self.conf_spin.value(), shape_mode=self.shape_combo.currentText(),
                     radius_px=self.radius_spin.value(), sp_diameter_px=self.sp_diam_spin.value(),
                     sp_tau_s=self.sp_tau_spin.value(), sp_threshold=self.sp_thr_spin.value(),
                     sp_max_rois=self.sp_max_spin.value(), sp_spatial_hp_px=self.sp_hp_spin.value())

        def detector_changed(self, name):
            self.sp_box.setVisible(name == SPARSERY)
            self.dl_box.setVisible(name != SPARSERY)

        def params_changed(self, *_):
            if self.a is None:
                return
            s = self.a.settings
            s.update(offset=self.offset_spin.value(), method=self.method_combo.currentText(),
                     window_s=self.window_spin.value(), pct=self.pct_spin.value(),
                     sigma_s=self.sigma_spin.value(), neuropil_r=self.neu_r_spin.value())
            if self.fps_spin.value() != self.a.fps:
                self.a.fps = self.fps_spin.value()
                self._restart_timer()
            self.a.recompute_dff()
            self.draw_traces()
            self.show_frame(self.frame)

        def neuropil_toggled(self, on):
            if self.a is None:
                return
            self.a.settings["neuropil"] = bool(on)
            self.start_extract()

        def error(self, title, text):
            logger.error("%s: %s", title, text)
            QtWidgets.QMessageBox.warning(self, title, str(text)[-2000:])

        # --- ROI actions ---
        def detect(self):
            self.read_roi_settings()
            if self.a.settings["detector"] == SPARSERY:
                self.detect_sparsery()
                return
            QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
            try:
                n = self.a.detect(replace=self.replace_chk.isChecked())
                self.statusBar().showMessage(f"{self.a.settings['detector']} found {n} cells on the "
                                             f"{self.a.settings['detect_on']} image")
            except Exception as exc:
                self.error("Detection failed", f"{exc}\n\n{traceback.format_exc()}")
            finally:
                QtWidgets.QApplication.restoreOverrideCursor()
            self.rois_changed()

        def detect_sparsery(self):
            """suite2p-style detection in a background thread (the window stays usable)."""
            if getattr(self, "detect_worker", None) is not None and self.detect_worker.isRunning():
                return
            replace = self.replace_chk.isChecked()
            self.detect_btn.setEnabled(False)
            self.detect_btn.setText("Detecting...")
            self.statusBar().showMessage(f"{SPARSERY}: detecting cells in {len(self.a.frames)} frames ...")
            analysis = self.a
            self.detect_worker = TraceWorker(lambda progress: (analysis, analysis.run_sparsery(progress)))
            self.detect_worker.progress.connect(lambda d, n: self.progress.setValue(int(100 * d / max(n, 1))))
            self.detect_worker.done.connect(lambda payload: self.sparsery_done(payload, replace))
            self.detect_worker.failed.connect(lambda tb: self.error("Detection failed", tb))
            self.detect_worker.finished.connect(lambda: (self.detect_btn.setEnabled(True),
                                                         self.detect_btn.setText("Detect")))
            self.progress.setValue(0)
            self.detect_worker.start()

        def sparsery_done(self, payload, replace):
            analysis, (rois, info) = payload
            if analysis is not self.a:  # another movie was opened meanwhile
                return
            self.a.apply_detection(rois, replace)
            self.a.last_detection = info
            self.selected = None
            self.rois_changed()
            self.statusBar().showMessage(detection_summary(self.a))

        def cell_position(self, row):
            """Index among the cells (trace / colour order) of ROI table row ``row``, or None."""
            flags = self.a.rois["is_cell"].astype(bool).to_numpy()
            return int(flags[:row].sum()) if flags[row] else None

        def on_image_click(self, ev):
            if self.a is None:
                return
            if not self.vb.sceneBoundingRect().contains(ev.scenePos()):
                return
            pos = self.vb.mapSceneToView(ev.scenePos())
            x, y = pos.x() - 0.5, pos.y() - 0.5  # pixel centres sit at +0.5
            row, col = int(round(y)), int(round(x))
            if not (0 <= row < self.a.shape[0] and 0 <= col < self.a.shape[1]):
                return
            ev.accept()
            self.read_roi_settings()
            try:
                label = int(self.label_image[row, col])
                toggle = ev.button() == QtCore.Qt.MiddleButton or (
                    ev.button() == QtCore.Qt.LeftButton and ev.modifiers() & QtCore.Qt.ControlModifier)
                if toggle:
                    if label == 0:
                        return
                    self.a.toggle_cell(label - 1)
                    self.selected = None
                elif ev.button() == QtCore.Qt.LeftButton:
                    if label > 0:
                        pos = self.cell_position(label - 1)
                        if pos is None:
                            self.statusBar().showMessage(
                                f"ROI {int(self.a.rois['roi_id'].iloc[label - 1])} is rejected (not a cell); "
                                f"Ctrl-click or middle-click to accept it")
                        else:
                            self.select(pos)
                        return
                    self.a.add_at(x, y)
                elif ev.button() == QtCore.Qt.RightButton:
                    candidates = self.a.rois if self.rejected_chk.isChecked() else self.a.cells
                    kept = remove_nearest(candidates, x, y, max(2.5 * self.a.settings["radius_px"], 10))
                    removed = set(candidates["roi_id"]) - set(kept["roi_id"])
                    self.a.set_rois(self.a.rois[~self.a.rois["roi_id"].isin(removed)])
                else:
                    return
            except Exception as exc:
                self.error("ROI edit failed", f"{exc}\n\n{traceback.format_exc()}")
                return
            self.rois_changed()

        def load_rois(self):
            path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Load ROIs", str(self.out_dir), "rois.json (*.json)")
            if path:
                try:
                    self.a.set_rois(load_rois_json(path, self.a.shape))
                except Exception as exc:
                    self.error("Could not load ROIs", exc)
                self.rois_changed()

        def load_dic(self):
            path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Load DIC image", str(Path(self.a.source).parent),
                                                            "Images (*.tif *.tiff *.png *.jpg *.webp)")
            if path:
                try:
                    self.a.set_dic(read_image(path))
                    self.on_combo.setCurrentText("dic")
                    self.proj_combo.setCurrentText("DIC")
                    self.static_chk.setChecked(True)
                    self.show_static()
                except Exception as exc:
                    self.error("Could not load DIC image", exc)

        def rois_changed(self):
            if self.a is None:
                return
            self.rois_version += 1
            self.label_image = rois_to_label_image(self.a.rois.assign(roi_id=np.arange(len(self.a.rois))),
                                                   self.a.shape)
            if self.selected is not None and self.selected >= len(self.a.cells):
                self.selected = None
            n_cells = len(self.a.cells)
            self.count_lbl.setText(f"{len(self.a.rois)} ROIs" + (f", {n_cells} cells" if n_cells != len(self.a.rois) else ""))
            self.draw_rois()
            if self.auto_chk.isChecked():
                self.debounce.start()
            else:
                self.statusBar().showMessage("ROIs changed: press Extract traces")

        # --- extraction (background thread) ---
        def start_extract(self):
            if self.a is None:
                return
            if self.worker is not None and self.worker.isRunning():
                self.rerun = True
                return
            rois, exclude, version = self.a.cells.copy(), self.a.rois.copy(), self.rois_version
            neuropil, cache = self.a.settings["neuropil"], dict(self.a._cache)
            self.worker = TraceWorker(lambda progress: (version, self.a.compute_traces(rois, neuropil, cache, progress,
                                                                                       exclude)))
            self.worker.progress.connect(lambda d, n: self.progress.setValue(int(100 * d / max(n, 1))))
            self.worker.done.connect(self.extract_done)
            self.worker.failed.connect(lambda tb: self.error("Extraction failed", tb))
            self.worker.finished.connect(self.worker_finished)
            self.progress.setValue(0)
            self.worker.start()

        def extract_done(self, payload):
            version, (F, Fneu, new_cache) = payload
            self.a._cache.update(new_cache)
            if version != self.rois_version:  # ROIs changed meanwhile; a rerun is queued
                self.rerun = True
                return
            self.a.apply_traces(F, Fneu, {})
            self.progress.setValue(100)
            self.draw_traces()

        def worker_finished(self):
            if self.rerun:
                self.rerun = False
                self.start_extract()

        # --- drawing ---
        def colour(self, i):
            return pg.intColor(i, hues=max(len(self.a.cells), 1), sat=200)

        def draw_rois(self):
            if self.a is None:
                return
            import cv2
            for item in self.roi_items:
                self.vb.removeItem(item)
            self.roi_items = []
            if not self.show_rois_chk.isChecked():
                return
            font = QtGui.QFont()
            font.setPointSize(11)
            font.setBold(True)
            show_rejected = self.rejected_chk.isChecked()
            i = -1  # position among the cells: trace order and colour
            for r in self.a.rois.itertuples(index=False):
                is_cell = bool(r.is_cell)
                if is_cell:
                    i += 1
                elif not show_rejected:
                    continue
                width = ROI_LINE_SELECTED if is_cell and i == self.selected else ROI_LINE
                colour = self.colour(i) if is_cell else pg.mkColor(170, 170, 170)
                pen = pg.mkPen(colour, width=width if is_cell else 1.5,
                               style=QtCore.Qt.SolidLine if is_cell else QtCore.Qt.DashLine)
                halo = pg.mkPen((0, 0, 0, 200), width=width + 2)  # dark edge: readable on bright cells
                ypix, xpix = np.asarray(r.ypix), np.asarray(r.xpix)
                if ypix.size == 0:
                    continue
                y0, x0 = ypix.min(), xpix.min()
                crop = np.zeros((ypix.max() - y0 + 3, xpix.max() - x0 + 3), np.uint8)
                crop[ypix - y0 + 1, xpix - x0 + 1] = 1
                contours, _ = cv2.findContours(crop, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for c in contours:
                    pts = c[:, 0, :].astype(float)
                    pts = np.vstack([pts, pts[:1]])
                    xs, ys = pts[:, 0] + x0 - 1 + 0.5, pts[:, 1] + y0 - 1 + 0.5
                    for p in (halo, pen):
                        item = pg.PlotCurveItem(xs, ys, pen=p)
                        self.vb.addItem(item)
                        self.roi_items.append(item)
                # id label just outside the ROI's upper-right edge, so it does not cover the cell
                offset = 0.75 * equivalent_radius(r.npix)
                label = pg.TextItem(str(int(r.roi_id)), color=colour, anchor=(0, 1),
                                    fill=pg.mkBrush(0, 0, 0, 170))
                label.setFont(font)
                label.setPos(r.med_x + 0.5 + offset, r.med_y + 0.5 - offset)
                self.vb.addItem(label)
                self.roi_items.append(label)

        def draw_traces(self):
            if self.a is None:
                return
            for c in self.curves:
                self.plot.removeItem(c)
            self.curves = []
            res = self.a.result
            if res is None:
                self.draw_xcorr(None)
                return
            t, d = self.a.t, res["dff"]
            cells = self.a.cells
            blank = [int(rid) for rid, row in zip(cells["roi_id"], d) if not np.isfinite(row).any()]
            if blank:  # dF/F is NaN wherever the baseline F0 <= 0
                self.statusBar().showMessage(
                    f"No dF/F for ROI {', '.join(map(str, blank))}: baseline F0 <= 0 after subtracting "
                    f"the dark offset ({self.a.settings['offset']:g}). Is the offset too high for this movie?")
            xc = self.a.correlations()
            self.draw_xcorr(xc)
            if xc is not None and not blank and np.isfinite(xc["peak_r"]).any():
                best = int(np.nanargmax(np.abs(xc["peak_r"])))
                self.statusBar().showMessage(
                    f"Strongest coupling: ROI {int(cells['roi_id'].iloc[best])}  {correlation_text(xc, best)}")
            spacing = trace_spacing(d)
            self.plot.setLabel("left", f"dF/F (stacked, {spacing:.2g} per row)")
            for i, (rid, row) in enumerate(zip(cells["roi_id"], d)):
                sel = self.selected is None or i == self.selected
                pen = pg.mkPen(self.colour(i), width=2.5 if i == self.selected else 1)
                if not sel:
                    pen.setColor(pg.mkColor(150, 150, 150, 90))
                curve = self.plot.plot(t, row + i * spacing, pen=pen)
                curve.curve.setClickable(True, width=6)
                curve.sigClicked.connect(lambda *_, idx=i: self.select(idx))
                text = f"{int(rid)}" if xc is None else f"{int(rid)}   {correlation_text(xc, i)}"
                label = pg.TextItem(text, color=self.colour(i), anchor=(0, 1))  # just above the trace start
                label.setPos(t[0], i * spacing)
                self.plot.addItem(label)
                self.curves += [curve, label]

        def draw_xcorr(self, xc):
            for item in self.xcurves:
                self.xplot.removeItem(item)
            self.xcurves = []
            if xc is None:
                return
            for i in range(len(xc["r_lag"])):
                if self.selected is not None and i != self.selected:
                    continue
                focus = self.selected is not None or len(xc["r_lag"]) == 1
                colour = self.colour(i)
                if not focus:
                    colour = pg.mkColor(colour)
                    colour.setAlpha(140)
                curve = self.xplot.plot(xc["lags_s"], xc["r_lag"][i], pen=pg.mkPen(colour, width=2.5 if focus else 1))
                self.xcurves.append(curve)
                if np.isfinite(xc["peak_r"][i]):
                    dot = pg.ScatterPlotItem([xc["peak_lag_s"][i]], [xc["peak_r"][i]], size=9 if focus else 6,
                                             brush=pg.mkBrush(self.colour(i)), pen=pg.mkPen("w"))
                    self.xplot.addItem(dot)
                    self.xcurves.append(dot)

        def select(self, idx):
            self.selected = None if self.selected == idx else idx
            self.draw_rois()
            self.draw_traces()
            if self.selected is not None:
                r = self.a.cells.iloc[idx]
                self.statusBar().showMessage(f"ROI {int(r.roi_id)}: {r.source}, {int(r.npix)} px, "
                                             f"conf {float(r.cell_prob):.2f}, centre ({r.med_x:.0f}, {r.med_y:.0f})")

        # --- static image / playback ---
        def show_static(self, *_):
            """Show the selected static image (Static on) or go back to the movie.
            The movie's contrast is remembered while a static image is shown,
            and each static image gets its own contrast."""
            if self.a is None:
                return
            if not self.static_chk.isChecked():
                self.showing_static = False
                self.img.setImage(np.asarray(self.a.frames[self.frame]), autoLevels=False,
                                  levels=self.movie_levels)
                return
            name = PROJECTION_LABELS[self.proj_combo.currentText()]
            if not self.showing_static:
                self.movie_levels = tuple(self.hist.getLevels())
            QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
            try:
                image = self.a.ref(name)  # computed once, then cached
            except Exception as exc:
                QtWidgets.QApplication.restoreOverrideCursor()
                self.error("No image", exc)
                self.static_chk.setChecked(False)
                return
            QtWidgets.QApplication.restoreOverrideCursor()
            if self.timer.isActive():
                self.toggle_play()
            self.showing_static = True
            self.img.setImage(image, autoLevels=False, levels=tuple(np.percentile(image, [1, 99.8])))
            self.statusBar().showMessage(f"Static image: {self.proj_combo.currentText()} "
                                         f"(S toggles back to the movie)")

        def show_frame(self, i):
            if self.a is None:
                return
            self.frame = int(i)
            if self.slider.value() != self.frame:
                self.slider.blockSignals(True)
                self.slider.setValue(self.frame)
                self.slider.blockSignals(False)
            if not self.showing_static:
                levels = self.hist.getLevels() if self.img.image is not None else self.movie_levels
                self.img.setImage(np.asarray(self.a.frames[self.frame]), autoLevels=False, levels=levels)
            t = self.frame / self.a.fps
            self.frame_lbl.setText(f"frame {self.frame + 1}/{len(self.a.frames)}  {t:.2f} s")
            for line in (self.cursor, self.icursor):
                line.blockSignals(True)
                line.setValue(t)
                line.blockSignals(False)

        def cursor_moved(self, line=None):
            if self.a is None:
                return
            value = (line if isinstance(line, pg.InfiniteLine) else self.cursor).value()
            self.show_frame(int(np.clip(round(value * self.a.fps), 0, len(self.a.frames) - 1)))

        # --- holding protocol ---
        def browse_holding(self):
            start = REPO_ROOT / "experiments" / "Data" / "patch_clamp_data"
            if self.a is not None and self.a.ephys is not None:
                start = Path(self.a.ephys["source"]).parent
            path, _ = QtWidgets.QFileDialog.getOpenFileName(
                self, "Holding protocol recording", str(start if start.exists() else Path.cwd()),
                "Holding protocol (HoldingProtocol*.csv *.csv);;All files (*)")
            if path:
                self.hold_edit.setText(path)
                self.load_holding_file(path)

        def load_holding_file(self, path=None):
            if self.a is None:
                return
            path = clean_path(self.hold_edit.text() if path is None else path)
            if not str(path) or str(path) == ".":
                return
            if not path.is_file():
                self.error("Recording not found", f"{path} is not a file")
                return
            QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
            QtWidgets.QApplication.processEvents()
            try:
                holding = load_holding(path, sweep=self.sweep_spin.value())
            except Exception as exc:
                QtWidgets.QApplication.restoreOverrideCursor()
                self.error("Could not load recording", f"{exc}\n\n{traceback.format_exc()}")
                return
            QtWidgets.QApplication.restoreOverrideCursor()
            self.hold_edit.setText(str(path))
            self.a.set_holding(holding)
            self.draw_holding()
            self.draw_traces()
            self.iplot.enableAutoRange(axis="y")

        def clear_holding(self):
            if self.a is not None:
                self.a.set_holding(None)
            self.hold_edit.clear()
            self.draw_holding()
            self.draw_traces()

        def holding_params_changed(self, *_):
            if self.a is None:
                return
            self.a.settings.update(holding_stretch=self.stretch_chk.isChecked(),
                                   holding_offset_s=self.hold_offset_spin.value(),
                                   holding_invert=self.invert_chk.isChecked(),
                                   max_lag_s=self.lag_spin.value(),
                                   holding_detrend_s=self.detrend_spin.value())
            self.draw_holding()
            self.draw_traces()

        def draw_holding(self):
            if self.a is None or self.a.ephys is None:
                for w in self.ephys_widgets:
                    w.hide()
                self.hold_info.setText("No recording loaded")
                self.hold_info.setStyleSheet("")
                return
            h = self.a.ephys
            t_aligned, info = self.a.holding_times()
            self.raw_curve.setData(t_aligned, h["current_pA"])
            self.bin_curve.setData(self.a.t + 0.5 / self.a.fps, self.a.binned_current())
            sweeps = f", sweep {h['sweep']} of {h['n_sweeps']}" if h["n_sweeps"] > 1 else ""
            self.hold_info.setText(
                f"{Path(h['source']).name}: {h['fs'] / 1000:g} kHz, {info['ephys_duration']:.2f} s vs movie "
                f"{info['movie_duration']:.2f} s ({info['mismatch_pct']:+.1f} %)"
                f"{', stretched to fit' if self.a.settings['holding_stretch'] else ''}{sweeps}")
            warn = abs(info["mismatch_pct"]) > MISMATCH_WARN_PCT
            self.hold_info.setStyleSheet("color: rgb(230, 120, 0); font-weight: bold;" if warn else "")
            for w in self.ephys_widgets:
                w.show()

        def _speed(self):
            return float(self.speed.currentText().rstrip("x"))

        def _restart_timer(self, *_):
            rate = self.a.fps * self._speed()  # frames per second wanted
            self.interval_ms = max(15, int(1000 / rate))
            self.step = max(1, int(round(rate * self.interval_ms / 1000)))
            if self.timer.isActive():
                self.timer.start(self.interval_ms)

        def toggle_play(self):
            if self.a is None:
                return
            if self.timer.isActive():
                self.timer.stop()
                self.play_btn.setText("Play")
                return
            self.static_chk.setChecked(False)  # playing always shows the movie
            self._restart_timer()
            self.timer.start(self.interval_ms)
            self.play_btn.setText("Pause")

        def tick(self):
            self.show_frame((self.frame + self.step) % len(self.a.frames))

        # --- export ---
        def choose_out(self):
            path = QtWidgets.QFileDialog.getExistingDirectory(self, "Export folder", str(self.out_dir.parent))
            if path:
                self.out_dir = Path(path)
                self.out_lbl.setText(path)

        def export(self):
            if self.a is None:
                return
            try:
                out = self.a.save(self.out_dir)
                self.statusBar().showMessage(f"Exported {len(self.a.cells)} cells ({len(self.a.rois)} ROIs) to {out}")
            except Exception as exc:
                self.error("Export failed", f"{exc}\n\n{traceback.format_exc()}")

        def closeEvent(self, ev):
            self.timer.stop()
            if self.worker is not None:
                self.worker.wait(5000)
            super().closeEvent(ev)

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    viewer = Viewer()
    viewer.resize(1500, 900)
    viewer.show()
    return app.exec_()


# ----------------------------------------------------------------------------
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("movie", nargs="?", help="multi-page TIFF or folder of single-frame TIFFs "
                                            "(optional: without it the viewer opens empty)")
    p.add_argument("--fps", type=float, help="frame rate; overrides TIFF metadata")
    p.add_argument("--channel", type=int, help="channel index for multi-channel TIFFs")
    p.add_argument("--dic", help="DIC / brightfield image of the same field, for detection")
    p.add_argument("--rois", help="rois.json from an earlier export")
    p.add_argument("--detector", default="pidnet", choices=(*ALL_DETECTORS, "none"),
                   help=f"{SPARSERY}: suite2p-style detection from the movie (set --diameter)")
    p.add_argument("--diameter", type=float, default=DEFAULTS["sp_diameter_px"], help="sparsery: cell diameter (px)")
    p.add_argument("--tau", type=float, default=DEFAULTS["sp_tau_s"], help="sparsery: indicator decay (s)")
    p.add_argument("--threshold", type=float, default=DEFAULTS["sp_threshold"], help="sparsery: threshold scaling")
    p.add_argument("--max-rois", type=int, default=DEFAULTS["sp_max_rois"], help="sparsery: maximum ROIs")
    p.add_argument("--spatial-hp", type=float, default=DEFAULTS["sp_spatial_hp_px"],
                   help="sparsery: spatial high-pass sigma (px); 0 = 2 x diameter")
    p.add_argument("--detect-on", default=None, choices=DETECT_ON,
                   help="image to detect on (default: dic if --dic given, else mean)")
    p.add_argument("--min-conf", type=float, default=DEFAULTS["min_conf"])
    p.add_argument("--shape", default="disk", choices=("disk", "sam"))
    p.add_argument("--radius-px", type=float, default=DEFAULTS["radius_px"])
    p.add_argument("--offset", type=float, default=DEFAULTS["offset"], help="camera dark offset (counts)")
    p.add_argument("--baseline", default=DEFAULTS["method"], choices=dff_mod.BASELINE_METHODS)
    p.add_argument("--window-s", type=float, default=DEFAULTS["window_s"])
    p.add_argument("--pct", type=float, default=DEFAULTS["pct"])
    p.add_argument("--neuropil", action="store_true")
    p.add_argument("--neuropil-r", type=float, default=DEFAULTS["neuropil_r"])
    p.add_argument("--holding", help="holding protocol CSV (time_s current_A command_V) to correlate with")
    p.add_argument("--holding-sweep", type=int, default=-1, help="sweep of an appended file (default: last)")
    p.add_argument("--holding-offset", type=float, default=0.0, help="shift the recording by this many s")
    p.add_argument("--holding-stretch", action="store_true", help="rescale the recording to the movie length")
    p.add_argument("--no-invert", action="store_true", help="correlate with the current as recorded "
                                                           "(default: inward current counts as positive)")
    p.add_argument("--holding-detrend", type=float, default=DEFAULTS["holding_detrend_s"],
                   help="high-pass the current over this many s before correlating (0 = off)")
    p.add_argument("--max-lag", type=float, default=DEFAULTS["max_lag_s"], help="cross-correlation window (s)")
    p.add_argument("--out", help="export folder (default: <data>_roi_analysis next to the data)")
    p.add_argument("--no-gui", action="store_true", help="detect/extract/export, then exit")
    return p.parse_args(argv)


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


def settings_from_args(args):
    return dict(DEFAULTS,
                detector=args.detector if args.detector != "none" else DEFAULTS["detector"],
                detect_on=args.detect_on or ("dic" if args.dic else "mean"), min_conf=args.min_conf,
                shape_mode=args.shape, radius_px=args.radius_px, offset=args.offset, method=args.baseline,
                window_s=args.window_s, pct=args.pct, neuropil=args.neuropil, neuropil_r=args.neuropil_r,
                holding_offset_s=args.holding_offset, holding_stretch=args.holding_stretch,
                holding_invert=not args.no_invert, max_lag_s=args.max_lag,
                holding_detrend_s=args.holding_detrend, sp_diameter_px=args.diameter, sp_tau_s=args.tau,
                sp_threshold=args.threshold, sp_max_rois=args.max_rois, sp_spatial_hp_px=args.spatial_hp)


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    settings = settings_from_args(args)
    if args.movie is None:
        if args.no_gui:
            sys.exit("--no-gui needs a movie path")
        return run_gui(None, settings, args.out, fps=args.fps, channel=args.channel,
                       holding=(args.holding, args.holding_sweep) if args.holding else None)

    analysis, note = open_analysis(args.movie, settings, fps=args.fps, channel=args.channel, dic_path=args.dic)
    out_dir = Path(args.out) if args.out else default_out_dir(analysis.source)
    if args.holding:
        analysis.set_holding(load_holding(clean_path(args.holding), sweep=args.holding_sweep))

    if args.rois:
        analysis.set_rois(load_rois_json(args.rois, analysis.shape))
    elif args.detector != "none" and args.no_gui:
        analysis.detect()
    elif args.detector != "none":
        try:
            analysis.detect()
        except Exception as exc:  # models missing etc.: still open the viewer
            note = f"Detection failed ({exc}); add ROIs by clicking"
            logger.warning(note)

    if args.no_gui:
        if len(analysis.cells) == 0:
            sys.exit("No ROIs: give --rois or a --detector that finds cells")
        if analysis.last_detection is not None:
            print(detection_summary(analysis))
        analysis.extract()
        out = analysis.save(out_dir)
        peaks = np.nanmax(analysis.result["dff"], axis=1)
        xc = analysis.correlations()
        if xc is not None:
            _, info = analysis.holding_times()
            print(f"Holding {Path(analysis.ephys['source']).name}: {info['ephys_duration']:.2f} s vs movie "
                  f"{info['movie_duration']:.2f} s ({info['mismatch_pct']:+.1f} %)")
        for i, (rid, peak) in enumerate(zip(analysis.cells["roi_id"], peaks)):
            line = f"ROI {int(rid):3d}  peak dF/F {peak:7.3f}"
            if xc is not None:
                line += f"  {correlation_text(xc, i)}"
            print(line)
        print(f"Exported {len(analysis.cells)} cells ({len(analysis.rois)} ROIs) to {out}")
        return 0
    return run_gui(analysis, settings, out_dir, note, fps=args.fps, channel=args.channel)


if __name__ == "__main__":
    sys.exit(main())
