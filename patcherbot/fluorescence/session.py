"""Fluor Connection Detection analysis (no Qt): a recorded movie plus the
holding recordings made during it -> ROIs, dF/F and every cell's
cross-correlation with each pipette's current, saved next to the movie.

Inputs come from patcherbot.fluorescence.protocol (live) but are plain data,
so a run can be re-analysed offline from its folder.

Files written into ``out_dir`` (besides movie.tif from the recorder):
    rois.json, dff.csv, F_raw.csv, F0.csv, traces.png       (export.save_results)
    holding_binned[_<pipette>].csv, correlation[_<pipette>].csv,
    xcorr[_<pipette>].csv                                    (export.save_correlation;
                                                              suffixed when several pipettes)
    frames.csv      frame number and time of every recorded frame
    holding_<pipette>.csv  the raw holding recording, EPhysLogger format
                    (time_s current_A command_V, space separated, no header;
                    save_holdings: the Holding Protocol window does not save it)
    summary.json    recording, settings, pipette tips, ranking per pipette
"""
import json
import logging
import time
from pathlib import Path
from typing import Callable, Dict, Optional

import numpy as np

from patcherbot.fluorescence.analysis import DEFAULTS, SPARSERY, Analysis
from patcherbot.fluorescence.ephys import holding_from_array
from patcherbot.fluorescence.export import save_correlation
from patcherbot.fluorescence.tiff_io import load_tiff_series

logger = logging.getLogger(__name__)

# ProtocolConfig parameter -> default, for the run (see ProtocolConfig "Fluor Connection Detection")
PROTOCOL_PARAMETERS = dict(fluor_duration=300.0, fluor_rate=10000, fluor_exposure=50.0, fluor_binning=2,
                           fluor_headroom=1.0, fluor_dark_offset=100.0, fluor_diameter=10.0, fluor_tau=1.0,
                           fluor_threshold=1.0, fluor_max_lag=2.0, fluor_detrend=10.0, fluor_tip_radius=60.0,
                           fluor_neuropil=True)


def protocol_parameters(protocol_config) -> dict:
    """The Fluor Connection parameters from a ProtocolConfig as plain values."""
    return {name: type(default)(getattr(protocol_config, name, default))
            for name, default in PROTOCOL_PARAMETERS.items()}


def analysis_settings(params: dict, recording: dict) -> dict:
    """Analysis settings for a run. The movie is 8-bit with sensor counts
    lo..hi mapped to 0..255, so the camera dark offset becomes
    (dark - lo) * 255 / (hi - lo) in movie units; dF/F is unchanged by the
    linear scale. Distances are converted to (binned) movie pixels."""
    lo, hi = recording["scale_lo"], recording["scale_hi"]
    binning = max(int(recording.get("binning") or 1), 1)
    return dict(DEFAULTS, detector=SPARSERY,
                offset=(float(params["fluor_dark_offset"]) - lo) * 255.0 / (hi - lo),
                neuropil=bool(params["fluor_neuropil"]),
                sp_diameter_px=float(params["fluor_diameter"]), sp_tau_s=float(params["fluor_tau"]),
                sp_threshold=float(params["fluor_threshold"]), max_lag_s=float(params["fluor_max_lag"]),
                holding_detrend_s=float(params["fluor_detrend"]), holding_invert=True,
                # the recorder starts before the DAQ: shift the ephys by the measured gap
                holding_offset_s=float(recording.get("daq_start_offset_s") or 0.0),
                tip_radius_px=float(params["fluor_tip_radius"]) / binning)


class FluorConnectionSession:
    def __init__(self, movie_path, recording: dict, holdings: Dict[str, np.ndarray], params: dict,
                 tips_px: Optional[Dict[str, tuple]] = None, out_dir=None):
        """``recording``: MovieRecorder.stop() summary. ``holdings``: label
        (pipette) -> DAQ holding array (3 x N: time_s, current_A, command_V).
        ``params``: protocol_parameters(). ``tips_px``: label -> (x, y) pipette
        tip in full-resolution sensor pixels."""
        self.movie_path = Path(movie_path)
        self.recording = dict(recording)
        self.holdings = dict(holdings)
        self.params = dict(params)
        self.tips_px = dict(tips_px or {})
        self.out_dir = Path(out_dir) if out_dir is not None else self.movie_path.parent
        self.analysis = None
        self.summary = None

    def run(self, progress: Optional[Callable[[int, int], None]] = None) -> Analysis:
        """Detect, extract, correlate and save. Returns the Analysis (viewer-ready)."""
        t_start = time.perf_counter()
        frames, meta = load_tiff_series(self.movie_path)
        fps = self.recording.get("fps") or meta.get("fps") or 1000.0 / float(self.params["fluor_exposure"])
        analysis = Analysis(frames, fps, str(self.movie_path))
        analysis.settings.update(analysis_settings(self.params, self.recording))
        binning = max(int(self.recording.get("binning") or 1), 1)
        analysis.tips = {label: (float(x) / binning, float(y) / binning) for label, (x, y) in self.tips_px.items()}
        for label, data in self.holdings.items():
            analysis.set_holding(holding_from_array(data, source=label), label)
        if self.holdings:
            analysis.select_holding(next(iter(self.holdings)))
        analysis.detect(progress=progress)
        analysis.extract(progress=progress)
        self.analysis = analysis
        self.save()
        self.summary["analysis_s"] = round(time.perf_counter() - t_start, 2)
        (self.out_dir / "summary.json").write_text(json.dumps(self.summary, indent=1, default=float), encoding="utf-8")
        return analysis

    def save(self):
        """Write everything for the current ROIs (call again after editing them)."""
        a = self.analysis
        self.out_dir.mkdir(parents=True, exist_ok=True)
        if a.result is not None:
            a.save(self.out_dir)
        rankings = {}
        selected = a.holding_label
        for label in a.holdings:
            a.select_holding(label)
            xc = a.correlations()
            if xc is not None and len(a.holdings) > 1:
                save_correlation(self.out_dir, a.t, a.binned_current(), xc, a.cells, suffix=f"_{label}")
            rankings[label] = a.ranking(top=20)
        if selected is not None:
            a.select_holding(selected)
        numbers = self.recording.get("frame_numbers") or []
        times = self.recording.get("frame_times") or []
        if numbers:
            t0 = times[0]
            rows = "\n".join(f"{n},{t - t0:.6f}" for n, t in zip(numbers, times))
            (self.out_dir / "frames.csv").write_text("frame_number,time_s\n" + rows + "\n", encoding="utf-8")
        recording = {k: v for k, v in self.recording.items() if k not in ("frame_numbers", "frame_times")}
        detection = a.last_detection or {}
        self.summary = dict(
            recording=recording, parameters=self.params,
            pipette_tips_px=self.tips_px, n_rois=int(len(a.rois)), n_cells=int(len(a.cells)),
            detection=dict(elapsed_s=detection.get("elapsed_s"), stopped=detection.get("stopped")),
            ranking=rankings)
        (self.out_dir / "summary.json").write_text(json.dumps(self.summary, indent=1, default=float), encoding="utf-8")

    def save_holdings(self):
        """Write each raw holding recording as holding_<pipette>.csv, in the
        format of the Holding Protocol window's files (ephys.load_holding and
        the analysis scripts read it)."""
        import pandas as pd

        self.out_dir.mkdir(parents=True, exist_ok=True)
        for label, data in self.holdings.items():
            rows = np.asarray(data, dtype=float)
            rows = rows if rows.shape[0] in (2, 3) else rows.T
            pd.DataFrame(rows.T).to_csv(self.out_dir / f"holding_{label}.csv", sep=" ", header=False,
                                        index=False, float_format="%.9g")

    def status_text(self) -> str:
        """One line for the GUI status bar."""
        r, a = self.recording, self.analysis
        text = (f"Fluor connections: {r.get('n_frames', 0)} frames at {r.get('fps') or 0:.1f} fps"
                f"{', ' + str(r['dropped_frames']) + ' dropped' if r.get('dropped_frames') else ''}; "
                f"{len(a.cells)} cells")
        best = a.ranking(top=1)
        if best:
            b = best[0]
            text += (f"; strongest: ROI {b['roi_id']} peak r {b['peak_r']:+.2f} @ {b['peak_lag_s']:+.2f} s"
                     f"{' [tip]' if b['near_tip'] else ''} ({a.holding_label})")
        return text
