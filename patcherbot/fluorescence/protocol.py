"""Fluor Connection Detection: record the fluorescence field of view while the
holding protocol runs, then analyse it in the background.

``FluorConnectionRun`` is registered as
``MultiPipettePatcher.daq_hooks["fluor_connection_protocol"]``. The protocol
matrix prepares the amplifiers as for a holding protocol, then calls the hook
with a ``run_daq`` function; the hook

  1. starts a MovieRecorder (exposure, binning, fixed 8-bit scale from the
     protocol parameters) and waits for its first frame
  2. runs the DAQ holding read, passing ``should_stop`` so Abort ends it within
     about a second (what was recorded is kept and analysed)
  3. stops the recorder (always, in ``finally``)
  4. hands movie + holding arrays to a FluorConnectionSession on its own
     thread, so the rig is usable while it detects ROIs and correlates them,
     and reports the result through ``on_result(analysis, session)``

Switch to the fluorescence cube yourself before running it.
"""
import logging
import threading
import time
from pathlib import Path
from typing import Callable, Dict, Optional

from patcherbot.fluorescence.recorder import MovieRecorder
from patcherbot.fluorescence.session import FluorConnectionSession, protocol_parameters

logger = logging.getLogger(__name__)


class FluorConnectionRun:
    def __init__(self, camera, protocol_config, output_dir: Callable[[], Path],
                 tip_positions: Optional[Callable[[list], Dict[str, tuple]]] = None,
                 on_result: Optional[Callable] = None, on_error: Optional[Callable] = None):
        """``output_dir()`` gives the folder for one run; ``tip_positions(pipette
        keys)`` gives {label: (x, y)} tips in sensor pixels; ``on_result`` /
        ``on_error`` are called from the analysis thread."""
        self.camera = camera
        self.protocol_config = protocol_config
        self.output_dir = output_dir
        self.tip_positions = tip_positions
        self.on_result = on_result
        self.on_error = on_error
        self.last_session = None
        self._analysis_thread = None

    def __call__(self, run_daq, info):
        controller = info["controller"]
        params = protocol_parameters(self.protocol_config)
        out = Path(self.output_dir())
        out.mkdir(parents=True, exist_ok=True)
        tips = {}
        if self.tip_positions is not None:
            try:
                tips = self.tip_positions(info["pipettes"])
            except Exception as exc:  # e.g. an uncalibrated pipette: just no tip flags
                controller.warning(f"Fluor connections: pipette tips unavailable ({exc})")

        recorder = MovieRecorder(self.camera, out / "movie.tif", binning=int(params["fluor_binning"]),
                                 exposure_ms=params["fluor_exposure"], headroom=params["fluor_headroom"])
        controller.info(f"Fluor connections: recording {params['fluor_duration']:g} s "
                        f"({', '.join(info['daq_keys'])}) to {out}")
        recorder.start()
        try:
            if not recorder.wait_for_first_frame():
                raise RuntimeError("Fluor connections: the camera delivered no frames")
            called_at = time.perf_counter()
            results = run_daq(should_stop=lambda: bool(getattr(controller, "abort_requested", False)))
        finally:
            recording = recorder.stop()
        # When the ephys started on the movie's clock: the DAQ stamps the moment
        # just before ai.start() (fallback: when the read was called), frames are
        # stamped by the recorder; both use time.perf_counter().
        daq = getattr(controller, "daq", None)
        daq_start = getattr(daq, "holding_started_at", None)
        if daq_start is None or daq_start < called_at:
            daq_start = called_at
        if recording["frame_times"]:
            recording["daq_start_offset_s"] = daq_start - recording["frame_times"][0]
        dropped = recording["dropped_frames"]
        controller.info(f"Fluor connections: {recording['n_frames']} frames at {recording['fps'] or 0:.1f} fps, "
                        f"{dropped} dropped, {100 * recording['clipped_fraction']:.2f} % pixels clipped")
        if dropped or recording["error"]:
            controller.warning(f"Fluor connections: {dropped} frames dropped"
                               f"{'; recorder error: ' + recording['error'] if recording['error'] else ''}")
        holdings = dict(results[0]) if results else {}
        session = FluorConnectionSession(out / "movie.tif", recording, holdings, params, tips, out)
        self.last_session = session
        self._analysis_thread = threading.Thread(target=self._analyse, args=(session, controller),
                                                 name="fluor_connection_analysis", daemon=True)
        self._analysis_thread.start()
        return results

    def wait(self, timeout: Optional[float] = None):
        """Wait for the background analysis of the last run (tests, scripts)."""
        if self._analysis_thread is not None:
            self._analysis_thread.join(timeout)

    def _analyse(self, session, controller):
        try:
            analysis = session.run()
            controller.info(session.status_text())
            if self.on_result is not None:
                self.on_result(analysis, session)
            session.save_holdings()  # after the window is up: ~3 M rows for a 5 min run
        except Exception as exc:
            logger.exception("Fluor connection analysis failed")
            controller.error(f"Fluor connections: analysis failed ({exc}); the movie is in {session.out_dir}")
            if self.on_error is not None:
                self.on_error(exc)
