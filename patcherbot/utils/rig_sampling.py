"""Rig recorder sampling on independent monotonic deadlines."""
import logging
import math
import threading
import time


class PeriodicSampler:
    def __init__(self, callback, interval_s, name, *, writers):
        if not math.isfinite(interval_s) or interval_s <= 0:
            raise ValueError("Sampling interval must be finite and positive")
        self._callback = callback
        self._interval_s = interval_s
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True, name=name)
        self.writers = writers

    def start(self):
        self._thread.start()

    def close(self):
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join()
        failures = []
        for writer in self.writers.values():
            try:
                writer.close()
            except OSError as exc:
                failures.append(str(exc))
        if failures:
            raise OSError("\n".join(failures))

    def _run(self):
        deadline = time.monotonic()
        while not self._stop.is_set():
            try:
                self._callback()
            except Exception:
                logging.exception("Failed to sample %s", self._thread.name)
            deadline += self._interval_s
            now = time.monotonic()
            if deadline < now:
                # Skip elapsed ticks when the hardware or recorder takes longer.
                deadline += (int((now - deadline) / self._interval_s) + 1) * self._interval_s
            self._stop.wait(deadline - now)


class GraphRecorder(PeriodicSampler):
    """Take one snapshot of the shared DAQ and pair each trace with its pressure."""

    def __init__(self, manager, daq, pressures, writers, interval_s=0.042):
        self.manager = manager
        self.daq = daq
        self.pressures = pressures
        self._last_timestamp = 0.0
        super().__init__(self.sample, interval_s, "graph recorder", writers=writers)

    def sample(self):
        if not self.manager.is_recording_enabled():
            return
        sampled_at = time.time()
        packets = self.daq.get_last_acquisition_all() or {}
        pressures = {key: controller.get_last_acquisition()
                     for key, controller in self.pressures.items()}
        # All packets come from the same completed live cycle. During a protocol
        # that cycle stays frozen, but the pressure controllers keep sampling.
        packet = next(iter(packets.values()), {})
        completed_at = packet.get("timestamp", 0.0)
        with self.manager.recording_tick() as enabled:
            if not enabled or sampled_at < self.manager.recording_started_at:
                return
            fresh = (completed_at >= self.manager.recording_started_at
                     and completed_at > self._last_timestamp)
            timestamp = completed_at if fresh else sampled_at
            for key, writer in self.writers.items():
                trace = packets.get(key, {}) if fresh else {}
                pressure = pressures[key]
                writer.write_graph_data(
                    timestamp, int(pressure) if pressure is not None else 0,
                    trace.get("totalResistance", float("nan")),
                    trace.get("respData", []), trace.get("readData", []),
                )
            self._last_timestamp = timestamp

