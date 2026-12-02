import threading
import time
from contextlib import contextmanager
from datetime import datetime
from weakref import WeakSet


class RecordingStateManager:
    STATE_PRESS_LABELS = {
        "locate_cell": "Locate Cell",
        "approach_cell": "Approach Cell",
        "hunt_cell": "Hunt Cell",
        "gigaseal": "Gigaseal",
        "break_in": "Break-in",
        "escape": "Escape Cell",
        "patch": "Patch Cell",
    }

    def __init__(self):
        self._recording_enabled = False
        self._lock = threading.RLock()
        self.session_time = datetime.now()
        self.recording_started_at = None
        self._recorders = WeakSet()
        self.sample_number = 0
        self.testMode = False
        self._state_press_counts = {
            state: 0 for state in self.STATE_PRESS_LABELS
        }
    
    def increment_sample_number(self):
        with self._lock:
            self.sample_number += 1
            print("Sample number incremented to:", self.sample_number)

    def increment_state_press(self, state):
        if not isinstance(state, str) or state not in self.STATE_PRESS_LABELS:
            raise ValueError(f"Unsupported patch state: {state!r}")
        with self._lock:
            self._state_press_counts[state] += 1
            return dict(self._state_press_counts)

    def reset_state_press_counts(self):
        with self._lock:
            for state in self._state_press_counts:
                self._state_press_counts[state] = 0
            return dict(self._state_press_counts)

    def get_state_press_counts(self):
        with self._lock:
            return dict(self._state_press_counts)

    def toggle_recording(self):
        with self._lock:
            self.set_recording(not self._recording_enabled)
            return self._recording_enabled

    def set_recording(self, state: bool) -> None:
        with self._lock:
            if self._recording_enabled == state:
                return
            self._recording_enabled = state
            if state:
                self.recording_started_at = time.time()
            else:
                failures = []
                for recorder in list(self._recorders):
                    try:
                        recorder.handle_recording_stopped()
                    except OSError as exc:
                        failures.append(str(exc))
                if failures:
                    raise OSError("\n".join(failures))

    def register_recorder(self, recorder):
        with self._lock:
            self._recorders.add(recorder)

    @contextmanager
    def recording_tick(self):
        """Keep start/stop from splitting a sample across pipette files."""
        with self._lock:
            yield self._recording_enabled

    def is_recording_enabled(self) -> bool:
        with self._lock:
            return self._recording_enabled
