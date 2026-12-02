"""Sample cached device positions for the movement CSVs and the live labels."""
import time
from typing import NamedTuple

from .rig_sampling import PeriodicSampler


class PositionSample(NamedTuple):
    stage: tuple
    pipettes: dict


class MovementRecorder(PeriodicSampler):
    def __init__(self, manager, interface, writers, interval_s=0.016):
        super().__init__(self.sample, interval_s, "movement recorder", writers=writers)
        self.interface = interface
        self.manager = manager
        self.latest = None

    def sample(self):
        # One polling time for the shared stage and all manipulators. The
        # device APIs return positions from their own acquisition loops.
        timestamp = time.time()
        x, y = self.interface.calibrated_stage.position()[:2]
        stage = (x, y, self.interface.microscope.position())
        positions = self.interface.get_pipette_positions()
        self.latest = PositionSample(stage, positions)

        with self.manager.recording_tick() as enabled:
            if enabled and timestamp >= self.manager.recording_started_at:
                for key, writer in self.writers.items():
                    writer.write_movement_data_batch(timestamp, *stage, *positions[key])

