import csv
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from patcherbot.utils.FileLogger import FileLogger
from patcherbot.utils.RecordingStateManager import RecordingStateManager
from patcherbot.utils.movement_recorder import MovementRecorder


class MovementRecordingTests(unittest.TestCase):
    def test_every_pipette_keeps_its_file_and_shared_stage_sample_across_switch(self):
        for count in (1, 2, 3):
            with self.subTest(count=count), tempfile.TemporaryDirectory() as directory:
                manager = RecordingStateManager()
                first = {f"pipette_{i}": (i, i+1, i+2) for i in range(count)}
                second = dict(first)
                active = f"pipette_{count-1}"
                second[active] = (101, 102, 103)
                stage = SimpleNamespace(position=Mock(side_effect=[(10, 20), (11, 21)]))
                microscope = SimpleNamespace(position=Mock(side_effect=[30, 31]))
                interface = SimpleNamespace(
                    active_pipette="pipette_0", calibrated_stage=stage, microscope=microscope,
                    get_pipette_positions=Mock(side_effect=[first, second]))
                writers = FileLogger.for_pipettes(manager, "movement_recording", first, directory)
                recorder = MovementRecorder(manager, interface, writers)
                try:
                    manager.set_recording(True)
                    start = manager.recording_started_at
                    with patch("patcherbot.utils.movement_recorder.time") as clock:
                        clock.time.side_effect = [start, start + 0.016]
                        recorder.sample()
                        interface.active_pipette = active
                        recorder.sample()
                    manager.set_recording(False)
                    self.assertEqual(stage.position.call_count, 2)
                    self.assertEqual(microscope.position.call_count, 2)
                    self.assertEqual(recorder.latest.pipettes[active], second[active])

                    timestamps = []
                    for i, key in enumerate(first):
                        path = Path(writers[key].filename)
                        suffix = "" if i == 0 else f"_{key}"
                        self.assertEqual(path.name, f"movement_recording{suffix}.csv")
                        with path.open(newline="") as f:
                            header, *rows = csv.reader(f, delimiter=";")
                        self.assertEqual(header, ["timestamp", "st_x", "st_y", "st_z",
                                                  "pi_x", "pi_y", "pi_z"])
                        self.assertEqual([tuple(map(float, row[1:])) for row in rows],
                                         [(10, 20, 30, *first[key]), (11, 21, 31, *second[key])])
                        timestamps.append([row[0] for row in rows])
                    self.assertTrue(all(group == timestamps[0] for group in timestamps))
                finally:
                    recorder.close()
