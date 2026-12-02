import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from patcherbot.utils.FileLogger import FileLogger
from patcherbot.utils.RecordingStateManager import RecordingStateManager


class RecorderWriteTests(unittest.TestCase):
    def test_stop_drains_all_files_and_restart_appends_in_order(self):
        with TemporaryDirectory() as tmp:
            manager = RecordingStateManager()
            files = FileLogger.for_pipettes(
                manager, "movement_recording", ["pipette_0", "pipette_1"], tmp)
            for start, end in [(0, 260), (260, 266)]:
                manager.set_recording(True)
                for tick in range(start, end):
                    with manager.recording_tick():
                        for index, writer in enumerate(files.values()):
                            writer.write_movement_data_batch(tick, 0, 0, 0, tick + index, 0, 0)
                manager.set_recording(False)
                for index, writer in enumerate(files.values()):
                    with open(writer.filename, newline="") as f:
                        rows = list(csv.DictReader(f, delimiter=";"))
                    self.assertEqual([int(row["timestamp"]) for row in rows], list(range(end)))
                    self.assertEqual([int(row["pi_x"]) for row in rows],
                                     [i + index for i in range(end)])

    def test_disk_failure_still_drains_other_pipettes(self):
        with TemporaryDirectory() as tmp:
            manager = RecordingStateManager()
            writers = FileLogger.for_pipettes(
                manager, "movement_recording", ["pipette_0", "pipette_1"], tmp)
            broken, healthy = writers.values()
            Path(broken.filename).mkdir(parents=True)
            manager.set_recording(True)
            with self.assertLogs(level="ERROR"):
                for n in range(140):
                    for writer in writers.values():
                        writer.write_movement_data_batch(n, 0, 0, 0, 2, 3, 4)
                with self.assertRaisesRegex(OSError, "movement_recording.csv"):
                    manager.set_recording(False)
            records = Path(healthy.filename).read_text().splitlines()
            self.assertEqual(len(records), 141)
            self.assertEqual(records[-1], "139;0;0;0;2;3;4")
