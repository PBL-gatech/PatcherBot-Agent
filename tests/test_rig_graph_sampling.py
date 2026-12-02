"""Graph CSV snapshots share a cycle and deadline across every selected pipette."""
import csv
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from patcherbot.utils.FileLogger import FileLogger
from patcherbot.utils.RecordingStateManager import RecordingStateManager
from patcherbot.utils.rig_sampling import GraphRecorder


class GraphRecordingTests(unittest.TestCase):
    def test_close_drains_the_other_pipettes_after_a_write_failure(self):
        writers = {key: Mock() for key in ("pipette_0", "pipette_1")}
        writers["pipette_0"].close.side_effect = OSError("pipette_0 disk error")
        recorder = GraphRecorder(Mock(), Mock(), {}, writers)
        with self.assertRaisesRegex(OSError, "pipette_0 disk error"):
            recorder.close()
        writers["pipette_1"].close.assert_called_once()

    def test_fresh_paused_and_restarted_recordings(self):
        for count in (1, 3):
            with self.subTest(count=count), tempfile.TemporaryDirectory() as folder:
                manager = RecordingStateManager()
                keys = [f"pipette_{i}" for i in range(count)]
                writers = FileLogger.for_pipettes(manager, "graph_recording", keys, folder)
                pressures = {key: Mock() for key in keys}
                packets = {}
                daq = Mock()
                daq.get_last_acquisition_all.return_value = packets
                recorder = GraphRecorder(manager, daq, pressures, writers)
                for i, key in enumerate(keys):
                    pressures[key].get_last_acquisition.return_value = 20 + i
                    packets[key] = {"timestamp": 100.0, "totalResistance": i + 1,
                                    "respData": np.array([i]), "readData": np.array([i + 10])}
                with patch("time.time", return_value=99.0):
                    manager.set_recording(True)
                with patch("time.time", return_value=101.0):
                    recorder.sample()
                for i, key in enumerate(keys):
                    pressures[key].get_last_acquisition.return_value = 30 + i
                with patch("time.time", return_value=102.0):
                    recorder.sample()  # a paused DAQ keeps returning the same cycle
                manager.set_recording(False)
                recorder.sample()  # off
                with patch("time.time", return_value=110.0):
                    manager.set_recording(True)
                with patch("time.time", return_value=111.0):
                    recorder.sample()  # the latest cycle predates this start
                for packet in packets.values():
                    packet["timestamp"] = 112.0
                with patch("time.time", return_value=113.0):
                    recorder.sample()
                manager.set_recording(False)
                recorder.close()
                self.assertEqual(daq.get_last_acquisition_all.call_count, 4)
                for i, key in enumerate(keys):
                    with open(writers[key].filename, newline="") as f:
                        rows = list(csv.DictReader(f, delimiter=";"))
                    self.assertEqual([float(r["timestamp"]) for r in rows],
                                     [100.0, 102.0, 111.0, 112.0])
                    self.assertEqual([int(r["pressure"]) for r in rows],
                                     [20 + i, 30 + i, 30 + i, 30 + i])
                    for row in (rows[0], rows[3]):
                        self.assertEqual(row["current"], str([i]))
                        self.assertEqual(row["voltage"], str([i + 10]))
                        self.assertEqual(float(row["resistance"]), i + 1)
                    for row in (rows[1], rows[2]):
                        self.assertEqual((row["current"], row["voltage"], row["resistance"]),
                                         ("[]", "[]", "nan"))
