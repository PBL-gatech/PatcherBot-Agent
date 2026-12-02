"""Verify channel isolation with the rig recorder's real directory layout."""
import json
import os
import pickle
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PyQt5 import QtWidgets

RECONSTRUCT = Path(__file__).resolve().parents[1] / "experiments/Analysis/Rig_Recorder/Reconstruct"
sys.path.insert(0, str(RECONSTRUCT))
from rig_replay3D import DataManager, IntegratedTimeline, calibrated_tip_from_home


class MultipipetteReplayTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.session = self.root / "rig_recorder_data/2001_01_01-12_00"
        camera = self.session / "camera_frames"
        camera.mkdir(parents=True)
        for i in range(3):
            (camera / f"{i}_{100 + i}.webp").touch()

    def movement(self, suffix, start_x):
        (self.session / f"movement_recording{suffix}.csv").write_text(
            "timestamp;st_x;st_y;st_z;pi_x;pi_y;pi_z\n"
            f"100;1;2;3;{start_x};0;0\n102;1;2;3;{start_x + 1000};0;0\n"
        )

    def graph(self, suffix, pressure, start=100):
        (self.session / f"graph_recording{suffix}.csv").write_text(
            "timestamp;pressure;resistance;current;voltage\n"
            f"{start};{pressure};1;[2.3];[4.5]\n{start + 2};{pressure};2;[3.2];[5.4]\n"
        )

    def state(self, channel, state):
        attempts = self.root / "state_recorder_data/2001_01_01-12_01" / channel / "attempt_1"
        attempts.mkdir(parents=True)
        (attempts / f"1_{state}_100.json").write_text(json.dumps(
            {"started": 100, "finished": 102, "outcome": 1}
        ))

    def test_switch_at_same_timestamp_reads_only_selected_streams(self):
        self.movement("", 1000)
        self.graph("", 50)
        self.state("", "hunt_cell")
        self.movement("_pipette_2", 5000)
        self.graph("_pipette_2", -20)
        self.state("pipette_2", "break_in")
        self.graph("_pipette_10", 15)  # No movement stream on this channel.
        manager = DataManager()
        manager.load_directory(self.session)
        self.assertEqual(tuple(manager.pipette_ids), ("pipette_0", "pipette_2", "pipette_10"))
        for key, x, pressure, state in (
            ("pipette_2", -5, -20, ("break_in", 1)),
            ("pipette_10", None, 15, (None, None)),
            ("pipette_0", -1, 50, ("hunt_cell", 1)),
        ):
            with self.subTest(key=key):
                manager.select_pipette(key)
                self.assertEqual(manager.timestamps, [100, 101, 102])
                entry = manager.get_closest_movement_entry(101)
                self.assertEqual(entry["pipette"][0] if entry else None, x)
                self.assertEqual(manager.get_graph_history(101)[-1]["pressure"], pressure)
                self.assertEqual(manager.get_active_state_for_timestamp(101), state)

    def test_single_pipette_reload_after_partial_multi_recording(self):
        self.movement("", 1000)
        self.graph("", 50)
        self.movement("_pipette_1", 2000)
        manager = DataManager()
        manager.load_directory(self.session)
        manager.select_pipette("pipette_1")
        self.assertEqual(manager.get_graph_history(101), [])
        (self.session / "movement_recording_pipette_1.csv").unlink()
        manager.load_directory(self.session)
        self.assertEqual(tuple(manager.pipette_ids), ("pipette_0",))
        self.assertEqual(manager.active_pipette, "pipette_0")
        self.assertEqual(manager.get_closest_movement_entry(102)["pipette"][0], -2)
        self.assertEqual(manager.get_graph_history(102)[-1]["pressure"], 50)

    def test_graph_history_uses_each_pipettes_clock_when_seeking(self):
        self.graph("", 50)
        self.graph("_pipette_1", -20, start=101)
        manager = DataManager()
        manager.load_directory(self.session)
        for selected in manager.pipette_ids:
            manager.select_pipette(selected)
            for timestamp, expected in (
                (102, [[(100, 50), (102, 50)], [(101, -20)]]),
                (100, [[(100, 50)], []]),
                (99, [[], []]),
            ):
                with self.subTest(selected=selected, timestamp=timestamp):
                    histories = [
                        [(row["time"], row["pressure"]) for row in manager.get_graph_history(timestamp, key)]
                        for key in manager.pipette_ids
                    ]
                    self.assertEqual(histories, expected)
                    self.assertEqual(manager.active_pipette, selected)

    def test_two_pipettes_have_eight_separate_live_plots(self):
        self.graph("", 50)
        self.graph("_pipette_1", -20)
        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(["replay-test", "-platform", "offscreen"])
        window = IntegratedTimeline()
        try:
            window.data_manager.load_directory(self.session)
            window._configure_graph_curves()
            window.update_graphs()
            views = set()
            for key, pressure in (("pipette_0", 50), ("pipette_1", -20)):
                curves = window.graph_curves[key]
                np.testing.assert_array_equal(curves["pressure"].getData()[1], [pressure])
                for metric in ("voltage", "current", "pressure", "resistance"):
                    views.add(curves[metric].getViewBox())
            self.assertEqual(len(views), 8)
            self.assertNotIn(None, views)
        finally:
            window.close()
            app.processEvents()

    def test_opposed_manipulators_use_independent_homes_and_a_shared_stage(self):
        stage_matrix = np.diag([2., 2.])
        # Both tips were centered, at different motor positions and focus heights.
        # A +10 encoder move on each of the opposing X axes moves the tips apart.
        for x_home, direction, scope_home in [(100, 1, 50), (800, -1, 80)]:
            calibration = {
                "home": np.array([x_home, 0, 0, 25, 0, scope_home]),
                "stage_M": stage_matrix,
                "manip_M": np.diag([2 * direction, 2, 1]),
            }
            motors = np.array([30, 0, 0, x_home + 10, 0, 0])
            np.testing.assert_allclose(calibrated_tip_from_home(calibration, motors),
                                       [5 + 10 * direction, 0, -scope_home])

    def test_rig_bodies_visible_before_cell_anchors_and_after_reload(self):
        self.movement("", 1000)
        self.movement("_pipette_1", 3000)
        snapshot = self.root / "calibration_data" / self.session.name / "calibration.pickle"
        snapshot.parent.mkdir(parents=True)
        channels = {
            key: {"manip": {"M": np.diag([sign, 1., 1.])}, "home": np.zeros(6)}
            for key, sign in (("pipette_0", 1.), ("pipette_1", -1.))
        }
        snapshot.write_bytes(pickle.dumps({"stage": {"M": np.eye(2)}, "pipettes": channels}))
        os.utime(snapshot, (90, 90))  # Calibration predates the first camera frame.
        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(["replay-test", "-platform", "offscreen"])
        window = IntegratedTimeline()
        try:
            manager = window.data_manager
            manager.load_directory(self.session)
            view = window.three_d_view
            for key in manager.pipette_ids:
                manager.select_pipette(key)
                window.update_3d_view()
                self.assertIsNone(window._reconstruction_positions)
                self.assertTrue(view.stage_mesh.visible() and view.microscope_mesh.visible())
                self.assertEqual(set(view.shaft_meshes), set(channels))
                for pipette, mesh in view.shaft_meshes.items():
                    self.assertTrue(mesh.visible())
                    np.testing.assert_allclose(mesh.transform().copyDataTo()[3:12:4],
                                               view.tip_markers[pipette][0].pos[0], atol=1e-6)
            (self.session / "movement_recording_pipette_1.csv").unlink()
            manager.load_directory(self.session)
            window.update_3d_view()
            self.assertEqual(view.shaft_meshes, {})
            self.assertTrue(view.pipette_mesh.visible())
        finally:
            window.close()
            app.processEvents()


if __name__ == "__main__":
    unittest.main()
