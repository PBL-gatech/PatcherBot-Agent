import logging
import os
import threading
import time
from collections import deque
from queue import Queue

import imageio
import numpy as np


class _CsvWriter(threading.Thread):
    """One ordered, bounded queue per file, drained before stop returns."""

    def __init__(self, filename, header):
        super().__init__(name=f"Write {os.path.basename(filename)}", daemon=True)
        self.filename = filename
        self.header = header
        self.rows = Queue(maxsize=128)
        self.error = None

    def run(self):
        file = None
        next_flush = 0
        try:
            for row in iter(self.rows.get, None):
                if self.error is not None:
                    continue
                try:
                    if file is None:
                        os.makedirs(os.path.dirname(self.filename), exist_ok=True)
                        file = open(self.filename, "a", encoding="utf-8")
                        if file.tell() == 0:
                            file.write(self.header + "\n")
                    # tolist() uses Python number literals for NumPy traces.
                    fields = (v.tolist() if hasattr(v, "tolist") else v for v in row)
                    file.write(";".join(map(str, fields)) + "\n")
                    now = time.monotonic()
                    if now >= next_flush:
                        file.flush()
                        next_flush = now + 0.25
                except Exception as exc:
                    self.error = exc
                    logging.exception("Unable to record %s", self.filename)
                    # Keep draining so a failed disk never strands a producer.
        finally:
            if file is not None:
                try:
                    file.close()
                except OSError as exc:
                    self.error = exc
                    logging.exception("Unable to close %s", self.filename)


class FileLogger:
    def __init__(self, recording_state_manager, folder_path="experiments/Data/", recorder_filename="recording", filetype="csv", isVideo=False, frame_batch_size=500, frame_folder_name="camera_frames", aux_frame_folder_name="aux_camera_frames"):
        self.recording_state_manager = recording_state_manager
        self.time_truth = recording_state_manager.session_time
        self.image_type = "webp"

        folder_path = os.fspath(folder_path)
        if recording_state_manager.testMode:
            folder_path = folder_path.replace("Data/", "Data/TEST_")
        self.frame_folder_name = frame_folder_name
        self.aux_frame_folder_name = aux_frame_folder_name
        self.folder_path = os.path.join(folder_path, self.time_truth.strftime("%Y_%m_%d-%H_%M"))
        self.camera_folder_path = os.path.join(self.folder_path, self.frame_folder_name)
        self.aux_camera_folder_path = os.path.join(self.folder_path, self.aux_frame_folder_name)
        self.filename = os.path.join(self.folder_path, recorder_filename + "." + filetype)
        self._writer = None
        self._writer_lock = threading.Lock()
        self._closed = False
        self._last_csv_time = None
        self.last_frameno = 0
        self.last_aux_frameno = 0
        self.frame_batch_size = frame_batch_size
        self.frame_batch_limit = int(frame_batch_size * 0.8)
        self.is_video = isVideo
        self.write_frame = threading.Event()
        self.write_frame.set()
        self.batch_frames = deque(maxlen=frame_batch_size)
        self.folder_created = False
        if not isVideo:
            recording_state_manager.register_recorder(self)

    @classmethod
    def for_pipettes(cls, manager, basename, pipette_keys, folder_path="experiments/Data/rig_recorder_data/"):
        """The first selected pipette keeps the filename used by older readers."""
        return {
            key: cls(manager, folder_path, basename if index == 0 else f"{basename}_{key}")
            for index, key in enumerate(pipette_keys)
        }

    def create_folder(self):
        if self.recording_state_manager.is_recording_enabled() and not self.folder_created:
            try:
                os.makedirs(self.camera_folder_path, exist_ok=True)
                os.makedirs(self.aux_camera_folder_path, exist_ok=True)
                self.folder_created = True
            except OSError as exc:
                logging.error("Error creating folder for recording: %s", exc)

    def _queue_row(self, header, row):
        with self.recording_state_manager.recording_tick() as enabled:
            if not enabled:
                return
            with self._writer_lock:
                if self._closed or self._last_csv_time == row[0]:
                    return
                if self._writer is None:
                    self._writer = _CsvWriter(self.filename, header)
                    self._writer.start()
                self._writer.rows.put(row)
                self._last_csv_time = row[0]

    def write_graph_data(self, time_value, pressure, resistance, current, voltage):
        # The writer may still be formatting this row when the caller reuses
        # its buffers. Snapshot the numeric data before handing it off.
        self._queue_row("timestamp;pressure;resistance;current;voltage",
                        (time_value, pressure, resistance,
                         np.array(current, copy=True), np.array(voltage, copy=True)))

    def write_movement_data_batch(self, time_value, stage_x, stage_y, stage_z, pipette_x, pipette_y, pipette_z):
        self._queue_row("timestamp;st_x;st_y;st_z;pi_x;pi_y;pi_z",
                        (time_value, stage_x, stage_y, stage_z, pipette_x, pipette_y, pipette_z))

    def _save_image(self, frame, path, wait=False):
        if wait:
            self._write_image(frame, path)
            return
        self.batch_frames.append((frame, path))
        if len(self.batch_frames) >= self.frame_batch_limit:
            # logging.info(f"Batch size reached for FRAMES. Writing to disk at {datetime.now() - self.time_truth} seconds after start")
            self.write_frame.clear()
            threading.Thread(target=self._write_batch_to_disk).start()
    
    def _save_image_sleep(self):
        if self.batch_frames:
            self.write_frame.clear()
            threading.Thread(target=self._write_batch_to_disk).start()

    def _write_image(self, frame, path):
        imageio.imwrite(path, frame, format=self.image_type)

    def _write_batch_to_disk(self):
        while self.batch_frames:
            frame, path = self.batch_frames.popleft()
            # imwrite(path, frame)
            self._write_image(frame, path)
            # qoi.write(path, frame)
        self.write_frame.set()  # Signal that image saving is done

    def write_camera_frames(self, time_value, frame, frameno):
        if not self.recording_state_manager.is_recording_enabled():
            self._save_image_sleep()
            return

        # * Add this back in if you change where this function is called within the update_image function in the LiveFeedQT class. 
        # if frameno is None:
        #     logging.info("No frame number detected. Closing the camera recorder")
        #     self.close()
        #     return

        if frameno <= self.last_frameno:
            return
        self.create_folder()  # Create the folder if recording is enabled and it's the first time
        image_path = os.path.join(self.camera_folder_path, f"{frameno}_{time_value}.{self.image_type}")
        self._save_image(frame, image_path)
        self.last_frameno = frameno

    def write_aux_camera_frames(self, time_value, frame, frameno):
        if not self.recording_state_manager.is_recording_enabled():
            self._save_image_sleep()
            return

        if frameno is None or frameno <= self.last_aux_frameno:
            return
        self.create_folder()
        image_path = os.path.join(self.aux_camera_folder_path, f"{frameno}_{time_value}.{self.image_type}")
        self._save_image(frame, image_path)
        self.last_aux_frameno = frameno

    def handle_recording_stopped(self):
        if self.is_video:
            self._save_image_sleep()
            self.write_frame.wait()
            return
        with self._writer_lock:
            if self._writer is None:
                return
            writer = self._writer
            writer.rows.put(None)
            writer.join()
            self._writer = None
            self._last_csv_time = None
            if writer.error is not None:
                raise OSError(f"Recording failed for {self.filename}") from writer.error

    def close(self):
        with self._writer_lock:
            self._closed = True
        self.handle_recording_stopped()
