"""Template for fluorescence-based cell detection, kept separate from the
patching cell detector. Nothing is implemented yet."""
from patcherbot.controller.base import TaskController


class FluorescenceController(TaskController):
    def __init__(self, camera):
        super().__init__()
        self.camera = camera

    def detect_fluorescence(self):
        """Detect cells from fluorescence. Placeholder: only logs."""
        self.info("Detect Fluorescence: not implemented yet")
