"""Test bed for fluorescence dF/F in cell ROIs: a launcher for the viewer in
patcherbot/fluorescence/viewer.py (all documentation, options and code
live there and in patcherbot/fluorescence/analysis.py, shared with the Fluor
Connection Detection protocol in patch_gui).

Usage:
    python experiments/Analysis/Fluorescence/FluorescenceROIViewer.py [movie.tif | folder] [options]
    python experiments/Analysis/Fluorescence/FluorescenceROIViewer.py --help
"""
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from patcherbot.fluorescence.analysis import *  # noqa: E402,F401,F403  (kept importable for scripts)
from patcherbot.fluorescence.viewer import *  # noqa: E402,F401,F403
from patcherbot.fluorescence.viewer import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
