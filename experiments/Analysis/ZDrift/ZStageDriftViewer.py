"""Viewer for "Test Z-Stage Movement" runs.

Shows the cell-plane and calibration-height images side by side as a timelapse,
with image sharpness over the cycles as a proxy for Z drift: the microscope goes
back to the same encoder position every cycle, so a change in sharpness means
the focus moved even though the encoder says it did not.

Usage:
    python experiments/Analysis/ZDrift/ZStageDriftViewer.py [run_folder] [--save]

With no run_folder, opens the newest z_stage_test_* folder under
experiments/Data/calibration_data. --save writes sharpness.png and
timelapse.gif into the run folder.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.widgets import Button, Slider

try:
    import cv2
except ImportError:  # fall back to matplotlib's reader (8-bit PNGs only)
    cv2 = None

PLANES = ("cell_plane", "calibration_height")
REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SEARCH = REPO_ROOT / "experiments" / "Data" / "calibration_data"


def newest_run(search_root):
    runs = [p for p in Path(search_root).rglob("z_stage_test_*") if (p / "z_stage_test.csv").is_file()]
    if not runs:
        sys.exit(f"No z_stage_test_* run found under {search_root}")
    return max(runs, key=lambda p: p.name.removeprefix("z_stage_test_"))


def load_run(run_dir):
    rows = list(csv.DictReader(open(run_dir / "z_stage_test.csv", newline="", encoding="utf-8")))
    if not rows:
        sys.exit(f"{run_dir / 'z_stage_test.csv'} has no rows")
    info_path = run_dir / "run_info.json"
    info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.is_file() else {}
    by_cycle = {}
    for row in rows:
        by_cycle.setdefault(int(row["cycle"]), {})[row["plane"]] = row
    # A run cut short by abort can end with only the cell-plane stop.
    cycles = sorted(by_cycle)
    data = {}
    for plane in PLANES:
        sharp = np.array([float(by_cycle[c][plane]["sharpness"]) if plane in by_cycle[c] else np.nan
                          for c in cycles])
        err = np.array([float(by_cycle[c][plane]["encoder_error"]) if plane in by_cycle[c] else np.nan
                        for c in cycles])
        first = sharp[np.isfinite(sharp)][0] if np.isfinite(sharp).any() else np.nan
        data[plane] = dict(sharpness=sharp, norm=sharp / first if first else sharp, error=err,
                           images=[run_dir / by_cycle[c][plane]["image"] if plane in by_cycle[c] else None
                                   for c in cycles])
    return np.array(cycles), data, info


_cache = {}


def load_image(path):
    """Read an image and stretch it to 1st-99th percentile for display."""
    if path is None:
        return None
    if path not in _cache:
        if cv2 is not None:
            img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            if img is not None and img.ndim == 3:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        else:
            img = plt.imread(str(path))
        if img is None:
            _cache[path] = None
        else:
            img = img.astype(np.float32)
            lo, hi = np.percentile(img, (1, 99))
            _cache[path] = np.clip((img - lo) / (hi - lo or 1), 0, 1)
    return _cache[path]


def blank_like(data):
    for plane in PLANES:
        for path in data[plane]["images"]:
            img = load_image(path)
            if img is not None:
                return np.zeros_like(img)
    return np.zeros((10, 10))


def build_figure(run_dir, cycles, data, info):
    lift = info.get("lift_um")
    lift_text = f" ({lift:+g} um)" if lift is not None else ""
    titles = {"cell_plane": "Cell plane", "calibration_height": f"Calibration height{lift_text}"}

    fig = plt.figure(figsize=(12, 9))
    fig.suptitle(f"Z-stage drift: {run_dir.name}")
    grid = fig.add_gridspec(2, 2, height_ratios=(3, 2), left=0.06, right=0.92, top=0.89, bottom=0.14,
                            hspace=0.25, wspace=0.08)
    blank = blank_like(data)
    image_axes, image_artists = {}, {}
    for col, plane in enumerate(PLANES):
        ax = fig.add_subplot(grid[0, col])
        ax.set_axis_off()
        image_axes[plane] = ax
        image_artists[plane] = ax.imshow(blank, cmap="gray", vmin=0, vmax=1)

    ax_s = fig.add_subplot(grid[1, :])
    colors = {"cell_plane": "tab:blue", "calibration_height": "tab:orange"}
    for plane in PLANES:
        ax_s.plot(cycles, data[plane]["norm"], "o-", ms=3, color=colors[plane],
                  label=f"{titles[plane]} sharpness")
    ax_s.axhline(1.0, color="0.6", lw=0.8, ls=":")
    ax_s.set_xlabel("Cycle")
    ax_s.set_ylabel("Sharpness / cycle 0")
    ax_e = ax_s.twinx()
    for plane in PLANES:
        ax_e.plot(cycles, data[plane]["error"], "x--", ms=4, lw=0.8, color=colors[plane], alpha=0.6,
                  label=f"{titles[plane]} encoder error")
    ax_e.set_ylabel("Encoder error (um)")
    ax_e.ticklabel_format(axis="y", useOffset=False)
    handles = ax_s.get_legend_handles_labels()[0] + ax_e.get_legend_handles_labels()[0]
    labels = ax_s.get_legend_handles_labels()[1] + ax_e.get_legend_handles_labels()[1]
    ax_s.legend(handles, labels, loc="best", fontsize=8)
    marker = ax_s.axvline(cycles[0], color="k", lw=1)

    def show(index):
        cycle = cycles[index]
        for plane in PLANES:
            img = load_image(data[plane]["images"][index])
            image_artists[plane].set_data(img if img is not None else blank)
            s = data[plane]["norm"][index]
            e = data[plane]["error"][index]
            text = "missing" if not np.isfinite(s) else f"sharpness {s:.3f}x, encoder err {e:+.2f} um"
            image_axes[plane].set_title(f"{titles[plane]}  cycle {cycle}\n{text}", fontsize=10)
        marker.set_xdata([cycle, cycle])

    return fig, ax_s, show


def interactive(run_dir, cycles, data, info):
    fig, ax_s, show = build_figure(run_dir, cycles, data, info)
    n = len(cycles)
    slider = Slider(fig.add_axes((0.15, 0.04, 0.6, 0.03)), "Cycle", 0, n - 1, valinit=0, valstep=1)
    play_button = Button(fig.add_axes((0.8, 0.03, 0.08, 0.05)), "Play")
    state = dict(playing=False)

    def on_slide(value):
        show(int(value))
        fig.canvas.draw_idle()

    def tick(_):
        if state["playing"]:
            slider.set_val((int(slider.val) + 1) % n)

    def toggle(_=None):
        state["playing"] = not state["playing"]
        play_button.label.set_text("Pause" if state["playing"] else "Play")
        fig.canvas.draw_idle()

    def on_key(event):
        if event.key == "right":
            slider.set_val(min(n - 1, int(slider.val) + 1))
        elif event.key == "left":
            slider.set_val(max(0, int(slider.val) - 1))
        elif event.key == " ":
            toggle()

    def on_click(event):
        if event.inaxes is not None and event.inaxes.get_shared_x_axes().joined(event.inaxes, ax_s) \
                and event.xdata is not None:
            slider.set_val(int(np.argmin(np.abs(cycles - event.xdata))))

    slider.on_changed(on_slide)
    play_button.on_clicked(toggle)
    fig.canvas.mpl_connect("key_press_event", on_key)
    fig.canvas.mpl_connect("button_press_event", on_click)
    timer = fig.canvas.new_timer(interval=400)
    timer.add_callback(tick, None)
    timer.start()
    show(0)
    plt.show()


def save_outputs(run_dir, cycles, data, info):
    fig, _, show = build_figure(run_dir, cycles, data, info)
    show(len(cycles) - 1)
    fig.savefig(run_dir / "sharpness.png", dpi=120)
    animation = FuncAnimation(fig, lambda i: show(i), frames=len(cycles), interval=400)
    animation.save(run_dir / "timelapse.gif", writer=PillowWriter(fps=2.5))
    plt.close(fig)
    print(f"Saved {run_dir / 'sharpness.png'} and {run_dir / 'timelapse.gif'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_folder", nargs="?", help="z_stage_test_* folder (default: newest)")
    parser.add_argument("--save", action="store_true", help="write sharpness.png and timelapse.gif")
    args = parser.parse_args()
    run_dir = Path(args.run_folder) if args.run_folder else newest_run(DEFAULT_SEARCH)
    cycles, data, info = load_run(run_dir)
    print(f"{run_dir}: {len(cycles)} cycles")
    if args.save:
        save_outputs(run_dir, cycles, data, info)
    else:
        interactive(run_dir, cycles, data, info)


if __name__ == "__main__":
    main()
