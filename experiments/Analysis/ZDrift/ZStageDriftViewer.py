"""Viewer for the Z drift tests: Test Z-Stage Movement, Test Pipette Z Drift,
Follow Stage Z and Test Z-Backlash.

Test Z-Stage Movement (z_stage_test_* folders) and Test Pipette Z Drift
(pipette_z_drift_* folders) cycle one device between two positions by encoder:
the microscope between the cell plane and the calibration height, or the pipette
between focus and a lifted position. The two positions' images are shown side
by side as a timelapse, with image sharpness over the cycles as a proxy for Z
drift (the encoder returns to the same value every cycle, so a change in
sharpness means the real position moved), and the device positions over time.
Newer runs (version 2) add a second phase that reaches focus alternately from
above and from below (microscope: cell plane, +1000 units below it, cell plane,
calibration height; pipette: focus, 100 um down, focus, lifted). Then the two
focus stops are shown side by side instead, both normalized to the first
from-above image, and the both-directions cycles are shaded: a gap between the
two sharpness traces at the same encoder reading is backlash.

Follow Stage Z (follow_stage_z_* folders): random focal-plane moves around the
start with the pipette following by the same distance. Shows the image at each
stop, sharpness per step (the tip should stay in focus), and the microscope and
pipette positions over time in true um, up positive: if the pipette follows,
the two traces lie on top of each other.

Test Z-Backlash (z_backlash_* folders): the microscope steps up from the cell
plane to -range um (negative = up), then down to +range um, imaging each stop.
The "Up-scan stop" slider picks an up-scan image; the "Offset (um)" slider (or
the up/down arrow keys) picks the down-scan image at that position + offset,
with the down/up relative sharpness. The sharpness plot shows the down scan
shifted by -offset, and the bottom plot the mismatch per offset: the offset
with the lowest mismatch is the backlash estimate.

Usage:
    python experiments/Analysis/ZDrift/ZStageDriftViewer.py [run_folder] [--save]

With no run_folder, opens the newest run of any kind under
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

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SEARCH = REPO_ROOT / "experiments" / "Data" / "calibration_data"
# Run folder prefix -> CSV it contains.
RUN_TYPES = {"z_stage_test_": "z_stage_test.csv", "pipette_z_drift_": "pipette_z_drift.csv",
             "follow_stage_z_": "follow_stage_z.csv", "z_backlash_": "z_backlash.csv"}
PLANE_COLORS = ["tab:blue", "tab:orange", "tab:green", "tab:purple"]


def newest_run(search_root):
    runs = []
    for prefix, csv_name in RUN_TYPES.items():
        runs += [(p.name.removeprefix(prefix), p) for p in Path(search_root).rglob(prefix + "*")
                 if (p / csv_name).is_file()]
    if not runs:
        sys.exit(f"No Z drift run ({', '.join(p + '*' for p in RUN_TYPES)}) found under {search_root}")
    return max(runs)[1]


def read_rows(run_dir, csv_name):
    rows = list(csv.DictReader(open(run_dir / csv_name, newline="", encoding="utf-8")))
    if not rows:
        sys.exit(f"{run_dir / csv_name} has no rows")
    info_path = run_dir / "run_info.json"
    info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.is_file() else {}
    return rows, info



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


def blank_for(paths):
    for path in paths:
        img = load_image(path)
        if img is not None:
            return np.zeros_like(img)
    return np.zeros((10, 10))


def normalized(values):
    finite = values[np.isfinite(values)]
    return values / finite[0] if finite.size and finite[0] else values


# ---- cycle runs (Test Z-Stage Movement, Test Pipette Z Drift) -------------------

def load_cycle_run(run_dir, kind):
    rows, info = read_rows(run_dir, RUN_TYPES[kind])
    planes = list(dict.fromkeys(row["plane"] for row in rows))
    by_cycle = {}
    for row in rows:
        by_cycle.setdefault(int(row["cycle"]), {})[row["plane"]] = row
    # A run cut short by abort can end with only the first position.
    cycles = np.array(sorted(by_cycle))
    data = {}
    for plane in planes:
        get = lambda name: np.array([float(by_cycle[c][plane][name]) if plane in by_cycle[c] else np.nan
                                     for c in cycles])
        sharp = get("sharpness")
        data[plane] = dict(sharpness=sharp, norm=normalized(sharp), time=get("elapsed_s"),
                           images=[run_dir / by_cycle[c][plane]["image"] if plane in by_cycle[c] else None
                                   for c in cycles])

    # Position of the moving device over time, every stop in order.
    time = np.array([float(r["elapsed_s"]) for r in rows])
    if kind == "pipette_z_drift_":
        series = [("Pipette (up from start)", np.array([float(r["pipette_up_um"]) for r in rows]), "tab:red")]
        scale = float(info.get("scope_units_per_um") or 1.0)
        scope = np.array([float(r["scope_encoder"]) for r in rows])
        series.append(("Microscope (up from start)",
                       (scope - float(info.get("scope_start", scope[0])))
                       * float(info.get("scope_up_direction", -1)) / scale, "tab:blue"))
        ylabel = "Position (um)"
        lift = info.get("lift_um")
        dip = info.get("dip_um")
        titles = {"pipette_focus": "Pipette at focus",
                  "pipette_focus_from_above": "Pipette at focus (from above)",
                  "pipette_focus_from_below": "Pipette at focus (from below)",
                  "pipette_lifted": f"Pipette lifted ({lift:g} um)" if lift is not None else "Pipette lifted",
                  "pipette_lowered": f"Pipette lowered ({dip:g} um)" if dip is not None else "Pipette lowered"}
    else:
        # Old runs record the microscope in controller units only.
        floor = float(info.get("floor_z", float(rows[0]["target"])))
        series = [("Microscope above cell plane",
                   np.array([floor - float(r["encoder_after"]) for r in rows]), "tab:blue")]
        ylabel = "Microscope (controller units)"
        lift = info.get("lift_um")
        drop = info.get("drop_um")
        titles = {"cell_plane": "Cell plane",
                  "cell_plane_from_above": "Cell plane (from above)",
                  "cell_plane_from_below": "Cell plane (from below)",
                  "calibration_height": "Calibration height" + (f" ({lift:+g} units)" if lift is not None else ""),
                  "below_cell_plane": "Below cell plane" + (f" ({drop:+g} units)" if drop is not None else "")}
    positions = dict(time=time, series=series, ylabel=ylabel)

    # Both-directions runs: show the two focus stops, normalized to the same
    # reference (the first from-above image) so the directions compare directly.
    below = [p for p in planes if p.endswith("_from_below")]
    above = [p for p in planes if p.endswith("_from_above")]
    if below and above:
        panels = [above[0], below[0]]
        ref = data[above[0]]["sharpness"]
        ref = ref[np.isfinite(ref)]
        if ref.size and ref[0]:
            for plane in panels:
                data[plane]["norm"] = data[plane]["sharpness"] / ref[0]
        norm_label = "Sharpness / first from-above"
    else:
        panels = planes[:2]
        norm_label = "Sharpness / cycle 0"
    phase2 = sorted({int(r["cycle"]) for r in rows if str(r.get("phase", "")).strip() == "2"})
    return dict(cycles=cycles, planes=planes, data=data, positions=positions, panels=panels,
                norm_label=norm_label, phase2=phase2, titles={p: titles.get(p, p) for p in planes})


def build_cycle_figure(run_dir, run, heading):
    cycles, planes, data, titles = run["cycles"], run["planes"], run["data"], run["titles"]
    fig = plt.figure(figsize=(12, 10))
    fig.suptitle(f"{heading}: {run_dir.name}")
    grid = fig.add_gridspec(3, 2, height_ratios=(3, 1.6, 1.6), left=0.07, right=0.95, top=0.9,
                            bottom=0.12, hspace=0.45, wspace=0.08)
    panels = run["panels"]
    blank = blank_for([p for plane in planes for p in data[plane]["images"]])
    image_axes, image_artists = {}, {}
    for col, plane in enumerate(panels):
        ax = fig.add_subplot(grid[0, col])
        ax.set_axis_off()
        image_axes[plane] = ax
        image_artists[plane] = ax.imshow(blank, cmap="gray", vmin=0, vmax=1)

    ax_s = fig.add_subplot(grid[1, :])
    for color, plane in zip(PLANE_COLORS, planes):
        ax_s.plot(cycles, data[plane]["norm"], "o-", ms=3, color=color, label=f"{titles[plane]} sharpness")
    ax_s.axhline(1.0, color="0.6", lw=0.8, ls=":")
    if run["phase2"]:
        ax_s.axvspan(run["phase2"][0] - 0.5, run["phase2"][-1] + 0.5, color="0.9", zorder=0,
                     label="both directions")
    ax_s.set_xlabel("Cycle")
    ax_s.set_ylabel(run["norm_label"])
    ax_s.legend(loc="best", fontsize=8)
    marker = ax_s.axvline(cycles[0], color="k", lw=1)

    ax_p = fig.add_subplot(grid[2, :])
    pos = run["positions"]
    for label, values, color in pos["series"]:
        ax_p.plot(pos["time"], values, ".-", ms=4, lw=0.8, color=color, label=label)
    ax_p.set_xlabel("Time (s)")
    ax_p.set_ylabel(pos["ylabel"])
    ax_p.ticklabel_format(axis="y", useOffset=False)
    ax_p.legend(loc="best", fontsize=8)
    time_marker = ax_p.axvline(pos["time"][0], color="k", lw=1)

    def show(index):
        cycle = cycles[index]
        for plane in panels:
            img = load_image(data[plane]["images"][index])
            image_artists[plane].set_data(img if img is not None else blank)
            s = data[plane]["norm"][index]
            text = "missing" if not np.isfinite(s) else f"sharpness {s:.3f}x"
            image_axes[plane].set_title(f"{titles[plane]}  cycle {cycle}\n{text}", fontsize=10)
        marker.set_xdata([cycle, cycle])
        t = data[panels[0]]["time"][index]
        if np.isfinite(t):
            time_marker.set_xdata([t, t])

    return fig, show, len(cycles), ax_s, cycles, "Cycle"


# ---- Follow Stage Z runs ----------------------------------------------------------

def load_follow_run(run_dir):
    rows, info = read_rows(run_dir, "follow_stage_z.csv")
    col = lambda name: np.array([float(r[name]) for r in rows])
    if "scope_up_um" in rows[0]:
        scope_up, pipette_up = col("scope_up_um"), col("pipette_up_um")
        labels = [r["label"] for r in rows]
    else:
        # First version (large sweeps, microscope units taken as um): rebuild the offsets.
        scope = col("scope_encoder")
        pipette = col("pipette_encoder_z")
        scope_up = -(scope - scope[0])
        pipette_up = pipette - pipette[0]
        labels = [r.get("leg", "") for r in rows]
    sharp = col("sharpness")
    return dict(step=col("step").astype(int), label=labels, sharpness=sharp, norm=normalized(sharp),
                time=col("elapsed_s"), scope_up=scope_up, pipette_up=pipette_up,
                images=[run_dir / r["image"] for r in rows])


def build_follow_figure(run_dir, data, heading="Follow Stage Z"):
    fig = plt.figure(figsize=(12, 10))
    fig.suptitle(f"{heading}: {run_dir.name}")
    grid = fig.add_gridspec(3, 1, height_ratios=(3, 1.6, 1.6), left=0.08, right=0.95, top=0.9,
                            bottom=0.12, hspace=0.45)
    ax_img = fig.add_subplot(grid[0])
    ax_img.set_axis_off()
    blank = blank_for(data["images"])
    image_artist = ax_img.imshow(blank, cmap="gray", vmin=0, vmax=1)

    steps = data["step"]
    ax_s = fig.add_subplot(grid[1])
    ax_s.plot(steps, data["norm"], "o-", ms=3, color="tab:green", label="sharpness")
    ax_s.axhline(1.0, color="0.6", lw=0.8, ls=":")
    ax_s.set_xlabel("Step")
    ax_s.set_ylabel("Sharpness / start")
    ax_s.legend(loc="best", fontsize=8)
    marker = ax_s.axvline(steps[0], color="k", lw=1)

    ax_p = fig.add_subplot(grid[2])
    ax_p.plot(data["time"], data["scope_up"], "o-", ms=3, lw=0.8, color="tab:blue",
              label="Microscope focal plane")
    ax_p.plot(data["time"], data["pipette_up"], "x--", ms=5, lw=0.8, color="tab:red", label="Pipette")
    ax_p.axhline(0, color="0.6", lw=0.8, ls=":")
    ax_p.set_xlabel("Time (s)")
    ax_p.set_ylabel("Up from start (um)")
    ax_p.legend(loc="best", fontsize=8)
    time_marker = ax_p.axvline(data["time"][0], color="k", lw=1)

    def show(index):
        img = load_image(data["images"][index])
        image_artist.set_data(img if img is not None else blank)
        ax_img.set_title(
            f"step {steps[index]} ({data['label'][index]}): microscope {data['scope_up'][index]:+.1f} um, "
            f"pipette {data['pipette_up'][index]:+.1f} um\nsharpness {data['norm'][index]:.3f}x", fontsize=10)
        marker.set_xdata([steps[index], steps[index]])
        time_marker.set_xdata([data["time"][index]] * 2)

    return fig, show, len(steps), ax_s, steps, "Step"


# ---- Test Z-Backlash runs ---------------------------------------------------------

def load_backlash_run(run_dir):
    rows, info = read_rows(run_dir, "z_backlash.csv")
    scans = {"up": [], "down": []}
    for row in rows:
        scans[row["scan"]].append((float(row["position_um"]), float(row["sharpness"]),
                                   run_dir / row["image"]))
    up, down = scans["up"], scans["down"]
    if not up:
        sys.exit(f"{run_dir} has no up-scan rows")
    positions = sorted({p for p, _, _ in up + down})
    step = float(info.get("step_um") or (np.min(np.diff(positions)) if len(positions) > 1 else 1.0))
    # Normalize everything to the up scan's cell-plane (0 um) image, or its first image.
    ref = next((s for p, s, _ in up if abs(p) < 1e-6), up[0][1]) or 1.0
    pack = lambda scan: dict(pos=np.array([p for p, _, _ in scan]),
                             norm=np.array([s / ref for _, s, _ in scan]),
                             images=[img for _, _, img in scan])
    return dict(up=pack(up), down=pack(down), step=step,
                range=float(info.get("range_um") or max(abs(p) for p in positions)))


def _lookup(scan, position, step):
    """Index of the scan stop at position (within a quarter step), or None."""
    if not len(scan["pos"]):
        return None
    i = int(np.argmin(np.abs(scan["pos"] - position)))
    return i if abs(scan["pos"][i] - position) < step / 4 else None


def build_backlash_figure(run_dir, run, heading="Z backlash"):
    up, down, step = run["up"], run["down"], run["step"]
    fig = plt.figure(figsize=(12, 11))
    fig.suptitle(f"{heading}: {run_dir.name}")
    grid = fig.add_gridspec(3, 2, height_ratios=(3, 1.6, 1.4), left=0.07, right=0.95, top=0.9,
                            bottom=0.17, hspace=0.5, wspace=0.08)
    blank = blank_for(up["images"] + down["images"])
    ax_up, ax_down = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])
    for ax in (ax_up, ax_down):
        ax.set_axis_off()
    art_up = ax_up.imshow(blank, cmap="gray", vmin=0, vmax=1)
    art_down = ax_down.imshow(blank, cmap="gray", vmin=0, vmax=1)

    # Sharpness vs position: up scan, down scan as recorded, and down scan shifted by -offset.
    ax_s = fig.add_subplot(grid[1, :])
    ax_s.plot(up["pos"], up["norm"], "o-", ms=4, color="tab:blue", label="Up scan")
    ax_s.plot(down["pos"], down["norm"], "o-", ms=3, color="tab:orange", alpha=0.3,
              label="Down scan (as recorded)")
    shifted, = ax_s.plot(down["pos"], down["norm"], "s--", ms=4, color="tab:orange",
                         label="Down scan shifted by -offset")
    ax_s.axhline(1.0, color="0.6", lw=0.8, ls=":")
    ax_s.set_xlabel("Position from cell plane (um, negative = up)")
    ax_s.set_ylabel("Sharpness / up scan at 0 um")
    ax_s.legend(loc="best", fontsize=8)
    marker_up = ax_s.axvline(up["pos"][0], color="tab:blue", lw=1)
    marker_down = ax_s.axvline(up["pos"][0], color="tab:orange", lw=1, ls="--")

    # Alignment score per offset: mean |log(down/up)| over positions both scans imaged.
    n_off = int(round(run["range"] / step))
    offsets = np.arange(-n_off, n_off + 1) * step
    scores = []
    for offset in offsets:
        ratios = [down["norm"][j] / u for p, u in zip(up["pos"], up["norm"])
                  if (j := _lookup(down, p + offset, step)) is not None and u > 0 and down["norm"][j] > 0]
        scores.append(np.mean(np.abs(np.log(ratios))) if len(ratios) >= 3 else np.nan)
    scores = np.array(scores)
    ax_a = fig.add_subplot(grid[2, :])
    ax_a.plot(offsets, scores, "o-", ms=3, color="tab:green")
    ax_a.set_xlabel("Offset: down-scan position - up-scan position (um)")
    ax_a.set_ylabel("Mismatch\nmean |log(down/up)|")
    if np.isfinite(scores).any():
        best = offsets[np.nanargmin(scores)]
        ax_a.axvline(best, color="tab:green", lw=0.8, ls=":")
        ax_a.set_title(f"best offset ~ {best:+g} um (lowest mismatch)", fontsize=9)
    marker_off = ax_a.axvline(0, color="k", lw=1)

    state = dict(index=0, offset=0.0)
    offset_slider = Slider(fig.add_axes((0.15, 0.08, 0.6, 0.03)), "Offset (um)", offsets[0], offsets[-1],
                           valinit=0.0, valstep=step)

    def show(index):
        state["index"] = index
        offset = state["offset"]
        p, u = up["pos"][index], up["norm"][index]
        img = load_image(up["images"][index])
        art_up.set_data(img if img is not None else blank)
        ax_up.set_title(f"Up scan at {p:+g} um\nsharpness {u:.3f}x", fontsize=10)
        q = p + offset
        j = _lookup(down, q, step)
        if j is None:
            art_down.set_data(blank)
            ax_down.set_title(f"Down scan at {q:+g} um\nno image", fontsize=10)
        else:
            img = load_image(down["images"][j])
            art_down.set_data(img if img is not None else blank)
            d = down["norm"][j]
            ax_down.set_title(f"Down scan at {q:+g} um (offset {offset:+g})\n"
                              f"sharpness {d:.3f}x, down/up {d / u if u else np.nan:.3f}", fontsize=10)
        shifted.set_xdata(down["pos"] - offset)
        marker_up.set_xdata([p, p])
        marker_down.set_xdata([q, q])
        marker_off.set_xdata([offset, offset])

    def on_offset(value):
        state["offset"] = float(value)
        show(state["index"])
        fig.canvas.draw_idle()

    def on_key(event):
        if event.key == "up":
            offset_slider.set_val(min(offsets[-1], state["offset"] + step))
        elif event.key == "down":
            offset_slider.set_val(max(offsets[0], state["offset"] - step))

    offset_slider.on_changed(on_offset)
    fig.canvas.mpl_connect("key_press_event", on_key)
    fig._offset_slider = offset_slider  # keep the widget alive
    return fig, show, len(up["pos"]), ax_s, up["pos"], "Up-scan stop"


# ---- shared display ---------------------------------------------------------------

def interactive(fig, show, n, click_axis, xvalues, slider_label):
    slider = Slider(fig.add_axes((0.15, 0.03, 0.6, 0.03)), slider_label, 0, n - 1, valinit=0, valstep=1)
    play_button = Button(fig.add_axes((0.8, 0.02, 0.08, 0.05)), "Play")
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
        if event.inaxes is click_axis and event.xdata is not None:
            slider.set_val(int(np.argmin(np.abs(np.asarray(xvalues) - event.xdata))))

    slider.on_changed(on_slide)
    play_button.on_clicked(toggle)
    fig.canvas.mpl_connect("key_press_event", on_key)
    fig.canvas.mpl_connect("button_press_event", on_click)
    timer = fig.canvas.new_timer(interval=400)
    timer.add_callback(tick, None)
    timer.start()
    show(0)
    plt.show()


def save_outputs(run_dir, fig, show, n):
    show(n - 1)
    fig.savefig(run_dir / "sharpness.png", dpi=120)
    animation = FuncAnimation(fig, lambda i: show(i), frames=n, interval=400)
    animation.save(run_dir / "timelapse.gif", writer=PillowWriter(fps=2.5))
    plt.close(fig)
    print(f"Saved {run_dir / 'sharpness.png'} and {run_dir / 'timelapse.gif'}")


def run_kind(run_dir):
    for prefix, csv_name in RUN_TYPES.items():
        if (run_dir / csv_name).is_file():
            return prefix
    sys.exit(f"{run_dir} has none of {', '.join(RUN_TYPES.values())}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_folder", nargs="?",
                        help="z_stage_test_*, pipette_z_drift_*, follow_stage_z_* or z_backlash_* folder (default: newest)")
    parser.add_argument("--save", action="store_true", help="write sharpness.png and timelapse.gif")
    args = parser.parse_args()
    run_dir = Path(args.run_folder) if args.run_folder else newest_run(DEFAULT_SEARCH)
    kind = run_kind(run_dir)
    if kind == "follow_stage_z_":
        data = load_follow_run(run_dir)
        print(f"{run_dir}: Follow Stage Z, {len(data['step'])} stops")
        fig, show, n, click_axis, xvalues, label = build_follow_figure(run_dir, data)
    elif kind == "z_backlash_":
        run = load_backlash_run(run_dir)
        print(f"{run_dir}: Z backlash, {len(run['up']['pos'])} up + {len(run['down']['pos'])} down stops")
        fig, show, n, click_axis, xvalues, label = build_backlash_figure(run_dir, run)
    else:
        run = load_cycle_run(run_dir, kind)
        heading = "Z-stage drift" if kind == "z_stage_test_" else "Pipette Z drift"
        print(f"{run_dir}: {heading}, {len(run['cycles'])} cycles")
        fig, show, n, click_axis, xvalues, label = build_cycle_figure(run_dir, run, heading)
    if args.save:
        save_outputs(run_dir, fig, show, n)
    else:
        interactive(fig, show, n, click_axis, xvalues, label)


if __name__ == "__main__":
    main()
