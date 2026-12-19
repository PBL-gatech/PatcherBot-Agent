"""Synthetic data for running Fluor Connection Detection without the rig.

Writes, into experiments/Data/fluor_test/ (or --out):
    fluor_test_movie.tif          16-bit movie, --size x --size px, --fps, --duration s
    HoldingProtocol_fluor_test.csv  holding recording of the same length
                                    (time_s current_A command_V, like EPhysLogger)

--cells somata under a 1-photon haze; the first --driven of them fire a
calcium transient --delay s after each inward PSC in the holding current, the
rest fire on their own. rig_setup/rig_configs/fake_fluor_rig.json replays both
(TiffReplayCamera + FakeDAQ realtime holding, on a shared clock, so they stay
in step): run patch_gui.py, pick "Fake Fluorescence Rig", tick
"Fluor. Connections" and Run Protocols. The driven cells should top the
ranking with a peak lag near --delay.

Usage:
    python experiments/Analysis/Fluorescence/make_fluor_test_data.py [--out DIR] [--duration 20]
"""
import argparse
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out", default=str(REPO_ROOT / "experiments" / "Data" / "fluor_test"))
    p.add_argument("--duration", type=float, default=20.0)
    p.add_argument("--fps", type=float, default=20.0)
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--cells", type=int, default=12)
    p.add_argument("--driven", type=int, default=3)
    p.add_argument("--delay", type=float, default=0.2)
    p.add_argument("--rate", type=int, default=10000, help="holding sample rate (Hz)")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    import tifffile

    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    n_frames, size = int(args.duration * args.fps), args.size
    tf = np.arange(n_frames) / args.fps

    # holding current: inward PSCs on a noisy baseline
    t_e = np.arange(int(args.duration * args.rate)) / args.rate
    psc_times = np.sort(rng.uniform(0.5, args.duration - 1.5, max(int(args.duration * 1.2), 3)))
    current = np.full_like(t_e, -15.0)
    width = int(0.04 * args.rate)
    for ts in psc_times:
        i = np.searchsorted(t_e, ts)
        current[i:i + width] -= 70 * np.exp(-np.arange(min(width, len(t_e) - i)) / (0.004 * args.rate))
    current += rng.normal(0, 3, t_e.size)
    holding_path = out / "HoldingProtocol_fluor_test.csv"
    np.savetxt(holding_path, np.column_stack([t_e, current * 1e-12, np.full_like(t_e, -0.07)]),
               fmt="%.8g", delimiter=" ")

    # movie: somata (sigma ~ size/128) + haze + dark offset + shot noise
    sigma = size / 128.0
    margin = 6 * sigma
    centres = rng.uniform(margin, size - margin, (args.cells, 2))
    activity = []
    for k in range(args.cells):
        times = psc_times + args.delay if k < args.driven else rng.uniform(0.5, args.duration - 1.5, len(psc_times))
        act = np.ones(n_frames)
        for ts in times:
            act += 0.6 * np.where(tf >= ts, np.exp(-(tf - ts) / 0.8), 0)
        activity.append(act)
    yy, xx = np.mgrid[:size, :size].astype(np.float32)
    blobs = [np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma ** 2)) for x, y in centres]
    haze = 250 * np.exp(-((xx - size * 0.4) ** 2 + (yy - size * 0.55) ** 2) / (2 * (size * 0.35) ** 2))
    movie_path = out / "fluor_test_movie.tif"
    with tifffile.TiffWriter(movie_path, bigtiff=True) as tw:
        for i in range(n_frames):
            frame = 100 + haze + sum(300 * b * a[i] for b, a in zip(blobs, activity))
            frame = frame + rng.normal(0, 1, frame.shape) * np.sqrt(np.maximum(frame - 90, 1))
            tw.write(np.clip(frame, 0, 65535).astype(np.uint16), contiguous=True,
                     metadata={"fps": args.fps} if i == 0 else None)
    print(f"Wrote {movie_path} ({n_frames} frames, {size}x{size}) and {holding_path}")
    print(f"Driven cells (x, y, full-res px): {np.round(centres[:args.driven], 1).tolist()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
