# plouf: camera paths through SPH simulations, rendered with shamrock
# Copyright (c) 2026 the plouf authors
# SPDX-License-Identifier: CECILL-2.1
# plouf is licensed under the CeCILL 2.1 License, see LICENSE for more information

"""
Render all the frames of a plouf camera path with shamrock (or plouf's native renderer
when shamrock is not installed, see --engine).

    ./plouf render campath.json --out frames/ [--frames 0:300] [--scale 0.5] [--mp4 movie.mp4]

Frames are written as frame_%05d.png. Use --frames to split a long movie between
several jobs / GPUs (--sycl), and --skip-existing to resume an interrupted render.

--stereo [angle]: flat-screen stereo pair (eyes seen angle degrees apart from the target,
default 4): frame i of the path is written as frame 2i (left eye) and 2i+1 (right eye).
--frames still counts path frames.
"""

import argparse
import os
import subprocess
import sys
import time

from .data.quantities import dims_of
from .data.readers import READERS, get_reader, resolve_format
from .data.units import migrate_quantity_ranges, time_label
from .path.track import build_target
from .path.track.sinks import SinkTracks
from .path.camera import stereo_eyes
from .path.campath import CameraPath, layer_looks
from .render.compose import save_png
from .render.frame import FrameRenderer
from .render.stars import star_exposure
from .scenes import ENGINES, make_scene


def main():
    ap = argparse.ArgumentParser(prog="plouf render", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", help="camera path JSON written by the editor")
    ap.add_argument("--out", default=None, help="output directory (default: <path>_frames)")
    ap.add_argument("--frames", default=None, help="frame range a:b (python slice, b excluded)")
    ap.add_argument("--scale", type=float, default=1.0, help="resolution scale, e.g. 0.5 for a draft")
    ap.add_argument("--sycl", default="0:0", help="shamrock sycl config")
    ap.add_argument("--engine", choices=ENGINES, default="auto",
                    help="renderer: shamrock, native (plouf's own, no shamrock needed), auto: shamrock if installed")  # fmt: skip
    ap.add_argument("--mp4", default=None, help="encode the frames into this movie with ffmpeg at the end")
    ap.add_argument("--crf", type=int, default=18, help="x264 quality for --mp4 (lower is better)")
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--format", choices=list(READERS), default=None,
                    help="dump format (default: the path's, else detected from the dumps)")  # fmt: skip
    ap.add_argument("--stereo", type=float, nargs="?", const=4.0, default=None, metavar="ANGLE",
                    help="stereo pair, eyes ANGLE degrees apart seen from the target (default 4): even files left, odd right")  # fmt: skip
    args = ap.parse_args()
    if args.stereo is not None and args.mp4:
        sys.exit("ERROR: --mp4 is not available with --stereo (the files alternate left / right eyes)")

    path = CameraPath.load(args.path)
    if not path.keyframes:
        sys.exit("ERROR: the camera path has no keyframe")
    if not path.dumps:
        sys.exit("ERROR: the camera path has no simulation dump")
    out = args.out or os.path.splitext(args.path)[0] + "_frames"
    os.makedirs(out, exist_ok=True)

    nx = int(round(path.resolution[0] * args.scale / 2)) * 2  # even sizes for yuv420p
    ny = int(round(path.resolution[1] * args.scale / 2)) * 2
    n = path.n_frames
    a, b = 0, n
    if args.frames:
        sa, sb = args.frames.split(":")
        a = int(sa) if sa else 0
        b = min(int(sb), n) if sb else n
    frames = range(a, b)

    fmt = resolve_format(args.format or path.format, path.dumps)
    if path.legacy_quantities:  # an old file: its quantities' ranges to cgs, once their dimensions are known
        reader = get_reader(fmt, path.dumps[0])
        dump = reader.open(path.dumps[0])
        main = reader.gas_layer(dump).name
        migrate_quantity_ranges(path, lambda n, q: dims_of(dump[main if n == "gas" else n], q) if (n == "gas" or n in dump) else None)
    scene = make_scene(args.engine, args.sycl, fmt)
    print(f"renderer: {scene.name}", flush=True)
    renderer = FrameRenderer(scene)
    # sink trajectories: cameras following a sink, sinks drawn between dumps
    t0 = time.perf_counter()
    tracks = SinkTracks.build(path.dumps, fmt=fmt)
    path.set_tracks(tracks)
    renderer.tracks = tracks
    print(f"sink tracks: {tracks.nsink} sinks in {tracks.ndump} dumps ({time.perf_counter() - t0:.1f} s)", flush=True)
    for key, target in path.used_targets().items():  # particles and groups the keys follow
        t0 = time.perf_counter()
        tr = build_target(path.dumps, target, fmt=fmt)
        path.set_target_track(key, tr)
        print(f"{key}: {tr.describe(target['dump'])} ({time.perf_counter() - t0:.1f} s)", flush=True)
    stereo = "" if args.stereo is None else f", stereo {args.stereo:g}° (files {2 * a}..{2 * b - 1}, even left, odd right)"
    print(f"rendering frames {a}..{b - 1} of {n} at {nx}x{ny} into {out}{stereo}", flush=True)

    t_start = time.perf_counter()
    for k, i in enumerate(frames):
        if args.stereo is None:
            fnames = [os.path.join(out, f"frame_{i:05d}.png")]
        else:
            fnames = [os.path.join(out, f"frame_{j:05d}.png") for j in (2 * i, 2 * i + 1)]
        if args.skip_existing and all(os.path.exists(f) for f in fnames):
            continue
        t0 = time.perf_counter()
        st = path.evaluate(path.frame_time(i))
        if scene.load(path.dump_path(st), fmt, [name for name, _ in layer_looks(path.look)]):
            print(f"loaded {scene.path} ({time_label(scene.time, scene.code_units, path.look.get('units'), 3)}, {scene.load_time:.1f} s)", flush=True)
        timings = {}
        exposure = star_exposure(path, path.frame_time(i), renderer.starlight, nx, ny)  # of the mono camera: same for both eyes
        cams = [st] if args.stereo is None else stereo_eyes(st, args.stereo, nx, ny)
        for cam, fname in zip(cams, fnames):
            if args.skip_existing and os.path.exists(fname):
                continue
            img = renderer.render(cam, nx, ny, path.look, timings, exposure)
            save_png(img, fname)
        dt = time.perf_counter() - t0
        el = time.perf_counter() - t_start
        eta = el / (k + 1) * (len(frames) - k - 1)
        print(
            f"PROGRESS {k + 1}/{len(frames)} frame {i} in {dt:.1f} s "
            f"(gas {timings.get('gas', 0):.1f} s, stars {timings.get('stars', 0):.1f} s), ETA {eta / 60:.1f} min",
            flush=True,
        )

    if args.mp4:
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-framerate", f"{path.fps:g}",
            "-start_number", str(a),
            "-i", os.path.join(out, "frame_%05d.png"),
            "-frames:v", str(len(frames)),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(args.crf),
            args.mp4,
        ]  # fmt: skip
        print("ffmpeg: " + " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)
    print(f"DONE {len(frames)} frames in {(time.perf_counter() - t_start) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
