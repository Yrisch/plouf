# plouf: camera paths through SPH simulations, rendered with shamrock
# Copyright (c) 2026 the plouf authors
# SPDX-License-Identifier: CECILL-2.1
# plouf is licensed under the CeCILL 2.1 License, see LICENSE for more information

"""
The editor's render process: server_main is the entry point of a multiprocessing
spawn process (gui/workers.RenderClient) talking over a Pipe. The scene's engine (shamrock:
MPI + SYCL) lives only there, so the GUI never blocks on it.
"""

import os
import time
import traceback

from ..path.track.sinks import SinkTracks
from ..path.camera import CamState
from ..path.campath import layer_looks
from ..scenes import Cancelled, make_scene
from .compose import save_png
from .figure import save_figure
from .frame import FrameRenderer

RENDER_NICE = 10  # the editor's render process runs at a lower priority: the GUI (proxy views) comes first


def server_main(conn, sycl_cfg="0:0", sample_n=400_000, engine="auto", generation=None):
    """
    Message loop of the render process (engine: see scenes.make_scene).

    requests:  {"cmd": "render", "id", "dump", "state", "nx", "ny", "look", "exposure" (optional),
                "format" (optional, the dump format), "gen" (optional),
                "save" (optional): the file to write the frame in (an export), instead of sending it back,
                "figure" (optional, with "save"): write it as a scientific figure with these options (render/figure.py)}
               {"cmd": "tracks", "path"}  (sink tracks cache, see path/track/sinks.py)
               {"cmd": "quit"}
    replies:   {"type": "engine", "name"} once ready (the scene's engine: "shamrock" or "native")
               {"type": "loaded", "meta", "sample", "weight", "sinks" (alive sinks: "id", "pos", "mass" [Msun], "racc")}
               {"type": "frame", "id", "rgb", "info"}  (without the overlays: the editor draws them at the view's resolution)
               {"type": "saved", "id", "file", "info"}  (the export is written)
               {"type": "cancelled", "id"}
               {"type": "status", "msg"} / {"type": "error", "id", "msg"}

    Pending render requests are collapsed: only the most recent one is rendered,
    except the exports ("save").

    generation: a shared multiprocessing.Value the editor increments when the view it
    asked a render for has changed (workers.RenderClient.cancel). A render whose "gen" is older
    is dropped as soon as the renderer checks (between steps, often in the native renderer)
    and answered "cancelled", so it does not compete with the GUI for nothing;
    exports are always finished. The process also runs at a lower priority.
    """
    try:
        os.nice(RENDER_NICE)
    except (AttributeError, OSError):
        pass
    try:
        scene = make_scene(engine, sycl_cfg)
        renderer = FrameRenderer(scene)
    except Exception:
        conn.send({"type": "error", "id": None, "msg": traceback.format_exc()})
        return
    conn.send({"type": "engine", "name": scene.name})
    if scene.name == "shamrock":
        conn.send({"type": "status", "msg": "shamrock ready"})
    elif engine == "auto":
        conn.send({"type": "status", "msg": "shamrock not available: renders with the native renderer"})

    while True:
        msgs = [conn.recv()]
        while conn.poll():
            msgs.append(conn.recv())
        if any(m["cmd"] == "quit" for m in msgs):
            break
        for m in msgs:
            if m["cmd"] == "tracks":
                try:
                    renderer.tracks = SinkTracks.load(m["path"]) if m["path"] else None
                except Exception:
                    conn.send({"type": "error", "id": None, "msg": traceback.format_exc()})
        renders = [m for m in msgs if m["cmd"] == "render"]
        todo = [m for m in renders if m.get("save")]
        latest = [m for m in renders if not m.get("save")]
        if latest:
            todo.append(latest[-1])

        for m in todo:

            def check(m=m):
                if generation is not None and not m.get("save") and generation.value > m.get("gen", 0):
                    raise Cancelled

            try:
                check()
                layers = [name for name, _ in layer_looks(m["look"])]
                if m["dump"] and m["dump"] != scene.path:
                    conn.send({"type": "status", "msg": f"loading {os.path.basename(m['dump'])} ..."})
                if m["dump"] and scene.load(m["dump"], m.get("format"), layers):  # the main (gas) layer was loaded
                    xyz, w = scene.gas_sample(sample_n)
                    conn.send(
                        {"type": "loaded", "meta": scene.meta(), "sample": xyz, "weight": w, "sinks": scene.sinks}
                    )
                if not scene.loaded:
                    raise RuntimeError("no dump loaded")
                state = CamState.from_dict(m["state"])
                timings = {}
                t0 = time.perf_counter()
                rgb = renderer.render(state, m["nx"], m["ny"], m["look"], timings, m.get("exposure"), check=check, overlays=bool(m.get("save")) and m.get("figure") is None)
                timings["total"] = time.perf_counter() - t0
                timings["engine"] = scene.name
                if m.get("save"):
                    if m.get("figure") is not None:
                        save_figure(m["save"], rgb, state, renderer.legend(state, m["look"]), m["figure"])
                    else:
                        save_png(rgb, m["save"])
                    conn.send({"type": "saved", "id": m["id"], "file": m["save"], "info": timings})
                else:
                    conn.send({"type": "frame", "id": m["id"], "rgb": rgb, "info": timings})
            except Cancelled:
                conn.send({"type": "cancelled", "id": m["id"]})
            except Exception:
                conn.send({"type": "error", "id": m.get("id"), "msg": traceback.format_exc()})
