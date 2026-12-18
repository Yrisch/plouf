# plouf: camera paths through SPH simulations, rendered with shamrock
# Copyright (c) 2026 the plouf authors
# SPDX-License-Identifier: CECILL-2.1
# plouf is licensed under the CeCILL 2.1 License, see LICENSE for more information

"""
Scenes: one simulation dump loaded and rendered as column densities. What a scene is
made of depends on the data paradigm (SPH particles today; AMR cells, moving mesh cells
later) and on the engine that integrates the columns:

    shamrock/<kind>.py   through shamrock (MPI + SYCL), one module per shamrock solver
    native/<kind>.py     plouf's own renderers (numba kernels, kernels/)

The paradigm of a dump comes from its reader (data/readers.py, DumpReader.kind); the
registry SCENES maps (engine, kind) to the scene class. Everything after the scene
(render/: frames, stars, compositing, the render process) only sees this interface:

    name                  the engine ("shamrock" or "native")
    kind                  the paradigm ("sph")
    loaded                a dump is loaded
    load(path, fmt)       load a dump (False if it already is); sets path, time, time_myr,
                          pc_per_unit, msun_per_unit, npart, sinks (alive_sinks)
    gas_sample(n)         (pos float32 (n, 3) [code units], weight [Msun/pc^2 per particle
                          per code area]): a random sample for the editor's first proxy
    meta()                dict of the above, for the GUI
    column(state, nx, ny, check)               column density [Msun/pc^2], (ny, nx), top
                                               row first, lens shift honoured (camera.project)
    column_to_points(origin, pts, state, check)  gas column [Msun/pc^2] between the camera
                                               and each point (star extinction)

check: called between steps; it raises Cancelled to drop the render (render/server.py).
"""

import importlib

import numpy as np

from ..data.readers import get_reader

ENGINES = ("auto", "shamrock", "native")

SCENES = {  # (engine, kind) -> (module in this package, class)
    ("shamrock", "sph"): ("shamrock.sph", "ShamrockSPHScene"),
    ("native", "sph"): ("native.sph", "NativeSPHScene"),
}


class Cancelled(Exception):
    """A render dropped on the way: the view it was for changed (see render/server.py)."""


def scene_class(engine, kind):
    mod, cls = SCENES[(engine, kind)]
    return getattr(importlib.import_module(f".{mod}", __name__), cls)


def make_scene(engine="auto", sycl_cfg="0:0", fmt=None):
    """
    The scene for dumps of format fmt (default phantom) with an engine: "shamrock",
    "native", or "auto": shamrock when it imports and has a solver for the paradigm,
    native otherwise.
    """
    if engine not in ENGINES:
        raise ValueError(f"unknown engine {engine!r} (known: {', '.join(ENGINES)})")
    kind = get_reader(fmt).kind
    if engine in ("auto", "shamrock"):
        if ("shamrock", kind) in SCENES:
            from . import shamrock

            try:
                shamrock.init_shamrock(sycl_cfg)
            except ImportError:
                if engine == "shamrock":
                    raise
            else:
                return scene_class("shamrock", kind)(fmt)
        elif engine == "shamrock":
            raise ValueError(f"shamrock cannot render {kind} data in plouf yet")
    if ("native", kind) not in SCENES:
        raise ValueError(f"no native renderer for {kind} data")
    return scene_class("native", kind)(fmt)


def alive_sinks(s, msun_per_unit):
    """The alive sinks of a reader's read_sinks() result: {"id", "pos", "mass" [Msun], "racc" [code units]}."""
    m = np.asarray(s["mass"], dtype=float)
    alive = m > 0
    return {
        "id": np.flatnonzero(alive),  # index in the dump sink arrays, stable across dumps
        "pos": np.asarray(s["pos"], dtype=float)[alive],
        "mass": m[alive] * msun_per_unit,
        "racc": np.asarray(s["racc"], dtype=float)[alive],
    }


def scene_meta(scene):
    """The meta() dict shared by the scenes."""
    return {
        "path": scene.path,
        "time": scene.time,
        "time_myr": scene.time_myr,
        "pc_per_unit": scene.pc_per_unit,
        "msun_per_unit": scene.msun_per_unit,
        "npart": scene.npart,
        "load_time": scene.load_time,
        "engine": scene.name,
        "kind": scene.kind,
    }
