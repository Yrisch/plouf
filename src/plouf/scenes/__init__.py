# plouf: camera paths through SPH simulations, rendered with shamrock
# Copyright (c) 2026 the plouf authors
# SPDX-License-Identifier: CECILL-2.1
# plouf is licensed under the CeCILL 2.1 License, see LICENSE for more information

"""
Scenes: one simulation dump loaded and rendered as column densities. What a scene is
made of depends on the data paradigm (SPH particles, AMR cells; moving mesh cells
later) and on the engine that integrates the columns:

    shamrock/<kind>.py   through shamrock (MPI + SYCL), one module per shamrock solver
    native/<kind>.py     plouf's own renderers (numba kernels, kernels/)

A scene renders one layer of a dump (data/model.py); the paradigm is the layer's kind,
and the registry SCENES maps (engine, kind) to the scene class. LayerScenes holds the
scenes of the layers drawn, the gas layer's being the main one (time, units, sinks, star
extinction). Everything after the scenes (render/: frames, stars, compositing, the
render process) only sees this interface:

    name                  the engine ("shamrock" or "native")
    kind                  the paradigm ("sph", "particles", "amr")
    main_only             True if it can only render the main (gas) layer (shamrock's loader)
    loaded                a dump is loaded
    load(path, fmt, layer)  load a layer of a dump (layer None: the main one; False if it already
                          is); sets path, time, time_myr, code_units ({"udist", "umass",
                          "utime"} in cgs), pc_per_unit, msun_per_unit, npart, sinks (alive_sinks)
    gas_sample(n)         (pos float32 (n, 3) [code units], weight [code mass per point, or one each]):
                          a random sample for the editor's first proxy
    meta()                dict of the above, for the GUI
    column(state, nx, ny, check)               column density [code units], (ny, nx), top
                                               row first, lens shift honoured (camera.project)
    plane_cgs(layer, quantity, slice)          cgs value of the code unit of what column draws
                                               (the colour ranges are in cgs: data/units.py)
    display(layer, quantity, units, slice)     (unit label, cgs value of the display unit) of it
    column_to_points(origin, pts, state, check)  gas column [Msun/pc^2] between the camera
                                               and each point (star extinction)
    quantities, slices, orthographic           True if column also draws a layer's quantities, slice
                                               cameras, orthographic cameras (missing: left to native)

check: called between steps; it raises Cancelled to drop the render (render/server.py).
"""

import importlib

import numpy as np

from ..constants import MAIN_LAYER
from ..data.quantities import display, plane_cgs
from ..data.readers import get_reader

ENGINES = ("auto", "shamrock", "native")

SCENES = {  # (engine, kind) -> (module in this package, class)
    ("shamrock", "sph"): ("shamrock.sph", "ShamrockSPHScene"),
    ("native", "sph"): ("native.sph", "NativeSPHScene"),
    ("native", "particles"): ("native.sph", "NativeParticlesScene"),
    ("native", "amr"): ("native.amr", "NativeAMRScene"),
}


class Cancelled(Exception):
    """A render dropped on the way: the view it was for changed (see render/server.py)."""


def scene_class(engine, kind):
    mod, cls = SCENES[(engine, kind)]
    return getattr(importlib.import_module(f".{mod}", __name__), cls)


def drawable_kinds():
    """The layer kinds some engine can render as columns (the layers the GUI offers to draw)."""
    return {kind for _, kind in SCENES}


def resolve_engine(engine="auto", sycl_cfg="0:0"):
    """
    "shamrock" or "native" for an engine option: "auto" is shamrock when it imports,
    native otherwise; "shamrock" raises ImportError when it does not.
    """
    if engine not in ENGINES:
        raise ValueError(f"unknown engine {engine!r} (known: {', '.join(ENGINES)})")
    if engine in ("auto", "shamrock"):
        from . import shamrock

        try:
            shamrock.init_shamrock(sycl_cfg)
            return "shamrock"
        except ImportError:
            if engine == "shamrock":
                raise
    return "native"


def make_scene(engine="auto", sycl_cfg="0:0", fmt=None):
    """The scenes of the layers of the dumps (LayerScenes), with an engine (resolve_engine)."""
    return LayerScenes(resolve_engine(engine, sycl_cfg), fmt)


class LayerScenes:
    """
    The scenes of the layers of one dump, created when a layer is first drawn, each with
    the engine for its kind: the chosen one if it has a scene for the kind (and, for an
    engine that only renders the gas, if the layer is the gas), else the native one.
    Gives the main (gas) layer's scene interface (time, units, sinks, column, ...) and
    column(..., layer=name) for the others.
    """

    def __init__(self, engine="native", fmt=None):
        self.name = engine  # the engine asked for (the main scene's when it can)
        self.fmt = fmt
        self.scenes = {}  # layer name -> scene
        self.main = None  # name of the main (gas) layer of the loaded dump (the looks call it MAIN_LAYER)
        self.structure = (None, None)  # (path, data.model.Dump) of the last dump opened

    def _open(self, path, fmt):
        if self.structure[0] != path:
            dump = get_reader(fmt or self.fmt, path).open(path)
            if dump.main is None:
                raise ValueError(f"{path}: no matter plouf can draw (layers: {', '.join(f'{n} ({lay.kind})' for n, lay in dump.layers.items())})")
            self.structure = (path, dump)
        return self.structure[1]

    def _name(self, layer):
        """The dump's name of a layer as the looks name it (None: the main one)."""
        return self.main if layer in (None, MAIN_LAYER) else layer

    def _scene(self, name, kind, main):
        sc = self.scenes.get(name)
        if sc is not None and sc.kind == kind:
            return sc
        engine = self.name
        if (engine, kind) not in SCENES or (scene_class(engine, kind).main_only and not main):
            engine = "native"
        if (engine, kind) not in SCENES:
            raise ValueError(f"no renderer for layer {name!r} ({kind} data)")
        sc = self.scenes[name] = scene_class(engine, kind)(self.fmt)
        return sc

    def load(self, path, fmt=None, layers=()):
        """
        Load the main (gas) layer of a dump, and these other layers (names; those the dump
        does not have are left out). True if the main layer was loaded now.
        """
        dump = self._open(path, fmt)
        self.main = main = dump.main.name
        changed = self._scene(main, dump[main].kind, True).load(path, fmt or self.fmt, main)
        for name in layers:
            if name not in (main, MAIN_LAYER) and name in dump:
                self._scene(name, dump[name].kind, False).load(path, fmt or self.fmt, name)
        return changed

    @property
    def main_scene(self):
        return self.scenes.get(self.main)

    def has(self, layer):
        """The layer is loaded for the current dump (can be drawn)."""
        sc = self.scenes.get(self._name(layer))
        return sc is not None and sc.loaded and sc.path == self.path

    @property
    def loaded(self):
        sc = self.main_scene
        return sc is not None and sc.loaded

    @property
    def kind(self):
        sc = self.main_scene
        return sc.kind if sc is not None else None

    def column(self, state, nx, ny, check=None, layer=None, quantity=None):
        """
        The column density of a layer (None: the main one) [M☉/pc²], or one of its
        quantities averaged along the rays (data/quantities.py); with a slice camera, the
        density [g/cm³] or the quantity on its plane. An engine that only draws columns
        leaves quantities, slices and orthographic cameras to a native scene of the layer.
        """
        name = self._name(layer)
        sc = self.scenes[name]
        if (quantity is not None and not getattr(sc, "quantities", False)) or not self._draws(sc, state):
            sc = self._quantity_scene(name)
        return sc.column(state, nx, ny, check) if quantity is None else sc.column(state, nx, ny, check, quantity=quantity)

    @staticmethod
    def _draws(sc, state):
        """True if a scene can draw what this camera sees (a scene without the attribute: columns in perspective only)."""
        return (not state.slice or getattr(sc, "slices", False)) and (not state.ortho or getattr(sc, "orthographic", False))

    def column_to_points(self, origin, pts, state=None, check=None):
        """Gas column in front of points (the main scene's, or a native one's if it cannot draw this camera)."""
        sc = self.main_scene
        if state is not None and state.ortho and not getattr(sc, "orthographic", False):
            sc = self._quantity_scene(self.main)
        return sc.column_to_points(origin, pts, state=state, check=check)

    def plane_cgs(self, layer=None, quantity=None, slice=False):
        """cgs value of the unit of a layer's map from column() (code units, data/quantities.py)."""
        dump = self.structure[1]
        return plane_cgs(dump[self._name(layer)], quantity, dump.units, slice)

    def display(self, layer=None, quantity=None, units=None, slice=False):
        """(unit label, cgs value of the display unit) of a layer's map from column() (data/quantities.py)."""
        dump = self.structure[1]
        return display(dump[self._name(layer)], quantity, units, dump.units, slice)

    def _quantity_scene(self, name):
        """A native scene of the layer, for its quantities, slices and orthographic views (the layer's own engine draws columns in perspective only), loaded with the same dump."""
        key = ("quantities", name)
        sc = self.scenes.get(key)
        if sc is None:
            sc = self.scenes[key] = scene_class("native", self.scenes[name].kind)(self.fmt)
        sc.load(self.path, self.fmt, name)
        return sc

    def meta(self):
        m = self.main_scene.meta()
        m["layers"] = {k: {"engine": sc.name, "kind": sc.kind} for k, sc in self.scenes.items() if isinstance(k, str) and sc.path == self.path}
        return m

    def __getattr__(self, key):  # the main scene's attributes: path, time, sinks, column_to_points, ...
        if key.startswith("__") or key in ("scenes", "main", "structure", "name", "fmt"):
            raise AttributeError(key)
        sc = self.__dict__.get("scenes", {}).get(self.__dict__.get("main"))
        if sc is None:
            if key == "path":
                return None
            raise AttributeError(f"{key} (no dump loaded)")
        return getattr(sc, key)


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
        "units": dict(scene.code_units),  # cgs values of the code units (data/units.py)
        "npart": scene.npart,
        "load_time": scene.load_time,
        "engine": scene.name,
        "kind": scene.kind,
    }
