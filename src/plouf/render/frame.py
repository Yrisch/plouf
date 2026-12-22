# plouf: camera paths through SPH simulations, rendered with shamrock
# Copyright (c) 2026 the plouf authors
# SPDX-License-Identifier: CECILL-2.1
# plouf is licensed under the CeCILL 2.1 License, see LICENSE for more information

"""
A full frame from the scenes of a dump: the column of each layer drawn (look["layers"],
each by its scene's engine), sinks split by the look, star layer, exact compositing
(render/compose.py, layers blended there). Real renders only: full precision,
never through the instant views' helpers (render/proxy.py).
"""

import time

import numpy as np

from ..path.track.sinks import split_sinks
from ..path.camera import ZNEAR, project
from ..path.campath import layer_looks
from .compose import compose, sinks_in_slice
from .legend import make_legend
from .stars import StarLight


class FrameRenderer:
    """
    Full frame (layers + cores + stars + overlays) from the scenes of a dump (scenes.LayerScenes,
    or a single scene: then the gas only), shared by the render process and the batch renderer.
    """

    def __init__(self, scene, tracks=None):
        self.scene = scene
        self.starlight = StarLight()
        self._lum_cache = (None, None)
        self.tracks = tracks  # track.sinks.SinkTracks: sinks drawn at their position between dumps

    def sinks_at(self, dump, look=None):
        """
        Sinks of the loaded dump to draw with this look (track.sinks.split_sinks), moved to
        their smooth position at a fractional dump.
        """
        raw = self.scene.sinks
        tr = self.tracks
        if tr is not None and abs(dump - round(dump)) > 1e-6:
            raw = dict(raw)
            ids = raw["id"]
            ok = ids < tr.nsink
            pos = raw["pos"].copy()
            if ok.any():
                pos[ok] = tr.positions_at(ids[ok], dump)
            raw["pos"] = pos
        return split_sinks(**raw, pc_per_unit=self.scene.pc_per_unit, look=look)

    def star_lum(self, star_mass):
        key = (self.scene.path, star_mass.tobytes())
        if self._lum_cache[0] != key:
            self._lum_cache = (key, self.starlight.luminosities(star_mass)[0])
        return self._lum_cache[1]

    def legend(self, state, look):
        """What is written beside the picture of a camera (render/legend.py): by its overlays, or by the figure it is in."""
        sc = self.scene
        names = [n for n, _ in layer_looks(look, state) if (sc.has(n) if hasattr(sc, "has") else n == "gas")]
        return make_legend(state, look, sc.code_units, sc.time, lambda n, q, s: sc.display(n, q, look.get("units"), s), names)

    def render(self, state, nx, ny, look, timings=None, exposure=None, check=None, overlays=True):
        """
        exposure: star exposure to use instead of state.exposure (auto exposure), dex.
        check: called now and then, raises Cancelled to drop the render (see server_main).
        overlays: False leaves them out (the editor's previews: it draws them itself, sharp on screen; the figures).
        """
        timings = {} if timings is None else timings
        sc = self.scene
        t0 = time.perf_counter()
        planes = []
        for name, opts in layer_looks(look, state):  # with the key's values (Σ ranges, opacities, colormap fades)
            if hasattr(sc, "has"):  # LayerScenes: any layer loaded for this dump
                if not sc.has(name):
                    continue
                q = opts.get("quantity")
                sigma = sc.column(state, nx, ny, check=check, layer=name, **({"quantity": q} if q else {}))
            elif name == "gas":  # a lone scene renders the gas (its column)
                q = None
                sigma = sc.column(state, nx, ny, check=check)
            else:
                continue
            if hasattr(sc, "plane_cgs"):  # the map is in code units: its colour range (cgs) is converted
                opts = dict(opts, unit=sc.plane_cgs(name, q, state.slice))
            planes.append((sigma, opts))
            if check:
                check()
        timings["gas"] = time.perf_counter() - t0
        if check:
            check()

        sinks = sinks_in_slice(self.sinks_at(state.dump, look), state, look, ny)  # a slice: those near its plane
        star_layer = None
        if look.get("show_stars", True) and len(sinks["star_pos"]):
            t0 = time.perf_counter()
            pos = sinks["star_pos"]
            sig = None
            if state.extinction > 0 and not state.slice:  # a slice shows no gas in front of the stars
                # only stars in front of the camera matter
                front = project(state, pos, nx, ny)[2] > ZNEAR
                sig = np.zeros(len(pos))
                sig[front] = sc.column_to_points(state.pos, pos[front], state=state, check=check)
            lum = self.star_lum(sinks["star_mass"])
            star_layer = self.starlight.render(state, pos, lum, sig, nx, ny, look, sc.pc_per_unit, exposure)
            timings["stars"] = time.perf_counter() - t0

        legend = self.legend(state, look) if overlays else None
        return compose(planes, state, look, sinks, star_layer, legend, shape=(ny, nx))
