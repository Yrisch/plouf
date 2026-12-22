# plouf: camera paths through SPH simulations, rendered with shamrock
# Copyright (c) 2026 the plouf authors
# SPDX-License-Identifier: CECILL-2.1
# plouf is licensed under the CeCILL 2.1 License, see LICENSE for more information

"""
What plouf's own scenes share, whatever the elements they draw: a layer read with the fast
readers (data/readers/), its units, sinks and quantities, and what column() gives of the maps
its subclass draws. A subclass (one per paradigm, registered in scenes.SCENES) gives its kind and

    read_elements(layer)      ({name: array} of the elements drawn, those with "pos" and "mass"
                              at least, mask of them among the layer's)
    draw_column(state, nx, ny, check, values)  column density [code units], (ny, nx), top row first;
                              with values (one per element drawn): (column, column of mass x value)
    draw_slice(state, nx, ny, check, values)   the same on the slice plane of the camera: density
    draw_to_points(state, pts, check)          column in front of each point [code units]
"""

import time

import numpy as np

from ...constants import MSUN_G, MYR_S, PC_CM, QUANTITY_EMPTY_BELOW
from ...data.previews import point_weights
from ...data.quantities import display, plane_cgs, read_quantity
from ...data.readers import get_reader
from ...kernels import image as kimage
from .. import alive_sinks, scene_meta


def density_weighted(num, den, empty_below=QUANTITY_EMPTY_BELOW):
    """num / den where the column is seen (NaN elsewhere: nothing to average there; empty_below: kimage.weighted_mean)."""
    return kimage.weighted_mean(num, den, empty_below)


class NativeScene:
    """A layer of a dump, read with the fast reader (interface: scenes/)."""

    name = "native"
    kind = None
    main_only = False  # renders any layer of its kind (gas, dust, ...)
    quantities = True  # draws a layer's quantities averaged along the rays (data/quantities.py), not only its column
    slices = True  # draws slices (CamState.slice)
    orthographic = True  # draws orthographic cameras (CamState.ortho)
    empty_below = QUANTITY_EMPTY_BELOW  # fraction of the bright columns under which a pixel sees nothing of a quantity

    def __init__(self, fmt=None):
        self.reader = get_reader(fmt) if fmt else None  # else from the first dump loaded
        self.path = None
        self.layer = None
        self.elements = None  # {name: array} of the elements drawn (read_elements)
        self._layer = None  # the data.model.Layer loaded (its quantities are read when first drawn)
        self._values = {}  # quantity -> its values for the elements drawn, as stored

    @property
    def loaded(self):
        return self.elements is not None

    def load(self, path, fmt=None, layer=None):
        """fmt: the dump format, or None: as before, detected from the first dump. layer: its name, None: the main one."""
        if (fmt and (self.reader is None or fmt != self.reader.name)) or self.reader is None:
            self.reader = get_reader(fmt, path)
            self.path = None
        if path == self.path and layer == self.layer:
            return False
        t0 = time.perf_counter()
        self.elements = None
        self._values = {}
        dump = self.reader.open(path)
        self._layer = dump[layer] if layer is not None else dump.main
        elements, self._drawn = self.read_elements(self._layer)
        self.path, self.layer = path, layer
        u = dump.units
        self.pc_per_unit = u["udist"] / PC_CM
        self.msun_per_unit = u["umass"] / MSUN_G
        self.sigma_unit = self.msun_per_unit / self.pc_per_unit**2  # code column -> Msun/pc^2
        self.code_units = {k: u[k] for k in ("udist", "umass", "utime")}  # cgs values of the code units
        self.time = dump.time
        self.time_myr = dump.time * u["utime"] / MYR_S
        self.npart = len(elements["pos"])
        self.particle_mass = float(np.mean(elements["mass"])) if self.npart else 0.0
        self.sinks = alive_sinks(self.reader.read_sinks(path), self.msun_per_unit)
        self.elements = elements
        self.load_time = time.perf_counter() - t0
        return True

    def gas_sample(self, n=400_000, seed=0):
        xyz, m = self.elements["pos"], self.elements["mass"]
        N = len(xyz)
        if N > n:
            keep = np.random.default_rng(seed).choice(N, n, replace=False)
            xyz, m = xyz[keep], m[keep] if np.ndim(m) else m
        return xyz.astype(np.float32), point_weights(m, len(xyz), self.particle_mass * N)

    def meta(self):
        return scene_meta(self)

    def plane_cgs(self, layer=None, quantity=None, slice=False):
        """cgs value of the unit of column()'s map (layer: unused, this scene's layer)."""
        return plane_cgs(self._layer, quantity, self.code_units, slice)

    def display(self, layer=None, quantity=None, units=None, slice=False):
        """(unit label, cgs value of the display unit) of column()'s map (layer: unused)."""
        return display(self._layer, quantity, units, self.code_units, slice)

    def values(self, quantity):
        """A quantity of the elements drawn, as stored (data/quantities.py), read once per dump."""
        if quantity not in self._values:
            self._values = {quantity: read_quantity(self._layer, quantity)[self._drawn]}
        return self._values[quantity]

    def column(self, state, nx, ny, check=None, quantity=None):
        """
        Column density seen by the camera [code units], (ny, nx), top row first; with a
        quantity, that quantity averaged along each ray, density weighted [as stored], NaN
        where nothing is seen. A slice camera (state.slice): the density on its plane
        [code units], or the quantity there, density weighted. The unit of each:
        data/quantities.py plane_cgs.
        """
        draw = self.draw_slice if getattr(state, "slice", False) else self.draw_column
        if quantity is None:
            return draw(state, nx, ny, check, None)
        den, num = draw(state, nx, ny, check, self.values(quantity))
        return density_weighted(num, den, self.empty_below)

    def column_to_points(self, origin, pts, state=None, check=None):
        """Column [Msun/pc^2] between the camera (state, at origin) and each point."""
        return self.draw_to_points(state, pts, check) * self.sigma_unit
