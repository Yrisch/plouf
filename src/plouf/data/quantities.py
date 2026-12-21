# plouf: camera paths through SPH simulations, rendered with shamrock
# Copyright (c) 2026 the plouf authors
# SPDX-License-Identifier: CECILL-2.1
# plouf is licensed under the CeCILL 2.1 License, see LICENSE for more information

"""
What a layer can be drawn as, whatever its paradigm: its column density (the default,
quantity None), or one of its quantities (a field, or the standard "density") averaged
along each line of sight, weighted by density (splash's and sarracen's density weighted
projection: <A> = int rho A dz / int rho dz). The scenes compute the averages (for SPH:
sum m A W / sum m W, the same kernel for both); this module says which quantities a
layer has, their dimensions and how to read them.

Values are read as the dump stores them (code units, or the physical unit a reader gives
a field, Field.unit, e.g. a temperature in K): plane_cgs gives the cgs value of the unit
of a layer's map; the display units (data/units.py) only convert them for showing.
"""

import numpy as np

from .units import code_cgs, unit_cgs, unit_label

COLUMN = None  # the column density, every layer's default
NOT_DRAWN = {"x", "y", "z", "h", "iorig", "itype"}  # positions, sizes, ids, types: not quantities to average
COLUMN_DIMS = (-2, 1, 0)  # mass / length^2
DENSITY_DIMS = (-3, 1, 0)  # mass / length^3: a column layer on a slice, and the quantity "density"


def quantities(layer):
    """The quantities a layer can be drawn as, other than its column density: names, in the layer's order."""
    out = ["density"] if "density" in layer.provides else []
    for name, f in layer.fields.items():
        if name not in NOT_DRAWN and np.dtype(f.dtype).kind == "f" and name != "density":
            out.append(name)
    return out


def dims_of(layer, name):
    """Dimensions (length, mass, time) of a quantity's code unit; None: not in code units (a physical unit of its own, or unknown)."""
    if name == "density":
        return DENSITY_DIMS
    f = layer.fields[name]
    return None if f.unit is not None else f.dims


def plane_dims(layer, name, slice=False):
    """Dimensions of what a layer is drawn as: its column (on a slice its density) or a quantity's (None: not in code units)."""
    if name is COLUMN:
        return DENSITY_DIMS if slice else COLUMN_DIMS
    return dims_of(layer, name)


def plane_cgs(layer, name, code, slice=False):
    """cgs value of the unit of a layer's map (code units; code: the dump's units): its colour range, in cgs, is converted with it."""
    dims = plane_dims(layer, name, slice)
    return 1.0 if dims is None else code_cgs(dims, code)


def display(layer, name, units, code, slice=False):
    """(unit label, cgs value of the display unit) of what a layer is drawn as, in the display units (data/units.py)."""
    dims = plane_dims(layer, name, slice)
    if dims is None:
        f = layer.fields.get(name)
        return (f.unit if f is not None and f.unit else ""), 1.0
    return unit_label(units, dims), unit_cgs(units, dims, code)


def read_quantity(layer, name, at=None):
    """(n,) float64 values of a quantity as stored (in the unit of plane_cgs), for the layer's elements (at: only these)."""
    v = layer.get("density", at=at)["density"] if name == "density" else layer.read(name, at=at)[name]
    return np.asarray(v, dtype=float)


def default_scale(values):
    """"log" for a quantity that is positive everywhere (densities, temperatures), else "linear" (velocities)."""
    v = np.asarray(values)
    v = v[np.isfinite(v)]
    return "log" if v.size and v.min() > 0 else "linear"


def label(name, unit, scale, slice=False):
    """Axis label of a layer's range: column density (on a slice: density), or the quantity (log10 when its scale is log)."""
    if name is COLUMN:
        return f"log ρ [{unit}]" if slice else f"log Σ [{unit}]"
    u = f" [{unit}]" if unit else ""
    return f"log {name}{u}" if scale == "log" else f"{name}{u}"
