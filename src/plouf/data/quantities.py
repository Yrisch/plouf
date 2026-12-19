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
layer has, their physical units and how to read them.

Values are in physical units: a field in code units is converted by its dimensions
(Field.dims) to the units of PHYS_UNITS; a field the reader gives in physical units
(Field.unit, e.g. a temperature in K) is kept; others are drawn as they are (no unit).
"""

import numpy as np

from ..constants import MSUN_G, MYR_S, PC_CM

COLUMN = None  # the column density, every layer's default
NOT_DRAWN = {"x", "y", "z", "h", "iorig", "itype"}  # positions, sizes, ids, types: not quantities to average

# physical units by dimensions (length, mass, time): (label, cgs value of the unit)
PHYS_UNITS = {
    (1, 0, 0): ("pc", PC_CM),
    (0, 1, 0): ("M☉", MSUN_G),
    (0, 0, 1): ("Myr", MYR_S),
    (0, 0, -1): ("1/Myr", 1 / MYR_S),
    (1, 0, -1): ("km/s", 1e5),
    (2, 0, -2): ("(km/s)²", 1e10),
    (-3, 1, 0): ("g/cm³", 1.0),
}


def quantities(layer):
    """The quantities a layer can be drawn as, other than its column density: names, in the layer's order."""
    out = ["density"] if "density" in layer.provides else []
    for name, f in layer.fields.items():
        if name not in NOT_DRAWN and np.dtype(f.dtype).kind == "f" and name != "density":
            out.append(name)
    return out


def dims_of(layer, name):
    return (-3, 1, 0) if name == "density" else layer.fields[name].dims


def unit_of(layer, name, units):
    """(label, factor from the stored values to that unit) of a quantity; units: the dump's (cgs)."""
    if name != "density" and layer.fields[name].unit is not None:
        return layer.fields[name].unit, 1.0
    dims = dims_of(layer, name)
    if dims is None:
        return "", 1.0
    cgs = units["udist"] ** dims[0] * units["umass"] ** dims[1] * units["utime"] ** dims[2]
    if dims in PHYS_UNITS:
        label, value = PHYS_UNITS[dims]
        return label, cgs / value
    parts = [f"{u}^{e}" if e != 1 else u for u, e in zip(("cm", "g", "s"), dims) if e]
    return " ".join(parts), cgs


def read_quantity(layer, name, units, at=None):
    """(n,) float64 values of a quantity in its physical unit (unit_of), for the layer's elements (at: only these)."""
    v = layer.get("density", at=at)["density"] if name == "density" else layer.read(name, at=at)[name]
    return np.asarray(v, dtype=float) * unit_of(layer, name, units)[1]


def default_scale(values):
    """"log" for a quantity that is positive everywhere (densities, temperatures), else "linear" (velocities)."""
    v = np.asarray(values)
    v = v[np.isfinite(v)]
    return "log" if v.size and v.min() > 0 else "linear"


def label(name, unit, scale, slice=False):
    """Axis label of a layer's range: column density (on a slice: density), or the quantity (log10 when its scale is log)."""
    if name is COLUMN:
        return "log ρ [g/cm³]" if slice else "log Σ [M☉/pc²]"
    u = f" [{unit}]" if unit else ""
    return f"log {name}{u}" if scale == "log" else f"{name}{u}"
