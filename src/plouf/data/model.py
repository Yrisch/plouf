# plouf: camera paths through SPH simulations, rendered with shamrock
# Copyright (c) 2026 the plouf authors
# SPDX-License-Identifier: CECILL-2.1
# plouf is licensed under the CeCILL 2.1 License, see LICENSE for more information

"""
What a simulation dump holds, independently of the code that wrote it: a Dump is a set
of named layers ("gas", "dust/0", "sinks", ...), each a set of elements of one kind
(how they represent matter) carrying named fields.

    kind "sph"      particles with a smoothing length (positions x, y, z and h)
    kind "particles" particles without gas physics that sample a density (dark matter, the star
                    particles of a galaxy): positions, m, and the length they are smoothed over
    kind "amr"      the leaf cells of an adaptive grid: cubes, "pos" their centres, "size" their widths
    kind "points"   point masses, each an object of its own, drawn as markers or stars (sinks)
    kind "unknown"  elements the reader lists but cannot interpret (fields still readable)

Beside its own fields (the code's names, what the GUI will list), a layer gives standard
quantities (Layer.get), so the rest of plouf never needs the code's names or conventions:

    "pos"    (n, 3) positions [code units]
    "size"   (n,) the extent of each element [code units]: smoothing length, cell width, sink
             accretion radius (meaningless for dead elements)
    "alive"  (n,) bool: False for slots of dead / accreted elements
    "id"     (n,) int64 permanent ids, stable from one dump to the next (the slot index
             when the code keeps elements in place); sink ids are small non-negative ints
    "mass"   mass of each element [code units]: (n,) array or a scalar (all equal)
    "vel"    (n, 3) velocities [code units]
    "density" (n,) volume density of each element [code units: mass / length^3], e.g. SPH
             particles' from their smoothing lengths (meaningless for dead elements)

Both reads take at=: indices of elements (0 .. n-1) to read only those, for following a
few elements through many dumps without reading whole arrays (path/track/). Element
indices are the layer's slots: a reader whose code keeps elements in place across dumps
gives the same element the same index in every dump (check with "id").

Opening a dump (DumpReader.open) reads its structure only: the layers, their sizes, the
names, types and units of their fields. Field values are read when asked for
(Layer.read), so a dump with dozens of arrays costs only what is displayed.
"""

from dataclasses import dataclass, field

from ..constants import MAIN_LAYER

KINDS = ("sph", "particles", "amr", "points", "unknown")
MATTER = ("sph", "particles")  # the distributions of matter plouf can draw: the main layer is one ("amr": not yet)
STANDARD = ("pos", "size", "alive", "id", "mass", "vel", "density")


@dataclass(frozen=True)
class Field:
    """
    A field of a layer: name (the code's own, e.g. Phantom's tags), numpy dtype, and the
    dimensions of its code unit as exponents of (length, mass, time), e.g. (1, 0, -1) for
    a velocity; None when unknown or not in code units (a temperature in K, an id). unit:
    the physical unit of a field not in code units, when the reader knows it ("K").
    """

    name: str
    dtype: str
    dims: tuple = None
    unit: str = None


@dataclass
class Layer:
    """
    One kind of matter in a dump. n: number of elements (slots, dead ones included, as the
    code stores them); fields: name -> Field; meta: per layer constants (e.g. "mass": the
    mass of every particle, code units; "grainsize"). reader(names, at) -> {name: array}
    (at: element indices, None: all); standard(what, at) -> {quantity: value} for the
    STANDARD quantities the layer has.
    """

    name: str
    kind: str
    n: int
    fields: dict
    reader: object = field(repr=False, default=None)
    meta: dict = field(default_factory=dict)
    standard: object = field(repr=False, default=None)
    provides: tuple = ()  # the STANDARD quantities this layer gives

    def read(self, *names, at=None):
        """{name: (n,) array} of these fields, read now (KeyError for a field the layer does not have); at: only these elements."""
        missing = [k for k in names if k not in self.fields]
        if missing:
            raise KeyError(f"layer {self.name!r} has no field {', '.join(map(repr, missing))} (has: {', '.join(self.fields)})")
        return self.reader(names, at) if names else {}

    def has(self, *names):
        return all(k in self.fields for k in names)

    def get(self, *what, at=None):
        """{quantity: value} of these STANDARD quantities (module docstring), read now; at: only these elements."""
        missing = [k for k in what if k not in self.provides]
        if missing:
            raise KeyError(f"layer {self.name!r} does not give {', '.join(map(repr, missing))} (gives: {', '.join(self.provides)})")
        return self.standard(what, at) if what else {}


@dataclass
class Dump:
    """
    A dump's structure. units: the code units in cgs ("udist" [cm], "umass" [g], "utime"
    [s], and others the code gives, e.g. "umagfd"); time, the one shown, in code units;
    clock: the time the velocities are the derivatives of the positions with, for what moves between
    dumps (None: time; a cosmological run has comoving positions and a time of its own); header: the
    code's own header values (name -> value, or list of values).
    """

    path: str
    format: str
    time: float
    units: dict
    layers: dict
    header: dict = field(default_factory=dict, repr=False)
    clock: float = None

    def __post_init__(self):
        if self.clock is None:
            self.clock = self.time

    def __getitem__(self, name):
        return self.layers[name]

    def __contains__(self, name):
        return name in self.layers

    @property
    def main(self):
        """
        The main layer: "gas", else the first one that is a distribution of matter (a dark
        matter only run); None if there is none. It gives the time, units and sinks of the renders.
        """
        matter = [lay for lay in self.layers.values() if lay.kind in MATTER]
        return next((lay for lay in matter if lay.name == "gas"), matter[0] if matter else None)

    @property
    def sinks(self):
        """The sinks: "sinks", else the first layer of point masses (None if none)."""
        return self.layers.get("sinks") or next(iter(self.of_kind("points")), None)

    def look_name(self, layer):
        """The name of a layer in the looks: its own, or MAIN_LAYER for the main one."""
        return MAIN_LAYER if layer is self.main else layer.name

    def in_look(self, name):
        """The layer a look names (None if this dump does not have it)."""
        return self.main if name == MAIN_LAYER else self.layers.get(name)

    def of_kind(self, kind):
        """The layers of a kind, in the dump's order."""
        return [layer for layer in self.layers.values() if layer.kind == kind]
