# plouf: camera paths through SPH simulations, rendered with shamrock
# Copyright (c) 2026 the plouf authors
# SPDX-License-Identifier: CECILL-2.1
# plouf is licensed under the CeCILL 2.1 License, see LICENSE for more information

"""
What a simulation dump holds, independently of the code that wrote it: a Dump is a set
of named layers ("gas", "dust/0", "sinks", ...), each a set of elements of one kind
(how they represent matter) carrying named fields.

    kind "sph"      particles with a smoothing length (positions x, y, z and h)
    kind "points"   point masses (sinks, stars: positions and m)
    kind "unknown"  elements the reader lists but cannot interpret (fields still readable)

Opening a dump (DumpReader.open) reads its structure only: the layers, their sizes, the
names, types and units of their fields. Field values are read when asked for
(Layer.read), so a dump with dozens of arrays costs only what is displayed.
"""

from dataclasses import dataclass, field

KINDS = ("sph", "points", "unknown")


@dataclass(frozen=True)
class Field:
    """
    A field of a layer: name (the code's own, e.g. Phantom's tags), numpy dtype, and the
    dimensions of its code unit as exponents of (length, mass, time), e.g. (1, 0, -1) for
    a velocity; None when unknown or not in code units (a temperature in K, an id).
    """

    name: str
    dtype: str
    dims: tuple = None


@dataclass
class Layer:
    """
    One kind of matter in a dump. n: number of elements (slots, dead ones included, as the
    code stores them); fields: name -> Field; meta: per layer constants (e.g. "mass": the
    mass of every particle, code units; "grainsize"). reader(names) -> {name: (n,) array}.
    """

    name: str
    kind: str
    n: int
    fields: dict
    reader: object = field(repr=False, default=None)
    meta: dict = field(default_factory=dict)

    def read(self, *names):
        """{name: (n,) array} of these fields, read now (KeyError for a field the layer does not have)."""
        missing = [k for k in names if k not in self.fields]
        if missing:
            raise KeyError(f"layer {self.name!r} has no field {', '.join(map(repr, missing))} (has: {', '.join(self.fields)})")
        return self.reader(names) if names else {}

    def has(self, *names):
        return all(k in self.fields for k in names)


@dataclass
class Dump:
    """
    A dump's structure. units: the code units in cgs ("udist" [cm], "umass" [g], "utime"
    [s], and others the code gives, e.g. "umagfd"); time in code units; header: the
    code's own header values (name -> list of values).
    """

    path: str
    format: str
    time: float
    units: dict
    layers: dict
    header: dict = field(default_factory=dict, repr=False)

    def __getitem__(self, name):
        return self.layers[name]

    def __contains__(self, name):
        return name in self.layers

    def of_kind(self, kind):
        """The layers of a kind, in the dump's order."""
        return [layer for layer in self.layers.values() if layer.kind == kind]
