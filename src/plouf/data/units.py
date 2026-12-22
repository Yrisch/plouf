# plouf: camera paths through SPH simulations, rendered with shamrock
# Copyright (c) 2026 the plouf authors
# SPDX-License-Identifier: CECILL-2.1
# plouf is licensed under the CeCILL 2.1 License, see LICENSE for more information

"""
Display units: what numbers are shown in, never what is computed with.

Everything plouf computes is in the dump's code units (the maps of the scenes and the
previews, the tracks); the values a path saves are in cgs (colour ranges: log10 of g/cm²,
g/cm³, cm/s, ...), so neither depends on the units chosen here. A unit system only
converts for showing: the colour ranges in the panels, the time label, lengths in the
settings. The dump gives the cgs value of its code units (Dump.units: "udist" [cm],
"umass" [g], "utime" [s], data/model.py), whatever the code that wrote it.

A unit system is a dict (saved in the look, look["units"]): length, mass, time (the base
units), and velocity, density, column, each a name of the tables below. "code" is the
dump's code unit; the derived "length/time", "mass/length³", "mass/length²" follow the base
units. detect() picks, for a dump, the choice nearest each of its code units (log scale),
and velocity, density and column from the preset nearest its code length.
"""

import math

from ..constants import AU_CM, DAY_S, KM_CM, LEGACY_UNITS, MEARTH_G, MJUP_G, MSUN_G, MYR_S, PC_CM, RSUN_CM, YR_S


LENGTHS = {"cm": 1.0, "km": KM_CM, "R☉": RSUN_CM, "au": AU_CM, "pc": PC_CM, "kpc": 1e3 * PC_CM, "Mpc": 1e6 * PC_CM}
MASSES = {"g": 1.0, "M⊕": MEARTH_G, "M_J": MJUP_G, "M☉": MSUN_G}
TIMES = {"s": 1.0, "day": DAY_S, "yr": YR_S, "kyr": 1e3 * YR_S, "Myr": MYR_S, "Gyr": 1e3 * MYR_S}
VELOCITIES = {"km/s": KM_CM, "cm/s": 1.0, "au/yr": AU_CM / YR_S, "length/time": None}
DENSITIES = {"g/cm³": 1.0, "mass/length³": None}
COLUMNS = {"g/cm²": 1.0, "M☉/pc²": MSUN_G / PC_CM**2, "mass/length²": None}
CHOICES = {"length": LENGTHS, "mass": MASSES, "time": TIMES, "velocity": VELOCITIES, "density": DENSITIES, "column": COLUMNS}
CODE = "code"  # any of them: the dump's code unit

PRESETS = {
    "stellar": {"length": "R☉", "mass": "M☉", "time": "day", "velocity": "km/s", "density": "g/cm³", "column": "g/cm²"},
    "disc": {"length": "au", "mass": "M☉", "time": "yr", "velocity": "km/s", "density": "g/cm³", "column": "g/cm²"},
    "cloud": dict(LEGACY_UNITS),
    "galaxy": {"length": "kpc", "mass": "M☉", "time": "Gyr", "velocity": "km/s", "density": "g/cm³", "column": "M☉/pc²"},
    "code": {k: CODE for k in CHOICES},
}
DEFAULT = PRESETS["cloud"]  # without a dump: plouf's units before they could be chosen

BASE_DIMS = {"length": (1, 0, 0), "mass": (0, 1, 0), "time": (0, 0, 1)}
NAMED_DIMS = {"velocity": (1, 0, -1), "density": (-3, 1, 0), "column": (-2, 1, 0)}


def code_cgs(dims, code):
    """cgs value of the code unit of these dimensions (length, mass, time); code: the dump's units ("udist", "umass", "utime")."""
    a, b, c = dims
    return code["udist"] ** a * code["umass"] ** b * code["utime"] ** c


def _nearest(table, value):
    named = {k: v for k, v in table.items() if v is not None}
    return min(named, key=lambda k: abs(math.log10(named[k] / value)))


def detect(code):
    """The unit system of a dump: each base unit the nearest to its code unit, the others from the preset of the nearest length."""
    if code is None:
        return dict(DEFAULT)
    preset = min((p for p in PRESETS if p != "code"), key=lambda p: abs(math.log10(LENGTHS[PRESETS[p]["length"]] / code["udist"])))
    out = dict(PRESETS[preset])
    for k, key in (("length", "udist"), ("mass", "umass"), ("time", "utime")):
        out[k] = _nearest(CHOICES[k], code[key])
    return out


def normalize(units):
    """A complete unit system (missing or unknown entries: the default's)."""
    out = dict(DEFAULT)
    for k, v in (units or {}).items():
        if k in CHOICES and (v == CODE or v in CHOICES[k]):
            out[k] = v
    return out


def _kind(dims):
    for k, d in {**BASE_DIMS, **NAMED_DIMS}.items():
        if tuple(dims) == d:
            return k
    return None


def unit_cgs(units, dims, code):
    """cgs value of the display unit of these dimensions (code: the dump's units, for "code" and the derived units)."""
    units = normalize(units)
    k = _kind(dims)
    if k is not None and units[k] == CODE:
        return code_cgs(dims, code)
    if k is not None and CHOICES[k][units[k]] is not None:
        return CHOICES[k][units[k]]
    out = 1.0  # from the base units
    for base, e in zip(("length", "mass", "time"), dims):
        if e:
            name = units[base]
            out *= (code_cgs(BASE_DIMS[base], code) if name == CODE else CHOICES[base][name]) ** e
    return out


def unit_label(units, dims):
    """Name of the display unit of these dimensions, e.g. "M☉/pc²", "km/s", "au", "g cm⁻³" (code: "code")."""
    units = normalize(units)
    k = _kind(dims)
    if k is not None and units[k] != CODE and CHOICES[k][units[k]] is not None:
        return units[k]
    names = [(units[b], e) for b, e in zip(("length", "mass", "time"), dims) if e]
    if k is not None and units[k] == CODE or any(n == CODE for n, _ in names):
        return "code"
    num = " ".join(n if e == 1 else f"{n}{_sup(e)}" for n, e in names if e > 0) or "1"
    den = " ".join(n if e == -1 else f"{n}{_sup(-e)}" for n, e in names if e < 0)
    return f"{num}/{den}" if den else num


def _sup(e):
    return str(e).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))


def describe(units):
    """One line: the base units and the column's, e.g. "pc · M☉ · Myr · M☉/pc²"."""
    u = normalize(units)
    return " · ".join(u[k] for k in ("length", "mass", "time", "column"))


def time_label(time, code, units, digits=2):
    """ "t = 5.24 Myr": a dump time (code units) in the display time unit."""
    u = normalize(units)
    t = time * code["utime"] / unit_cgs(u, (0, 0, 1), code)
    return f"t = {t:.{digits}f} {unit_label(u, (0, 0, 1))}".replace(" code", " (code)")


def number(x):
    """A round number as text: "0.05", "200", "2×10⁻⁵"."""
    if x == 0 or 1e-3 <= abs(x) < 1e5:
        return f"{x:g}"
    m, e = f"{x:e}".split("e")
    m = f"{float(m):g}"
    power = f"10{_sup(int(e))}"
    return m.replace("1", "") + power if m in ("1", "-1") else f"{m}×{power}"


def length_label(x, unit):
    """ "0.5 pc": a round length already in the display unit of that name (unit_label)."""
    return f"{number(x)} {'(code)' if unit == CODE else unit}"


# the units of a quantity's colour range in files from before the units (path version 1), by dimensions
_LEGACY = {(1, 0, 0): PC_CM, (0, 1, 0): MSUN_G, (0, 0, 1): MYR_S, (0, 0, -1): 1 / MYR_S, (1, 0, -1): KM_CM, (2, 0, -2): KM_CM**2, (-3, 1, 0): 1.0}


def migrate_quantity_ranges(path, dims_of):
    """
    The ranges of the layers an old path file draws as a quantity (path.legacy_quantities),
    from the units shown then to cgs. dims_of(layer, quantity): its dimensions (None: not
    in code units, kept). The ranges of a slice key are a density weighted average too.
    """
    for name, q in path.legacy_quantities.items():
        v = _LEGACY.get(tuple(dims_of(name, q) or ()), 1.0)
        if v == 1.0:
            continue
        scale = path.look["layers"][name].get("scale", "log")

        def conv(c):
            return (c[0] + math.log10(v), c[1] + math.log10(v)) if scale == "log" else (c[0] * v, c[1] * v)

        for k in path.keyframes:
            if name == "gas":
                k.state.clim = conv(k.state.clim)
            elif "clim" in k.state.layers.get(name, {}):
                k.state.layers[name]["clim"] = conv(k.state.layers[name]["clim"])
        o = path.look["layers"][name]
        if name != "gas" and o.get("clim") is not None:
            o["clim"] = list(conv(o["clim"]))
    path.legacy_quantities = {}
    path.invalidate()
