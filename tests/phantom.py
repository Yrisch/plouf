# plouf: camera paths through SPH simulations, rendered with shamrock
# Copyright (c) 2026 the plouf authors
# SPDX-License-Identifier: CECILL-2.1
# plouf is licensed under the CeCILL 2.1 License, see LICENSE for more information

"""
Writer of small synthetic Phantom binary dumps for the tests: the layout read by
plouf.data.readers.PhantomReader (magic record, file id, 8 header tables, block
table, then per block a tag record and a data record per array).
"""

import struct

import numpy as np

from plouf.constants import MSUN_G, MYR_S, PC_CM

# data kinds: fortran int, int8, int16, int32, int64, default real, real4, real8
INT, INT1, INT8, DEFAULT_REAL, REAL4, REAL8 = 0, 1, 4, 5, 6, 7


def _rec(f, data):
    f.write(struct.pack("<i", len(data)))
    f.write(data)
    f.write(struct.pack("<i", len(data)))


def _tags(names):
    return b"".join(n.ljust(16).encode() for n in names)


def write_dump(path, time, gas, sinks=None, single=False, massoftype=1e-3, units=(PC_CM, MSUN_G, MYR_S),
               header=None, gas_extra=(), blocks=()):  # fmt: skip
    """
    gas: {"x", "y", "z", "h", optional "iorig", "itype", "vx" "vy" "vz"} arrays; sinks: {"x", "y", "z",
    "m", "h", "vx", "vy", "vz"} arrays or None. single: small dump (default reals in
    single precision). Extra arrays are written that the reader must skip. header: more
    header values {data kind: [(tag, value), ...]}; gas_extra: more gas arrays [(data
    kind, tag, array)] (a tag may repeat); blocks: more blocks [(n, {data kind: [(tag,
    array)]})] after the others.
    """
    real = "<f4" if single else "<f8"
    kind_dtype = {INT: "<i4", INT1: "<i1", INT8: "<i8", DEFAULT_REAL: real, REAL4: "<f4", REAL8: "<f8"}
    mt = list(massoftype) if np.ndim(massoftype) else [massoftype, 0.0]
    hdr = {
        DEFAULT_REAL: [("time", time)] + [("massoftype", m) for m in mt],  # tags repeat per type
        REAL8: [("udist", units[0]), ("umass", units[1]), ("utime", units[2])],
    }
    for kind, items in (header or {}).items():
        hdr.setdefault(kind, []).extend(items)
    n = len(gas["x"])
    vel = [(k, gas[k]) for k in ("vx", "vy", "vz")] if "vx" in gas else [("vx", np.zeros(n))]  # vx alone: not a velocity
    gas_arrays = {
        INT8: [("iorig", gas["iorig"])] if "iorig" in gas else [],  # small dumps have no ids
        INT1: [("itype", gas["itype"])] if "itype" in gas else [],
        DEFAULT_REAL: [("x", gas["x"]), ("y", gas["y"]), ("z", gas["z"]), *vel],
        REAL4: [("h", gas["h"])],
    }
    for kind, tag, data in gas_extra:
        gas_arrays.setdefault(kind, []).append((tag, data))
    extra_blocks, blocks = list(blocks), [(n, gas_arrays)]
    if sinks is not None:
        ns = len(sinks["m"])
        names = ("x", "y", "z", "m", "h", "spinx", "vx", "vy", "vz")
        blocks.append((ns, {DEFAULT_REAL: [(k, sinks.get(k, np.zeros(ns))) for k in names]}))
    blocks += extra_blocks

    with open(path, "wb") as f:
        if single:
            _rec(f, struct.pack("<ifiii", 60769, 1.0, 60878, 1, 690706))  # as Phantom's write_header
        else:
            _rec(f, struct.pack("<idiii", 60769, 1.0, 60878, 1, 690706))
        _rec(f, b"FT:Phantom synthetic test dump".ljust(100))
        for kind in range(8):
            items = hdr.get(kind, [])
            _rec(f, struct.pack("<i", len(items)))
            if items:
                _rec(f, _tags([k for k, _ in items]))
                _rec(f, np.array([v for _, v in items], dtype=kind_dtype[kind]).tobytes())
        _rec(f, struct.pack("<i", len(blocks)))
        for nb, arrays in blocks:
            nums = [len(arrays.get(k, [])) for k in range(8)]
            _rec(f, struct.pack("<q", nb) + struct.pack("<8i", *nums))
        for nb, arrays in blocks:
            for kind in range(8):
                for tag, data in arrays.get(kind, []):
                    _rec(f, tag.ljust(16).encode())
                    _rec(f, np.asarray(data, dtype=kind_dtype[kind]).tobytes())


def write_dusty(path, time=0.0):
    """
    A dump with gas (type 1) and one dust size (type 7, 10x lighter particles): two balls
    of 2000 particles, the gas at x = 0, the dust at x = 1.5 (code units: pc); a sink at 0.
    """
    rng = np.random.default_rng(3)
    n = 4000
    pos = rng.normal(0, 0.3, (n, 3))
    pos[n // 2 :, 0] += 1.5
    itype = np.where(np.arange(n) < n // 2, 1, 7).astype(np.int8)
    g = {"x": pos[:, 0], "y": pos[:, 1], "z": pos[:, 2], "h": np.full(n, 0.1, np.float32), "iorig": np.arange(n), "itype": itype}
    s = {k: np.array([v]) for k, v in dict(x=0.0, y=0.0, z=0.0, m=1.0, h=0.05, vx=0.0, vy=0.0, vz=0.0).items()}
    write_dump(path, time, g, s, massoftype=[1e-3, 0, 0, 0, 0, 0, 1e-4],
               header={INT: [("idust", 7), ("ndustlarge", 1)], DEFAULT_REAL: [("grainsize", 1e-3)]})  # fmt: skip
    return path


def write_warm(path, time=0.0):
    """
    A gas ball of 3000 particles (code units: pc) with a temperature (10 K at x < 0, 1000 K at
    x > 0, written as Phantom does in K) and a velocity vx = x (pc/Myr), vy = vz = 0.
    """
    rng = np.random.default_rng(7)
    n = 3000
    pos = rng.normal(0, 0.5, (n, 3))
    T = np.where(pos[:, 0] > 0, 1000.0, 10.0)
    g = {"x": pos[:, 0], "y": pos[:, 1], "z": pos[:, 2], "h": np.full(n, 0.08, np.float32), "iorig": np.arange(n),
         "vx": pos[:, 0], "vy": np.zeros(n), "vz": np.zeros(n)}  # fmt: skip
    write_dump(path, time, g, None, gas_extra=[(REAL4, "temperature", T.astype(np.float32))])
    return path
