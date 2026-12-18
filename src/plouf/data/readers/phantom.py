# plouf: camera paths through SPH simulations, rendered with shamrock
# Copyright (c) 2026 the plouf authors
# SPDX-License-Identifier: CECILL-2.1
# plouf is licensed under the CeCILL 2.1 License, see LICENSE for more information

"""
Phantom binary dumps (full and small; https://phantomsph.github.io). Layout: magic
numbers, file id, 8 header tables (one per data kind: tags then values), then blocks
(gas and other SPH particles, sinks, ...) whose arrays are each written as a tag record
followed by a data record, so unneeded arrays are skipped with a seek.
"""

import struct

import numpy as np

from .base import DumpReader
from .fortran import FortranFile

# numpy types of the 8 Phantom data kinds: fortran int, int8, int16, int32, int64, default real, real4, real8
_PHANTOM_KINDS = ("<i4", "<i1", "<i2", "<i4", "<i8", "<f8", "<f4", "<f8")
_MAGIC = (60769, 690706)  # the integers around the default real in the first record


class PhantomReader(DumpReader):
    """
    Phantom binary dumps (full and small). Layout: magic numbers, file id, 8 header
    tables (one per data kind: tags then values), then blocks (gas, sinks, ...) whose
    arrays are each written as a tag record followed by a data record, so unneeded
    arrays are skipped with a seek.
    """

    name = "phantom"
    kind = "sph"

    @classmethod
    def sniff(cls, path):
        """The first record: magic int, a default real (4 or 8 bytes: small or full dump), then the magic ints of Phantom."""
        try:
            with open(path, "rb") as fh:
                head = fh.read(4 + 24)
        except OSError:
            return False
        if len(head) < 24:
            return False
        (n,) = struct.unpack("<i", head[:4])
        if n not in (20, 24) or struct.unpack("<i", head[4:8])[0] != _MAGIC[0]:
            return False
        rest = head[8 + (n - 16) : 4 + n]  # after the real
        return len(rest) == 12 and struct.unpack("<i", rest[:4])[0] == _MAGIC[1]

    def _open(self, fh):
        """Parse up to the block table. Returns (fortran file, header, [(n, nums)], kinds)."""
        ff = FortranFile(fh)
        single = ff.record_length() == 4 * 4 + 4  # small dumps: default reals in single precision
        kinds = list(_PHANTOM_KINDS)
        if single:
            kinds[5] = "<f4"
        ff.read()  # magic numbers
        ff.read()  # file id
        header = {}  # tag -> list of values (some tags repeat, e.g. massoftype per particle type)
        for dt in kinds:
            (nvars,) = struct.unpack("<i", ff.read())
            if nvars == 0:
                continue
            tags = ff.read()
            vals = np.frombuffer(ff.read(), dtype=dt)
            for i in range(nvars):
                header.setdefault(tags[16 * i : 16 * (i + 1)].decode().strip(), []).append(vals[i])
        (nblocks,) = struct.unpack("<i", ff.read())
        blocks = []
        for _ in range(nblocks):
            rec = ff.read()
            blocks.append((struct.unpack("<q", rec[:8])[0], struct.unpack("<8i", rec[8:40])))
        return ff, header, blocks, kinds

    def _read_block(self, ff, n, nums, kinds, wanted):
        """Arrays of one block whose tag is in wanted (the others are skipped)."""
        arrays = {}
        for k, num in enumerate(nums):
            for _ in range(num):
                tag = ff.read().decode().strip()
                if tag in wanted and tag not in arrays:
                    arrays[tag] = np.frombuffer(ff.read(), dtype=kinds[k])
                else:
                    ff.skip()
        return arrays

    @staticmethod
    def _units(header):
        first = lambda k, d: float(header[k][0]) if k in header else d  # noqa: E731
        return {
            "time": first("time", 0.0),
            "udist": first("udist", 1.0),
            "umass": first("umass", 1.0),
            "utime": first("utime", 1.0),
        }

    def read_sinks(self, path):
        with open(path, "rb") as fh:
            ff, header, blocks, kinds = self._open(fh)
            sink = None
            for n, nums in blocks:
                # the sink block: few particles, with a mass and an accretion radius per particle
                wanted = ("x", "y", "z", "m", "h", "vx", "vy", "vz") if n < 100_000 else ()
                arrays = self._read_block(ff, n, nums, kinds, wanted)
                if {"x", "y", "z", "m", "h"} <= arrays.keys():
                    sink = {k: v.astype(float) for k, v in arrays.items()}
                    break  # nothing needed after the sink block
        out = self._units(header)
        if sink is None:
            z = np.zeros(0)
            out.update(pos=np.zeros((0, 3)), vel=np.zeros((0, 3)), mass=z, racc=z.copy())
            return out
        n = len(sink["x"])
        vel = np.stack([sink["vx"], sink["vy"], sink["vz"]], axis=1) if {"vx", "vy", "vz"} <= sink.keys() else np.zeros((n, 3))
        out.update(
            pos=np.stack([sink["x"], sink["y"], sink["z"]], axis=1),
            vel=vel,
            mass=sink["m"].copy(),
            racc=sink["h"].copy(),
        )
        return out

    def read_gas(self, path):
        with open(path, "rb") as fh:
            ff, header, blocks, kinds = self._open(fh)
            n, nums = blocks[0]  # gas (and other SPH particles) come first
            a = self._read_block(ff, n, nums, kinds, ("x", "y", "z", "h", "iorig", "itype"))
        pos = np.stack([a["x"], a["y"], a["z"]], axis=1)
        alive = a["h"] > 0  # Phantom marks accreted / dead particles with h <= 0
        if "itype" in a:  # several particle types: keep the gas (itype 1)
            alive &= a["itype"] == 1
        out = self._units(header)
        out.update(
            pos=pos,
            h=a["h"],
            alive=alive,
            ids=a["iorig"].astype(np.int64) if "iorig" in a else None,
            mass=float(header["massoftype"][0]) if "massoftype" in header else 1.0,
        )
        return out
