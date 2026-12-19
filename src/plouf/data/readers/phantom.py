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

from ..model import Dump, Field, Layer
from .base import DumpReader
from .fortran import FortranFile

# numpy types of the 8 Phantom data kinds: fortran int, int8, int16, int32, int64, default real, real4, real8
_PHANTOM_KINDS = ("<i4", "<i1", "<i2", "<i4", "<i8", "<f8", "<f4", "<f8")
_MAGIC = (60769, 60878, 690706)  # first record: 60769, a default real, 60878, the file version, 690706


class PhantomReader(DumpReader):
    """
    Phantom binary dumps (full and small). Layout: magic numbers, file id, 8 header
    tables (one per data kind: tags then values), then blocks (gas, sinks, ...) whose
    arrays are each written as a tag record followed by a data record, so unneeded
    arrays are skipped with a seek.
    """

    name = "phantom"

    @classmethod
    def sniff(cls, path):
        """The first record: 60769, a default real (4 or 8 bytes: small or full dump), 60878, a version, 690706."""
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
        if len(rest) != 12:
            return False
        after, _, last = struct.unpack("<3i", rest)
        return (after, last) == _MAGIC[1:]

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

    # -- structure

    def open(self, path):
        """
        Layers from the blocks: a block with positions and a mass per element (m) holds
        point masses (the sinks); a block with positions and smoothing lengths holds SPH
        particles, one layer per particle type (itype, all gas without it); a block without
        positions and as many elements as a particle block adds fields to its particles
        (e.g. MHD arrays); any other block is a layer of unknown kind. Only the record
        headers are read (tags, offsets, types) and the particle types.
        """
        with open(path, "rb") as fh:
            ff, header, blocks, kinds = self._open(fh)
            index = []  # per block: (n, {field: (offset of its data, dtype)})
            for n, nums in blocks:
                tags = {}
                for k, num in enumerate(nums):
                    for _ in range(num):
                        tag = ff.read().decode().strip()
                        name, j = tag, 1
                        while name in tags:  # a tag written twice in a block: tag#2, tag#3, ...
                            j += 1
                            name = f"{tag}#{j}"
                        tags[name] = (fh.tell() + 4, kinds[k])
                        ff.skip()
                index.append((int(n), tags))
        units = self._units(header)
        time = units.pop("time")
        units.update({k: float(v[0]) for k, v in header.items() if k.startswith("u") and k not in units and len(v) == 1})
        layers = {}
        owned = {}  # layer name -> (n of its block, its block's tags: shared with its reader, extended below)
        for b, (n, tags) in enumerate(index):
            if n == 0:
                continue
            pos = {"x", "y", "z"} <= tags.keys()
            if pos and "m" in tags:
                name = "sinks" if "sinks" not in layers else f"points{b}"
                layers[name] = self._layer(path, name, "points", n, dict(tags), None)
            elif pos and "h" in tags:
                shared = dict(tags)
                for name, t, sel in self._particle_types(path, header, n, tags):
                    meta = {"itype": t}
                    if "hfact" in header:
                        meta["hfact"] = float(header["hfact"][0])
                    mt = header.get("massoftype", [])
                    if 0 < t <= len(mt):
                        meta["mass"] = float(mt[t - 1])
                    if name.startswith("dust/") and "grainsize" in header:
                        k = int(name[5:])
                        if k < len(header["grainsize"]):
                            meta["grainsize"] = float(header["grainsize"][k])
                    layers[name] = self._layer(path, name, "sph", n, shared, sel, meta)
                    owned[name] = (n, shared)
        for b, (n, tags) in enumerate(index):
            if n == 0 or ({"x", "y", "z"} <= tags.keys() and ("m" in tags or "h" in tags)):
                continue
            owners = [name for name, (bn, _) in owned.items() if bn == n]
            if owners:  # more arrays of the same particles
                for name in owners:
                    owned[name][1].update(tags)  # the block's tags, read by the layers' readers
                    layers[name].fields.update(self._fields(tags))
            else:
                layers[f"block{b}"] = self._layer(path, f"block{b}", "unknown", n, dict(tags), None)
        return Dump(path=path, format=self.name, time=time, units=units, layers=layers, header=header)

    @staticmethod
    def _particle_types(path, header, n, tags):
        """(layer name, itype, selection of the block's slots or None for all) of each particle type present."""
        if "itype" not in tags:
            return [("gas", 1, None)]
        off, dt = tags["itype"]
        itype = np.fromfile(path, dtype=dt, count=n, offset=off)
        first = lambda k, d: int(header[k][0]) if k in header else d  # noqa: E731
        idust, ndust = first("idust", -1), first("ndustlarge", 0)
        out = []
        for t in np.unique(itype).tolist():
            if t == 1:
                name = "gas"
            elif ndust > 0 and idust <= t < idust + ndust:
                name = f"dust/{t - idust}"  # large grains, one particle type per grain size
            else:
                name = f"type{t}"  # a particle type plouf has no name for (still SPH particles)
            out.append((name, t, np.flatnonzero(itype == t)))
        return out

    # array dimensions of Phantom's tags in code units (length, mass, time); unknown ones: None
    _DIMS = {"x": (1, 0, 0), "y": (1, 0, 0), "z": (1, 0, 0), "h": (1, 0, 0), "hsoft": (1, 0, 0),
             "vx": (1, 0, -1), "vy": (1, 0, -1), "vz": (1, 0, -1), "m": (0, 1, 0), "maccreted": (0, 1, 0),
             "u": (2, 0, -2), "dt": (0, 0, 1), "divv": (0, 0, -1), "tlast": (0, 0, 1), "tbirth": (0, 0, 1),
             "spinx": (2, 1, -1), "spiny": (2, 1, -1), "spinz": (2, 1, -1)}  # fmt: skip
    _UNITS = {"temperature": "K", "Teff": "K"}  # tags written in physical units

    def _fields(self, tags):
        return {k: Field(k, dt, self._DIMS.get(k), self._UNITS.get(k)) for k, (_, dt) in tags.items()}

    def _layer(self, path, name, kind, n, tags, sel, meta=None):
        """A layer of the n slots of a block (sel: the slots of this layer, None: all); tags: field -> (offset, dtype)."""
        size = n if sel is None else len(sel)

        def read(names, at=None):
            out = {}
            slots = None if at is None else (np.asarray(at, dtype=np.int64) if sel is None else sel[at])
            for k in names:
                off, dt = tags[k]
                if slots is None:
                    a = np.fromfile(path, dtype=dt, count=n, offset=off)
                    out[k] = a if sel is None else a[sel]
                else:  # a few elements: only the pages that hold them are read
                    out[k] = np.array(np.memmap(path, dtype=dt, mode="r", offset=off, shape=(n,))[slots])
            return out

        meta = dict(meta or {})
        standard, provides = self._standard(kind, tags, meta, read, size)
        return Layer(name, kind, size, self._fields(tags), read, meta, standard, provides)

    @staticmethod
    def _standard(kind, tags, meta, read, n):
        """
        Phantom's conventions as standard quantities (data/model.py): SPH particles are dead
        when h <= 0 (accreted), with permanent ids iorig (else their slot), the mass of
        their type (massoftype) and the density of their smoothing length, rho = m (hfact /
        h)^3; sinks keep their slot (the id), are dead when m <= 0, and their h is the
        accretion radius.
        """
        has = lambda *k: all(x in tags for x in k)  # noqa: E731
        provides = []
        if has("x", "y", "z"):
            provides.append("pos")
        if kind in ("sph", "points") and has("h"):
            provides += ["size", "alive", "density"] if kind == "sph" else ["size"]
        if kind == "points" and has("m"):
            provides += ["alive", "mass"]
        if kind == "sph":
            provides += ["id", "mass"]
        if kind == "points":
            provides.append("id")
        if has("vx", "vy", "vz"):
            provides.append("vel")

        def standard(what, at=None):
            need = set()
            for w in what:
                need |= {"pos": {"x", "y", "z"}, "vel": {"vx", "vy", "vz"}, "size": {"h"},
                         "alive": {"h"} if kind == "sph" else {"m"}, "mass": {"m"} if kind == "points" else set(),
                         "density": {"h"},
                         "id": {"iorig"} if kind == "sph" and has("iorig") else set()}[w]  # fmt: skip
            a = read(tuple(k for k in tags if k in need), at)  # in file order
            if kind == "points":  # few elements: in double precision
                a = {k: v.astype(float) for k, v in a.items()}
            out = {}
            for w in what:
                if w == "pos":
                    out[w] = np.stack([a["x"], a["y"], a["z"]], axis=1)
                elif w == "vel":
                    out[w] = np.stack([a["vx"], a["vy"], a["vz"]], axis=1)
                elif w == "size":
                    out[w] = a["h"] if kind == "points" else np.abs(a["h"])
                elif w == "alive":
                    out[w] = a["h"] > 0 if kind == "sph" else a["m"] > 0
                elif w == "id":
                    out[w] = a["iorig"].astype(np.int64) if "iorig" in a else (np.arange(n, dtype=np.int64) if at is None else np.asarray(at, dtype=np.int64))
                elif w == "mass":
                    out[w] = a["m"] if kind == "points" else meta.get("mass", 1.0)
                elif w == "density":
                    with np.errstate(divide="ignore"):
                        out[w] = meta.get("mass", 1.0) * (meta.get("hfact", 1.2) / np.abs(a["h"].astype(float))) ** 3
            return out

        return standard, tuple(provides)

    @staticmethod
    def _units(header):
        first = lambda k, d: float(header[k][0]) if k in header else d  # noqa: E731
        return {
            "time": first("time", 0.0),
            "udist": first("udist", 1.0),
            "umass": first("umass", 1.0),
            "utime": first("utime", 1.0),
        }
