# plouf: camera paths through SPH simulations, rendered with shamrock
# Copyright (c) 2026 the plouf authors
# SPDX-License-Identifier: CECILL-2.1
# plouf is licensed under the CeCILL 2.1 License, see LICENSE for more information

"""
RAMSES outputs: a folder output_XXXXX holding info_XXXXX.txt (units, box, cosmology) and, for each
process of the run, amr_XXXXX.outYYYYY (its part of the octree), hydro_XXXXX.outYYYYY (the gas in the
cells) and part_XXXXX.outYYYYY (stars, dark matter). Fortran unformatted files.

The octree: an oct ("grid") of level l is a set of 2 x 2 x 2 cells of width boxlen / 2^l; a cell is a leaf,
or refined, holding an oct of level l + 1. The leaves fill the box once: they are the elements of the
"gas" layer (kind "amr"). A file lists, level by level, the octs of its process, then those it knows
of the others (their copies: skipped) and of the boundary regions. How many of each is in its header,
which gives the position of every record without going through them (_blocks).

Particles are of one kind in the files: stars and dark matter are told apart by their family (recent
versions) or their birth time (_Particles.kinds). They have no smoothing length: each is given the cell size at its
level, over which RAMSES spreads its mass to compute gravity.

Lengths are in units of unit_l, x from 0 to boxlen. In a cosmological run they are comoving, the units
change from one output to the next, and the time of the files is the "conformal" one the velocities go with:
Dump.clock; Dump.time is the age of the universe.
"""

import glob
import os
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ...constants import KM_CM, PC_CM
from ..model import Dump, Field, Layer
from .base import DumpReader
from .fortran import FortranFile

READ_THREADS = min(8, os.cpu_count() or 1)
_AXES = "xyz"
_VELOCITIES = tuple(f"velocity_{x}" for x in _AXES)
_DIMS = {"x": (1, 0, 0), "y": (1, 0, 0), "z": (1, 0, 0), "mass": (0, 1, 0), "density": (-3, 1, 0),
         "pressure": (-1, 1, -2), "thermal_pressure": (-1, 1, -2), **{v: (1, 0, -1) for v in _VELOCITIES}}  # fmt: skip
# the names of recent versions' descriptors that plouf has a shorter one for
_RENAMED = {**{f"position_{x}": x for x in _AXES}, "identity": "id", "particle_identity": "id", "levelp": "level",
            "particle_position_x": "x", "particle_position_y": "y", "particle_position_z": "z"}  # fmt: skip
_FAMILY = {"dark_matter": 1, "stars": 2}  # the column "family" of recent versions (others: sink clouds, debris, tracers)


class RamsesReader(DumpReader):
    name = "ramses"

    @classmethod
    def sniff(cls, path):
        """A folder with info_XXXXX.txt and the first amr_XXXXX.outYYYYY."""
        number = cls._number(path)
        return number is not None and os.path.isfile(cls._file(path, "amr", number, 1))

    @classmethod
    def locate(cls, path):
        """An output's folder, or any file in it (file dialogs do not pick folders)."""
        folder = os.path.dirname(os.path.abspath(path))
        return path if cls.sniff(path) else folder if os.path.isfile(path) and cls.sniff(folder) else None

    @staticmethod
    def _number(path):
        """ "00080", None if the path is not such a folder."""
        if not os.path.isdir(path):
            return None
        infos = sorted(glob.glob(os.path.join(glob.escape(path), "info_*.txt")))
        found = [m.group(1) for m in (re.fullmatch(r"info_(\d+)\.txt", os.path.basename(f)) for f in infos) if m]
        return found[0] if found else None

    @staticmethod
    def _file(path, kind, number, cpu):
        return os.path.join(path, f"{kind}_{number}.out{cpu:05d}")

    def open(self, path):
        number = self._number(path)
        if number is None:
            raise ValueError(f"{path}: not a RAMSES output (no info_XXXXX.txt)")
        info = _read_info(os.path.join(path, f"info_{number}.txt"))
        if int(info["ndim"]) != 3:
            raise ValueError(f"{path}: a {int(info['ndim'])}D RAMSES run (only 3D ones can be drawn)")
        files = lambda kind: [self._file(path, kind, number, i + 1) for i in range(int(info["ncpu"]))]  # noqa: E731
        units = {"udist": info["unit_l"], "umass": info["unit_d"] * info["unit_l"] ** 3, "utime": info["unit_t"]}
        layers = {}
        parts = None
        if os.path.isfile(files("part")[0]):
            parts = _Particles(files("part"), _descriptor(path, "part"), info["boxlen"])
        if os.path.isfile(files("hydro")[0]):
            cells = _Cells(files("amr"), files("hydro"), _descriptor(path, "hydro"), info["boxlen"],
                           parts is not None and "metallicity" in parts.columns)  # fmt: skip
            layers["gas"] = cells.layer()
        if parts is not None:
            layers.update({k: parts.layer(k, info) for k in parts.present})
        time = clock = info["time"]
        if _cosmological(info):
            time = _age(info) / units["utime"]
        return Dump(path=path, format=self.name, time=time, units=units, layers=layers, header=info, clock=clock)


def _read_info(path):
    """{name: number} of the "name = value" lines of info_XXXXX.txt."""
    out = {}
    with open(path, errors="replace") as fh:
        for line in fh:
            k, eq, v = line.partition("=")
            try:
                if eq:
                    out[k.strip()] = float(v)
            except ValueError:
                pass  # "ordering type=hilbert"
    missing = [k for k in ("ncpu", "ndim", "boxlen", "time", "unit_l", "unit_d", "unit_t") if k not in out]
    if missing:
        raise ValueError(f"{path}: no {', '.join(missing)}")
    return out


def _cosmological(info):
    return info.get("H0", 1.0) != 1.0  # (1 in the others)


def _age(info):
    """Age of the universe [s] at the expansion factor of an output: the integral of da / (a H(a)), smooth in u = sqrt(a)."""
    x, w = np.polynomial.legendre.leggauss(64)
    top = np.sqrt(info["aexp"])
    u = 0.5 * top * (x + 1)
    om, ol, ok = (info.get(k, 0.0) for k in ("omega_m", "omega_l", "omega_k"))
    hubble = info["H0"] * KM_CM / (1e6 * PC_CM)  # [1/s]
    return float(0.5 * top * np.sum(w * 2 * u**2 / np.sqrt(om + ol * u**6 + ok * u**2)) / hubble)


def _descriptor(path, kind):
    """The names of the columns of the hydro or part files, in order, where the run wrote them (None: an older version)."""
    try:
        with open(os.path.join(path, f"{kind}_file_descriptor.txt"), errors="replace") as fh:
            lines = fh.read().splitlines()
    except OSError:
        return None
    names = []
    for line in lines:
        old = re.match(r"\s*variable\s*#\s*\d+\s*:\s*(\S+)", line)
        new = re.match(r"\s*\d+\s*,\s*([^,\s]+)\s*,", line)
        if old or new:
            names.append((old or new).group(1))
    return [_RENAMED.get(n, n) for n in names] or None


def _fields(names, dtypes=None, dims=None):
    dims = {**_DIMS, **(dims or {})}
    return {n: Field(n, (dtypes or {}).get(n, "<f8"), dims.get(n)) for n in names}


def _map(fn, items):
    with ThreadPoolExecutor(READ_THREADS) as ex:
        return list(ex.map(fn, items))


def _pick(values, at):
    return values if at is None else values[at]


# ---------------------------------------------------------------------- cells


def _blocks(counts, size, start, path):
    """Where the block of each (level, process) begins in a file [bytes]: counts (nlevel, nproc) octs, size(n) bytes of a block of n."""
    sizes = size(counts.astype(np.int64)).ravel()
    ends = start + np.cumsum(sizes)
    if ends[-1] != os.path.getsize(path):
        raise ValueError(f"{path}: not the layout plouf knows ({os.path.getsize(path)} bytes, {ends[-1]} expected)")
    return (ends - sizes).reshape(counts.shape)


def _records(data, offset, count, n, dtype):
    """(count, n) values of count records of n values each, one after the other."""
    w = np.dtype(dtype).itemsize * n + 8  # with the two record markers
    return np.ascontiguousarray(data[offset : offset + count * w].reshape(count, w)[:, 4:-4]).view(dtype)


class _Cells:
    """The leaf cells of an output, in the order of the files: by process, level, place in the oct, oct."""

    def __init__(self, amr, hydro, names, boxlen, metals):
        self.amr, self.hydro, self.boxlen = amr, hydro, boxlen
        with open(hydro[0], "rb") as fh:
            ff = FortranFile(fh)
            ff.skip()
            self.nvar = int(np.frombuffer(ff.read(), "<i4")[0])
        self.names = self._names(names, metals)
        self._tree = None

    def _names(self, names, metals):
        """The variables' names: the run's, else those of the usual hydro and MHD layouts."""
        if names is not None and len(names) == self.nvar:
            return names
        out = ["density", *_VELOCITIES]
        if self.nvar >= 11 and self._is_mhd():
            out += [f"B_{x}_{side}" for side in ("left", "right") for x in _AXES]
        out.append("pressure")
        rest = self.nvar - len(out)
        # not known what they are: the first is the metallicity in the runs that follow metals (the particles have theirs)
        return (out + (["metallicity"] if metals else ["scalar_1"]) + [f"scalar_{k}" for k in range(2, rest + 1)])[: self.nvar]

    def _is_mhd(self):
        """
        True if variables 5 to 10 are the magnetic field on the left and right faces of the cells: in an
        oct, the right face of a cell is the left one of the next, the same number (variable 5 of a hydro run
        is the pressure, never what variable 8 is in the cell beside).
        """
        for cpu in range(len(self.hydro)):
            counts, _, _ = self._header(self.amr[cpu])
            level = int(np.argmax(counts[:, cpu]))
            if counts[level, cpu]:
                v = self._block(cpu, counts, level)
                return bool(np.array_equal(v[0::2, 7], v[1::2, 4]) and (v[:, 10] > 0).all())
        return False

    @staticmethod
    def _header(path):
        """An amr file's: (octs (nlevel, nproc + nboundary), octs of the whole run per level, where the octs begin [bytes])."""
        with open(path, "rb") as fh:
            ff = FortranFile(fh)
            i4 = lambda: np.frombuffer(ff.read(), "<i4")  # noqa: E731
            ncpu, _, _, nlevel, _, nbound = (int(i4()[0]) for _ in range(6))
            for _ in range(13):  # octs in use, boxlen, output times, time steps, cosmology, mass_sph
                ff.skip()
            ff.skip()  # linked lists: heads
            ff.skip()  # tails
            counts = i4().reshape(nlevel, ncpu)
            total = np.frombuffer(ff.read(), "<i4").reshape(nlevel, -1)
            total = total[:, 0] if total.shape[1] >= 1 else counts.sum(axis=1)
            if nbound:
                ff.skip()
                ff.skip()
                counts = np.concatenate([counts, i4().reshape(nlevel, nbound)], axis=1)
            ff.skip()  # free octs
            for _ in range(5 if ff.read().strip() == b"bisection" else 1):  # the processes' domains
                ff.skip()
            for _ in range(3):  # the coarse grid
                ff.skip()
            return counts, total, fh.tell()

    def _block(self, cpu, counts, level):
        """(8, nvar, n) the variables of the cells of a process' octs of a level (a view of the file where it can)."""
        data = np.memmap(self.hydro[cpu], np.uint8, "r")
        at = _blocks(counts, self._hydro_size, self._hydro_start(), self.hydro[cpu])
        n = int(counts[level, cpu])
        return _records(data, at[level, cpu] + 24, 8 * self.nvar, n, "<f8").reshape(8, self.nvar, n)

    def _hydro_size(self, n):
        return 24 + np.where(n > 0, 8 * self.nvar * (8 * n + 8), 0)  # level and count, then the variables of each place

    @staticmethod
    def _hydro_start():
        return 5 * 12 + 16  # nproc, nvar, ndim, nlevel, nboundary, gamma

    @staticmethod
    def _amr_size(n):
        """3 index lists, 3 positions, father, 6 neighbours, then for each of 8 places: son, process, refinement flag."""
        return np.where(n > 0, 3 * (8 * n + 8) + 34 * (4 * n + 8), 0)

    @property
    def n(self):
        """How many leaves, from the counts alone: every oct brings 8 cells and refines one (those of level 1: the box)."""
        total = self._header(self.amr[0])[1].astype(np.int64)
        return int(8 * total.sum() - total[1:].sum())

    def _read_tree(self, cpu):
        """[(level, octs' centres (3, n), leaves (8, n) bool)] of a process, and its counts."""
        counts, _, start = self._header(self.amr[cpu])
        at = _blocks(counts, self._amr_size, start, self.amr[cpu])
        data = np.memmap(self.amr[cpu], np.uint8, "r")
        out = []
        for level in np.flatnonzero(counts[:, cpu]):
            n = int(counts[level, cpu])
            o = at[level, cpu] + 3 * (4 * n + 8)
            centres = _records(data, o, 3, n, "<f8")
            sons = _records(data, o + 3 * (8 * n + 8) + 7 * (4 * n + 8), 8, n, "<i4")
            out.append((int(level), centres, sons == 0))
        return out, counts

    def tree(self):
        """[per process: (its octs, its counts)], and where the box is in the coarse grid: (its corner (3,), a length of 1 there [code])."""
        if self._tree is None:
            parts = _map(self._read_tree, range(len(self.amr)))
            # with boundary regions around the box, it is not the whole coarse grid: the octs of level 1 are in it
            first = np.concatenate([c for octs, _ in parts for level, c, _ in octs if level == 0], axis=1)
            lo, hi = np.floor(first.min(axis=1)), np.floor(first.max(axis=1)) + 1
            self._tree = parts, (lo, self.boxlen / (hi - lo).max())
        return self._tree

    def geometry(self):
        """(centres (n, 3), widths (n,)) of the leaves [code units]."""
        parts, (corner, scale) = self.tree()

        def one(octs):
            pos, size = [np.zeros((0, 3))], [np.zeros(0)]
            for level, centres, leaf in octs:
                dx = 0.5 ** (level + 1)
                for place in range(8):
                    side = np.array([(place >> d) & 1 for d in range(3)]) - 0.5
                    pos.append((centres[:, leaf[place]].T + side * dx - corner) * scale)
                size.append(np.full(int(leaf.sum()), dx * scale))
            return np.concatenate(pos), np.concatenate(size)

        got = _map(lambda p: one(p[0]), parts)
        return np.concatenate([p for p, _ in got]), np.concatenate([s for _, s in got])

    def values(self, names, at=None):
        """{name: (n,)} variables of the leaves [code units]."""
        parts, _ = self.tree()
        which = [self.names.index(k) for k in names]

        def one(cpu):
            octs, counts = parts[cpu]
            got = [np.zeros((len(which), 0))]
            if octs:
                start = _blocks(counts, self._hydro_size, self._hydro_start(), self.hydro[cpu])
                data = np.memmap(self.hydro[cpu], np.uint8, "r")
            for level, centres, leaf in octs:
                w = 8 * centres.shape[1] + 8  # bytes of a record
                raw = data[start[level, cpu] + 24 :][: 8 * self.nvar * w].reshape(8, self.nvar, w)
                got.append(np.stack([np.ascontiguousarray(raw[:, k, 4:-4]).view("<f8")[leaf] for k in which]))
            return np.concatenate(got, axis=1)

        v = np.concatenate(_map(one, range(len(parts))), axis=1) if names else []
        return {k: _pick(a, at) for k, a in zip(names, v)}

    def layer(self):
        provides = ["pos", "size", "alive"]
        if "density" in self.names:
            provides += ["mass", "density"]
        if set(_VELOCITIES) <= set(self.names):
            provides.append("vel")

        def standard(what, at=None):
            out = {}
            if {"pos", "size", "mass", "alive"} & set(what):
                pos, size = (_pick(a, at) for a in self.geometry())
                out.update(pos=pos, size=size, alive=np.ones(len(size), bool))
            if {"mass", "density"} & set(what):
                out["density"] = self.values(["density"], at)["density"]
                if "mass" in what:
                    out["mass"] = out["density"] * size**3
            if "vel" in what:
                out["vel"] = np.stack(list(self.values(_VELOCITIES, at).values()), axis=1)
            return {w: out[w] for w in what}

        return Layer("gas", "amr", self.n, _fields(self.names), self.values, {}, standard, tuple(provides))


# ---------------------------------------------------------------------- particles


class _Particles:
    """All the particles of an output, in the order of the files; the layers are parts of them (the others: not alive)."""

    def __init__(self, files, names, boxlen):
        self.boxlen = boxlen
        heads = _map(self._header, files)
        self.files = [(f, n, rec) for f, (n, _, rec) in zip(files, heads) if n]
        self.n = sum(n for _, n, _ in self.files)
        self.nstar = heads[0][1]
        self.columns = self._columns(names) if self.files else {}
        self.present = [k for k, some in (("dark_matter", self.n > self.nstar), ("stars", self.nstar > 0)) if some and self.n]
        self._kinds = None

    @staticmethod
    def _header(path):
        """(particles, stars of the whole run, [(where, bytes) of each column])."""
        with open(path, "rb") as fh:
            ff = FortranFile(fh)
            ff.skip()  # nproc
            ff.skip()  # ndim
            n = int(np.frombuffer(ff.read(), "<i4")[0])
            ff.skip()  # random seed
            stars = ff.read()
            for _ in range(3):  # mass of the stars, lost by them, sinks
                ff.skip()
            columns = []
            end = os.path.getsize(path)
            while n and fh.tell() < end:
                size = ff.record_length()
                columns.append((fh.tell() + 4, size))
                ff.skip()
        return n, int(np.frombuffer(stars, "<i8" if len(stars) == 8 else "<i4")[0]), columns

    def _columns(self, names):
        """{name: (its place in the files, its type)}: the run's names, else the order of the older versions."""
        path, n, rec = self.files[0]
        width = [size // n for _, size in rec]
        if names is None or len(names) != len(rec):
            names = [*_AXES, *_VELOCITIES, "mass", "id", "level"]
            names += ["family", "tag"] if width[9:11] == [1, 1] else []
            names += ["birth_time", "metallicity"]
            names = (names + [f"scalar_{k}" for k in range(1, len(rec) + 1)])[: len(rec)]
        kinds = {1: "<i1", 4: "<i4", 8: "<f8"}
        out = {}
        for k, (name, w) in enumerate(zip(names, width)):
            if w not in kinds or rec[k][1] != w * n:
                raise ValueError(f"{path}: not the layout plouf knows (column {name})")
            out[name] = (k, "<i8" if name in ("id", "level") and w == 8 else kinds[w])
        missing = [k for k in (*_AXES, "mass", "id", "level") if k not in out]
        if missing:
            raise ValueError(f"{path}: particles without {', '.join(missing)}")
        return out

    def values(self, names, at=None):
        def one(f):
            path, n, rec = f
            return [np.fromfile(path, self.columns[k][1], n, offset=rec[self.columns[k][0]][0]) for k in names]

        got = _map(one, self.files) if names else []
        return {k: _pick(np.concatenate([g[i] for g in got]), at) for i, k in enumerate(names)}

    def kinds(self):
        """
        {layer: (n,) bool}, by the family. Older versions: ids are positive (else the cloud of a sink, debris), and
        stars have a birth time; some initial conditions give one to the dark matter too, which has no
        metals: that rule is taken where it gives the number of stars in the header, and the other does not.
        """
        if self._kinds is None:
            has = self.columns.keys()
            v = self.values([k for k in ("family", "id", "birth_time", "metallicity") if k in has])
            if "family" in has:
                self._kinds = {k: v["family"] == f for k, f in _FAMILY.items()}
            else:
                real = v["id"] > 0
                stars = real & (v["birth_time"] != 0) if "birth_time" in has and self.nstar else np.zeros(self.n, bool)
                if "metallicity" in has and stars.sum() != self.nstar == (stars & (v["metallicity"] > 0)).sum():
                    stars &= v["metallicity"] > 0
                self._kinds = {"dark_matter": real & ~stars, "stars": stars}
        return self._kinds

    def layer(self, kind, info):
        provides = ("pos", "size", "alive", "id", "mass", *(["vel"] if set(_VELOCITIES) <= self.columns.keys() else []))
        need = {"pos": _AXES, "vel": _VELOCITIES, "mass": ("mass",), "size": ("level",), "id": ("id",), "alive": ()}

        def standard(what, at=None):
            v = self.values(list(dict.fromkeys(k for w in what for k in need[w])), at)
            alive = _pick(self.kinds()[kind], at)
            out = {"alive": alive}
            for w in what:
                if w in ("pos", "vel"):
                    out[w] = np.stack([v[k] for k in need[w]], axis=1)
                elif w == "mass":
                    out[w] = v["mass"]
                elif w == "size":
                    out[w] = self.boxlen * 0.5 ** v["level"].astype(float)
                elif w == "id":  # (the stars and the dark matter may have the same ones)
                    slots = np.arange(self.n) if at is None else np.asarray(at)
                    out[w] = np.where(alive, v["id"], -1 - slots).astype(np.int64)
            return {w: out[w] for w in what}

        dims = {} if _cosmological(info) else {"birth_time": (0, 0, 1)}  # (a conformal time: no physical unit)
        fields = _fields(self.columns, {k: t for k, (_, t) in self.columns.items()}, dims)
        return Layer(kind, "particles", self.n, fields, self.values, {}, standard, provides)
