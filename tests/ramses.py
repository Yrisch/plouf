# plouf: camera paths through SPH simulations, rendered with shamrock
# Copyright (c) 2026 the plouf authors
# SPDX-License-Identifier: CECILL-2.1
# plouf is licensed under the CeCILL 2.1 License, see LICENSE for more information

"""
Writer of small synthetic RAMSES outputs for the tests: an octree refined where asked, shared between a few
processes (each file also holding copies of octs of the others, and of boundary regions), its gas, and particles.
"""

import os

import numpy as np

UNITS = {"unit_l": 3.0857e21, "unit_d": 6.77e-23, "unit_t": 4.7e14}  # kpc, Msun / pc^3, G = 1
SIDES = np.array([[(k >> d) & 1 for d in range(3)] for k in range(8)]) - 0.5  # the cells' places in their oct


def _rec(f, *values, dtype="<i4"):
    data = np.concatenate([np.atleast_1d(np.asarray(v, dtype=dtype)).ravel() for v in values]).tobytes()
    n = np.array([len(data)], "<i4").tobytes()
    f.write(n + data + n)


def octree(refine, levelmin, levelmax):
    """[(octs' centres (n, 3), refined (n, 8) bool)] of each level, x in 0..1; refine(centres, level): the cells to refine from levelmin on."""
    octs, out = np.full((1, 3), 0.5), []
    for level in range(1, levelmax + 1):
        cells = octs[:, None] + SIDES * 0.5**level
        flag = np.zeros(cells.shape[:2], bool)
        if level < levelmax:
            flag = np.ones_like(flag) if level < levelmin else refine(cells, level)
        out.append((octs, flag))
        octs = cells[flag]
    return out


def leaves(tree):
    """(centres (n, 3), levels (n,)) of the leaves, x in 0..1."""
    pos = [(octs[:, None] + SIDES * 0.5 ** (i + 1))[~flag] for i, (octs, flag) in enumerate(tree)]
    return np.concatenate(pos), np.concatenate([np.full(len(p), i + 1) for i, p in enumerate(pos)])


def write_output(folder, number=1, tree=None, hydro=None, particles=None, ncpu=3, boxlen=1.0, time=0.5, units=None, info=None,
                 boundary=False, hydro_names=None, part_names=None, nstar=0):  # fmt: skip
    """
    The output folder/output_XXXXX (its path). hydro(centres in 0..1, level) -> [(n,) variables]; particles: [columns];
    info: more or other values of info_XXXXX.txt; boundary: a region on each side in x, as in a run with walls;
    hydro_names, part_names: the lines of the descriptors.
    """
    out = os.path.join(str(folder), f"output_{number:05d}")
    os.makedirs(out)
    levels = len(tree)
    values = {"ncpu": ncpu, "ndim": 3, "levelmin": 1, "levelmax": levels, "ngridmax": 1000, "nstep_coarse": 7,
              "boxlen": boxlen, "time": time, "aexp": 1.0, "H0": 1.0,
              "omega_m": 1.0, "omega_l": 0.0, "omega_k": 0.0, "omega_b": 0.0, **UNITS, **(units or {}), **(info or {})}  # fmt: skip
    with open(f"{out}/info_{number:05d}.txt", "w") as f:
        f.writelines(f"{k:12s}={v:>12d}\n" + "\n" * (k == "nstep_coarse") if isinstance(v, int) else f"{k:12s}={v:23.15E}\n" for k, v in values.items())
        f.write("\nordering type=hilbert\n   DOMAIN   ind_min   ind_max\n")
        f.writelines(f"{c + 1:8d} {8.0**levels * c / ncpu:23.15E} {8.0**levels * (c + 1) / ncpu:23.15E}\n" for c in range(ncpu))
    for kind, names in (("hydro", hydro_names), ("part", part_names)):
        if names:
            with open(f"{out}/{kind}_file_descriptor.txt", "w") as f:
                f.write("\n".join(names) + "\n")
    nb = 2 if boundary else 0
    owner = [np.arange(len(octs)) * ncpu // len(octs) for octs, _ in tree]
    for cpu in range(ncpu):
        # the octs of each level: those of this process, copies of half of the others', a few of the boundaries
        lists = [[np.flatnonzero(own == c)[:: 1 if c == cpu else 2] for c in range(ncpu)] + [np.arange(min(len(own), 2 + b)) for b in range(nb)]
                 for own in owner]  # fmt: skip
        counts = np.array([[len(i) for i in row] for row in lists])
        with open(f"{out}/amr_{number:05d}.out{cpu + 1:05d}", "wb") as f:
            for v in (ncpu, 3, [3, 1, 1] if boundary else [1, 1, 1], levels, 1000, nb, counts.sum()):
                _rec(f, v)
            _rec(f, boxlen, dtype="<f8")
            _rec(f, [1, 1, 1])  # output times: how many
            for v in (0.0, 0.0, time, np.zeros(levels), np.zeros(levels)):  # them, now, time steps
                _rec(f, v, dtype="<f8")
            _rec(f, [7, 7])
            for n in (3, 7, 5, 1):  # expansion, cosmology, mass
                _rec(f, np.zeros(n), dtype="<f8")
            _rec(f, np.zeros(ncpu * levels))
            _rec(f, np.zeros(ncpu * levels))
            _rec(f, counts[:, :ncpu])
            _rec(f, [[len(octs)] + [0] * 9 for octs, _ in tree])
            if boundary:
                _rec(f, np.zeros(nb * levels))
                _rec(f, np.zeros(nb * levels))
                _rec(f, counts[:, ncpu:])
            _rec(f, np.zeros(5))
            f.write(np.array([128], "<i4").tobytes() + b"hilbert".ljust(128) + np.array([128], "<i4").tobytes())
            _rec(f, np.zeros(ncpu + 1), dtype="<f8")
            for _ in range(3):
                _rec(f, np.ones(3 if boundary else 1))
            for (octs, flag), row in zip(tree, lists):
                for i in row:
                    if not len(i):
                        continue
                    for _ in range(3):
                        _rec(f, i + 1)
                    for d in range(3):
                        _rec(f, octs[i, d] + (1.0 if boundary and d == 0 else 0.0), dtype="<f8")
                    for _ in range(7):
                        _rec(f, i + 1)
                    for k in range(8):
                        _rec(f, np.where(flag[i, k], 1 + i, 0))
                    for _ in range(16):
                        _rec(f, np.ones(len(i)))
        if hydro is not None:
            with open(f"{out}/hydro_{number:05d}.out{cpu + 1:05d}", "wb") as f:
                nvar = len(hydro(np.zeros((1, 3)), 1))
                for v in (ncpu, nvar, 3, levels, nb):
                    _rec(f, v)
                _rec(f, 5 / 3, dtype="<f8")
                for level, ((octs, _), row) in enumerate(zip(tree, lists), 1):
                    for c, i in enumerate(row):
                        _rec(f, level)
                        _rec(f, len(i))
                        for k in range(8) if len(i) else ():
                            # copies hold wrong values: a reader that takes them is seen
                            for v in hydro(octs[i] + SIDES[k] * 0.5**level, level):
                                _rec(f, v if c == cpu else np.full(len(i), -1e30), dtype="<f8")
        if particles is not None:
            n = len(particles[0])
            mine = np.flatnonzero(np.arange(n) * (ncpu - 1) // max(n, 1) == cpu) if ncpu > 1 else np.arange(n)  # none for the last process
            with open(f"{out}/part_{number:05d}.out{cpu + 1:05d}", "wb") as f:
                for v in (ncpu, 3, len(mine), np.zeros(4), nstar):
                    _rec(f, v)
                _rec(f, 0.0, dtype="<f8")
                _rec(f, 0.0, dtype="<f8")
                _rec(f, 0)
                for col in particles:
                    _rec(f, col[mine], dtype=col.dtype)
    return out
