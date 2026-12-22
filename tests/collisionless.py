# plouf: camera paths through SPH simulations, rendered with shamrock
# Copyright (c) 2026 the plouf authors
# SPDX-License-Identifier: CECILL-2.1
# plouf is licensed under the CeCILL 2.1 License, see LICENSE for more information

"""
A made-up dump format for the tests: a run without gas, dark matter (particles of several masses) and
stars, in a .npz file. It is registered in READERS by the tests that need it.
"""

import numpy as np

from plouf.data.model import Dump, Field, Layer
from plouf.data.readers.base import DumpReader

UNITS = {"udist": 3.0857e21, "umass": 1.989e42, "utime": 3.156e16}  # kpc, 1e9 Msun, Gyr


def write_run(path, seed=0, n=3000, ns=500, time=1.0):
    rng = np.random.default_rng(seed)
    m = np.where(rng.random(n) < 0.3, 8.0, 1.0)  # two resolutions
    np.savez(path, time=time, dm_pos=rng.normal(size=(n, 3)), dm_m=m, dm_size=np.full(n, 0.2) * m ** (1 / 3),
             st_pos=0.2 * rng.normal(size=(ns, 3)), st_m=np.full(ns, 0.5), st_size=np.full(ns, 0.05))  # fmt: skip
    return str(path)


class CollisionlessReader(DumpReader):
    name = "collisionless"

    @classmethod
    def sniff(cls, path):
        return str(path).endswith(".npz")

    def open(self, path):
        def layer(name, k):
            def standard(what, at=None):
                with np.load(path) as f:
                    m = f[f"{k}_m"]
                    q = {"pos": f[f"{k}_pos"], "size": f[f"{k}_size"], "mass": m, "alive": np.ones(len(m), bool), "id": np.arange(len(m))}
                return {w: q[w] if at is None else q[w][at] for w in what}

            def read(names, at=None):
                return {w: standard(["mass"], at)["mass"] for w in names}

            with np.load(path) as f:
                n = len(f[f"{k}_m"])
            return Layer(name, "particles", n, {"m": Field("m", "<f8", (0, 1, 0))}, read, {}, standard, ("pos", "size", "alive", "id", "mass"))

        with np.load(path) as f:
            time = float(f["time"])
        return Dump(path, self.name, time, dict(UNITS), {"dark_matter": layer("dark_matter", "dm"), "stars": layer("stars", "st")})
