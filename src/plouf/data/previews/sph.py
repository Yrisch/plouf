# plouf: camera paths through SPH simulations, rendered with shamrock
# Copyright (c) 2026 the plouf authors
# SPDX-License-Identifier: CECILL-2.1
# plouf is licensed under the CeCILL 2.1 License, see LICENSE for more information

"""
The preview of SPH particles: a fixed-rank sample of the particles.

Sample: the n living particles with the lowest rank, the rank being a fixed hash of the
particle id. The same particles are kept from one dump to the next; when one is accreted
the next ranked particle replaces it, so the sample always has n particles and does not
flicker. Each sampled particle carries (living mass) / n, and a smoothing length grown by
(living / n)^(1/3) so the sample fills the same volume as the full layer (with n times
fewer, heavier particles the kernels must overlap as much as the original ones).
"""

import numpy as np


from ..quantities import plane_cgs, read_quantity
from . import point_weights


def particle_rank(ids, seed=0x5EED):
    """Fixed pseudo-random uint64 rank of each particle id (splitmix64)."""
    with np.errstate(over="ignore"):
        z = ids.astype(np.uint64) + np.uint64(seed) + np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))


def preview(dump, layer, n, quantity=None):
    """
    {"type": "points", "pos", "size", "weight", "time", "nalive"} (previews/__init__.py) of
    a layer of particles (SPH, dark matter, ...); with a quantity, its "values" for the sampled particles and "quantity".
    """
    q = layer.get("pos", "size", "alive", "id", "mass")
    alive = np.flatnonzero(q["alive"])
    if len(alive) > n:
        keep = np.argpartition(particle_rank(q["id"][alive]), n - 1)[:n]
        sel = np.sort(alive[keep])
    else:
        sel = alive
    m = q["mass"]
    total = float(np.sum(m[alive], dtype=float)) if np.ndim(m) else float(m) * len(alive)
    extra = {}
    if quantity is not None:
        extra = {"quantity": quantity, "values": read_quantity(layer, quantity)[sel].astype(np.float32),
                 "value_cgs": plane_cgs(layer, quantity, dump.units)}  # fmt: skip
    return {
        **extra,
        "type": "points",
        "pos": q["pos"][sel].astype(np.float32),
        "size": (q["size"][sel] * (len(alive) / max(len(sel), 1)) ** (1 / 3)).astype(np.float32),
        "weight": point_weights(m[sel] if np.ndim(m) else m, len(sel), total),
        "code": {k: dump.units[k] for k in ("udist", "umass", "utime")},  # cgs values of the code units
        "time": dump.time,
        "nalive": len(alive),
    }
