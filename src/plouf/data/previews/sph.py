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

from ...constants import MSUN_G, PC_CM
from ..quantities import read_quantity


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
    an SPH layer; with a quantity, its "values" for the sampled particles and "quantity".
    """
    q = layer.get("pos", "size", "alive", "id", "mass")
    alive = np.flatnonzero(q["alive"])
    if len(alive) > n:
        keep = np.argpartition(particle_rank(q["id"][alive]), n - 1)[:n]
        sel = np.sort(alive[keep])
    else:
        sel = alive
    m = q["mass"]
    total = float(np.sum(m[alive])) if np.ndim(m) else float(m) * len(alive)
    msun_per_unit = dump.units["umass"] / MSUN_G
    pc_per_unit = dump.units["udist"] / PC_CM
    sigma_unit = msun_per_unit / pc_per_unit**2  # code column density -> Msun/pc^2
    extra = {}
    if quantity is not None:
        extra = {"quantity": quantity, "values": read_quantity(layer, quantity, dump.units)[sel].astype(np.float32)}
    return {
        **extra,
        "type": "points",
        "pos": q["pos"][sel].astype(np.float32),
        "size": (q["size"][sel] * (len(alive) / max(len(sel), 1)) ** (1 / 3)).astype(np.float32),
        # splat weight such that render/proxy.py splat_column gives Msun/pc^2 with code-unit areas
        "weight": total / max(len(sel), 1) * sigma_unit,
        # weight x this: g/cm^3 per code unit (the SPH interpolation of slices, render/proxy.py splat_layer)
        "density_unit": dump.units["umass"] / dump.units["udist"] ** 3 / sigma_unit,
        "time": dump.time,
        "nalive": len(alive),
    }
