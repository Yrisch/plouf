# plouf: camera paths through SPH simulations, rendered with shamrock
# Copyright (c) 2026 the plouf authors
# SPDX-License-Identifier: CECILL-2.1
# plouf is licensed under the CeCILL 2.1 License, see LICENSE for more information

"""
The preview of the cells of an AMR grid: a coarser grid, its small cells merged into bigger ones where there is little mass.

A block of the octree (a cell once split, at any level) is drawn as one cell if its mass is under a threshold, the lowest
one that leaves n cells at most. So the detail stays where the matter is, as with the equal masses of SPH particles, and all
the mass is there. Each is a point at its centre of mass with a size (previews/__init__.py, type "points"); they fill
the space, so none can be left out to draw faster ("whole").
"""

import numpy as np

from ..quantities import plane_cgs, read_quantity

DEPTH = 20  # levels under the whole grid told apart (3 x 20 bits in a key): smaller cells, 1e-6 of it, are merged
SIZE = 0.8  # smoothing length of a cell in its widths: smooth where cells are side by side (a bump on each if much smaller)


def _spread_bits(v):
    """Two 0 bits before each of the 21 low bits of v (uint64)."""
    for shift, mask in ((32, 0x1F00000000FFFF), (16, 0x1F0000FF0000FF), (8, 0x100F00F00F00F00F), (4, 0x10C30C30C30C30C3), (2, 0x1249249249249249)):
        v = (v | (v << np.uint64(shift))) & np.uint64(mask)
    return v


def octree_keys(pos, width):
    """
    (keys (n,) uint64, width of the root) of cells: 3 bits per level under the root (DEPTH of them), so that the cells of a
    block have the same first bits and follow each other once sorted. The root is the smallest block holding all the
    cells, its corner theirs.
    """
    corner = (pos - 0.5 * width[:, None]).min(axis=0)
    root = width.max()
    while root < (pos + 0.5 * width[:, None] - corner).max() * (1 - 1e-9):
        root *= 2
    place = np.minimum((pos - corner) / root * 2**DEPTH, 2**DEPTH - 1).astype(np.uint64)
    return _spread_bits(place[:, 0]) | (_spread_bits(place[:, 1]) << np.uint64(1)) | (_spread_bits(place[:, 2]) << np.uint64(2)), root


def merged(keys, width, mass, root, n):
    """
    (starts, widths) of at most n groups of consecutive cells (sorted by key, n < their number) that are blocks of the
    octree of mass under one threshold, or single cells.
    """
    starts, m, w = np.arange(len(keys)), mass, width
    single = np.ones(len(keys), bool)
    blocks = []  # per level, those that a bigger block could replace: (start, mass, mass of the bigger one, single, width)
    for level in range(DEPTH - 1, -1, -1):
        keys = keys >> np.uint64(3)
        first = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
        count = np.diff(np.r_[first, len(keys)])
        total = np.add.reduceat(m, first)
        several = count > 1
        inside = np.repeat(several, count)
        blocks.append((starts[inside], m[inside], np.repeat(total, count)[inside], single[inside], w[inside]))
        starts, keys, m = starts[first], keys[first], total
        single, w = single[first] & ~several, np.where(several, root * 0.5**level, w[first])
    blocks.append((starts, m, np.full(len(m), np.inf), single, w))
    start, m, bigger, single, w = (np.concatenate(v) for v in zip(*blocks))
    alone = np.where(single, 0.0, m)  # a cell is drawn whatever its mass, if the block around is not
    lo, hi = np.log(mass[mass > 0].min() / 2), np.log(2 * mass.sum())  # thresholds that merge nothing, and everything
    for _ in range(30):
        middle = np.exp(0.5 * (lo + hi))
        few = np.count_nonzero(bigger >= middle) - np.count_nonzero(alone >= middle) <= n  # those with alone < threshold <= bigger
        lo, hi = (lo, np.log(middle)) if few else (np.log(middle), hi)
    drawn = (alone < np.exp(hi)) & (bigger >= np.exp(hi))
    order = np.argsort(start[drawn])
    return start[drawn][order], w[drawn][order]


def preview(dump, layer, n, quantity=None):
    """
    {"type": "points", "pos", "size", "weight", "whole", "time", "nalive"} (previews/__init__.py) of a layer of cells;
    with a quantity, its "values" (averaged by mass over the merged cells) and "quantity".
    """
    q = layer.get("pos", "size", "mass", "alive")
    alive = q["alive"]
    pos, width, mass = (q[k][alive].astype(float) for k in ("pos", "size", "mass"))
    mass = np.maximum(mass, 1e-30 * mass.max(initial=0))  # (centres of mass of empty cells too)
    values = None if quantity is None else read_quantity(layer, quantity)[alive].astype(float)
    nalive = len(pos)
    if nalive > n:
        keys, root = octree_keys(pos, width)
        order = np.argsort(keys)
        keys, pos, width, mass = keys[order], pos[order], width[order], mass[order]
        starts, width = merged(keys, width, mass, root, n)
        total = np.add.reduceat(mass, starts)
        mean = lambda v: np.add.reduceat(v * mass, starts) / total  # noqa: E731
        pos = np.stack([mean(x) for x in pos.T], axis=1)
        values = None if values is None else mean(values[order])
        mass = total
    extra = {}
    if quantity is not None:
        extra = {"quantity": quantity, "values": values.astype(np.float32), "value_cgs": plane_cgs(layer, quantity, dump.units)}
    return {
        **extra,
        "type": "points",
        "pos": pos.astype(np.float32),
        "size": (SIZE * width).astype(np.float32),
        "weight": mass.astype(np.float32),
        "whole": True,
        "code": {k: dump.units[k] for k in ("udist", "umass", "utime")},  # cgs values of the code units
        "time": dump.time,
        "nalive": nalive,
    }
