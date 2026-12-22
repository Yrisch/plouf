# plouf: camera paths through SPH simulations, rendered with shamrock
# Copyright (c) 2026 the plouf authors
# SPDX-License-Identifier: CECILL-2.1
# plouf is licensed under the CeCILL 2.1 License, see LICENSE for more information

"""
Cubic cells (the leaves of an AMR grid) integrated along the lines of sight of an image's pixels, and
cut by a plane (scenes/native/amr.py): a cell is uniform, so it adds its density times the length of the ray in it.

The view is given as numbers: origin (3,) and axes (3, 3), rows: right, up, forward; (cx, cy) the pixel
coordinates of the view axis (y down); a pixel is step + slope x depth wide at a depth: slope is 0 for an
orthographic view, step for a perspective one. The ray of a pixel at (u, v) pixels from the axis (v up) is

    origin + step (u right + v up) + t (forward + slope (u right + v up)),  t > 0 in perspective.

How a cell is sampled depends on its width in pixels, w = width / pixel at its depth:

    w >= RESOLVED          at the pixel centres
    SMALL <= w < RESOLVED  on 2 to 32 times finer pixels, averaged: RESOLVED rays across it or more. Every cell uses
                           the same rays at a given fineness, so the cells of a uniform region tile it (no moire)
    w < SMALL              its exact mass, spread over the pixels under a box as wide as it (the projection of
                           a cube has the variance of such a box along any axis, however it is turned)
"""

import math

import numba
import numpy as np
from numba import njit, prange

RESOLVED = 8  # rays across a cell from which one per pixel is enough
SMALL = 0.25  # px, below which a cell is spread: this wide, uniform regions seen at an angle ripple by 0.3% (rays: 0.01%; spread at 1 px: 2%)
NOT_SEEN, SPREAD = -1, 0  # what a cell is besides its number of rays per pixel and axis


@njit(nogil=True, cache=True, inline="always")
def _inside(o, d, lo, hi, t0, t1):
    """The part (t0, t1) of a line o + t d between two planes of an axis; a line along them is in [lo, hi): in one of two neighbours."""
    if d == 0.0:
        return (t0, t1) if lo <= o < hi else (1.0, 0.0)
    a, b = (lo - o) / d, (hi - o) / d
    if a > b:
        a, b = b, a
    return max(t0, a), min(t1, b)


@njit(nogil=True, cache=True, inline="always")
def _chord(ox, oy, oz, dx, dy, dz, x, y, z, h, t0, t1):
    """How much of t is in the cube centred on (x, y, z), of half width h, between t0 and t1."""
    t0, t1 = _inside(ox, dx, x - h, x + h, t0, t1)
    if t1 > t0:
        t0, t1 = _inside(oy, dy, y - h, y + h, t0, t1)
    if t1 > t0:
        t0, t1 = _inside(oz, dz, z - h, z + h, t0, t1)
    return max(t1 - t0, 0.0)


@njit(parallel=True, nogil=True, cache=True)
def _place(pos, width, origin, axes, cx, cy, slope, step, nx, ny, rays, box, spot):
    """
    Where each cell is on screen: rays (n,) its rays per pixel and axis (or NOT_SEEN, SPREAD); box (n, 4) its first and
    last columns and rows, in pixels / rays; spot (n, 4), of a SPREAD one: its centre and its widths [px].
    """
    ortho = slope == 0.0
    for i in prange(len(width)):
        h = 0.5 * width[i]
        c = np.zeros(3)  # the centre in the axes of the view
        e = np.zeros((3, 3))  # the half edges
        for k in range(3):
            for d in range(3):
                c[k] += (pos[i, d] - origin[d]) * axes[k, d]
                e[k, d] = h * axes[k, d]
        x0 = y0 = zmin = np.inf
        x1 = y1 = -np.inf
        left = right = above = below = behind = 0  # corners beyond each side of the frame
        for corner in range(8):
            s0, s1, s2 = (1.0 if corner & 1 else -1.0), (1.0 if corner & 2 else -1.0), (1.0 if corner & 4 else -1.0)
            x = c[0] + s0 * e[0, 0] + s1 * e[0, 1] + s2 * e[0, 2]
            y = c[1] + s0 * e[1, 0] + s1 * e[1, 1] + s2 * e[1, 2]
            z = c[2] + s0 * e[2, 0] + s1 * e[2, 1] + s2 * e[2, 2]
            p = step + slope * z  # a pixel there; negative behind the camera, where these are still the sides of its pyramid
            left += x < -cx * p
            right += x > (nx - cx) * p
            above += y > cy * p
            below += y < (cy - ny) * p
            zmin = min(zmin, z)
            behind += z <= 0.0
            if p > 0.0:
                x0, x1 = min(x0, cx + x / p), max(x1, cx + x / p)
                y0, y1 = min(y0, cy - y / p), max(y1, cy - y / p)
        if max(left, right, above, below) == 8 or (behind == 8 and not ortho):
            rays[i] = NOT_SEEN
            continue
        p = step + slope * c[2]
        crossing = zmin <= 0.0 and not ortho  # the plane of the camera: its projection has no bounds
        w = 2 * h / p if p > 0.0 and not crossing else np.inf
        if w < SMALL:
            rays[i] = SPREAD
            a, b = slope * c[0] / p, slope * c[1] / p  # tan of the angles off the axis, where cells are stretched
            spot[i, 0], spot[i, 1] = cx + c[0] / p, cy - c[1] / p
            spot[i, 2], spot[i, 3] = w * math.sqrt(1 + a * a), w * math.sqrt(1 + b * b)
            continue
        n = 1
        while n * w < RESOLVED:
            n *= 2
        rays[i] = n
        if crossing:
            x0, x1, y0, y1 = 0.0, float(nx), 0.0, float(ny)
        # the rays whose place is in the bounds, those of the frame
        box[i, 0] = max(0, math.ceil(max(x0, -1.0) * n - 0.5))
        box[i, 1] = min(nx * n - 1, math.floor(min(x1, nx + 1.0) * n - 0.5))
        box[i, 2] = max(0, math.ceil(max(y0, -1.0) * n - 0.5))
        box[i, 3] = min(ny * n - 1, math.floor(min(y1, ny + 1.0) * n - 0.5))


@njit(parallel=True, nogil=True, cache=True)
def _add_columns(img, pos, width, weights, origin, axes, cx, cy, slope, step, rays, box, spot, nthread):
    """Add the cells to img (k, ny, nx). Thread b has the rows b, b + nthread, ...: no pixel is shared, and each sums its cells in their order."""
    nw, ny, nx = img.shape
    t_first = -np.inf if slope == 0.0 else 0.0  # an orthographic view sees everything along its lines, a perspective one what is in front
    for b in prange(nthread):
        for i in range(len(width)):
            n = rays[i]
            if n == NOT_SEEN:
                continue
            if n == SPREAD:
                x, y, wx, wy = spot[i]
                r0, r1 = max(0, math.floor(y - wy / 2)), min(ny - 1, math.floor(y + wy / 2))
                r0 += (b - r0) % nthread
                if r0 > r1:
                    continue
                c0, c1 = max(0, math.floor(x - wx / 2)), min(nx - 1, math.floor(x + wx / 2))
                # its column if spread over one pixel: mass / area of the pixel seen from the camera
                a, v = slope * (x - cx), slope * (cy - y)
                z = 0.0
                for d in range(3):
                    z += (pos[i, d] - origin[d]) * axes[2, d]
                mass = width[i] ** 3 / (step + slope * z) ** 2 * math.sqrt(1 + a * a + v * v) / (wx * wy)
                for row in range(r0, r1 + 1, nthread):
                    fy = min(y + wy / 2, row + 1.0) - max(y - wy / 2, float(row))
                    for col in range(c0, c1 + 1):
                        f = mass * fy * (min(x + wx / 2, col + 1.0) - max(x - wx / 2, float(col)))
                        for k in range(nw):
                            img[k, row, col] += weights[k, i] * f
                continue
            r0, r1 = box[i, 2] // n, box[i, 3] // n
            r0 += (b - r0) % nthread
            h = 0.5 * width[i]
            for row in range(r0, r1 + 1, nthread):
                for sub in range(max(row * n, box[i, 2]), min(row * n + n - 1, box[i, 3]) + 1):
                    v = cy - (sub + 0.5) / n
                    for s in range(box[i, 0], box[i, 1] + 1):
                        u = (s + 0.5) / n - cx
                        ox = origin[0] + step * (u * axes[0, 0] + v * axes[1, 0])
                        oy = origin[1] + step * (u * axes[0, 1] + v * axes[1, 1])
                        oz = origin[2] + step * (u * axes[0, 2] + v * axes[1, 2])
                        dx = axes[2, 0] + slope * (u * axes[0, 0] + v * axes[1, 0])
                        dy = axes[2, 1] + slope * (u * axes[0, 1] + v * axes[1, 1])
                        dz = axes[2, 2] + slope * (u * axes[0, 2] + v * axes[1, 2])
                        t = _chord(ox, oy, oz, dx, dy, dz, pos[i, 0], pos[i, 1], pos[i, 2], h, t_first, np.inf)
                        if t > 0.0:
                            f = t * math.sqrt(1 + slope * slope * (u * u + v * v)) / (n * n)
                            for k in range(nw):
                                img[k, row, s // n] += weights[k, i] * f


def _doubles(*arrays):
    return [np.ascontiguousarray(a, dtype=np.float64) for a in arrays]


def cell_columns(pos, width, weights, origin, axes, cx, cy, slope, step, nx, ny, check=None, chunk=262_144):
    """
    (k, ny, nx) sums over the cells centred on pos (n, 3), width (n,) wide, of weights[k] (n,) x length of each pixel's
    ray in them (the view: module docstring). Chunks of cells, check() before each (it raises to drop the render).
    """
    pos, width, weights, origin, axes = _doubles(pos, width, np.atleast_2d(weights), origin, axes)
    img = np.zeros((len(weights), ny, nx))
    view = origin, axes, float(cx), float(cy), float(slope), float(step)
    for start in range(0, len(width), chunk):
        if check:
            check()
        part = slice(start, start + chunk)
        n = len(width[part])
        rays, box, spot = np.empty(n, np.int32), np.empty((n, 4), np.int64), np.empty((n, 4))
        _place(pos[part], width[part], *view, nx, ny, rays, box, spot)
        w = np.ascontiguousarray(weights[:, part])
        _add_columns(img, pos[part], width[part], w, *view, rays, box, spot, numba.get_num_threads())
    return img


@njit(parallel=True, nogil=True, cache=True)
def _columns_to(pos, width, density, start, way, length, out):
    for j in prange(len(out)):
        s = 0.0
        for i in range(len(width)):
            s += density[i] * _chord(start[j, 0], start[j, 1], start[j, 2], way[j, 0], way[j, 1], way[j, 2],
                                     pos[i, 0], pos[i, 1], pos[i, 2], 0.5 * width[i], 0.0, length[j])  # fmt: skip
        out[j] = s


def columns_between(pos, width, density, start, end):
    """(m,) columns of the cells along the segments from start to end, (m, 3) each."""
    pos, width, density, start, end = _doubles(pos, width, density, start, end)
    way = end - start
    length = np.linalg.norm(way, axis=1)
    out = np.zeros(len(way))
    _columns_to(pos, width, density, start, way / np.where(length > 0, length, 1.0)[:, None], length, out)
    return out


# ---------------------------------------------------------------------- slices


@njit(parallel=True, nogil=True, cache=True)
def _cut(img, pos, width, weights, origin, axes, cx, cy, size, nthread):
    nw, ny, nx = img.shape
    reach = np.abs(axes).sum(axis=1)  # half the extent of a cube of half width 1 along each axis of the view
    for b in prange(nthread):
        for i in range(len(width)):
            h = 0.5 * width[i]
            x = y = z = 0.0
            for d in range(3):
                q = pos[i, d] - origin[d]
                x, y, z = x + q * axes[0, d], y + q * axes[1, d], z + q * axes[2, d]
            if abs(z) > h * reach[2]:
                continue
            x, y = cx + x / size, cy - y / size
            wx, wy = h * reach[0] / size, h * reach[1] / size
            if not (x + wx > 0 and x - wx < nx and y + wy > 0 and y - wy < ny):
                continue
            c0, c1 = max(0, math.floor(x - wx - 0.5)), min(nx - 1, math.ceil(x + wx - 0.5))
            r0, r1 = max(0, math.floor(y - wy - 0.5)), min(ny - 1, math.ceil(y + wy - 0.5))
            r0 += (b - r0) % nthread
            for row in range(r0, r1 + 1, nthread):
                v = (cy - row - 0.5) * size
                for col in range(c0, c1 + 1):
                    u = (col + 0.5 - cx) * size
                    for d in range(3):
                        p = origin[d] + u * axes[0, d] + v * axes[1, d]
                        if not pos[i, d] - h <= p < pos[i, d] + h:
                            break
                    else:
                        for k in range(nw):
                            img[k, row, col] = weights[k, i]


def cell_slice(pos, width, weights, origin, axes, cx, cy, size, nx, ny):
    """
    (k, ny, nx): weights[k] of the cell where each pixel centre is, on the plane through origin along the first two axes, size
    the length of a pixel there; 0 outside the grid.
    """
    pos, width, weights, origin, axes = _doubles(pos, width, np.atleast_2d(weights), origin, axes)
    img = np.zeros((len(weights), ny, nx))
    _cut(img, pos, width, weights, origin, axes, float(cx), float(cy), float(size), numba.get_num_threads())
    return img
