# plouf: camera paths through SPH simulations, rendered with shamrock
# Copyright (c) 2026 the plouf authors
# SPDX-License-Identifier: CECILL-2.1
# plouf is licensed under the CeCILL 2.1 License, see LICENSE for more information

"""
The proxy splat's per point pass (render/proxy.splat_sph does the rest): each point of a
sample with a size (an SPH smoothing length, or that of a cell) is projected, given a
Gaussian width on screen, sorted into a size class and deposited (bilinear) on that
class's grid. Float32, as the proxy sample; serial and nogil: it runs in the GUI process,
on the proxy worker thread, while the GUI thread keeps the GIL.
"""

import math

import numpy as np
from numba import njit

_F32 = np.float32


@njit(nogil=True, cache=True)
def _deposit(pts, size, w, w0, basis, p0, z0, cx, cy, scale, znear, nx, ny, nlev, sig_per_size, sig_min, buf, offs, gw, gh, counts, wide):
    f32 = np.float32
    dx, dy, dz = basis[0], basis[1], basis[2]
    rx, ry, rz = basis[3], basis[4], basis[5]
    ux, uy, uz = basis[6], basis[7], basis[8]
    one = f32(1.0)
    across = np.empty(wide.shape[1], np.float32)
    for i in range(pts.shape[0]):
        ax = f32(pts[i, 0]) - p0[0]
        ay = f32(pts[i, 1]) - p0[1]
        az = f32(pts[i, 2]) - p0[2]
        z = z0 + (ax * dx + ay * dy + az * dz)
        if not z > znear:
            continue
        ipix = scale / z
        sx = (ax * rx + ay * ry + az * rz) * ipix + cx
        sy = (ax * ux + ay * uy + az * uz) * -ipix + cy
        sig = f32(size[i]) * ipix * sig_per_size
        if sig < sig_min:
            sig = sig_min
        m = f32(3.0) * sig
        if not (sx + m > 0 and sx - m < nx and sy + m > 0 and sy - m < ny):
            continue
        lam = math.log2(f32(sig / sig_min))
        if lam >= nlev + 1:  # wider than the coarsest class: its Gaussian itself, on that class's grid
            f = f32(1 << nlev)
            s2 = f32(0.5) * (f / sig) ** 2
            peak = ipix * ipix * (w[i] if w.shape[0] else w0) / (f32(2 * math.pi) * sig * sig)
            for col in range(wide.shape[1]):
                across[col] = math.exp(-((col + f32(0.5) - sx / f) ** 2) * s2)
            for row in range(wide.shape[0]):
                g = peak * math.exp(-((row + f32(0.5) - sy / f) ** 2) * s2)
                for col in range(wide.shape[1]):
                    wide[row, col] += g * across[col]
            counts[-1] += 1
            continue
        lev = min(max(int(math.floor(lam)), 0), nlev)
        half = min(max(int(math.floor(f32(2.0) * (lam - f32(lev)))), 0), 1)
        cls = 2 * lev + half  # two classes per level, sqrt(2) apart
        if cls == 1:
            cls = 0  # one blur on the full resolution grid
        f = 1 << lev
        wt = ipix * ipix  # weight / pixel area at the point's depth
        wt = wt * (w[i] if w.shape[0] else w0)
        wt = wt / f32(f * f)
        x = sx / f32(f) - f32(0.5)
        y = sy / f32(f) - f32(0.5)
        ixf = math.floor(x)
        iyf = math.floor(y)
        fx = x - ixf
        fy = y - iyf
        mw = gw[cls]
        W = mw + 3
        ix = min(max(int(ixf), -1), mw) + 1
        iy = min(max(int(iyf), -1), gh[cls]) + 1
        b = offs[cls] + iy * W + ix
        buf[b] += (one - fx) * (one - fy) * wt
        buf[b + 1] += fx * (one - fy) * wt
        buf[b + W] += (one - fx) * fy * wt
        buf[b + W + 1] += fx * fy * wt
        counts[cls] += 1


def class_grids(pts, size, weights, basis, p0, z0, cx, cy, scale, znear, nx, ny, nlev, sig_per_size, sig_min):
    """
    The deposited grid of each size class, coarse level L (pixels 2^L wide) holding classes
    2L and 2L + 1 (class 1 is folded into 0): a list of 2 nlev + 2 float32 (my, mx) arrays,
    None for an empty class, and a last one like the coarsest, of the points wider still, already blurred (few:
    those near the camera). The camera as numbers: basis (9,) the view direction, right
    and up vectors, p0 (3,) its position, z0 added to the depths along the view direction
    (an orthographic camera: a null direction and z0 the one depth of all), (cx, cy) the screen centre [px, lens shift
    included], scale = pixels per tan unit; a point at depth z has the screen width
    size z^-1 scale sig_per_size [px] (at least sig_min). weights: scalar or one per point.
    """
    ncls = 2 * nlev + 2
    gw = np.array([-(-nx // 2 ** (c // 2)) for c in range(ncls)], np.int64)
    gh = np.array([-(-ny // 2 ** (c // 2)) for c in range(ncls)], np.int64)
    sizes = (gw + 3) * (gh + 3)  # each grid with a 1 px border (no bounds checks)
    offs = np.concatenate(([0], np.cumsum(sizes)[:-1])).astype(np.int64)
    buf = np.zeros(int(sizes.sum()))  # float64 sums
    counts = np.zeros(ncls + 1, np.int64)
    wide = np.zeros((gh[-1], gw[-1]))
    w = np.asarray(weights, dtype=_F32) if np.ndim(weights) else np.zeros(0, _F32)
    _deposit(
        np.asarray(pts), np.asarray(size), w, _F32(0.0 if np.ndim(weights) else weights),
        np.asarray(basis, _F32), np.asarray(p0, _F32), _F32(z0), _F32(cx), _F32(cy), _F32(scale), _F32(znear),
        nx, ny, nlev, _F32(sig_per_size), _F32(sig_min), buf, offs, gw, gh, counts, wide,
    )  # fmt: skip
    grids = []
    for c in range(ncls):
        mx, my = int(gw[c]), int(gh[c])
        g = buf[offs[c] : offs[c] + sizes[c]].reshape(my + 3, mx + 3)[1 : my + 1, 1 : mx + 1].astype(_F32)
        grids.append(g if counts[c] else None)
    return [*grids, wide.astype(_F32) if counts[-1] else None]
