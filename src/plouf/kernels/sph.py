# plouf: camera paths through SPH simulations, rendered with shamrock
# Copyright (c) 2026 the plouf authors
# SPDX-License-Identifier: CECILL-2.1
# plouf is licensed under the CeCILL 2.1 License, see LICENSE for more information

"""
The SPH M4 (cubic spline) kernel integrated along a line of sight, and its stamps on
pixel grids (scenes/native/sph.py draws the levels with them).

A particle at p = z (a, b, 1) in the camera frame (a, b: tan coordinates, y up) adds
m / h^2 F(d / h) to each pixel, d the distance from p to the pixel's ray along (X, Y, 1):
    d = |p x ray| / |ray| = z kpix sqrt(dx^2 + dy^2 + (a dy' - b dx)^2) / sqrt(1 + X^2 + Y^2),
dx, dy the pixel centre minus the particle [px, y down], dy' = -dy, X = a + kpix dx,
Y = b + kpix dy', kpix the tan units per pixel (z kpix: the pixel size at depth z).
stamp_q2 is that formula vectorised (for a few points); the loops inline it, in float32,
F looked up in a table in q^2 (nearest entry, no square root).
"""

import math

import numba
import numpy as np
from numba import njit, prange

SUPPORT = 2.0  # M4 kernel support, in smoothing lengths
_F32 = np.float32


def _column_kernel(n=512):
    """F(q), q in [0, SUPPORT]: the M4 kernel integrated along a line at impact parameter q h, times h^2."""

    def w3(r):  # 3D M4 kernel times h^3
        return np.where(r < 1, 1 - 1.5 * r**2 + 0.75 * r**3, np.where(r < 2, 0.25 * (2 - r) ** 3, 0.0)) / math.pi

    q = np.linspace(0.0, SUPPORT, n)
    s = np.linspace(0.0, SUPPORT, 2001)
    trapz = getattr(np, "trapezoid", None) or np.trapz  # numpy < 2
    F = 2 * trapz(w3(np.hypot(q[:, None], s[None, :])), s, axis=1)
    F /= trapz(F * 2 * math.pi * q, q)  # a particle's column integrates to its mass
    F[-1] = 0.0
    return q, F


_Q, _F = _column_kernel()


def kernel_column(q):
    """F(q) with q = b / h; the column of a particle is m / h^2 F(b / h)."""
    return np.interp(q, _Q, _F, right=0.0)


# F tabulated in q^2 for the stamps; the last entry is 0, beyond the support
NQ2 = 4096
Q2_SCALE = (NQ2 - 1) / SUPPORT**2
F_Q2 = np.append(kernel_column(np.sqrt(np.arange(NQ2) / Q2_SCALE)), 0.0).astype(np.float32)


def stamp_q2(dx, dy, a, b, kpix, hp):
    """
    (d / h)^2 (module docstring) for dx (n, K), dy (n, K) [px], a, b, hp (n,) [hp: h in px
    at the particle depth]: (n, K, K), rows along dy. Vectorised, for a few points
    (scenes/native/sph.column_to_points); the stamps inline it.
    """
    a, b = a[:, None], b[:, None]
    up = -dy
    X2 = (a + kpix * dx) ** 2  # (n, K)
    Y2 = (b + kpix * up) ** 2
    cross = (a * up)[:, :, None] - (b * dx)[:, None, :]  # (n, K, K)
    num = (dy**2)[:, :, None] + (dx**2)[:, None, :] + cross**2
    den = (1 + Y2)[:, :, None] + X2[:, None, :]
    den *= (hp**2)[:, None, None]
    return num / den


@njit(nogil=True, cache=True, inline="always")
def _table_index(q2s, nq):
    """Index in F_Q2 of a q^2 already times Q2_SCALE: the nearest entry, the last one (0) beyond the support (or NaN)."""
    v = q2s + np.float32(0.5)
    if not v < nq - 1:
        return nq - 1
    return int(v)


@njit(parallel=True, nogil=True, cache=True)
def _stamps_bands(img, top, left, x, y, a, b, kpix, hp, amp, norm, ks, table, q2scale, order, band_rows, nthread, miss):
    """
    deposit_stamps on bands of image rows in parallel: each band adds the rows of the
    stamps that fall in it, particles in the order given (by stamp top row), so every
    pixel sums its particles in one fixed order. top / left: stamp corner [img px]; ks:
    half width of each particle's stamp [px]. The bands are dealt to the threads in turn
    (thread t: bands t, t + nthread, ...): prange hands each thread one contiguous block
    of iterations, and contiguous bands would leave the dense middle of a cloud to one or
    two threads.
    """
    f32 = np.float32
    kmax = 0
    for i in range(ks.shape[0]):
        kmax = max(kmax, ks[i])
    Kmax = 2 * kmax + 1
    nrow = img.shape[0]
    nband = (nrow + band_rows - 1) // band_rows
    tops = top[order]
    nq = table.shape[0]
    per = (nband + nthread - 1) // nthread
    for it in prange(per * nthread):
        bnd = (it % per) * nthread + it // per
        if bnd >= nband:
            continue
        r0 = bnd * band_rows
        r1 = min(r0 + band_rows, nrow)
        j0 = np.searchsorted(tops, r0 - Kmax + 1)
        j1 = np.searchsorted(tops, r1)
        f = np.empty((Kmax, Kmax), np.float32)
        dx = np.empty(Kmax, np.float32)
        dy = np.empty(Kmax, np.float32)
        X2 = np.empty(Kmax, np.float32)
        Y2 = np.empty(Kmax, np.float32)
        for jj in range(j0, j1):
            i = order[jj]
            k = ks[i]
            K = 2 * k + 1
            if top[i] + K <= r0:
                continue  # a smaller stamp than the widest: above this band
            ai, bi = f32(a[i]), f32(b[i])
            fx0 = f32(math.floor(x[i]) - x[i])
            fy0 = f32(math.floor(y[i]) - y[i])
            for c in range(K):
                dx[c] = (f32(c - k) + f32(0.5)) + fx0
                dy[c] = (f32(c - k) + f32(0.5)) + fy0
                X2[c] = (ai + kpix * dx[c]) ** 2
                Y2[c] = (bi + kpix * -dy[c]) ** 2
            hs = f32(hp[i]) ** 2 / q2scale
            s = 0.0
            for rr in range(K):
                up = -dy[rr]
                for cc in range(K):
                    cross = ai * up - bi * dx[cc]
                    num = dy[rr] ** 2 + dx[cc] ** 2 + cross**2
                    den = ((f32(1.0) + Y2[rr]) + X2[cc]) * hs
                    v = table[_table_index(num / den, nq)]
                    f[rr, cc] = v
                    s += v
            if norm[i]:
                if s <= 0:
                    miss[i] = True
                fac = f32(amp[i] / (s if s > 0 else 1.0))
            else:
                fac = f32(amp[i])
            t0, l0 = top[i], left[i]
            for rr in range(max(r0 - t0, 0), min(r1 - t0, K)):
                row = t0 + rr
                for cc in range(K):
                    img[row, l0 + cc] += f[rr, cc] * fac


def deposit_stamps(img, pad, x, y, a, b, kpix, hp, amp, norm, k, check=None, chunk=262_144):
    """
    Add kernel stamps to img (float64), in place. img has pad extra pixels on each side
    (>= 2k + 1, so no stamp of a visible particle falls outside it); x, y [px] are in the
    unpadded frame, a, b their tan coordinates, kpix tan units per pixel, hp h in px at the
    particle depth, k the stamp half width [px] of each particle (or one for all). Particle
    i adds amp[i] F(q) at each pixel, or, where norm[i] (too small for point sampling),
    spreads amp[i] (its column times pixel area, in pixel units) in proportion to F(q), so
    it deposits exactly that. Returns the mask of the normalised particles too small to
    touch a pixel centre (nothing deposited for them). Chunks of particles, check() before
    each (it raises to drop the render).
    """
    ks = np.broadcast_to(np.asarray(k, np.int64), np.shape(x))
    miss = np.zeros(len(x), bool)
    for s0 in range(0, len(x), chunk):
        if check:
            check()
        sl = slice(s0, s0 + chunk)
        kc = np.ascontiguousarray(ks[sl])
        cx, cy = np.floor(x[sl]).astype(np.int64), np.floor(y[sl]).astype(np.int64)
        top = cy + pad - kc
        left = cx + pad - kc
        order = np.argsort(top, kind="stable")
        m = np.zeros(len(top), bool)
        band_rows = max(8, 2 * int(kc.max(initial=0)) + 1)
        _stamps_bands(
            img, top, left, np.asarray(x[sl], np.float64), np.asarray(y[sl], np.float64), a[sl], b[sl], _F32(kpix),
            hp[sl], np.asarray(amp[sl], np.float64), norm[sl], kc, F_Q2, _F32(Q2_SCALE), order, band_rows,
            numba.get_num_threads(), m,
        )  # fmt: skip
        miss[sl] = m
    return miss


@njit(parallel=True, nogil=True, cache=True)
def _whole_rows(img, pad, x, y, a, b, kpix, hp, amp, table, q2scale):
    """deposit_whole, rows of img in parallel."""
    f32 = np.float32
    ny, nx = img.shape
    nq = table.shape[0]
    for row in prange(ny):
        cyr = f32(row) + f32(0.5) - f32(pad)
        for i in range(x.shape[0]):
            ai, bi = f32(a[i]), f32(b[i])
            dy = cyr - f32(y[i])
            up = -dy
            Y2 = (bi + kpix * up) ** 2
            hs = f32(hp[i]) ** 2
            ampi = f32(amp[i])
            for col in range(nx):
                dx = (f32(col) + f32(0.5) - f32(pad)) - f32(x[i])
                X2 = (ai + kpix * dx) ** 2
                cross = ai * up - bi * dx
                q2 = (dy * dy + dx * dx + cross * cross) / (((f32(1.0) + Y2) + X2) * hs)
                img[row, col] += table[_table_index(q2 * q2scale, nq)] * ampi


def deposit_whole(img, pad, x, y, a, b, kpix, hp, amp):
    """Particles wider than a stamp (the coarsest level only): amp F(q) at every pixel of img (pad px around the frame)."""
    if len(x):
        _whole_rows(img, pad, x, y, a, b, _F32(kpix), hp, np.asarray(amp, np.float64), F_Q2, _F32(Q2_SCALE))


# ---------------------------------------------------------------------- slices


@njit(nogil=True, cache=True)
def _slice_rows(img, r0, r1, sx, sy, dz, h, w, ps):
    """
    Rows r0 .. r1 - 1 of slice_deposit: each particle's 3D M4 kernel at the plane point of
    each pixel centre, w W(r / h) / h^3, r^2 = (offset in the plane)^2 + dz^2.
    """
    k, ny, nx = img.shape
    for i in range(sx.shape[0]):
        hi = h[i]
        R2 = (SUPPORT * hi) ** 2 - dz[i] ** 2
        if R2 <= 0.0:
            continue
        Rp = math.sqrt(R2) / ps  # radius of the kernel's section in the plane, px
        y0 = max(r0, int(math.floor(sy[i] - Rp - 0.5)))
        y1 = min(r1, int(math.ceil(sy[i] + Rp + 0.5)))
        if y0 >= y1:
            continue
        x0 = max(0, int(math.floor(sx[i] - Rp - 0.5)))
        x1 = min(nx, int(math.ceil(sx[i] + Rp + 0.5)))
        inv = 1.0 / hi
        norm = inv * inv * inv / math.pi
        dz2 = dz[i] * dz[i]
        for y in range(y0, y1):
            dy = (y + 0.5 - sy[i]) * ps
            for x in range(x0, x1):
                dx = (x + 0.5 - sx[i]) * ps
                q = math.sqrt(dx * dx + dy * dy + dz2) * inv
                if q >= 2.0:
                    continue
                if q < 1.0:
                    W = norm * (1.0 - 1.5 * q * q + 0.75 * q * q * q)
                else:
                    W = norm * 0.25 * (2.0 - q) ** 3
                for c in range(k):
                    img[c, y, x] += w[c, i] * W


@njit(parallel=True, nogil=True, cache=True)
def _slice_bands(img, sx, sy, dz, h, w, ps, band):
    ny = img.shape[1]
    nb = (ny + band - 1) // band
    for b in prange(nb):  # one band of rows per thread at a time: no pixel shared
        _slice_rows(img, b * band, min(ny, (b + 1) * band), sx, sy, dz, h, w, ps)


def slice_deposit(sx, sy, dz, h, weights, ps, nx, ny, parallel=True, band=8):
    """
    (k, ny, nx) sums over particles of weights[c] W(r / h) / h^3 at the pixel centres of a
    plane (an SPH interpolation on a plane facing the camera): sx, sy the particles' feet
    on the plane in pixels, dz their distances to it, h their smoothing lengths, ps the
    pixel size on the plane (same length unit), weights (k, n). parallel=False: serial
    (the GUI process's instant views); both give the same sums.
    """
    w = np.ascontiguousarray(np.atleast_2d(weights), dtype=np.float64)
    img = np.zeros((w.shape[0], ny, nx))
    args = [np.ascontiguousarray(a, dtype=np.float64) for a in (sx, sy, dz, h)]
    if parallel:
        _slice_bands(img, *args, w, float(ps), band)
    else:
        _slice_rows(img, 0, ny, *args, w, float(ps))
    return img
