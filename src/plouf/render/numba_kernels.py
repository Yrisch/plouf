# plouf: camera paths through SPH simulations, rendered with shamrock
# Copyright (c) 2026 the plouf authors
# SPDX-License-Identifier: CECILL-2.1
# plouf is licensed under the CeCILL 2.1 License, see LICENSE for more information

"""
numba versions of the heavy loops (render/accel.py chooses them). Each one follows its
numpy reference step by step, in the same precision (float32 where the numpy code works
in float32, float64 elsewhere): results agree to float rounding (summation orders differ),
tested in tests/test_accel.py. The numpy versions stay the reference: change both.

Why numba helps here: the numpy versions are bound by memory traffic (every step writes
an (n,) or (n, K, K) temporary array) and by per-star Python loops; these kernels do one
pass per particle / star / pixel. They release the GIL (nogil), so the editor's GUI
thread does not slow them down, and the render ones run in parallel (prange) over bands
of image rows, so no two threads write the same pixel and the result does not depend on
the number of threads.

Compiled at first call and cached on disk (cache=True: the first run of a new version
takes a few seconds per kernel).
"""

import math

import numba
import numpy as np
from numba import njit, prange

from ..path.camera import ZNEAR

_F32 = np.float32


# ---------------------------------------------------------------------- proxy splat (compose.splat_sph)


@njit(nogil=True, cache=True)
def _splat_deposit(pts, h, w, w0, basis, p0, cx, cy, scale, nx, ny, nlev, sig_h, sig_min, buf, offs, gw, gh, counts):
    """
    compose.splat_sph's projection (_project_f32), width, culling, size class and bilinear
    deposit (_deposit_bilinear) in one pass, float32 as there; buf: the class grids, each
    with a 1 px border, float64 (as bincount sums). w: per particle weights, or empty (w0).
    """
    f32 = np.float32
    dx, dy, dz = basis[0], basis[1], basis[2]
    rx, ry, rz = basis[3], basis[4], basis[5]
    ux, uy, uz = basis[6], basis[7], basis[8]
    one = f32(1.0)
    for i in range(pts.shape[0]):
        ax = f32(pts[i, 0]) - p0[0]
        ay = f32(pts[i, 1]) - p0[1]
        az = f32(pts[i, 2]) - p0[2]
        z = ax * dx + ay * dy + az * dz
        if not z > ZNEAR:
            continue
        ipix = scale / z
        sx = (ax * rx + ay * ry + az * rz) * ipix + cx
        sy = (ax * ux + ay * uy + az * uz) * -ipix + cy
        sig = f32(h[i]) * ipix * sig_h
        if sig < sig_min:
            sig = sig_min
        m = f32(3.0) * sig
        if not (sx + m > 0 and sx - m < nx and sy + m > 0 and sy - m < ny):
            continue
        lam = math.log2(f32(sig / sig_min))
        lev = min(max(int(math.floor(lam)), 0), nlev)
        half = min(max(int(math.floor(f32(2.0) * (lam - f32(lev)))), 0), 1)
        cls = 2 * lev + half
        if cls == 1:
            cls = 0  # one blur on the full resolution grid
        f = 1 << lev
        wt = ipix * ipix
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


def splat_sph(pts, h, weights, state, nx, ny, dtype=np.float64):
    """compose.splat_sph (same arguments and result), the per particle work in one numba pass."""
    from . import compose as C

    nlev = max(0, int(math.log2(max(nx, ny) / 8)))
    ncls = 2 * nlev + 2
    gw = np.array([-(-nx // 2 ** (c // 2)) for c in range(ncls)], np.int64)
    gh = np.array([-(-ny // 2 ** (c // 2)) for c in range(ncls)], np.int64)
    sizes = (gw + 3) * (gh + 3)
    offs = np.concatenate(([0], np.cumsum(sizes)[:-1])).astype(np.int64)
    buf = np.zeros(int(sizes.sum()))
    counts = np.zeros(ncls, np.int64)
    d, r, u = state.basis()
    th = math.tan(math.radians(state.fov) / 2)
    w = np.asarray(weights, dtype=_F32) if np.ndim(weights) else np.zeros(0, _F32)
    _splat_deposit(
        np.asarray(pts), np.asarray(h), w, _F32(0.0 if np.ndim(weights) else weights),
        np.concatenate((d, r, u)).astype(_F32), state.pos.astype(_F32),
        _F32(0.5 * nx * (1.0 - state.shift)), _F32(0.5 * ny), _F32(ny / (2 * th)), nx, ny, nlev,
        _F32(C.SPLAT_SIGMA_H), _F32(C.SPLAT_SIGMA_MIN), buf, offs, gw, gh, counts,
    )  # fmt: skip
    acc = None
    for L in range(nlev, -1, -1):  # as compose.splat_sph: coarse to fine, blur each class, upsample, sum
        mx, my = int(gw[2 * L]), int(gh[2 * L])
        if acc is not None:
            acc = C._upsample2(acc)[:my, :mx]
        for k in (0, 1):
            c = 2 * L + k
            if not counts[c]:
                continue
            img = buf[offs[c] : offs[c] + sizes[c]].reshape(my + 3, mx + 3)[1 : my + 1, 1 : mx + 1].astype(_F32)
            s_level = C.SPLAT_SIGMA_MIN * 2 ** ((k + 0.5) / 2) if L else C.SPLAT_SIGMA_MIN * 1.2
            C.gaussian_filter(img, math.sqrt(max(s_level**2 - 0.17, 0.0)), output=img, truncate=3.0)
            if acc is None:
                acc = img
            else:
                acc += img
    return acc.astype(dtype, copy=False) if acc is not None else np.zeros((ny, nx), dtype)


# ---------------------------------------------------------------------- numpy SPH renderer (sph.py)


@njit(nogil=True, cache=True, inline="always")
def _kernel_index(q2s, nq):
    """sph._kernel_q2 on a q^2 already times _Q2_SCALE: the nearest table entry, the last one (0) beyond."""
    v = q2s + np.float32(0.5)
    if not v < nq - 1:  # also NaN: beyond the support
        return nq - 1
    return int(v)


@njit(parallel=True, nogil=True, cache=True)
def _stamps_bands(img, top, left, x, y, a, b, kpix, hp, amp, norm, ks, table, q2scale, order, band_rows, nthread, miss):
    """
    sph._deposit_stamps on bands of image rows in parallel: each band adds the rows of the
    stamps that fall in it, particles in the order given (by stamp top row), so every
    pixel sums its particles in one fixed order. top / left: stamp corner [img px];
    ks: half width of each particle's stamp [px] (column_render groups them by width, this
    takes them all at once). The bands are dealt to the threads in turn (thread t: bands t,
    t + nthread, ...): prange hands each thread one contiguous block of iterations, and
    contiguous bands would leave the dense middle of a cloud to one or two threads.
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
                    v = table[_kernel_index(num / den, nq)]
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
    sph._deposit_stamps (same arguments and result); k: the half width of all the stamps,
    or one per particle. Chunks of particles, check() between them.
    """
    from . import sph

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
            hp[sl], np.asarray(amp[sl], np.float64), norm[sl], kc, sph._F_Q2, _F32(sph._Q2_SCALE), order, band_rows,
            numba.get_num_threads(), m,
        )  # fmt: skip
        miss[sl] = m
    return miss


@njit(parallel=True, nogil=True, cache=True)
def _whole_rows(img, pad, x, y, a, b, kpix, hp, amp, table, q2scale):
    """sph._deposit_whole, rows of img in parallel: amp F(q) of every particle at every pixel."""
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
                img[row, col] += table[_kernel_index(q2 * q2scale, nq)] * ampi


def deposit_whole(img, pad, x, y, a, b, kpix, hp, amp):
    """sph._deposit_whole (same arguments and result)."""
    from . import sph

    if len(x):
        _whole_rows(img, pad, x, y, a, b, _F32(kpix), hp, np.asarray(amp, np.float64), sph._F_Q2, _F32(sph._Q2_SCALE))


@njit(parallel=True, nogil=True, cache=True)
def _bspline_add(out, C, bx, wx, by, wy, r0, r1):
    """out += the cubic B-spline of coefficients C at the output pixels (separable: bx / wx along x, by / wy along y)."""
    ny, nx = out.shape
    tmp = np.empty((r1 - r0, nx))
    for r in prange(r1 - r0):
        for j in range(nx):
            c = bx[j]
            tmp[r, j] = (C[r0 + r, c] * wx[j, 0] + C[r0 + r, c + 1] * wx[j, 1]) + (C[r0 + r, c + 2] * wx[j, 2] + C[r0 + r, c + 3] * wx[j, 3])
    for i in prange(ny):
        q = by[i] - r0
        for j in range(nx):
            out[i, j] += (tmp[q, j] * wy[i, 0] + tmp[q + 1, j] * wy[i, 1]) + (tmp[q + 2, j] * wy[i, 2] + tmp[q + 3, j] * wy[i, 3])


def _bspline_weights(o, f, npad):
    """First coefficient and the 4 cubic B-spline weights at output pixels o of a zoom by f (grid_mode, as scipy)."""
    t_in = (o + 0.5) / f - 0.5
    i0 = np.floor(t_in)
    t = t_in - i0
    w = np.stack([(1 - t) ** 3, 3 * t**3 - 6 * t**2 + 4, -3 * t**3 + 3 * t**2 + 3 * t + 1, t**3], axis=1) / 6.0
    return (i0.astype(np.int64) - 1 + npad), w


def upsample_add(out, sub, f, x0, y0):
    """
    out += scipy.ndimage.zoom(sub, f, order=3, mode="nearest", grid_mode=True)[y0 : y0 + ny, x0 : x0 + nx]
    (column_render's upsampling of a coarse level), only the pixels kept evaluated: scipy's
    prefilter of the small coarse grid (padded by 12 edge pixels, as zoom does), then the
    spline at full resolution with numba (to float rounding the same as zoom).
    """
    from scipy.ndimage import spline_filter

    npad = 12
    C = spline_filter(np.pad(sub, npad, mode="edge"), order=3, output=np.float64, mode="nearest")
    ny, nx = out.shape
    bx, wx = _bspline_weights(np.arange(x0, x0 + nx), f, npad)
    by, wy = _bspline_weights(np.arange(y0, y0 + ny), f, npad)
    _bspline_add(out, C, bx, wx, by, wy, int(by.min()), int(by.max()) + 4)


# ---------------------------------------------------------------------- stars (stars.py)


@njit(nogil=True, cache=True, inline="always")
def _moffat(r2, fwhm, beta):
    a2 = (fwhm / (2 * math.sqrt(2 ** (1 / beta) - 1))) ** 2
    return (beta - 1) / (math.pi * a2) * (1 + r2 / a2) ** -beta


@njit(parallel=True, nogil=True, cache=True)
def _psf_table(R, over, s, lam, spikes, angle, core_fwhm, core_beta, halo_fwhm, halo_beta, halo_frac, spike_frac):
    """StarLight.kernels' PSF integration: (over, over, 3, n, n) float32, each phase in parallel."""
    n = 2 * R + 1
    K = np.zeros((over, over, 3, n, n), np.float32)
    ca, sa = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    sq2pi = math.sqrt(2 * math.pi)
    for ph in prange(over * over):
        py, px = ph // over, ph % over
        fy, fx = (py + 0.5) / over - 0.5, (px + 0.5) / over - 0.5
        acc = np.zeros((3, n, n))
        for isy in range(4):
            sy = (isy + 0.5) / 4 - 0.5
            for isx in range(4):
                sx = (isx + 0.5) / 4 - 0.5
                for c in range(3):
                    w = s * lam[c] / 550.0
                    sw = 0.6 * core_fwhm * w
                    L = 6.0 * w
                    for i in range(n):
                        yv = (i - R) + sy - fy
                        for j in range(n):
                            xv = (j - R) + sx - fx
                            r2 = xv * xv + yv * yv
                            core = _moffat(r2, core_fwhm * w, core_beta)
                            halo = _moffat(r2, halo_fwhm * w, halo_beta)
                            v = (1 - halo_frac - spike_frac * spikes) * core + halo_frac * halo
                            if spikes > 0:
                                uu = xv * ca - yv * sa
                                vv = xv * sa + yv * ca
                                spk = 0.0
                                spk = spk + math.exp(-0.5 * (vv / sw) ** 2) / (sq2pi * sw) / (1 + (uu / L) ** 2) / (2 * math.pi * L)
                                spk = spk + math.exp(-0.5 * (uu / sw) ** 2) / (sq2pi * sw) / (1 + (vv / L) ** 2) / (2 * math.pi * L)
                                v = v + spike_frac * spk
                            acc[c, i, j] += v
        for c in range(3):
            for i in range(n):
                for j in range(n):
                    K[py, px, c, i, j] = acc[c, i, j] / 16.0
    return K


def psf_table(starlight, R, over, s, spikes, angle):
    """The integrated PSF stamps of StarLight.kernels, before its taper (same result as its numpy loops)."""
    sl = starlight
    return _psf_table(
        int(R), int(over), float(s), np.asarray(sl.LAMBDA_RGB, np.float64), 1.0 if spikes else 0.0, float(angle),
        sl.CORE_FWHM, sl.CORE_BETA, sl.HALO_FWHM, sl.HALO_BETA, sl.HALO_FRAC, sl.SPIKE_FRAC,
    )  # fmt: skip


@njit(nogil=True, cache=True)
def _stamp_stars(lin, K, F, ix, iy, phx, phy, rad, R):
    """StarLight._stamp's loop: each visible star's PSF stamp (radius rad) times its flux, added to lin (padded by R)."""
    H, W = lin.shape[0], lin.shape[1]
    for k in range(F.shape[0]):
        r = rad[k]
        if r < 0:
            continue
        x0, y0 = ix[k] + R - r, iy[k] + R - r
        if x0 + 2 * r + 1 <= 0 or y0 + 2 * r + 1 <= 0 or x0 >= W or y0 >= H:
            continue
        ax0, ay0 = max(x0, 0), max(y0, 0)
        ax1, ay1 = min(x0 + 2 * r + 1, W), min(y0 + 2 * r + 1, H)
        p, q = phy[k], phx[k]
        for yy in range(ay0, ay1):
            ky = R - r + yy - y0
            for xx in range(ax0, ax1):
                kx = R - r + xx - x0
                for c in range(3):
                    lin[yy, xx, c] += np.float64(K[p, q, c, ky, kx]) * F[k, c]


@njit(parallel=True, nogil=True, cache=True)
def _stretch(img, g, Is, Iw):
    """StarLight.stretch per pixel: asinh of the mean intensity, colours kept, highlights blended toward white."""
    ny, nx = img.shape[0], img.shape[1]
    out = np.empty((ny, nx, 3))
    norm = math.asinh(Iw / Is)
    for i in prange(ny):
        for j in range(nx):
            I = (img[i, j, 0] + img[i, j, 1] + img[i, j, 2]) / 3.0 * g
            k = math.asinh(I / Is) / norm / I if I > 0 else 0.0
            m = 0.0
            for c in range(3):
                out[i, j, c] = img[i, j, c] * g * k
                m = max(m, out[i, j, c])
            over = max(m, 1.0)
            w = 1.0 - 1.0 / over
            for c in range(3):
                out[i, j, c] = min(max(out[i, j, c] / over * (1 - w) + w, 0.0), 1.0)
    return out


def stretch(img, exposure, Is, Iw):
    return _stretch(np.ascontiguousarray(img, np.float64), 10.0**exposure, Is, Iw)


def stamp_stars(lin, K, F, ix, iy, phx, phy, rad, R):
    _stamp_stars(lin, K, np.asarray(F, np.float64), ix.astype(np.int64), iy.astype(np.int64),
                 phx.astype(np.int64), phy.astype(np.int64), np.asarray(rad, np.int64), int(R))  # fmt: skip


# ---------------------------------------------------------------------- colour pass (compose.py)


@njit(parallel=True, nogil=True, cache=True)
def _gas_index(sigma, lo, span):
    """compose.gas_index on a flat array: log scale between 10**lo and 10**(lo + span), float64, the same steps in the same order."""
    n = sigma.shape[0]
    out = np.empty(n, np.uint8)
    for i in prange(n):
        v = max(sigma[i], 1e-40)
        v = math.log10(v)
        v -= lo
        v /= span
        if v != v:
            v = 0.0
        v = min(max(v, 0.0), 1.0)
        out[i] = np.uint8(v * 255)
    return out


def gas_index(sigma, clim):
    """compose.gas_index (any shape)."""
    lo, hi = clim
    a = np.ascontiguousarray(sigma, np.float64)
    return _gas_index(a.reshape(-1), float(lo), max(hi - lo, 1e-6)).reshape(a.shape)


@njit(parallel=True, nogil=True, cache=True)
def _gather(idx, table):
    """table[idx] for an (ny, nx) uint8 index and a (256, c) table."""
    ny, nx = idx.shape
    nc = table.shape[1]
    out = np.empty((ny, nx, nc), table.dtype)
    for i in prange(ny):
        for j in range(nx):
            for c in range(nc):
                out[i, j, c] = table[idx[i, j], c]
    return out


def gather(idx, table):
    return _gather(np.ascontiguousarray(idx), np.ascontiguousarray(table))


@njit(parallel=True, nogil=True, cache=True)
def _shade(idx, lut, show_gas, layer, over):
    """compose's float path without the discs: gas colour, star layer (screen blend, or over), quantized."""
    ny, nx = layer.shape[0], layer.shape[1]
    out = np.empty((ny, nx, 3), np.uint8)
    for i in prange(ny):
        for j in range(nx):
            for c in range(3):
                g = np.float64(lut[idx[i, j], c]) if show_gas else 0.0
                if over:
                    v = g * (1 - layer[i, j, 3]) + layer[i, j, c]
                else:
                    v = 1.0 - (1.0 - g) * (1.0 - layer[i, j, c])
                v = min(max(v, 0.0), 1.0)
                out[i, j, c] = np.uint8(v * 255 + 0.5)
    return out


def shade(idx, lut, layer):
    """(ny, nx, 3) uint8: compose's float path with a star layer, everywhere but the discs (compose patches those)."""
    show_gas = idx is not None
    if not show_gas:
        idx = np.zeros(layer.shape[:2], np.uint8)
    return _shade(np.ascontiguousarray(idx), lut, show_gas, np.ascontiguousarray(layer, np.float64), layer.shape[-1] == 4)
