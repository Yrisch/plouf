# plouf: camera paths through SPH simulations, rendered with shamrock
# Copyright (c) 2026 the plouf authors
# SPDX-License-Identifier: CECILL-2.1
# plouf is licensed under the CeCILL 2.1 License, see LICENSE for more information

"""
Per pixel image kernels: cubic upsampling of a coarse level (native renderers), colour
index of a column density map, colormap gather, shading with a star layer (compose).
float64 where compose's exact path is float64.
"""

import math

import numpy as np
from numba import njit, prange
from scipy.ndimage import spline_filter

# ---------------------------------------------------------------------- upsampling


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


def upsample_add(out, sub, f, x0, y0, interpolate=True):
    """
    out += scipy.ndimage.zoom(sub, f, order=3, mode="nearest", grid_mode=True)[y0 : y0 + ny, x0 : x0 + nx]
    with only the pixels kept evaluated: scipy's prefilter of the small coarse grid (padded
    by 12 edge pixels, as zoom does), then the spline at full resolution (the same values
    as zoom to float rounding, tested).
    interpolate=False: no prefilter, the cubic B-spline of the coarse values themselves
    (zoom(..., prefilter=False)): every output a weighted mean of them with positive
    weights (smoother by ~0.6 coarse px), so ratios of two grids upsampled alike stay
    within the ratios of their values (no ringing where they are near 0).
    """
    npad = 12
    C = np.pad(sub, npad, mode="edge")
    if interpolate:
        C = spline_filter(C, order=3, output=np.float64, mode="nearest")
    else:
        C = np.ascontiguousarray(C, dtype=np.float64)
    ny, nx = out.shape
    bx, wx = _bspline_weights(np.arange(x0, x0 + nx), f, npad)
    by, wy = _bspline_weights(np.arange(y0, y0 + ny), f, npad)
    _bspline_add(out, C, bx, wx, by, wy, int(by.min()), int(by.max()) + 4)


def weighted_mean(num, den, empty_below):
    """
    num / den per pixel (a quantity averaged along the rays, data/quantities.py), NaN where
    nothing is seen: den <= 0, or below empty_below x the 99th percentile of the positive den.
    """
    den = np.asarray(den, dtype=np.float64)
    pos = den[den > 0]
    floor = empty_below * np.percentile(pos, 99) if pos.size else 0.0
    seen = den > floor
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(seen, np.asarray(num, dtype=np.float64) / np.where(seen, den, 1.0), np.nan)


# ---------------------------------------------------------------------- colour


@njit(parallel=True, nogil=True, cache=True)
def _gas_index(sigma, lo, span):
    n = sigma.shape[0]
    out = np.empty(n, np.uint8)
    for i in prange(n):
        v = max(sigma[i], 1e-40)
        v = math.log10(v)
        v -= lo
        v /= span
        if v != v:  # NaN
            v = 0.0
        v = min(max(v, 0.0), 1.0)
        out[i] = np.uint8(v * 255)
    return out


def gas_index(sigma, clim):
    """Colormap index (uint8, any shape) of column densities [Msun/pc^2]: log scale between 10**clim[0] and 10**clim[1], float64."""
    lo, hi = clim
    a = np.ascontiguousarray(sigma, np.float64)
    return _gas_index(a.reshape(-1), float(lo), max(hi - lo, 1e-6)).reshape(a.shape)


@njit(parallel=True, nogil=True, cache=True)
def _gather(idx, table):
    ny, nx = idx.shape
    nc = table.shape[1]
    out = np.empty((ny, nx, nc), table.dtype)
    for i in prange(ny):
        for j in range(nx):
            for c in range(nc):
                out[i, j, c] = table[idx[i, j], c]
    return out


def gather(idx, table):
    """table[idx] for an (ny, nx) uint8 index and a (256, c) table: (ny, nx, c)."""
    return _gather(np.ascontiguousarray(idx), np.ascontiguousarray(table))


@njit(parallel=True, nogil=True, cache=True)
def _shade(idx, lut, show_gas, layer, over):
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
    """
    (ny, nx, 3) uint8: the gas colour lut[idx] (black if idx is None) with a star layer,
    float64, quantized: an RGB layer screen-blended, an RGBA one (premultiplied) drawn over.
    """
    show_gas = idx is not None
    if not show_gas:
        idx = np.zeros(layer.shape[:2], np.uint8)
    return _shade(np.ascontiguousarray(idx), lut, show_gas, np.ascontiguousarray(layer, np.float64), layer.shape[-1] == 4)
