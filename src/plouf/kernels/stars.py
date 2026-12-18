# plouf: camera paths through SPH simulations, rendered with shamrock
# Copyright (c) 2026 the plouf authors
# SPDX-License-Identifier: CECILL-2.1
# plouf is licensed under the CeCILL 2.1 License, see LICENSE for more information

"""
Star kernels (render/stars.StarLight holds the look constants and calls them): the
analytic point spread function and its table of pixel-integrated stamps, the stamping of
stars on a flux image, and the asinh stretch. float64.
"""

import math

import numpy as np
from numba import njit, prange


@njit(nogil=True, cache=True)
def moffat(r2, fwhm, beta):
    """Moffat profile at squared radius r2 [px^2], unit integral over the plane (scalar)."""
    a2 = (fwhm / (2 * math.sqrt(2 ** (1 / beta) - 1))) ** 2
    return (beta - 1) / (math.pi * a2) * (1 + r2 / a2) ** -beta


@njit(nogil=True, cache=True)
def psf(x, y, w, spikes, ca, sa, core_fwhm, core_beta, halo_fwhm, halo_beta, halo_frac, spike_frac):
    """
    The PSF (unit integral) at offset x, y [px, y down]: a Moffat core and halo, and 4
    spikes (spikes: 1.0 or 0.0) along the angle of cosine ca, sine sa (counterclockwise on
    screen), thin across, ~1/r^2 along. w: size factor times wavelength / 550 nm (sizes
    scale with it, so the spikes are longer in the red).
    """
    r2 = x * x + y * y
    v = (1 - halo_frac - spike_frac * spikes) * moffat(r2, core_fwhm * w, core_beta) + halo_frac * moffat(r2, halo_fwhm * w, halo_beta)
    if spikes > 0:
        sw = 0.6 * core_fwhm * w
        L = 6.0 * w
        u = x * ca - y * sa  # along the first spike pair (y is down)
        vv = x * sa + y * ca
        g = math.sqrt(2 * math.pi) * sw
        spk = math.exp(-0.5 * (vv / sw) ** 2) / g / (1 + (u / L) ** 2) / (2 * math.pi * L)
        spk = spk + math.exp(-0.5 * (u / sw) ** 2) / g / (1 + (vv / L) ** 2) / (2 * math.pi * L)
        v = v + spike_frac * spk
    return v


@njit(parallel=True, nogil=True, cache=True)
def _psf_table(R, over, s, lam, spikes, angle, core_fwhm, core_beta, halo_fwhm, halo_beta, halo_frac, spike_frac):
    n = 2 * R + 1
    K = np.zeros((over, over, 3, n, n), np.float32)
    ca, sa = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    for ph in prange(over * over):
        py, px = ph // over, ph % over
        fy, fx = (py + 0.5) / over - 0.5, (px + 0.5) / over - 0.5  # star offset inside its pixel
        acc = np.zeros((3, n, n))
        for isy in range(4):
            sy = (isy + 0.5) / 4 - 0.5
            for isx in range(4):
                sx = (isx + 0.5) / 4 - 0.5
                for c in range(3):
                    w = s * lam[c] / 550.0
                    for i in range(n):
                        for j in range(n):
                            acc[c, i, j] += psf((j - R) + sx - fx, (i - R) + sy - fy, w, spikes, ca, sa, core_fwhm,
                                                core_beta, halo_fwhm, halo_beta, halo_frac, spike_frac)  # fmt: skip
        for c in range(3):
            for i in range(n):
                for j in range(n):
                    K[py, px, c, i, j] = acc[c, i, j] / 16.0
    return K


def psf_table(R, over, s, lam_rgb, spikes, angle, core_fwhm, core_beta, halo_fwhm, halo_beta, halo_frac, spike_frac):
    """
    The PSF integrated over each pixel (4x4 sub-samples) for each sub-pixel phase of the
    star: (over, over, 3, n, n) float32, n = 2R + 1. s: size factor; lam_rgb [nm]; angle
    of the spikes [degrees]; the rest as psf. Each phase in parallel.
    """
    return _psf_table(
        int(R), int(over), float(s), np.asarray(lam_rgb, np.float64), 1.0 if spikes else 0.0, float(angle),
        float(core_fwhm), float(core_beta), float(halo_fwhm), float(halo_beta), float(halo_frac), float(spike_frac),
    )  # fmt: skip


@njit(nogil=True, cache=True)
def _stamp_stars(lin, K, F, ix, iy, phx, phy, rad, R):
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


def stamp_stars(lin, K, F, ix, iy, phx, phy, rad, R):
    """
    Add each star's PSF stamp (table K of psf_table, phase phy, phx, cut to radius rad, -1:
    none) times its flux F (N, 3) to lin, a (ny + 2R, nx + 2R, 3) image padded by R; ix, iy:
    the stars' pixels in the unpadded frame. In order, star by star.
    """
    _stamp_stars(lin, K, np.asarray(F, np.float64), ix.astype(np.int64), iy.astype(np.int64),
                 phx.astype(np.int64), phy.astype(np.int64), np.asarray(rad, np.int64), int(R))  # fmt: skip


@njit(parallel=True, nogil=True, cache=True)
def _stretch(img, g, Is, Iw):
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
            w = 1.0 - 1.0 / over  # how far above white: blend toward white
            for c in range(3):
                out[i, j, c] = min(max(out[i, j, c] / over * (1 - w) + w, 0.0), 1.0)
    return out


def stretch(img, exposure, Is, Iw):
    """
    Linear RGB flux image -> display RGB in [0, 1]: asinh of the mean intensity times
    10**exposure (soft below Is, white at Iw), colours kept, highlights blended to white.
    """
    return _stretch(np.ascontiguousarray(img, np.float64), 10.0**exposure, float(Is), float(Iw))
