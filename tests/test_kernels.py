# plouf: camera paths through SPH simulations, rendered with shamrock
# Copyright (c) 2026 the plouf authors
# SPDX-License-Identifier: CECILL-2.1
# plouf is licensed under the CeCILL 2.1 License, see LICENSE for more information

"""
The numba kernels (kernels/) against independent references written here in plain numpy
/ scipy (the formulas, brute force loops, conservation laws). The native renderer's
stamps are also checked against brute-force ray integrals in test_native_sph.py.
"""

import numpy as np
import pytest

from plouf.kernels import image, sph, stars
from plouf.path.camera import CamState
from plouf.render.stars import StarLight
from plouf.scenes.native.sph import column_render


def gas(n=20_000, seed=5):
    rng = np.random.default_rng(seed)
    pos = rng.normal(size=(n, 3)) * np.exp(rng.normal(scale=0.5, size=(n, 1)))
    h = 0.03 * np.exp(0.8 * np.linalg.norm(pos, axis=1))
    return pos, h, rng.uniform(0.5, 1.5, n)


INSIDE = CamState(pos=[0.1, -0.3, 0.05], target=[0, 0, 0], up=[0, 0, 1], fov=90)  # huge and whole-level particles


# ---------------------------------------------------------------------- image


def test_gas_index_is_the_log_scale():
    rng = np.random.default_rng(4)
    sigma = 10 ** rng.uniform(-2, 4, (90, 160))
    sigma[0, :3] = (0.0, np.nan, -1.0)  # empty, undefined, negative: the bottom of the scale
    ref = np.clip(np.nan_to_num((np.log10(np.maximum(sigma, 1e-40)) + 1.0) / 3.5, nan=0.0), 0, 1) * 255
    got = image.gas_index(sigma, (-1.0, 2.5))
    assert got.dtype == np.uint8 and got.shape == sigma.shape
    np.testing.assert_array_equal(got, ref.astype(np.uint8))
    np.testing.assert_array_equal(image.gas_index(sigma.ravel(), (-1.0, 2.5)), got.ravel())  # any shape


def test_gather_and_shade():
    rng = np.random.default_rng(1)
    idx = rng.integers(0, 256, (40, 70), dtype=np.uint8)
    lut = rng.uniform(0, 1, (256, 3)).astype(np.float32)
    lut8 = (lut * 255).astype(np.uint8)
    np.testing.assert_array_equal(image.gather(idx, lut8), lut8[idx])
    q = lambda v: (np.clip(v, 0, 1) * 255 + 0.5).astype(np.uint8)  # noqa: E731
    g = lut[idx].astype(np.float64)
    glow = rng.uniform(0, 0.6, (40, 70, 3))
    dots = np.concatenate([rng.uniform(0, 0.3, (40, 70, 3)), rng.uniform(0, 0.5, (40, 70, 1))], axis=2)
    np.testing.assert_array_equal(image.shade(idx, lut, glow), q(1 - (1 - g) * (1 - glow)))  # screen blend
    np.testing.assert_array_equal(image.shade(idx, lut, dots), q(g * (1 - dots[..., 3:]) + dots[..., :3]))  # over
    np.testing.assert_array_equal(image.shade(None, lut, glow), q(glow))  # no gas: black under the stars


@pytest.mark.parametrize("f", [2, 3, 8, 64])
def test_upsampling_is_scipy_zoom(f):
    """The native renderer's cubic upsampling of a coarse level: only the frame's pixels evaluated, scipy's zoom values."""
    from scipy.ndimage import zoom

    sub = np.random.default_rng(f).normal(size=(23, 31)) ** 2
    mg = 6
    ny, nx = (23 - 2 * mg) * f, (31 - 2 * mg) * f
    ref = zoom(sub, f, order=3, mode="nearest", grid_mode=True)[mg * f : mg * f + ny, mg * f : mg * f + nx]
    out = np.ones((ny, nx))
    image.upsample_add(out, sub, f, mg * f, mg * f)
    np.testing.assert_allclose(out - 1.0, ref, rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------- stars


def numpy_psf(sl, x, y, s, lam, spikes, angle):
    """The PSF formula of kernels.stars.psf, vectorised."""

    def moffat(r2, fwhm, beta):
        a2 = (fwhm / (2 * np.sqrt(2 ** (1 / beta) - 1))) ** 2
        return (beta - 1) / (np.pi * a2) * (1 + r2 / a2) ** -beta

    w = s * lam / 550.0
    r2 = x * x + y * y
    v = (1 - sl.HALO_FRAC - sl.SPIKE_FRAC * spikes) * moffat(r2, sl.CORE_FWHM * w, sl.CORE_BETA)
    v = v + sl.HALO_FRAC * moffat(r2, sl.HALO_FWHM * w, sl.HALO_BETA)
    if spikes:
        sw, L, a = 0.6 * sl.CORE_FWHM * w, 6.0 * w, np.radians(angle)
        u, vv = x * np.cos(a) - y * np.sin(a), x * np.sin(a) + y * np.cos(a)
        for along, across in ((u, vv), (vv, u)):
            v = v + sl.SPIKE_FRAC * np.exp(-0.5 * (across / sw) ** 2) / (np.sqrt(2 * np.pi) * sw) / (1 + (along / L) ** 2) / (2 * np.pi * L)
    return v


@pytest.mark.parametrize("spikes, angle", [(False, 0.0), (True, 0.0), (True, 30.0)])
def test_psf_table_integrates_the_psf_over_the_pixels(spikes, angle):
    sl = StarLight()
    R, over, s = 12, 2, 1.3
    K = stars.psf_table(R, over, s, sl.LAMBDA_RGB, spikes, angle, sl.CORE_FWHM, sl.CORE_BETA, sl.HALO_FWHM,
                        sl.HALO_BETA, sl.HALO_FRAC, sl.SPIKE_FRAC)  # fmt: skip
    assert K.shape == (over, over, 3, 2 * R + 1, 2 * R + 1) and K.dtype == np.float32
    sub = (np.arange(4) + 0.5) / 4 - 0.5
    ii = np.arange(-R, R + 1, dtype=float)
    for py, px in ((0, 0), (1, 0)):
        fy, fx = (py + 0.5) / over - 0.5, (px + 0.5) / over - 0.5
        for c in range(3):
            ref = sum(numpy_psf(sl, (ii + sx - fx)[None, :], (ii + sy - fy)[:, None], s, sl.LAMBDA_RGB[c], spikes, angle)
                      for sy in sub for sx in sub) / 16  # fmt: skip
            np.testing.assert_allclose(K[py, px, c], ref, rtol=1e-6, atol=1e-9)
    a2 = (2.0 / (2 * np.sqrt(2 ** (1 / 3) - 1))) ** 2  # Moffat of FWHM 2 px, beta 3: peak (beta - 1) / (pi a^2)
    assert stars.moffat(0.0, 2.0, 3.0) == pytest.approx(2 / (np.pi * a2), rel=1e-14)


def test_star_stamps_and_stretch():
    rng = np.random.default_rng(3)
    R, over, n = 6, 4, 40
    K = rng.uniform(0, 1, (over, over, 3, 2 * R + 1, 2 * R + 1)).astype(np.float32)
    F = rng.uniform(0, 2, (n, 3))
    ix, iy = rng.integers(-10, 70, n), rng.integers(-10, 50, n)  # some beyond the frame
    phx, phy = rng.integers(0, over, n), rng.integers(0, over, n)
    rad = rng.integers(-1, R + 1, n)  # -1: not drawn
    lin = np.zeros((40 + 2 * R, 60 + 2 * R, 3))
    stars.stamp_stars(lin, K, F, ix, iy, phx, phy, rad, R)
    P = 10 + 2 * R  # a reference canvas wide enough that no stamp is clipped, cropped to lin after
    ref = np.zeros((40 + 2 * P, 60 + 2 * P, 3))
    for k in np.flatnonzero(rad >= 0):
        r = rad[k]
        x0, y0 = ix[k] + P - r, iy[k] + P - r
        st = K[phy[k], phx[k], :, R - r : R + r + 1, R - r : R + r + 1].astype(np.float64)
        ref[y0 : y0 + 2 * r + 1, x0 : x0 + 2 * r + 1] += np.moveaxis(st, 0, -1) * F[k]
    np.testing.assert_allclose(lin, ref[P - R : P + 40 + R, P - R : P + 60 + R], rtol=1e-12, atol=1e-12)

    img = rng.uniform(0, 3, (30, 50, 3)) ** 3
    img[0, 0] = 0.0
    Is, Iw, g = 0.02, 1.5, 10.0**0.3
    I = img.mean(axis=-1, keepdims=True) * g
    with np.errstate(divide="ignore", invalid="ignore"):
        out = img * g * np.where(I > 0, np.arcsinh(I / Is) / np.arcsinh(Iw / Is) / I, 0.0)
    over_ = np.maximum(out.max(axis=-1, keepdims=True), 1.0)
    ref = np.clip(out / over_ * (1 / over_) + (1 - 1 / over_), 0.0, 1.0)
    np.testing.assert_allclose(stars.stretch(img, 0.3, Is, Iw), ref, rtol=1e-12, atol=1e-14)


# ---------------------------------------------------------------------- sph stamps


def test_stamps_mixed_widths_and_normalised_mass():
    """Stamps of any widths in one call: each as drawn alone; normalised particles deposit exactly their mass."""
    rng = np.random.default_rng(7)
    n, pad = 300, 30
    x, y = rng.uniform(0, 100, n), rng.uniform(0, 60, n)
    a, b = rng.uniform(-0.3, 0.3, n), rng.uniform(-0.2, 0.2, n)
    hp = rng.uniform(0.3, 5.0, n)
    k = np.ceil(sph.SUPPORT * hp * 1.2).astype(np.int64)
    norm = hp < 1.5
    amp = rng.uniform(0.5, 2.0, n)
    img = np.zeros((60 + 2 * pad, 100 + 2 * pad))
    miss = sph.deposit_stamps(img, pad, x, y, a, b, 0.002, hp, amp, norm, k)
    one = np.zeros_like(img)
    for kk in np.unique(k):  # grouped by width, as separate calls
        g = k == kk
        sph.deposit_stamps(one, pad, x[g], y[g], a[g], b[g], 0.002, hp[g], amp[g], norm[g], int(kk))
    np.testing.assert_allclose(img, one, rtol=1e-12, atol=1e-12 * img.max())
    alone = np.zeros_like(img)
    sph.deposit_stamps(alone, pad, x[norm & ~miss], y[norm & ~miss], a[norm & ~miss], b[norm & ~miss], 0.002,
                       hp[norm & ~miss], amp[norm & ~miss], np.ones((norm & ~miss).sum(), bool), k[norm & ~miss])  # fmt: skip
    assert alone.sum() == pytest.approx(amp[norm & ~miss].sum(), rel=1e-6)


def test_native_renderer_does_not_depend_on_the_threads():
    import numba

    pos, h, m = gas()
    n = numba.get_num_threads()
    try:
        numba.set_num_threads(1)
        one = column_render(pos, h, m, INSIDE, 240, 135)
        numba.set_num_threads(n)
        many = column_render(pos, h, m, INSIDE, 240, 135)
    finally:
        numba.set_num_threads(n)
    np.testing.assert_array_equal(one, many)  # bands of rows: one fixed order per pixel


def test_native_renderer_can_be_cancelled_in_the_stamps():
    from plouf.scenes import Cancelled

    pos, h, m = gas()
    calls = []

    def check():
        calls.append(1)
        if len(calls) > 2:
            raise Cancelled

    with pytest.raises(Cancelled):
        column_render(pos, h, m, INSIDE, 240, 135, check=check)
    assert len(calls) == 3  # stopped at the third check


def test_weighted_mean_leaves_out_what_is_not_seen():
    """num / den, NaN where den <= 0 or below empty_below x its 99th percentile (residues of nothing)."""
    from plouf.kernels.image import weighted_mean

    den = np.array([[1.0, 2.0, 0.0, -1e-20], [1e-9, 1e-5, 3.0, 4.0]])
    num = 5.0 * den
    r = weighted_mean(num, den, 1e-6)
    np.testing.assert_allclose(r[np.isfinite(r)], 5.0)
    assert np.isnan(r).tolist() == [[False, False, True, True], [True, False, False, False]]
    assert np.isnan(weighted_mean(np.zeros((2, 2)), np.zeros((2, 2)), 1e-6)).all()


def test_slice_deposit_is_the_sph_interpolation_on_the_plane():
    """Every pixel centre: sum w W(r/h)/h^3 (M4, 3D), r the distance to the particle; parallel = serial."""
    from plouf.kernels.sph import slice_deposit

    rng = np.random.default_rng(3)
    n, nx, ny, ps = 300, 40, 30, 0.1
    sx, sy = rng.uniform(-5, 45, n), rng.uniform(-5, 35, n)
    dz, h = rng.uniform(-0.6, 0.6, n), rng.uniform(0.05, 0.5, n)
    w = rng.uniform(0.5, 2, (2, n))
    got = slice_deposit(sx, sy, dz, h, w, ps, nx, ny)
    np.testing.assert_array_equal(got, slice_deposit(sx, sy, dz, h, w, ps, nx, ny, parallel=False))
    ys, xs = np.mgrid[0:ny, 0:nx] + 0.5
    r = np.sqrt(((xs[None] - sx[:, None, None]) * ps) ** 2 + ((ys[None] - sy[:, None, None]) * ps) ** 2 + dz[:, None, None] ** 2)
    q = r / h[:, None, None]
    W = np.where(q < 1, 1 - 1.5 * q**2 + 0.75 * q**3, np.where(q < 2, 0.25 * (2 - q) ** 3, 0)) / np.pi / h[:, None, None] ** 3
    np.testing.assert_allclose(got, np.tensordot(w, W, 1), rtol=1e-12, atol=1e-12)
