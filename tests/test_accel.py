# plouf: camera paths through SPH simulations, rendered with shamrock
# Copyright (c) 2026 the plouf authors
# SPDX-License-Identifier: CECILL-2.1
# plouf is licensed under the CeCILL 2.1 License, see LICENSE for more information

"""
The numpy / numba switch (render/accel.py): the numba kernels give the numpy results
(the reference) on the renders and the proxy. The whole suite also runs under either one
(PLOUF_COMPUTE=numpy / numba ./plouf test).
"""

import numpy as np
import pytest

from plouf.path.camera import CamState
from plouf.path.campath import DEFAULT_LOOK
from plouf.render import accel, compose, sph
from plouf.render.stars import StarLight

needs_numba = pytest.mark.skipif(not accel.numba_available(), reason="numba not installed")


@pytest.fixture
def use():
    """use("numpy") / use("numba"): the compute of this test (restored after)."""
    prev = accel._active
    yield accel.set_compute
    accel._active = prev


def both(use, fn):
    """fn() with numpy, then with numba."""
    use("numpy")
    a = fn()
    use("numba")
    return a, fn()


def gas(n=20_000, seed=5):
    rng = np.random.default_rng(seed)
    pos = rng.normal(size=(n, 3)) * np.exp(rng.normal(scale=0.5, size=(n, 1)))
    h = 0.03 * np.exp(0.8 * np.linalg.norm(pos, axis=1))
    return pos, h, rng.uniform(0.5, 1.5, n)


CAMERAS = {
    "far": CamState(pos=[0, -8, 2], target=[0, 0, 0], up=[0, 0, 1], fov=40),
    "inside": CamState(pos=[0.1, -0.3, 0.05], target=[0, 0, 0], up=[0, 0, 1], fov=90),  # huge and whole-level particles
    "wide, lens shift": CamState(pos=[0, -5, 1], target=[0, 0, 0], up=[0, 0, 1], fov=100, shift=0.05),
}


def test_the_switch(use, monkeypatch):
    assert use("numpy") == "numpy" and not accel.use_numba()
    with pytest.raises(ValueError):
        use("cuda")
    monkeypatch.setattr(accel, "numba_available", lambda: False)
    assert use("auto") == "numpy"  # no numba: numpy
    with pytest.raises(ImportError):
        use("numba")
    monkeypatch.setenv("PLOUF_COMPUTE", "numpy")
    assert use(None) == "numpy"  # from the environment


@needs_numba
def test_auto_takes_numba_when_installed(use):
    assert use("auto") == "numba" and accel.use_numba()


@needs_numba
@pytest.mark.parametrize("cam", CAMERAS)
def test_numba_sph_renderer_is_the_numpy_one(use, cam):
    pos, h, m = gas()
    a, b = both(use, lambda: sph.column_render(pos, h, m, CAMERAS[cam], 240, 135))
    np.testing.assert_allclose(b, a, rtol=1e-5, atol=1e-9 * a.max())  # summation order only


@needs_numba
def test_numba_sph_renderer_does_not_depend_on_the_threads(use):
    import numba

    pos, h, m = gas()
    use("numba")
    n = numba.get_num_threads()
    try:
        numba.set_num_threads(1)
        one = sph.column_render(pos, h, m, CAMERAS["inside"], 240, 135)
        numba.set_num_threads(n)
        many = sph.column_render(pos, h, m, CAMERAS["inside"], 240, 135)
    finally:
        numba.set_num_threads(n)
    np.testing.assert_array_equal(one, many)  # bands of rows: one fixed order per pixel


@needs_numba
def test_numba_sph_renderer_can_be_cancelled(use):
    from plouf.render.backend import Cancelled

    pos, h, m = gas()
    use("numba")
    calls = []

    def check():
        calls.append(1)
        if len(calls) > 2:
            raise Cancelled

    with pytest.raises(Cancelled):
        sph.column_render(pos, h, m, CAMERAS["inside"], 240, 135, check=check)


@needs_numba
@pytest.mark.parametrize("cam", CAMERAS)
@pytest.mark.parametrize("size", [(320, 180), (843, 474)])
def test_numba_proxy_splat_is_the_numpy_one(use, cam, size):
    pos, h, _ = gas()
    pts, hh = pos.astype(np.float32), h.astype(np.float32)
    for k in (1, 2):  # the full sample, and the strided half the viewfinder splats while moving
        a, b = both(use, lambda: compose.splat_sph(pts[::k], hh[::k], 1e-3 * k, CAMERAS[cam], *size, np.float32))
        assert a.dtype == b.dtype == np.float32
        np.testing.assert_allclose(b, a, rtol=1e-4, atol=1e-6 * a.max())  # float32 rounding
    w = np.random.default_rng(0).uniform(0.5, 2.0, len(pts)) * 1e-3  # per particle weights
    a, b = both(use, lambda: compose.splat_sph(pts, hh, w, CAMERAS[cam], *size))
    assert b.dtype == np.float64
    np.testing.assert_allclose(b, a, rtol=1e-4, atol=1e-6 * a.max())


@needs_numba
def test_numba_star_layer_is_the_numpy_one(use):
    rng = np.random.default_rng(2)
    pos, mass = rng.normal(size=(300, 3)), 10 ** rng.uniform(-1, 1.7, 300)
    st = CAMERAS["far"]
    for look in (dict(DEFAULT_LOOK), dict(DEFAULT_LOOK, spike_angle=30.0, psf_scale=1.3), dict(DEFAULT_LOOK, star_spikes=False)):

        def layer():
            sl = StarLight()  # its own PSF table cache
            lum, _ = sl.luminosities(mass)
            return sl.kernels(320, look["psf_scale"], look["star_spikes"], angle=look["spike_angle"])[0], sl.render(
                st, pos, lum, None, 320, 180, look, 1.0, 4.0
            )

        (ka, la), (kb, lb) = both(use, layer)
        np.testing.assert_allclose(kb, ka, rtol=1e-5, atol=1e-7 * ka.max())
        np.testing.assert_allclose(lb, la, rtol=1e-6, atol=1e-9)


@needs_numba
def test_numba_compose_is_the_numpy_one(use):
    """Gas index, colormap, discs and star blend: the same pixels (a colour index at most one step off, on a boundary)."""
    rng = np.random.default_rng(4)
    st = CamState(pos=[0, -10, 0], target=[0, 0, 0], up=[0, 0, 1], clim=(-1.0, 2.5))
    sigma = 10 ** rng.uniform(-2, 4, (90, 160))
    sinks = {"core_pos": rng.normal(scale=0.5, size=(6, 3)), "core_racc": rng.uniform(0.01, 0.3, 6)}
    a, b = both(use, lambda: compose.gas_index(sigma, st.clim))
    assert np.abs(a.astype(int) - b).max() <= 1 and (a == b).mean() > 0.999
    screen = rng.uniform(0, 0.6, (90, 160, 3))
    over = np.concatenate([rng.uniform(0, 0.3, (90, 160, 3)), rng.uniform(0, 0.5, (90, 160, 1))], axis=2)
    for layer in (None, screen, over):
        for look in (DEFAULT_LOOK, dict(DEFAULT_LOOK, sinks="cluster"), dict(DEFAULT_LOOK, show_gas=False)):
            a, b = both(use, lambda: compose.compose(sigma, st, look, sinks, layer, "t = 1 Myr"))
            assert a.dtype == b.dtype == np.uint8
            assert np.abs(a.astype(int) - b).max() <= 3 and (a == b).all(axis=2).mean() > 0.999


@needs_numba
@pytest.mark.parametrize("f", [2, 3, 8, 64])
def test_numba_upsampling_is_scipy_zoom(f):
    """column_render's cubic upsampling of a coarse level: only the frame's pixels evaluated, scipy's zoom values."""
    from scipy.ndimage import zoom

    from plouf.render import numba_kernels as nk

    sub = np.random.default_rng(f).normal(size=(23, 31)) ** 2
    mg = 6
    ny, nx = (23 - 2 * mg) * f, (31 - 2 * mg) * f
    ref = zoom(sub, f, order=3, mode="nearest", grid_mode=True)[mg * f : mg * f + ny, mg * f : mg * f + nx]
    out = np.ones((ny, nx))
    nk.upsample_add(out, sub, f, mg * f, mg * f)
    np.testing.assert_allclose(out - 1.0, ref, rtol=1e-12, atol=1e-12)
