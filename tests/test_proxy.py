# plouf: camera paths through SPH simulations, rendered with shamrock
# Copyright (c) 2026 the plouf authors
# SPDX-License-Identifier: CECILL-2.1
# plouf is licensed under the CeCILL 2.1 License, see LICENSE for more information

"""The instant views' helpers (render/proxy.py): approximate on purpose, never in a real render."""

import numpy as np
import pytest

from plouf.path.camera import CamState, pixel_size
from plouf.render.compose import compose
from plouf.render.proxy import splat_column

LOOK = {"cmap": "inferno", "show_gas": True, "show_cores": True, "core_radius": None, "core_color": [1.0, 0.27, 0.0],
        "sinks": "cluster"}


def view():
    return CamState(pos=[0, -10, 0], target=[0, 0, 0], up=[0, 0, 1], clim=(0.0, 2.0))


def test_splat_conserves_mass():
    """Particles in the plane of the target: sum of column x pixel area = total mass."""
    rng = np.random.default_rng(0)
    pts = np.c_[rng.uniform(-1, 1, 5000), np.zeros(5000), rng.uniform(-1, 1, 5000)]
    st = view()
    img = splat_column(pts, 0.01, st, 200, 100, smooth=0.7)
    area = pixel_size(st, 10.0, 100) ** 2
    assert img.sum() * area == pytest.approx(50.0, rel=1e-6)


def test_proxy_splat_with_smoothing_lengths():
    """splat_sph: the column of the particles (mass kept), each as wide as its kernel on screen."""
    from plouf.render.proxy import SPLAT_SIGMA_H, splat_sph

    st = view()
    for h in (1e-4, 0.05, 0.4):  # below a pixel, a few pixels, tens of pixels (coarse grids)
        img = splat_sph(np.zeros((1, 3)), np.array([h]), 2.0, st, 320, 180)
        assert img.sum() * pixel_size(st, st.distance, 180) ** 2 == pytest.approx(2.0, rel=0.01)
        sig_px = max(SPLAT_SIGMA_H * h / pixel_size(st, st.distance, 180), 0.7)
        prof = img[90]
        width = np.sqrt(np.sum(prof * (np.arange(320) + 0.5 - 160) ** 2) / prof.sum())
        assert width == pytest.approx(np.sqrt(sig_px**2 + 1 / 12), rel=0.25)  # Gaussian of the kernel's width


@pytest.mark.parametrize("shift", [0.0, 0.1])
def test_proxy_splat_puts_points_where_project_does(shift):
    """splat_sph's float32 projection (kernels/splat.py): each point lands at project()'s position, lens shift included."""
    from plouf.path.camera import project
    from plouf.render.proxy import splat_sph

    st = view()
    st.shift = shift
    pts = np.array([[0.3, 0.0, 0.2], [-0.5, 1.0, -0.1], [0.0, -30.0, 0.0]])  # the last one behind the camera
    sx, sy, _ = project(st, pts, 320, 180)
    for i in range(2):
        img = splat_sph(pts[i : i + 1], np.array([1e-5]), 1.0, st, 320, 180)
        ys, xs = np.mgrid[0:180, 0:320] + 0.5
        cx, cy = (img * xs).sum() / img.sum(), (img * ys).sum() / img.sum()
        assert cx == pytest.approx(sx[i], abs=0.05) and cy == pytest.approx(sy[i], abs=0.05)
    assert not splat_sph(pts[2:], np.array([1e-5]), 1.0, st, 320, 180).any()


def test_proxy_frame_is_compose_within_one_colormap_step():
    """proxy_frame (viewfinder only): compose's pixels, packed 0xffRRGGBB, the float32 index at most one step off."""
    from plouf.render.compose import disc_cover, gas_index, lut8, sink_discs
    from plouf.render.proxy import gas_index_fast, proxy_frame

    st = view()
    rng = np.random.default_rng(1)
    sigma = 10 ** rng.uniform(-1, 4, (90, 160))
    sinks = {"core_pos": rng.normal(scale=0.5, size=(6, 3)), "core_racc": rng.uniform(0.01, 0.3, 6)}
    exact, fast = gas_index(sigma, st.clim), gas_index_fast(sigma, st.clim)
    assert np.abs(exact.astype(int) - fast).max() <= 1 and (exact == fast).mean() > 0.99
    for look in (LOOK, dict(LOOK, sinks="markers"), dict(LOOK, show_gas=False)):
        px = proxy_frame(sigma, st, look, sinks)
        assert px.dtype == np.uint32 and px.shape == sigma.shape and ((px >> 24) == 0xFF).all()
        rgb = np.stack([(px >> 16) & 0xFF, (px >> 8) & 0xFF, px & 0xFF], axis=-1).astype(np.uint8)
        ref = compose(sigma, st, look, sinks, None, None)
        same = (exact == fast) if look["show_gas"] else np.ones(sigma.shape, bool)
        np.testing.assert_array_equal(rgb[same], ref[same])
        if look["show_gas"]:  # elsewhere (off the discs): the neighbouring colour of the colormap
            discs = np.zeros(sigma.size, bool)
            discs[disc_cover(90, 160, *sink_discs(st, look, sinks, 160, 90)[:3])[0]] = True
            off = ~same & ~discs.reshape(sigma.shape)
            np.testing.assert_array_equal(rgb[off], lut8("inferno")[fast][off])


def test_renders_keep_full_precision():
    """The approximations of the instant views stay out of the render path: float64 columns, exact index."""
    from plouf.render.compose import gas_index
    from plouf.render.proxy import splat_sph

    st = view()
    assert splat_sph(np.zeros((1, 3)), np.array([0.05]), 2.0, st, 32, 18).dtype == np.float64  # default: as before
    # two columns 1e-9 dex apart around a colour step boundary: float64 tells them apart, float32 cannot
    edge = 10 ** (st.clim[0] + 100 / 255 * (st.clim[1] - st.clim[0]))
    sig = np.array([[edge * (1 - 1e-9), edge * (1 + 1e-9)]])
    idx = gas_index(sig, st.clim)
    assert idx[0, 1] - idx[0, 0] == 1


def test_real_renders_never_import_the_proxy_helpers():
    """render/proxy.py (float32, tables) is for the instant views: the render process and the batch renderer do not load it."""
    import subprocess
    import sys

    code = ("import sys, plouf.render.server, plouf.render.frame, plouf.render_movie, plouf.scenes.native.sph; "
            "print('plouf.render.proxy' in sys.modules)")  # fmt: skip
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


def test_proxy_blends_layers_like_compose():
    """Several layers in the proxy: about the pixels of compose's blend (float32, the fast colour index)."""
    from plouf.path.camera import CamState
    from plouf.render.compose import compose
    from plouf.render.proxy import proxy_frame

    rng = np.random.default_rng(4)
    gas = (10 ** rng.uniform(-1, 4, (90, 160))).astype(np.float32)
    dust = (10 ** rng.uniform(-3, 2, (90, 160))).astype(np.float32)
    st = CamState(pos=[0, -5, 0], target=[0, 0, 0], up=[0, 0, 1], clim=(0.1, 3.5), layers={"dust/0": {"clim": (-2.0, 1.0)}})
    look = {"layers": {"gas": {"cmap": "inferno"}, "dust/0": {"show": True, "cmap": "viridis", "opacity": 0.7}}, "show_cores": False}
    from plouf.path.campath import layer_looks

    planes = [(gas.astype(float) if n == "gas" else dust.astype(float), o) for n, o in layer_looks(look, st)]
    want = compose(planes, st, look).astype(int)
    px = proxy_frame(gas, st, look, None, {"dust/0": dust})
    got = np.stack([(px >> 16) & 255, (px >> 8) & 255, px & 255], axis=-1).astype(int)
    assert np.abs(got - want).mean() < 1.5
    gas_only = proxy_frame(gas, st, look)  # no preview of the dust yet: the gas alone, as before
    np.testing.assert_array_equal(gas_only, proxy_frame(gas, st, {"layers": {"gas": {"cmap": "inferno"}}, "show_cores": False}))


@pytest.mark.parametrize("x", [0.0, 0.9])
def test_points_wider_than_the_frame_keep_their_brightness(x):
    """A particle, or a cell, beside the camera: its Gaussian, whatever its width on screen and even centred out of the frame."""
    from plouf.path.camera import CamState, pixel_size
    from plouf.render.proxy import SPLAT_SIGMA_H, splat_sph

    st, nx, ny = CamState(pos=[0, -1, 0], target=[0, 0, 0], up=[0, 0, 1], fov=40), 320, 180
    px = pixel_size(st, 1.0, ny)
    for h in (1.0, 5.0) if x else (0.3, 1.0, 5.0):
        s = SPLAT_SIGMA_H * h
        ys, xs = np.mgrid[:ny, :nx] + 0.5
        ref = 2.0 * np.exp(-(((xs - nx / 2) * px - x) ** 2 + ((ys - ny / 2) * px) ** 2) / (2 * s * s)) / (2 * np.pi * s * s)
        img = splat_sph(np.array([[x, 0, 0]]), np.array([h]), 2.0, st, nx, ny)
        np.testing.assert_allclose(img, ref, atol=0.12 * ref.max())


def test_mass_sphere():
    """What the views are framed on follows the mass, not the number of points."""
    from plouf.gui.livecamera import mass_sphere

    rng = np.random.default_rng(0)
    pos = rng.normal(size=(5000, 3))
    c, r = mass_sphere(pos, 0.1, 0.9)
    np.testing.assert_array_equal(c, np.median(pos, axis=0))
    assert r == np.percentile(np.linalg.norm(pos - c, axis=1), 90)
    c2, r2 = mass_sphere(pos, np.full(5000, 0.1), 0.9)
    np.testing.assert_allclose([*c2, r2], [*c, r], atol=0.01)
    void = np.concatenate([pos, 100 * rng.random((20000, 3))])  # many cells, nearly no mass
    c3, r3 = mass_sphere(void, np.r_[np.full(5000, 0.1), np.full(20000, 1e-9)], 0.9)
    np.testing.assert_allclose([*c3, r3], [*c, r], atol=0.01)
