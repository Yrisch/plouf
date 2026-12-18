# plouf: camera paths through SPH simulations, rendered with shamrock
# Copyright (c) 2026 the plouf authors
# SPDX-License-Identifier: CECILL-2.1
# plouf is licensed under the CeCILL 2.1 License, see LICENSE for more information

"""Gas colours, proxy splats, cores and labels (render/compose.py)."""

import numpy as np
import pytest

from plouf.path.camera import CamState, pixel_size
from plouf.render.compose import compose, core_radius, draw_label, gas_rgb, lut, splat_column

LOOK = {"cmap": "inferno", "show_gas": True, "show_cores": True, "core_radius": None, "core_color": [1.0, 0.27, 0.0],
        "sinks": "cluster"}


def view():
    return CamState(pos=[0, -10, 0], target=[0, 0, 0], up=[0, 0, 1], clim=(0.0, 2.0))


def test_gas_rgb_maps_the_log_range_to_the_colormap():
    rgb = gas_rgb(np.array([[1e-5, 1.0, 100.0, 1e9]]), (0.0, 2.0), "inferno")
    np.testing.assert_array_equal(rgb[0, 0], lut("inferno")[0])
    np.testing.assert_array_equal(rgb[0, 1], lut("inferno")[0])
    np.testing.assert_array_equal(rgb[0, 2], lut("inferno")[255])
    np.testing.assert_array_equal(rgb[0, 3], lut("inferno")[255])


def test_splat_conserves_mass():
    """Particles in the plane of the target: sum of column x pixel area = total mass."""
    rng = np.random.default_rng(0)
    pts = np.c_[rng.uniform(-1, 1, 5000), np.zeros(5000), rng.uniform(-1, 1, 5000)]
    st = view()
    img = splat_column(pts, 0.01, st, 200, 100, smooth=0.7)
    area = pixel_size(st, 10.0, 100) ** 2
    assert img.sum() * area == pytest.approx(50.0, rel=1e-6)


def test_core_radius_physical_or_override():
    sinks = {"core_racc": np.array([0.02, 0.03])}
    np.testing.assert_array_equal(core_radius(LOOK, sinks), [0.02, 0.03])
    assert core_radius(dict(LOOK, core_radius=0.3), sinks) == 0.3
    np.testing.assert_array_equal(core_radius(dict(LOOK, core_radius=0.0), sinks), [0.02, 0.03])


def test_compose_draws_cores_stars_and_label():
    st = view()
    sigma = np.full((100, 200), 10.0)
    sinks = {"core_pos": np.array([[0.0, 0.0, 0.0]]), "core_racc": np.array([0.5])}
    out = compose(sigma, st, LOOK, sinks, None, None)
    assert out.shape == (100, 200, 3) and out.dtype == np.uint8
    np.testing.assert_array_equal(out[50, 100], [255, 69, 0])  # core colour at the centre
    assert (out[5, 5] == np.round(lut("inferno")[127] * 255)).all()  # gas half way in the log range
    stars = np.zeros((100, 200, 3))
    stars[10, 10] = 1.0
    assert (compose(sigma, st, LOOK, sinks, stars, None)[10, 10] == 255).all()  # screen blend
    dots = np.zeros((100, 200, 4))
    dots[10, 10] = [0.5, 0.25, 0.0, 0.5]  # premultiplied RGBA: half opaque (1, 0.5, 0)
    gas = lut("inferno")[127].astype(float)
    expected = np.round((gas * 0.5 + [0.5, 0.25, 0.0]) * 255 + 1e-9)
    np.testing.assert_allclose(compose(sigma, st, LOOK, sinks, dots, None)[10, 10], expected, atol=1)  # drawn over
    lab = compose(sigma, st, dict(LOOK, label_size=200), None, None, "t = 1.00 Myr")  # 18 px on this 100 px frame
    changed = (lab != compose(sigma, st, LOOK, None, None, None)).any(axis=2)
    assert changed[60:, 100:].any() and not changed[:60].any()  # text bottom right
    assert lab[changed].max() > 240  # in white
    dark = compose(sigma, st, dict(LOOK, show_gas=False, show_cores=False), sinks, None, None)
    assert dark.max() == 0


def test_label_size_is_a_parameter_scaled_with_the_frame_height():
    """label_size px on a 1080 px tall frame: twice the size -> twice as tall, same look in a draft."""

    def text_height(ny, size):
        img = draw_label(np.zeros((ny, 2 * ny, 3), np.uint8), "t = 1.00 Myr", size)
        rows = np.flatnonzero(img.max(axis=(1, 2)) > 128)
        return rows[-1] - rows[0] + 1

    h = text_height(1080, 36)
    assert h > 20  # a scalable font, not the 11 px bitmap fallback
    assert text_height(1080, 72) == pytest.approx(2 * h, rel=0.1)
    assert text_height(540, 36) == pytest.approx(h / 2, rel=0.1)


def test_markers_have_a_minimum_size_and_their_colour():
    st = view()
    sigma = np.full((108, 192), 1e-6)  # no gas visible
    sinks = {"core_pos": np.array([[0.0, 0.0, 0.0]]), "core_racc": np.array([1e-6])}  # a tiny accretion radius
    look = dict(LOOK, sinks="markers", marker_size=10.0, marker_color=[0.0, 1.0, 0.0])
    out = compose(sigma, st, look, sinks, None, None)
    green = (out[..., 1] > 200) & (out[..., 0] < 50)
    assert 1 <= green.sum() <= 8  # 10 px radius on a 1080 px frame: 1 px here, still visible
    big = compose(np.full((1080, 1920), 1e-6), st, look, sinks, None, None)
    ys, xs = np.nonzero((big[..., 1] > 200) & (big[..., 0] < 50))
    assert 9 <= (xs.max() - xs.min() + 1) / 2 <= 11


def test_compose_without_star_layer_is_the_same_frame_as_with_the_float_path():
    """The fast path of the instant views (uint8 colormap, discs blended in their box) changes no pixel."""
    from plouf.render.compose import _quantize, draw_discs, gas_rgb, sink_discs

    st = view()
    rng = np.random.default_rng(0)
    sigma = 10 ** rng.uniform(-1, 4, (90, 160))
    sinks = {"core_pos": rng.normal(scale=0.5, size=(6, 3)), "core_racc": rng.uniform(0.01, 0.3, 6)}
    for look in (LOOK, dict(LOOK, sinks="markers"), dict(LOOK, show_gas=False)):
        ref = gas_rgb(sigma, st.clim, "inferno").astype(np.float64) if look["show_gas"] else np.zeros((90, 160, 3))
        draw_discs(ref, *sink_discs(st, look, sinks, 160, 90))
        np.testing.assert_array_equal(compose(sigma, st, look, sinks, None, None), _quantize(ref))


def test_proxy_splat_with_smoothing_lengths():
    """splat_sph: the column of the particles (mass kept), each as wide as its kernel on screen."""
    from plouf.render.compose import SPLAT_SIGMA_H, splat_sph

    st = view()
    for h in (1e-4, 0.05, 0.4):  # below a pixel, a few pixels, tens of pixels (coarse grids)
        img = splat_sph(np.zeros((1, 3)), np.array([h]), 2.0, st, 320, 180)
        assert img.sum() * pixel_size(st, st.distance, 180) ** 2 == pytest.approx(2.0, rel=0.01)
        sig_px = max(SPLAT_SIGMA_H * h / pixel_size(st, st.distance, 180), 0.7)
        prof = img[90]
        width = np.sqrt(np.sum(prof * (np.arange(320) + 0.5 - 160) ** 2) / prof.sum())
        assert width == pytest.approx(np.sqrt(sig_px**2 + 1 / 12), rel=0.25)  # Gaussian of the kernel's width


def test_proxy_frame_is_compose_within_one_colormap_step():
    """proxy_frame (viewfinder only): compose's pixels, packed 0xffRRGGBB, the float32 index at most one step off."""
    from plouf.render.compose import disc_cover, gas_index, gas_index_fast, lut8, proxy_frame, sink_discs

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
    from plouf.render.compose import gas_index, splat_sph

    st = view()
    assert splat_sph(np.zeros((1, 3)), np.array([0.05]), 2.0, st, 32, 18).dtype == np.float64  # default: as before
    # two columns 1e-9 dex apart around a colour step boundary: float64 tells them apart, float32 cannot
    edge = 10 ** (st.clim[0] + 100 / 255 * (st.clim[1] - st.clim[0]))
    sig = np.array([[edge * (1 - 1e-9), edge * (1 + 1e-9)]])
    idx = gas_index(sig, st.clim)
    assert idx[0, 1] - idx[0, 0] == 1


def test_proxy_projection_in_float32_is_project():
    """splat_sph's float32 projection: project()'s screen positions (lens shift included), behind the camera dropped."""
    from plouf.path.camera import project
    from plouf.render.compose import _project_f32

    st = view()
    st.shift = 0.1
    pts = np.random.default_rng(2).normal(scale=4.0, size=(2000, 3))
    sx, sy, ipix, front = _project_f32(st, pts, 320, 180)
    rx, ry, z = project(st, pts, 320, 180)
    np.testing.assert_array_equal(front, np.flatnonzero(np.isfinite(rx)))
    np.testing.assert_allclose(sx, rx[front], rtol=1e-5, atol=1e-2)  # float32: ~1e-6 relative (far off-screen too)
    np.testing.assert_allclose(sy, ry[front], rtol=1e-5, atol=1e-2)
    np.testing.assert_allclose(1 / ipix, pixel_size(st, z[front], 180), rtol=1e-5)


def test_disc_cover_with_no_disc_on_the_frame():
    """Discs all off the frame (moving close to the gas, the cores behind or beside): nothing covered, no error."""
    from plouf.render.compose import disc_cover

    pix, T = disc_cover(90, 160, np.array([-50.0, 400.0, np.nan]), np.array([20.0, 30.0, 5.0]), np.array([3.0, 10.0, 2.0]))
    assert pix.shape == T.shape == (0,) and pix.dtype == np.int64


def test_disc_cover_of_discs_wider_than_the_frame():
    """The camera next to / inside a core: the disc is drawn on the frame only (no window of its size), same pixels."""
    from plouf.render.compose import disc_cover

    ny, nx, pad = 60, 100, 300  # on a frame padded by pad px the same discs are small: the windowed path
    sx, sy, rad = np.array([-120.0, 50.3, 20.0]), np.array([30.7, 200.0, 10.0]), np.array([150.0, 170.4, 2.5])
    pix, T = disc_cover(ny, nx, sx, sy, rad)
    big_pix, big_T = disc_cover(ny + 2 * pad, nx + 2 * pad, sx + pad, sy + pad, rad)
    ref = np.ones((ny + 2 * pad, nx + 2 * pad))
    ref.reshape(-1)[big_pix] = big_T
    got = np.ones((ny, nx))
    got.reshape(-1)[pix] = T
    np.testing.assert_allclose(got, ref[pad:-pad, pad:-pad])
    assert (got < 1).any() and (got == 0).any()
    huge = disc_cover(ny, nx, np.array([50.0]), np.array([30.0]), np.array([1e12]))  # inside the core: all covered, at once
    assert len(huge[0]) == nx * ny and (huge[1] == 0).all()


@pytest.mark.parametrize("cores", [[[0.0, 0.0, -30.0]], [[0.0, 0.0, -30.0], [0.0, -10.0, 0.0]]])
def test_frames_with_the_camera_next_to_cores(cores):
    """A core behind the camera (no disc on the frame) and one around it (a disc wider than the frame)."""
    from plouf.path.campath import DEFAULT_LOOK
    from plouf.render.compose import proxy_frame

    st = CamState(pos=[0, -10.01, 0], target=[0, 0, 0], up=[0, 0, 1])
    sinks = {"core_pos": np.array(cores), "core_racc": np.full(len(cores), 0.5)}
    sigma = np.full((90, 160), 10.0)
    for look in (dict(DEFAULT_LOOK, sinks="cluster"), dict(DEFAULT_LOOK, sinks="cluster", show_gas=False)):
        assert proxy_frame(sigma, st, look, sinks).shape == (90, 160)
        assert compose(sigma, st, look, sinks).shape == (90, 160, 3)
