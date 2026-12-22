# plouf: camera paths through SPH simulations, rendered with shamrock
# Copyright (c) 2026 the plouf authors
# SPDX-License-Identifier: CECILL-2.1
# plouf is licensed under the CeCILL 2.1 License, see LICENSE for more information

"""Gas colours, proxy splats, cores (render/compose.py) and the overlays (render/overlays.py)."""

import numpy as np
import pytest

from plouf.path.camera import CamState, pixel_size
from plouf.render.compose import compose, core_radius, gas_rgb, lut
from plouf.render.legend import Legend
from plouf.render.overlays import ANCHORS, draw_overlays, patches

LOOK = {"cmap": "inferno", "show_gas": True, "show_cores": True, "core_radius": None, "core_color": [1.0, 0.27, 0.0],
        "sinks": "cluster"}


def time_look(**opts):
    return {"overlays": {"time": opts}}


def view():
    return CamState(pos=[0, -10, 0], target=[0, 0, 0], up=[0, 0, 1], clim=(0.0, 2.0))


def test_gas_rgb_maps_the_log_range_to_the_colormap():
    rgb = gas_rgb(np.array([[1e-5, 1.0, 100.0, 1e9]]), (0.0, 2.0), "inferno")
    np.testing.assert_array_equal(rgb[0, 0], lut("inferno")[0])
    np.testing.assert_array_equal(rgb[0, 1], lut("inferno")[0])
    np.testing.assert_array_equal(rgb[0, 2], lut("inferno")[255])
    np.testing.assert_array_equal(rgb[0, 3], lut("inferno")[255])


def test_core_radius_physical_or_override():
    sinks = {"core_racc": np.array([0.02, 0.03])}
    np.testing.assert_array_equal(core_radius(LOOK, sinks), [0.02, 0.03])
    assert core_radius(dict(LOOK, core_radius=0.3), sinks) == 0.3
    np.testing.assert_array_equal(core_radius(dict(LOOK, core_radius=0.0), sinks), [0.02, 0.03])


def test_compose_draws_cores_stars_and_overlays():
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
    lab = compose(sigma, st, dict(LOOK, label_size=200), None, None, Legend(time="t = 1.00 Myr"))  # 18 px on this 100 px frame
    changed = (lab != compose(sigma, st, LOOK, None, None, None)).any(axis=2)
    assert changed[60:, 100:].any() and not changed[:60].any()  # text bottom right
    assert lab[changed].max() > 240  # in white
    dark = compose(sigma, st, dict(LOOK, show_gas=False, show_cores=False), sinks, None, None)
    assert dark.max() == 0


def test_time_label_size_is_a_parameter_scaled_with_the_frame_height():
    """size px on a 1080 px tall frame: twice the size -> twice as tall, same look in a draft."""

    def text_height(ny, size):
        img = draw_overlays(np.zeros((ny, 2 * ny, 3), np.uint8), time_look(size=size), Legend(time="t = 1.00 Myr"))
        rows = np.flatnonzero(img.max(axis=(1, 2)) > 128)
        return rows[-1] - rows[0] + 1

    h = text_height(1080, 36)
    assert h > 20  # a scalable font, not the 11 px bitmap fallback
    assert text_height(1080, 72) == pytest.approx(2 * h, rel=0.1)
    assert text_height(540, 36) == pytest.approx(h / 2, rel=0.1)


def test_overlays_are_placed_at_their_anchor():
    """The text stays whole inside the frame, in the third of it its anchor names."""
    nx, ny = 600, 300
    for anchor in ANCHORS:
        img = draw_overlays(np.zeros((ny, nx, 3), np.uint8), time_look(size=72, anchor=anchor), Legend(time="t = 1.0"))
        y, x = np.nonzero(img.max(axis=2))
        assert 0 < x.min() and x.max() < nx - 1 and 0 < y.min() and y.max() < ny - 1
        col = "left" if x.mean() < nx / 3 else "right" if x.mean() > 2 * nx / 3 else ""
        row = "top" if y.mean() < ny / 3 else "bottom" if y.mean() > 2 * ny / 3 else ""
        assert f"{row} {col}".strip() == anchor


def test_overlays_opacity_and_what_is_not_drawn():
    img = np.full((108, 200, 3), 100, np.uint8)
    leg = Legend(time="t = 1.0")
    full, half = (draw_overlays(img, time_look(size=300, opacity=a), leg) for a in (1.0, 0.5))
    assert full.max() == 255 and abs(int(half.max()) - (100 + 155 / 2)) <= 1  # white over grey, half of it
    assert (img == 100).all()  # the frame given is not modified
    for look, legend in ((time_look(show=False), leg), (time_look(), Legend()), (time_look(), None)):
        assert patches(look, legend, 200, 108) == [] and draw_overlays(img, look, legend) is img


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
    from plouf.render.proxy import proxy_frame

    st = CamState(pos=[0, -10.01, 0], target=[0, 0, 0], up=[0, 0, 1])
    sinks = {"core_pos": np.array(cores), "core_racc": np.full(len(cores), 0.5)}
    sigma = np.full((90, 160), 10.0)
    for look in (dict(DEFAULT_LOOK, sinks="cluster"), dict(DEFAULT_LOOK, sinks="cluster", show_gas=False)):
        assert proxy_frame(sigma, st, look, sinks).shape == (90, 160)
        assert compose(sigma, st, look, sinks).shape == (90, 160, 3)


def test_layers_compose():
    """One layer as a list is the array path, pixel for pixel; several are blended (first opaque, the next by their colormap position)."""
    from plouf.path.campath import DEFAULT_LAYER_LOOK
    from plouf.render.compose import _quantize, gas_index

    st = view()
    rng = np.random.default_rng(1)
    a, b = 10 ** rng.uniform(-1, 4, (90, 160)), 10 ** rng.uniform(-1, 4, (90, 160))
    sinks = {"core_pos": np.array([st.target]), "core_racc": np.array([0.05])}
    stars = rng.uniform(0, 1, (90, 160, 4)) * [1, 1, 1, 0.5]
    gas = dict(DEFAULT_LAYER_LOOK)
    for star_layer in (None, stars):
        ref = compose(a, st, LOOK, sinks, star_layer, None)
        np.testing.assert_array_equal(compose([(a, gas)], st, LOOK, sinks, star_layer, None), ref)
    dust = dict(DEFAULT_LAYER_LOOK, cmap="viridis", clim=(0.0, 2.0), opacity=0.5)
    got = compose([(a, gas), (b, dust)], st, dict(LOOK, show_cores=False), None, None, None)
    alpha = 0.5 * gas_index(b, (0.0, 2.0)).astype(float)[..., None] / 255
    want = gas_rgb(a, st.clim, "inferno") * (1 - alpha) + gas_rgb(b, (0.0, 2.0), "viridis") * alpha
    np.testing.assert_array_equal(got, _quantize(want))
    black = compose([], st, dict(LOOK, show_cores=False), None, None, None, shape=(90, 160))
    assert black.shape == (90, 160, 3) and not black.any()


def test_colormap_fade_mixes_the_colours():
    """A key's colormap fade: the colours of the two colormaps mixed, pixel for pixel, with or without stars."""
    from plouf.path.campath import DEFAULT_LAYER_LOOK
    from plouf.render.compose import _quantize
    from plouf.render.proxy import proxy_frame

    st = view()
    sigma = 10 ** np.random.default_rng(2).uniform(-1, 4, (90, 160))
    fade = (("inferno", 0.3), ("viridis", 0.7))
    want = _quantize(0.3 * gas_rgb(sigma, st.clim, "inferno").astype(float) + 0.7 * gas_rgb(sigma, st.clim, "viridis").astype(float))
    look = dict(LOOK, show_cores=False)
    st.layers = {"gas": {"cmap": fade}}  # as CameraPath.evaluate gives it between two keys
    np.testing.assert_array_equal(compose(sigma, st, look, None, None, None), want)
    np.testing.assert_array_equal(compose([(sigma, dict(DEFAULT_LAYER_LOOK, cmap=fade))], st, look, None, None, None), want)
    stars = np.zeros((90, 160, 4))
    np.testing.assert_array_equal(compose(sigma, st, look, None, stars, None), want)  # the shade kernel path
    px = proxy_frame(sigma.astype(np.float32), st, look)  # the proxy: weights rounded to 1/32, about the same colours
    rgb = np.stack([(px >> 16) & 255, (px >> 8) & 255, px & 255], axis=-1).astype(int)
    assert np.abs(rgb - want.astype(int)).mean() < 3


def test_quantity_layers_draw_nothing_where_nothing_is_seen():
    """A layer drawn as a quantity: NaN pixels black alone, the layers under it over them; a linear scale across its range."""
    from plouf.path.camera import CamState
    from plouf.render.compose import compose
    from plouf.render.proxy import proxy_frame

    st = CamState(pos=[0, -5, 0], target=[0, 0, 0], up=[0, 0, 1], clim=(-10.0, 10.0))
    v = np.array([[-10.0, 0.0, 10.0, np.nan]])
    look = {"layers": {"gas": {"quantity": "vx", "scale": "linear", "cmap": "gray"}}, "show_cores": False}
    img = compose(v, st, look)
    assert img[0, :, 0].tolist()[:1] == [0] and 120 <= img[0, 1, 0] <= 135 and img[0, 2, 0] == 255 and img[0, 3].tolist() == [0, 0, 0]
    px = proxy_frame(v.astype(np.float32), st, look)
    assert (px[0] & 255).tolist()[3] == 0 and abs(int(px[0, 1] & 255) - int(img[0, 1, 0])) <= 2  # the instant view alike
    col = np.full((1, 4), 1e3)  # a column under it, white in its range
    look2 = {"layers": {"dust/0": {"cmap": "gray", "clim": (0.0, 3.0)}, "gas": {"quantity": "vx", "scale": "linear", "cmap": "gray"}},
             "show_cores": False}  # fmt: skip
    img2 = compose([(col, dict(look2["layers"]["dust/0"], opacity=1.0, quantity=None, scale="log")),
                    (v, dict(look2["layers"]["gas"], clim=(-10.0, 10.0), opacity=1.0))], st, look2)  # fmt: skip
    assert img2[0, 3].tolist() == [255, 255, 255]  # nothing seen of the gas: the layer under it
