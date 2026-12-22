# plouf: camera paths through SPH simulations, rendered with shamrock
# Copyright (c) 2026 the plouf authors
# SPDX-License-Identifier: CECILL-2.1
# plouf is licensed under the CeCILL 2.1 License, see LICENSE for more information

"""The scientific figure (render/figure.py) and the camera of its window (path/camera.py window_state)."""

import numpy as np
import pytest
from PIL import Image

from plouf.path.camera import CamState, project, window_state
from plouf.path.campath import new_look
from plouf.render.figure import FORMATS, axes_of, axis_name, make_figure, save_figure
from plouf.render.legend import Colorbar, Legend

BARS = (Colorbar("gas: log Σ [M☉/pc²]", -3.3, 0.9, "inferno"), Colorbar("dust/1: vx [km/s]", -2.0, 2.0, "coolwarm"))


def camera(**kw):
    return CamState(**{**dict(pos=[2, -5, 3], target=[0.4, -0.2, 0.1], up=[0, 0, 1], ortho=True), **kw})


def legend(st, unit=1.0, bars=BARS):
    return Legend("t = 1.00 Myr", st.frame_height * unit, "au", bars)


def test_axis_names():
    s = 0.5**0.5
    assert axis_name([1, 0, 0]) == ("x", 1) and axis_name([0, -1, 0]) == ("y", -1) and axis_name([0, 1e-9, 1]) == ("z", 1)
    assert axis_name([s, s, 0]) == ("0.71 x + 0.71 y", 1)
    assert axis_name([-s, 0, s]) == ("−0.71 x + 0.71 z", 1)
    assert axis_name([(1 - 0.004**2) ** 0.5, 0, -0.004]) == ("1.000 x − 0.004 z", 1)  # nearly x is not x


@pytest.mark.parametrize("pos", [[0.4, -5, 0.1], [0.4, 5, 0.1], [-5, -0.2, 0.1], [2, -5, 3]])
def test_axes_are_the_simulation_coordinates(pos):
    """A point of the simulation is, on the axes, at the combination of its coordinates their labels say."""
    nx, ny, unit = 300, 200, 206.0
    st = camera(pos=pos)
    p = st.target + np.random.default_rng(1).normal(scale=0.5, size=(20, 3))
    sx, sy, _ = project(st, p, nx, ny)
    basis = dict(zip("xyz", np.eye(3)))
    for (label, first, last), t, v in zip(axes_of(st, legend(st, unit), nx, ny), (sx / nx, 1 - sy / ny), st.basis()[1:]):
        name = label.removesuffix(" [au]")
        want = p @ (basis[name] if name in basis else v) * unit
        np.testing.assert_allclose(first + t * (last - first), want, rtol=1e-9, atol=1e-6)


@pytest.mark.parametrize("slice", [False, True])
def test_window_state_is_a_crop_of_the_view(sim, slice):
    """Same points at the same places, and the same picture up to the sampling of the pixels."""
    from plouf.scenes import make_scene

    st = camera(target=[0, 0, 0], slice=slice)
    nx, ny = 320, 200
    x0, y0, w, h = 40, 30, 200, 120  # the window [px]
    win = window_state(st, (x0 + w / 2 - nx / 2) / ny, (y0 + h / 2 - ny / 2) / ny, h / ny)
    p = np.random.default_rng(0).normal(size=(50, 3))
    a, b = project(st, p, nx, ny), project(win, p, w, h)
    np.testing.assert_allclose(b[0], a[0] - x0, atol=1e-9)
    np.testing.assert_allclose(b[1], a[1] - y0, atol=1e-9)
    assert abs((win.target - st.target) @ st.basis()[0]) < 1e-12  # the same plane
    sc = make_scene("native", "0:0", "phantom")
    sc.load(sim.dumps[0], "phantom", ["gas"])
    full, crop = sc.column(st, nx, ny), sc.column(win, w, h)
    inner = full[y0 : y0 + h, x0 : x0 + w]
    assert np.abs(crop - inner).max() < 0.01 * full.max()


def test_figure_holds_the_picture_pixel_for_pixel(tmp_path):
    st = camera()
    img = np.random.default_rng(0).integers(0, 256, (150, 240, 3), dtype=np.uint8)
    for i, opts in enumerate(({}, {"title": "A title", "font_size": 17.0, "dark": True})):
        f = str(tmp_path / f"{i}.png")
        save_figure(f, img, st, legend(st), {"time_opacity": 0.0, **opts})
        out = np.array(Image.open(f).convert("RGB"))
        assert (out[0] == (0 if opts else 255)).all() and (out[:, -1] == (0 if opts else 255)).all()  # its background, nothing cut
        inner = img[3:-3, 3:-3]  # (the frame is drawn over the edges)
        found = [
            (y, x) for y, x in np.argwhere((out == inner[0, 0]).all(axis=2))
            if out[y : y + 144, x : x + 234].shape == inner.shape and (out[y : y + 144, x : x + 234] == inner).all()
        ]  # fmt: skip
        assert len(found) == 1


def test_figure_contents():
    st = camera()
    img = np.zeros((90, 160, 3), np.uint8)
    fig = make_figure(img, st, legend(st), {"title": "costs 5$ {", "time_opacity": 0.4, "font_size": 9})
    ax, *caxes = fig.axes
    assert ax.get_title() == "costs 5$ {"  # not valid math: as it is
    assert [t.get_text() for t in ax.texts] == ["t = 1.00 Myr"] and ax.texts[0].get_alpha() == 0.4
    assert ax.get_ylim()[1] - ax.get_ylim()[0] == pytest.approx(st.frame_height)
    assert [c.get_ylabel() for c in caxes] == [b.label for b in BARS]
    np.testing.assert_allclose([c.get_ylim() for c in caxes], [(b.lo, b.hi) for b in BARS])
    assert {t.get_fontsize() for a in fig.axes for t in (a.xaxis.label, a.yaxis.label, *a.get_yticklabels())} == {9.0}
    renderer = fig.canvas.get_renderer()
    boxes = [a.get_tightbbox(renderer) for a in fig.axes]
    assert all(b.x0 > a.x1 for a, b in zip(boxes, boxes[1:]))  # side by side
    assert all(b.x0 > 0 and b.y0 > 0 and b.x1 < fig.bbox.width and b.y1 < fig.bbox.height for b in boxes)
    assert not make_figure(img, st, legend(st), {"time_opacity": 0.0}).axes[0].texts
    assert len(make_figure(img, st, legend(st, bars=())).axes) == 1
    with pytest.raises(ValueError, match="orthographic"):
        make_figure(img, camera(ortho=False), legend(st))


def test_figure_formats(tmp_path):
    st = camera()
    for ext in FORMATS:
        f = tmp_path / f"f.{ext}"
        save_figure(str(f), np.zeros((90, 160, 3), np.uint8), st, legend(st), {"title": "$t_0$"})
        assert f.read_bytes()[:4] == {"png": b"\x89PNG", "pdf": b"%PDF", "svg": b"<?xm"}[ext]


def test_figures_have_no_overlays_and_the_legend_of_the_overlays(sim):
    """The renderer gives the figure the legend its overlays write; the picture it is drawn from has none of them (watermark)."""
    from plouf.render.frame import FrameRenderer
    from plouf.scenes import make_scene

    sc = make_scene("native", "0:0", "phantom")
    sc.load(sim.dumps[1], "phantom", ["gas"])
    look, st = new_look(), camera()
    look["overlays"]["watermark"]["text"] = "Me"
    r = FrameRenderer(sc)
    leg = r.legend(st, look)
    assert leg.time == "t = 0.10 Myr" and [b.label for b in leg.colorbars] == ["log Σ [M☉/pc²]"]
    bare = r.render(st, 160, 90, look, overlays=False)
    for o in look["overlays"].values():
        o["show"] = False
    np.testing.assert_array_equal(bare, r.render(st, 160, 90, look))
