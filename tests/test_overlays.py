# plouf: camera paths through SPH simulations, rendered with shamrock
# Copyright (c) 2026 the plouf authors
# SPDX-License-Identifier: CECILL-2.1
# plouf is licensed under the CeCILL 2.1 License, see LICENSE for more information

"""The marks over the picture (render/overlays.py) and what they say (render/legend.py)."""

import itertools

import numpy as np
import pytest

from plouf.data.units import length_label, number
from plouf.path.camera import CamState, project
from plouf.path.campath import DEFAULT_OVERLAYS, CameraPath, new_look
from plouf.render.colormaps import lut, quantize
from plouf.render.legend import Colorbar, Legend, make_legend
from plouf.render.overlays import ANCHORS, COLORBAR_LENGTH, ORIENTATIONS, SCALE_BAR_MAX, draw_overlays, patches, round_below, text_font, ticks

PC = {"udist": 3.086e18, "umass": 1.989e33, "utime": 3.15e13}


def only(name, **opts):
    """A look showing one overlay."""
    return {"overlays": {n: {"show": n == name, **(opts if n == name else {})} for n in DEFAULT_OVERLAYS}}


def time_look(**opts):
    return {"overlays": {"time": opts}}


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


def test_shown_by_default():
    assert [n for n, o in new_look()["overlays"].items() if o["show"]] == ["time", "watermark"]
    assert len(patches(new_look(), Legend(time="t = 1.0"), 192, 108)) == 1  # (a watermark nobody signed is nothing)


def test_older_paths_have_no_watermark():
    for look in ({"time_label": True}, {"overlays": {"time": {"size": 20.0}}}):
        assert CameraPath.from_dict({"look": look}).look["overlays"]["watermark"]["show"] is False
    signed = {"overlays": {"watermark": {"text": "me"}}}
    w = CameraPath.from_dict({"look": signed}).look["overlays"]["watermark"]
    assert w["show"] and w["text"] == "me"


def test_watermark_ends_with_a_copyright_sign():
    """Added once; nothing drawn without a text."""

    def draw(text):
        return draw_overlays(np.zeros((1080, 1920, 3), np.uint8), only("watermark", text=text), Legend())

    assert draw("Me").any()
    np.testing.assert_array_equal(draw("Me"), draw("Me ©"))
    assert (draw("Me") != draw("Me ®")).any()
    assert not draw(" ").any() and not draw("").any()


def test_round_numbers():
    assert [round_below(x) for x in (1.0, 1.9, 2.0, 4.99, 5.0, 9.9, 0.03, 730.0)] == [1, 1, 2, 2, 5, 5, 0.02, 500]
    assert [number(x) for x in (0.05, 200.0, 2e-5, 1e5, -1e5, -2.5e6, 0)] == ["0.05", "200", "2×10⁻⁵", "10⁵", "-10⁵", "-2.5×10⁶", "0"]
    assert length_label(0.5, "pc") == "0.5 pc" and length_label(2.0, "code") == "2 (code)"
    assert ticks(-3.3, 0.9) == [(-3, "-3"), (-2, "-2"), (-1, "-1"), (0, "0")]
    assert [t for _, t in ticks(-0.25, 0.25)] == ["-0.2", "-0.1", "0.0", "0.1", "0.2"]
    assert [t for _, t in ticks(-2.5e5, 2.5e5)] == ["-2×10⁵", "-10⁵", "0", "10⁵", "2×10⁵"]
    assert ticks(1.0, 1.0) == [] and ticks(float("nan"), 1.0) == []
    rng = np.random.default_rng(0)
    for lo, w in zip(rng.normal(scale=100, size=200), 10 ** rng.uniform(-6, 6, 200)):
        t = ticks(lo, lo + w)
        assert 2 <= len(t) <= 8 and all(lo - 1e-3 * w <= v <= lo + 1.001 * w for v, _ in t)


def test_the_font_has_the_signs_of_the_units():
    f = text_font(40)
    missing = f.getmask("\ufffe").getbbox(), bytes(f.getmask("\ufffe"))
    for c in "☉⊕Σρ×⁻⁰¹²³⁴⁵⁶⁷⁸⁹³°":
        assert (f.getmask(c).getbbox(), bytes(f.getmask(c))) != missing, c


@pytest.mark.parametrize("ortho", [False, True])
@pytest.mark.parametrize("fov", [3.0, 45.0, 100.0])
def test_scale_bar_is_its_length_at_the_target(ortho, fov):
    """Drawn as long as project() shows that length on the plane through the target; in orthographic at any depth."""
    nx, ny = 1600, 900
    st = CamState(pos=[1, -7, 2], target=[0.3, 0, 0], up=[0, 0, 1], fov=fov, ortho=ortho)
    leg = make_legend(st, new_look(), PC, None, lambda *a: ("", 1.0))
    img = draw_overlays(np.zeros((ny, nx, 3), np.uint8), only("scale_bar"), leg)
    cols = np.flatnonzero((img[-60:] == 255).all(axis=2).sum(axis=0) > 6)  # its upright ends
    length = round_below(SCALE_BAR_MAX * st.frame_height)
    d, r, _ = st.basis()
    for depth in (0.0, 5.0) if ortho else (0.0,):
        p = st.target + depth * d
        x = project(st, np.array([p, p + length * r]), nx, ny)[0]
        assert cols[-1] + 1 - cols[0] == pytest.approx(x[1] - x[0], abs=1.5)


def test_colorbar_ticks_are_at_their_colours():
    """The colour beside each tick is the one compose gives its value; a fade between colormaps too."""
    from plouf.render.compose import layer_index

    ny, nx = 1080, 1920
    for cmap in ("viridis", (("inferno", 0.25), ("viridis", 0.75))):
        cb = Colorbar("log Σ [g/cm²]", -3.3, 0.9, cmap)
        (x, y, px), = patches(only("colorbar"), Legend(colorbars=(cb,)), nx, ny)
        h = round(COLORBAR_LENGTH * ny)
        assert 0 <= x and x + px.shape[1] - 26 <= nx  # (its margin is transparent)
        top = (ny - h) / 2 - y
        for v, _ in ticks(cb.lo, cb.hi):
            row = int(top + h * (1 - (v - cb.lo) / (cb.hi - cb.lo)))
            idx = layer_index(np.array([[v]]) * 0 + 10.0**v, {"clim": (cb.lo, cb.hi)}, None)[0, 0]
            np.testing.assert_allclose(px[row, 26 + 3, :3], lut(cmap)[idx] * 255, atol=5)
            assert px[row, 26 + 3, 3] == 255


def test_lying_colorbar():
    """Ticks at their colours, no texts touching each other, all of it in the frame; several bars under each other."""
    ny, nx = 1080, 1920
    text = Colorbar("vx [km/s]", -2.5e5, 2.5e5, "viridis")  # wide values
    for size in (26, 60):
        for cb in (Colorbar("log Σ [g/cm²]", -3.3, 0.9, "viridis"), text):
            look = only("colorbar", orientation="horizontal", anchor="bottom", size=size)
            (x, y, px), = patches(look, Legend(colorbars=(cb,)), nx, ny)
            n = round(COLORBAR_LENGTH * ny)
            bar = round(0.7 * size)
            row = size + round(1.4 * size) + bar // 3  # in the bar, above its ticks (after the margin)
            ref = quantize(lut("viridis"))
            ends = [int(np.flatnonzero((px[row, :, :3] == ref[k]).all(axis=1))[i]) for k, i in ((0, 0), (255, -1))]
            assert ends[1] - ends[0] + 1 == n and x + (ends[0] + ends[1]) / 2 == pytest.approx(nx / 2, abs=size)
            white = (px[size + round(1.4 * size) + bar - 2, :, :3] == 255).all(axis=1)
            at = np.flatnonzero(white[ends[0] + 3 : ends[1] - 3]) + 3  # its ticks
            values = cb.lo + (at + 0.5) / n * (cb.hi - cb.lo)
            candidates = [v for least in (3, 2, 1) for v, _ in ticks(cb.lo, cb.hi, least)]
            assert len(at) and all(min(abs(v - c) for c in candidates) < 0.01 * (cb.hi - cb.lo) for v in values)
            texts = (px[size + round(1.8 * size) + bar :, :, :3] > 200).all(axis=2) & (px[size + round(1.8 * size) + bar :, :, 3] > 200)
            inked = np.flatnonzero(texts.any(axis=0))
            assert 1 <= (np.diff(inked) > 0.3 * size).sum() + 1 <= 8  # separate texts
    (_, _, one), = patches(only("colorbar", orientation="horizontal"), Legend(colorbars=(text,)), nx, ny)
    (_, _, two), = patches(only("colorbar", orientation="horizontal"), Legend(colorbars=(text, text)), nx, ny)
    assert two.shape[1] == one.shape[1] and two.shape[0] > 1.5 * one.shape[0]


@pytest.mark.parametrize("ny", [270, 1080])
def test_vertical_marks_are_the_lying_ones_turned(ny):
    """Every overlay: the same mark a quarter turn anticlockwise, at its anchor; the scale bar keeps its length. The colorbar has its own upright layout."""
    leg = Legend("t = 1.0 Myr", 3.0, "pc", (Colorbar("a", 0, 1, "inferno"),))
    nx = ny * 16 // 9

    def drawn(name, orientation, anchor):
        look = only(name, orientation=orientation, anchor=anchor, opacity=1.0, **({"text": "Me"} if name == "watermark" else {}))
        img = draw_overlays(np.zeros((ny, nx, 3), np.uint8), look, leg)
        ys, xs = np.nonzero(img.any(axis=2))
        return img[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1], (xs.min(), nx - 1 - xs.max(), ys.min(), ny - 1 - ys.max())

    for name in DEFAULT_OVERLAYS:
        for anchor in ("top left", "bottom right"):
            (a, _), (b, edges) = (drawn(name, o, anchor) for o in ("horizontal", "vertical"))
            assert b.shape[0] > b.shape[1] and a.shape[1] > a.shape[0]
            size = DEFAULT_OVERLAYS[name]["size"] * ny / 1080
            near = (edges[0], edges[2]) if anchor == "top left" else (edges[1], edges[3])
            assert all(0.4 * size <= e <= 2 * size + 2 for e in near)
            if name != "colorbar":
                turned = np.rot90(a)
                assert np.abs(np.subtract(turned.shape, b.shape)).max() <= 1  # (the position's fraction of a pixel)
                assert abs(turned.astype(float).mean() / b.mean() - 1) < 0.05


def test_marks_are_readable_on_any_background():
    """White, with a dark outline that stays close to them, at any resolution."""
    leg = Legend("t = 1.0 Myr", 3.0, "pc")
    for ny in (270, 1080, 2160):
        for name in ("time", "scale_bar"):
            white = np.full((ny, 2 * ny, 3), 255, np.uint8)
            img = draw_overlays(white, only(name, size=36), leg)[..., 0]
            on_black = draw_overlays(0 * white, only(name, size=36), leg)[..., 0]
            assert img.min() < 80 and on_black.max() > 240
            ys, xs = np.nonzero(img < 250)
            yb, xb = np.nonzero(on_black > 128)
            reach = max(xb.min() - xs.min(), xs.max() - xb.max(), yb.min() - ys.min(), ys.max() - yb.max())
            assert 1 <= reach <= max(3, 0.25 * 36 * ny / 1080)


def test_marks_at_one_anchor_do_not_overlap():
    leg = Legend("t = 1.0 Myr", 3.0, "pc", (Colorbar("a", 0, 1, "inferno"), Colorbar("b", 0, 1, "magma")))
    for anchor, orientation in itertools.product(ANCHORS, ORIENTATIONS):
        look = {"overlays": {n: {"show": True, "anchor": anchor} for n in DEFAULT_OVERLAYS}}
        look["overlays"]["watermark"]["text"] = "Me"
        for o in look["overlays"].values():
            o["orientation"] = orientation
        seen = np.zeros((1080, 1920), int)
        for x, y, px in patches(look, leg, 1920, 1080):
            ys, xs = np.nonzero(px[..., 3])
            assert xs.min() + x >= 0 and ys.min() + y >= 0 and xs.max() + x < 1920 and ys.max() + y < 1080
            seen[ys + y, xs + x] += 1
        assert seen.max() == 1


def test_layers_are_named_when_there_are_several():
    look = new_look()
    look["layers"]["dust/1"] = {"show": True, "quantity": "vx", "scale": "linear", "clim": [-2e5, 2e5]}
    st = CamState(pos=[0, -5, 0], target=[0, 0, 0], up=[0, 0, 1], clim=(-4.0, -1.0))
    disp = lambda name, q, s: ("km/s", 1e5) if q else ("g/cm²", 1.0)  # noqa: E731
    a, b = make_legend(st, look, PC, 1.0, disp).colorbars
    assert (a.label, a.lo, a.hi) == ("gas: log Σ [g/cm²]", -4, -1) and (b.label, b.lo, b.hi) == ("dust/1: vx [km/s]", -2, 2)
    assert len(make_legend(st, look, PC, 1.0, disp, names=["gas"]).colorbars) == 1  # a layer this dump does not have


def test_shamrock_scenes_name_their_columns_unit():
    """(No shamrock needed: it is imported when a dump is loaded.)"""
    from types import SimpleNamespace

    from plouf.scenes.shamrock.sph import ShamrockSPHScene

    unit, cgs = ShamrockSPHScene.display(SimpleNamespace(code_units=PC), "gas", None, {"column": "g/cm²"}, False)
    assert (unit, cgs) == ("g/cm²", 1.0)
